"""Autonomous Phase 5.4/5.5 reward comparison with Phase 4 safety limits."""

import argparse
import shutil
from dataclasses import asdict
from pathlib import Path
from time import time

from .phase4 import (PROFILES, PREVIOUS, ROOT, Status, baseline_folder, benchmark_location,
                     load, location, pilot_sample, protocol_for, save, stage_file)
from .q_memory import GIB, Headroom, measure, run_lock
from .q_rewards import RECORD, RECIPES, recipe
from .q_study_scheduler import MINIMUM, paths, run_queue

OUTPUT = ROOT / "artifacts/phase54-55"
MODULE = "falling_blocks.phase54"
FACTORS = "BCDEFGHI"
A = "A"


class RewardStatus(Status):
    names = dict(zip(RECIPES, ("A 標準", "B +0.01", "C +0.1", "D +0.5", "E +1.0",
                               "F 空洞", "G 最大高", "H 凹凸", "I 合成")))
    phase = "5.4–5.5"

    def training(self, state, telemetry, rates, pending):
        # Pilot timings understate the cost of later greedy inference and saves.
        if not hasattr(self, "speeds"):
            self.speeds = {}
        for job in self.jobs:
            file = stage_file(location(self.output, *job), "training")
            if job not in self.speeds and file.is_file():
                self.speeds[job] = load(file)["pieces_per_s"]
        if self.speeds:
            rates = dict.fromkeys(rates, len(self.speeds) / sum(1/v for v in self.speeds.values()))
        super().training(state, telemetry, rates, pending)


def specification():
    manifest = protocol_for(load(ROOT / "configs/phase4.json"), PREVIOUS)
    protocol = manifest["protocol"]
    if (protocol["seeds"] != dict(train=[0, 9999], validation=[10000, 10099], final=[20000, 20199])
            or [(protocol["conditions"][s]["episodes"], protocol["conditions"][s]["piece_limit"])
                for s in "SL"] != [(200, 1000), (50, 10000)]):
        raise ValueError("Unexpected seed panel or evaluation budget")
    manifest["settings"] = dict(scheduler=manifest["settings"]["scheduler"], pilot_pieces=24000,
                                rewards={key: recipe(key) for key in RECIPES}, reserved=[30000, 30199],
                                base_commit="1cddea1c86f0be446af6ba05ebf4814b08c86654")
    for seed in manifest["roots"]:
        old = load(baseline_folder(PREVIOUS, seed) / "done.json")["metadata"]
        if old["workers"] != 8 or old["inference"] != "cuda" or old["condition"] != "DQN-C":
            raise ValueError("Expected the original eight-lane DQN-C")
    return manifest


def config_for(manifest, factor, seed, trial=False):
    config = dict(manifest["base"], seed=seed, deduplicate=True,
                  reward_experiment=manifest["settings"]["rewards"][factor])
    if trial:
        n = manifest["settings"]["pilot_pieces"]
        config.update(pieces=n, checkpoints=[0, 10000, n])
    return config


def worker(stage, factor, seed, device):
    manifest = load(OUTPUT / "manifest.json")
    trial = stage == "pilot"
    folder = benchmark_location(OUTPUT, factor, device) if trial else location(OUTPUT, factor, seed)
    if stage == "evaluation":
        from .phase54_evaluation import evaluate
        result = evaluate(manifest, factor, seed)
    else:
        if factor == A or factor not in FACTORS or seed not in manifest["roots"]:
            raise ValueError("Unexpected training job")
        from .q_variant_training import train
        profile = device if trial else load(OUTPUT / "pilot/selection.json")["profile"]
        compute, processes = PROFILES[profile]
        result = train(config_for(manifest, factor, seed, trial), folder, manifest["workers"], compute,
                       manifest["protocol"]["seeds"]["train"], device_name=compute,
                       retain_full_milestones=False, collector_processes=processes)
    if not trial:
        save(paths(folder, stage)[0], result if result.get("paused") else {"complete": True})


def pilot(manifest, status):
    home = OUTPUT / "pilot"
    home.mkdir(exist_ok=True)
    selection = home / "selection.json"
    if selection.exists():
        return load(selection)
    trials = []
    for profile in ("cpu", "cuda-inline", "cuda"):
        room, telemetry = measure()
        estimate = Headroom(int(1.8*GIB), int((2.2 if profile == "cuda-inline" else 2.7)*GIB), 450*2**20)
        if not room.allows(MINIMUM, estimate):
            trials.append(dict(success=False, device=profile, reason="preflight reserve"))
            continue
        status.write("5.4–5.5", "パイロット", method=f"I / {profile}")
        trials.append(pilot_sample(OUTPUT, manifest, "I", profile, MODULE))
    eligible = [t for t in trials if t["success"] and t["device"].startswith("cuda")]
    if not eligible:
        raise MemoryError("No safe CUDA pilot completed")
    best = max(eligible, key=lambda t: t["pieces_per_s"])
    runs = len(status.jobs)
    # Include startup/recovery overhead and extrapolate replay to full capacity.
    rate = best["pieces_per_s"]
    peak = Headroom(**best["peak_used"]).maximum(Headroom(GIB, 2*GIB, 400*2**20))
    estimated = runs * (3*(532*200000 + 8*2**20) + 16*1200000 +
                        RECORD.itemsize*1000000 + 50*2**20)
    result = dict(profile=best["device"], trials=trials, peak=asdict(peak), rate=rate,
                  training_seconds_serial=runs * 1000000 / rate, estimated_bytes=estimated)
    save(selection, result)
    return result


def supervise(manifest, status):
    frozen = OUTPUT / "manifest.json"
    if frozen.exists() and load(frozen) != manifest:
        raise ValueError("Reward protocol changed")
    save(frozen, manifest)
    selection = pilot(manifest, status)
    evaluate_jobs = [(k, s) for k in RECIPES for s in manifest["roots"]]
    run_stages(manifest, status, selection, evaluate_jobs, MODULE)
    status.write("5.4–5.5", "集計・照合")
    from .phase54_analysis import analyze
    analyze(manifest)
    status.write("5.4–5.5", "完了", ended=time(), remaining_s=0)


def run_stages(manifest, status, selection, evaluate_jobs, module):
    output = status.output
    if shutil.disk_usage(output).free < selection["estimated_bytes"] + 5*GIB:
        raise OSError("Insufficient storage")
    for stage in ("training", "evaluation"):
        training = stage == "training"
        jobs = status.jobs if training else evaluate_jobs
        rates = dict.fromkeys((f for f, _ in jobs), selection["rate"])
        peak = Headroom(**selection["peak"]) if training else Headroom(GIB, int(1.7*GIB), 0)

        def update(state, telemetry, pending):
            if training:
                status.training(state, telemetry, rates, pending)
            else:
                fields = {}
                if pending and not state["active"]:
                    key, reserve = next(iter(pending.items()))
                    status.waiting(fields, telemetry, key, reserve)
                done = sum(complete(job) for job in jobs)
                status.write(status.phase, "検証・S/L評価", method=f"{done}/{len(jobs)}  " + " ".join(state["active"]),
                             remaining_s=state["wall_s"]*(len(jobs)-done)/done if done else None, **fields)

        def complete(job):
            return stage_file(location(output, *job), stage).exists()

        elapsed, failed = run_queue(output, manifest, stage, jobs, lambda job: location(output, *job),
                                    complete, module=module, initial_peak=peak, on_update=update, protect_single=True,
                                    factor_peaks=dict.fromkeys(rates, peak), profile=selection["profile"])
        save(output / f"{stage}.json", dict(elapsed_s=elapsed, failed=failed))
        if failed:
            raise RuntimeError(f"{stage} incomplete: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["all", "worker", "pilot"], nargs="?", default="all")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--job")
    parser.add_argument("--factor", choices=list(RECIPES))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=list(PROFILES))
    args = parser.parse_args()
    if args.output.resolve() != OUTPUT:
        parser.error("Use the dedicated Phase 5.4–5.5 directory")
    if args.command == "worker":
        return worker(args.job, args.factor, args.seed, args.device)
    with run_lock(OUTPUT):
        if (OUTPUT / "analysis/done.json").exists():
            return
        manifest = specification()
        jobs = [(factor, seed) for factor in FACTORS for seed in manifest["roots"]]
        status = RewardStatus(OUTPUT, jobs, 1000000)
        try:
            if args.command == "pilot":
                path = OUTPUT / "manifest.json"
                if not path.exists():
                    save(path, manifest)
                return pilot(manifest, status)
            supervise(manifest, status)
        except Exception as error:
            status.write("5.4–5.5", "異常停止", error=str(error))
            raise


if __name__ == "__main__":
    main()
