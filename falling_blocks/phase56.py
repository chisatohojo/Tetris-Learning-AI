"""Afterstate study supervisor. Workers import torch only after admission."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import time

from .phase4 import ROOT, benchmark_location, load, location, pilot_sample, save, tail
from .phase54 import RewardStatus, run_stages, specification as previous
from .q_memory import GIB, Headroom, measure, run_lock
from .q_study_scheduler import MINIMUM, paths

OUTPUT = ROOT / "artifacts/phase56"
MODULE = "falling_blocks.phase56"
FACTORS = "ABCD"
PROFILES = {
    "cpu": ("cpu", True, 8, 128),
    "inline": ("cuda", False, 8, 128),
    "four": ("cuda", True, 4, 128),
    "eight": ("cuda", True, 8, 128),
    "split": ("cuda", True, 8, 64),
}


class StudyStatus(RewardStatus):
    names = {k: "AS-" + k for k in FACTORS}
    phase = "5.6"


def specification():
    manifest = previous()
    manifest["settings"] = dict(scheduler=manifest["settings"]["scheduler"],
                                base_commit="6d6e8df5c601df56af32ab498714e3fe306288fa",
                                reserved=[30000, 30199], factors=list(FACTORS),
                                pilot_pieces=14000, profiles={k:list(v) for k,v in PROFILES.items()})
    return manifest


def worker(stage, factor, seed, profile):
    manifest = load(OUTPUT / "manifest.json")
    folder = location(OUTPUT, factor, seed)
    if stage == "evaluation":
        from .phase56_evaluation import evaluate
        result = evaluate(manifest, factor, seed)
    else:
        from .after_learning import reward_spec
        from .q_variant_training import train
        if factor not in FACTORS or seed not in manifest["roots"]:
            raise ValueError("Unknown afterstate training job")
        if stage == "pilot":
            folder = benchmark_location(OUTPUT, factor, profile)
        else:
            profile = load(OUTPUT / "pilot/selection.json")["profile"]
        compute, processes, lanes, chunk = PROFILES[profile]
        config = dict(manifest["base"], seed=seed, deduplicate=True, afterstate=factor,
                      target_chunk=chunk, reward_experiment=reward_spec(factor))
        if stage == "pilot":
            end = manifest["settings"]["pilot_pieces"]
            config.update(pieces=end, checkpoints=[0, 10000, end], epsilon_decay=10000)
        result = train(config, folder, lanes, compute, manifest["protocol"]["seeds"]["train"],
                       device_name=compute, collector_processes=processes, retain_full_milestones=False)
    if stage != "pilot":
        save(paths(folder, stage)[0], result if result.get("paused") else {"complete": True})


def pilot(manifest, status):
    home = OUTPUT / "pilot"
    home.mkdir(exist_ok=True)
    path = home / "selection.json"
    if path.exists():
        return load(path)
    trials = []
    for key in PROFILES:
        folder = benchmark_location(OUTPUT, "D", key)
        reserve = Headroom(int(1.8*GIB), int((2.3 if key == "inline" else 2.9)*GIB), 700*2**20)
        if not measure()[0].allows(MINIMUM, reserve) and not (folder / "done.json").exists():
            trials.append(dict(success=False, device=key, reason="preflight reserve"))
            continue
        status.write(status.phase, "パイロット", method=key)
        trial = pilot_sample(OUTPUT, manifest, "D", key, MODULE)
        if trial["success"]:
            logs = tail(folder / "training.jsonl")
            warm = next(r for r in logs if r["placements"] == 10000)
            trial["early_rate"] = 5000 / logs[4]["elapsed_s"]
            trial["saved_rate"] = 4000 / (trial["elapsed_s"] - warm["elapsed_s"])
        trials.append(trial)
    eligible = [t for t in trials if t["success"]]
    if not eligible:
        raise MemoryError("No completed pilot")
    best = max(eligible, key=lambda t: t["saved_rate"])
    peak = Headroom(**best["peak_used"]).maximum(Headroom(GIB, 2*GIB, 600*2**20))
    rate = best["saved_rate"]
    # 3 full replays + optimizer, models, reward log, diagnostics and panel allowance.
    estimate = 20 * (3*(777*200000+9*2**20) + 16*1200000 + 200*2**20)
    selected = dict(profile=best["device"], rate=rate, peak=asdict(peak), trials=trials,
                    estimated_bytes=estimate, training_seconds_serial=20_000_000/rate)
    save(path, selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["all", "worker", "pilot"], nargs="?", default="all")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--job", choices=["pilot", "training", "evaluation"])
    parser.add_argument("--factor", choices=[*FACTORS, "immediate"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=list(PROFILES))
    args = parser.parse_args()
    if args.output.resolve() != OUTPUT:
        parser.error("Use the dedicated Phase 5.6 directory")
    if args.command == "worker":
        return worker(args.job, args.factor, args.seed, args.device)
    with run_lock(OUTPUT):
        if (OUTPUT / "analysis/done.json").exists():
            return
        manifest = specification()
        path = OUTPUT / "manifest.json"
        if path.exists() and load(path) != manifest:
            raise ValueError("Frozen study settings changed")
        save(path, manifest)
        jobs = [(factor, seed) for factor in FACTORS for seed in manifest["roots"]]
        status = StudyStatus(OUTPUT, jobs, 1000000)
        try:
            selection = pilot(manifest, status)
            if args.command == "pilot":
                return
            run_stages(manifest, status, selection, [("immediate", 0), *jobs], MODULE)
            status.write(status.phase, "集計・照合")
            from .phase56_analysis import analyze
            analyze(manifest)
            status.write(status.phase, "完了", ended=time(), remaining_s=0)
        except Exception as error:
            status.write(status.phase, "異常停止", error=str(error))
            raise


if __name__ == "__main__":
    main()
