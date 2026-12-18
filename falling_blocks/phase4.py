"""Unattended Phase 4 CNN/representation study with guarded, resumable jobs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep, time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from .phase21 import ROOT, load, save
from .q_memory import COMMIT_EMERGENCY_RESERVE, COMMIT_START_RESERVE, GIB, Headroom, measure, run_lock
from .q_study_scheduler import MINIMUM, ZERO, paths, run_queue

DEFAULT = ROOT / "artifacts/phase4"
PREVIOUS = ROOT / "artifacts/phase23-26"
NAMES = {"A": "MLP-Raw", "B": "MLP-Binary", "C": "CNN-Raw", "D": "CNN-Binary"}
PROFILES = {"cpu": ("cpu", True), "cuda": ("cuda", True),
            "cpu-lite": ("cpu", False), "cuda-inline": ("cuda", False)}
TRAINING = "学習"
END = "完了"


def location(output, factor, seed):
    return output / "runs" / factor / f"seed-{seed}"


def baseline_folder(previous, seed):
    return previous / "short/C" / f"seed-{seed}"


def protocol_for(settings, previous):
    baseline = load(previous / "manifest.json")
    base = load(ROOT / "configs/phase2.json")
    protocol = load(ROOT / "configs/phase1.json")
    if (settings["schema"] != 1 or settings["models"] != {
        "A": {"architecture": "mlp", "board": "raw"}, "B": {"architecture": "mlp", "board": "binary"},
        "C": {"architecture": "cnn", "board": "raw"}, "D": {"architecture": "cnn", "board": "binary"},
    } or settings["reserved_evaluation"] != [30000, 30199] or any(end >= 30000 for _, end in protocol["seeds"].values())
            or baseline["base"] != base or baseline["protocol"] != protocol
            or base["pieces"] != 1_000_000 or base["conditions"]["DQN-C"] != ["DQN", .995]
            or baseline["settings"]["factors"]["C"] != {"per": False, "deduplicate": True}):
        raise ValueError("Phase 4 requires the frozen Phase 2.4 recipe and separated evaluation seeds")
    roots = baseline["settings"]["roots"]
    if len(roots) != 5 or len(set(roots)) != 5 or baseline["execution"]["workers"] != 8:
        raise ValueError("Unexpected baseline pairing or number of environment lanes")
    for seed in roots:
        directory = baseline_folder(previous, seed)
        status = load(directory / "done.json")
        if (status["placements"] != 1_000_000 or status["updates"] != 247_500
                or status["metadata"]["config"] != {**base, "seed": seed, "deduplicate": True}
                or not (directory / "evaluation/done.json").is_file()):
            raise ValueError(f"Baseline C is incomplete for learning root {seed}")
    return {"settings": settings, "base": base, "protocol": protocol, "previous": str(previous),
            "roots": roots, "workers": baseline["execution"]["workers"], "collapse": baseline["collapse"]}


def config_for(manifest, factor, seed, pilot=False):
    config = {**manifest["base"], "seed": seed, "deduplicate": True,
              "model": manifest["settings"]["models"][factor]}
    if pilot:
        cap = manifest["settings"]["pilot_pieces"]
        config.update(pieces=cap, checkpoints=[0, 10000, cap])
    return config


def benchmark_location(output, factor, device):
    return output / "pilot" / device / factor


def execution_for(output):
    changed = output / "execution.json"
    return load(changed) if changed.exists() else load(output / "pilot/selection.json")


def worker(output, stage, factor, seed, device):
    manifest = load(output / "manifest.json")
    protocol = manifest["protocol"]
    if stage != "pilot":
        device = execution_for(output)["profile"]
    compute, collector_processes = PROFILES[device]
    cpu_runtime = output / "runtime/torch-cpu"
    if device == "cpu-lite" or stage == "evaluation" and (cpu_runtime / "torch").exists():
        sys.path.insert(0, str(cpu_runtime))
    if stage == "pilot":
        from .q_variant_training import train
        config = config_for(manifest, factor, seed, pilot=True)
        return train(config, benchmark_location(output, factor, device), manifest["workers"], compute,
                     protocol["seeds"]["train"], device_name=compute, retain_full_milestones=False,
                     collector_processes=collector_processes)
    folder = location(output, factor, seed)
    if stage == "training":
        from .q_variant_training import train
        result = train(config_for(manifest, factor, seed), folder, manifest["workers"], compute,
                       protocol["seeds"]["train"], device_name=compute, retain_full_milestones=False,
                       collector_processes=collector_processes, allow_collector_change=(output / "execution.json").exists())
    else:
        from .phase4_evaluation import evaluate
        result = evaluate(folder, protocol, config_for(manifest, factor, seed))
    marker, _, _ = paths(folder, stage)
    save(marker, result if result.get("paused") else {"complete": True})


def tail(path, limit=20):
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 32768))
            lines = stream.read().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines[-limit:]:
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeError):
            continue
    return rows


def stage_file(folder, stage):
    return folder / ("done.json" if stage == "training" else "evaluation/done.json")


class Status:
    names = NAMES
    phase = "4.1"

    def __init__(self, output, jobs, budget):
        self.output, self.jobs, self.budget = output, jobs, budget
        marker = output / "status.json"
        prior = load(marker) if marker.exists() else {}
        self.started = prior.get("started", time())

    def write(self, phase, stage, **fields):
        complete = sum(stage_file(location(self.output, *job), "training").is_file() for job in self.jobs)
        defaults = {"phase": phase, "stage": stage, "started": self.started, "done_runs": complete,
                    "total_runs": len(self.jobs), "placements": complete * self.budget,
                    "total_pieces": len(self.jobs) * self.budget, "run_budget": self.budget}
        save(self.output / "status.json", defaults | fields)

    def training(self, state, telemetry, rates, pending):
        train = []
        estimate = 0.
        pieces = 0
        for factor, seed in self.jobs:
            folder = location(self.output, factor, seed)
            if stage_file(folder, "training").is_file():
                pieces += self.budget
                continue
            if not folder.exists():
                estimate += self.budget / rates[factor]
                continue
            active = f"{factor}-{seed}" in state["active"]
            records = tail(folder / "training.jsonl", 5)
            if active and records:
                record = records[-1]
                step = record["placements"]
                rate = sum(r["pieces_per_s"] for r in records) / len(records)
                episodes = tail(folder / "episodes.jsonl", 64)
                scores = [r["score"] for r in episodes]
                train.append((factor, seed, step, rate, record["updates"], scores, [r["lines"] for r in episodes],
                              [r["pieces"] for r in episodes]))
            else:
                point = folder / "progress.json"
                step = load(point)["placements"] if point.exists() else 0
                rate = rates[factor]
            pieces += step
            estimate += (self.budget - step) / max(rate, 1)
        model = " / ".join(self.names[t[0]] for t in train) or "起動待ち"
        snap = {"method": model, "placements": pieces, "remaining_s": estimate / max(1, len(train)),
                "workers": len(state["active"]), "updates": sum(t[4] for t in train), "error": None}
        if pending and not state["active"]:
            key, reserve = min(pending.items(), key=lambda item: item[1].commit)
            self.waiting(snap, telemetry, key, reserve)
        if train:
            scores = [value for t in train for value in t[5]]
            lines = [value for t in train for value in t[6]]
            snap.update(seed=" / ".join(str(t[1]) for t in train), run_pieces=train[0][2], pieces_per_s=sum(t[3] for t in train),
                        max_score=max(scores, default=0), mean_score=round(sum(scores) / max(1, len(scores)), 2),
                        max_lines=max(lines, default=0))
            if self.phase != "4.1":
                lengths = [value for t in train for value in t[7]]
                snap.update(mean_lines=round(sum(lines) / max(1, len(lines)), 3),
                            mean_pieces=round(sum(lengths) / max(1, len(lengths)), 2))
                if self.phase == "5.6" and lines:
                    snap.update(current_lines=lines[-1], current_pieces=lengths[-1])
        self.write(self.phase, TRAINING, **snap)

    @staticmethod
    def waiting(fields, telemetry, job, reserve):
        needed = MINIMUM.commit + reserve.commit
        fields["commit_required_bytes"] = needed
        fields["resume_condition"] = (f"{job} の起動 · コミット残量 {needed / GIB:.2f} GiB以上、"
                                      f"RAM空き {(MINIMUM.ram + reserve.ram) / GIB:.2f} GiB以上、"
                                      f"VRAM空き {(MINIMUM.vram + reserve.vram) / GIB:.2f} GiB以上")
        reasons = []
        if telemetry["commit"] < needed:
            reasons.append("コミット残量不足")
        if telemetry["ram"] < MINIMUM.ram + reserve.ram:
            reasons.append("RAM空き不足")
        if telemetry["vram"] < MINIMUM.vram + reserve.vram:
            reasons.append("VRAM空き不足")
        fields["waiting_reason"] = " / ".join(reasons) or "起動処理待ち"


def pilot_sample(output, manifest, factor, device, module="falling_blocks.phase4"):
    folder = benchmark_location(output, factor, device)
    folder.mkdir(parents=True, exist_ok=True)
    result_file = folder / "measurement.json"
    previous = load(result_file) if result_file.exists() else None
    before, start_metrics = measure()
    if previous and previous["success"]:
        return previous
    if previous and previous.get("telemetry"):
        earlier = previous["telemetry"]
        measured_use = max(item["committed"] - earlier[0]["committed"] for item in earlier)
        if before.commit < MINIMUM.commit + measured_use:
            return previous
    if not before.allows(MINIMUM, ZERO):
        return {"factor": factor, "device": device, "success": False, "reason": "initial resource guard"}
    (folder / "pause.request").unlink(missing_ok=True)
    args = [sys.executable, "-u", "-m", module, "worker", "--output", str(output), "--job", "pilot",
            "--factor", factor, "--seed", str(manifest["roots"][0]), "--device", device]
    worst = before
    samples = [start_metrics]
    under = 0
    start = monotonic()
    with (folder / "worker.log").open("ab") as stdout, (folder / "worker.err").open("ab") as stderr:
        process = subprocess.Popen(args, stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
        while process.poll() is None:
            room, telemetry = measure()
            worst = Headroom(min(worst.ram, room.ram), min(worst.commit, room.commit), min(worst.vram, room.vram))
            samples.append(telemetry)
            under = under + 1 if room.ram < GIB else 0
            if room.commit < COMMIT_EMERGENCY_RESERVE or under >= 3 or monotonic() - start > 480:
                (folder / "pause.request").touch()
            if monotonic() - start > 515:
                process.terminate()
                process.wait(timeout=10)
                break
            sleep(2)
    completed = folder / "done.json"
    log = [r for r in tail(folder / "training.jsonl", 30) if r["placements"] > manifest["base"]["learning_starts"]]
    if process.returncode != 0 or not completed.exists():
        result = {"factor": factor, "device": device, "success": False, "reason": "worker exit or memory pause",
                  "telemetry": samples, "exit_code": process.returncode,
                  "placements": log[-1]["placements"] if log else 0,
                  "pieces_per_s": sum(r["pieces_per_s"] for r in log) / len(log) if log else None}
    else:
        status = load(completed)
        result = {"factor": factor, "device": device, "success": True, "placements": status["placements"],
                  "elapsed_s": status["elapsed_s"], "updates": status["updates"],
                  "pieces_per_s": sum(r["pieces_per_s"] for r in log) / len(log),
                  "peak_torch_vram_bytes": status["peak_torch_vram_bytes"],
                  "peak_used": asdict(worst.peak_use_since(before)), "telemetry": samples}
    if previous:
        save(folder / f"measurement-{time():.0f}.json", previous)
    save(result_file, result)
    return result


def pilot(output, manifest, jobs, status):
    root = output / "pilot"
    root.mkdir(exist_ok=True)
    path = root / "selection.json"
    if path.exists():
        return load(path)
    trials = []
    for device in ("cpu", "cuda", "cuda-inline", "cpu-lite"):
        if device == "cpu-lite" and not (output / "runtime/torch-cpu/torch").is_dir():
            continue
        for factor in "BCD":
            status.write("4.0", "パイロット", method=f"{NAMES[factor]} / {device.upper()}")
            trials.append(pilot_sample(output, manifest, factor, device))
            save(root / "measurements.json", trials)
        if device == "cuda" and all(any(r["device"] == "cuda" and r["factor"] == factor and r["success"]
                                        for r in trials) for factor in "BCD"):
            break
    devices = {device: [r for r in trials if r["device"] == device and r["success"]] for device in PROFILES}
    complete = {device: data for device, data in devices.items() if len(data) == 3}
    if not complete:
        raise MemoryError("Neither device completed every pilot arm under the Windows memory guard")
    pieces = manifest["base"]["pieces"]
    estimated = {device: sum(5 * pieces / row["pieces_per_s"] for row in data) for device, data in complete.items()}
    chosen = min(estimated, key=estimated.get)
    rates = {row["factor"]: row["pieces_per_s"] for row in complete[chosen]}
    # Starting a new process requires the worst observed startup headroom in addition to the reserve.
    peak = Headroom(0, 0, 0)
    for row in complete[chosen]:
        peak = peak.maximum(Headroom(**row["peak_used"]))
    sample = benchmark_location(output, "D", chosen)
    small_bytes = max(p.stat().st_size for p in (sample / "models").glob("*.pt"))
    estimated_bytes = len(jobs) * (len(manifest["base"]["checkpoints"]) * small_bytes + 3 * (200_000 * 528 + 5 * small_bytes))
    result = {"profile": chosen, "device": PROFILES[chosen][0], "rates": rates,
              "estimated_training_s": estimated[chosen], "estimate_by_device": estimated,
              "estimated_checkpoint_bytes": estimated_bytes, "initial_peak": asdict(peak), "trials": trials}
    save(path, result)
    return result


def pilot_admission(output, profiles=PROFILES):
    minimum = []
    for profile in profiles:
        if profile == "cpu-lite" and not (output / "runtime/torch-cpu/torch").is_dir():
            continue
        deltas = []
        for factor in "BCD":
            file = benchmark_location(output, factor, profile) / "measurement.json"
            sample = load(file) if file.exists() else {}
            if sample.get("success"):
                continue
            observations = sample.get("telemetry", [])
            if observations:
                deltas.append(max(r["committed"] for r in observations) - observations[0]["committed"])
            else:
                deltas.append(2 * GIB if profile.startswith("cuda") else GIB)
        minimum.append(MINIMUM.commit + max(deltas, default=0) + int(.2 * GIB))
    return min(minimum)


def guarded_pilot(output, manifest, jobs, status):
    deadline = monotonic() + 4 * 3600
    while True:
        try:
            return pilot(output, manifest, jobs, status)
        except MemoryError as error:
            if monotonic() >= deadline:
                raise MemoryError("Timed out waiting for safe Windows commit headroom for the pilot") from error
            required = pilot_admission(output)
            status.write("4.0", "メモリ待ち", method="CPU / GPU パイロット", commit_required_bytes=required,
                         waiting_reason="Windowsコミット残量不足",
                         resume_condition=f"コミット残量 {required / GIB:.2f} GiB以上かつ空きRAM {MINIMUM.ram / GIB:.2f} GiB以上")
            while monotonic() < deadline:
                sleep(20)
                room, _ = measure()
                if room.commit >= required and room.ram >= MINIMUM.ram:
                    break


def inline_pilot(output, manifest, original, status):
    changed = output / "execution.json"
    if changed.exists():
        previous = load(changed)
        if previous["profile"] == "cuda-inline":
            return previous
    if original["device"] != "cuda":
        raise ValueError("Inline resume preserves the original CUDA backend")
    deadline = monotonic() + 4 * 3600
    while monotonic() < deadline:
        trials = []
        for factor in "BCD":
            status.write("4.1", "省メモリの収集方式を測定", method=NAMES[factor])
            trials.append(pilot_sample(output, manifest, factor, "cuda-inline"))
        if all(row["success"] for row in trials):
            peak = Headroom(0, 0, 0)
            for row in trials:
                peak = peak.maximum(Headroom(**row["peak_used"]))
            rates = {row["factor"]: row["pieces_per_s"] for row in trials}
            remaining = 0.
            for factor, rate in rates.items():
                for seed in manifest["roots"]:
                    progress = location(output, factor, seed) / "progress.json"
                    saved = load(progress)["placements"] if progress.exists() else 0
                    remaining += (manifest["base"]["pieces"] - saved) / rate
            result = {**original, "profile": "cuda-inline", "trials": [*original["trials"], *trials], "rates": rates,
                      "initial_peak": asdict(peak), "original_profile": original["profile"],
                      "estimated_remaining_after_switch_s": remaining,
                      "operational_change": "Eight unchanged logical lanes collected in the learner process"}
            save(changed, result)
            return result
        required = pilot_admission(output, ("cuda-inline",))
        status.write("4.1", "メモリ待ち", method="CUDA / 同一プロセス収集", commit_required_bytes=required,
                     waiting_reason="省メモリ構成のパイロットの起動容量を待機中",
                     resume_condition=f"コミット残量 {required / GIB:.2f} GiB以上かつ空きRAM {MINIMUM.ram / GIB:.2f} GiB以上")
        while monotonic() < deadline:
            sleep(20)
            room, _ = measure()
            if room.commit >= required and room.ram >= MINIMUM.ram:
                break
    raise MemoryError("Timed out waiting for safe memory headroom for the inline CUDA pilot")


def parallel_resume(output, manifest, original):
    file = output / "execution.json"
    previous = execution_for(output)
    if previous["profile"] == original["profile"]:
        return previous
    if previous["device"] != "cuda" or original["profile"] != "cuda":
        raise ValueError("Parallel collection must preserve the original CUDA backend")
    room, _ = measure()
    peak = Headroom(**original["initial_peak"])
    if not room.allows(MINIMUM, peak):
        return previous
    archive = output / "execution-inline.json"
    if not archive.exists():
        save(archive, previous)
    trials = {(row["factor"], row["device"]): row for row in (*previous["trials"], *original["trials"])}
    remaining = 0.
    for factor, speed in original["rates"].items():
        for seed in manifest["roots"]:
            progress = location(output, factor, seed) / "progress.json"
            saved = load(progress)["placements"] if progress.exists() else 0
            remaining += (manifest["base"]["pieces"] - saved) / speed
    result = {**original, "trials": list(trials.values()), "original_profile": previous["profile"],
              "estimated_remaining_after_switch_s": remaining,
              "operational_change": "Same CUDA backend and eight logical lanes; spawned collectors reinstated after reserve approval"}
    save(file, result)
    return result


def run(output, previous, publish, monitor, inline_resume=False, parallel_collectors=False):
    settings = load(ROOT / "configs/phase4.json")
    manifest = protocol_for(settings, previous)
    jobs = [(factor, seed) for factor in "BCD" for seed in manifest["roots"]]
    status = Status(output, jobs, manifest["base"]["pieces"])
    with run_lock(output):
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and load(manifest_path) != manifest:
            raise ValueError("Phase 4 manifest changed")
        if not manifest_path.exists():
            save(manifest_path, manifest)
        runtime_safety = output / "runtime-safety.json"
        safety = {"commit_start_reserve_bytes": COMMIT_START_RESERVE,
                  "commit_emergency_reserve_bytes": COMMIT_EMERGENCY_RESERVE,
                  "ram_start_reserve_bytes": MINIMUM.ram, "vram_start_reserve_bytes": MINIMUM.vram}
        if not runtime_safety.exists() or any(load(runtime_safety).get(k) != v for k, v in safety.items()):
            save(runtime_safety, {**safety, "effective_at": time(), "previous_commit_start_reserve_bytes": 4 * GIB})
        if monitor:
            pythonw = Path(sys.executable).with_name("pythonw.exe")
            subprocess.Popen([str(pythonw), "-m", "falling_blocks.evolution_monitor", "--output", str(output)],
                             cwd=ROOT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            completion = output / "delivery.json"
            if completion.exists() and (not publish or load(completion).get("pushed")):
                status.write("4.0–4.1", END, ended=load(completion)["ended"])
                return
            selection = guarded_pilot(output, manifest, jobs, status)
            if parallel_collectors:
                selection = parallel_resume(output, manifest, selection)
            elif inline_resume:
                selection = inline_pilot(output, manifest, selection, status)
            else:
                selection = execution_for(output)
            if shutil.disk_usage(output).free < selection["estimated_checkpoint_bytes"] + 5 * GIB:
                raise OSError("Insufficient Phase 4 artifact space")
            failures = {}
            for stage in ("training", "evaluation"):
                stage_jobs = jobs if stage == "training" else [job for job in jobs if stage_file(location(output, *job), "training").exists()]
                if stage == "evaluation":
                    status.write("4.1", "正式評価", method="100万固定モデル / 検証選択モデル")
                def progress(state, telemetry, pending):
                    if stage == "training":
                        status.training(state, telemetry, selection["rates"], pending)
                peak = Headroom(**selection["initial_peak"]) if stage == "training" else Headroom(GIB // 2, GIB * 2, 0)
                per_factor = ({row["factor"]: Headroom(**row["peak_used"]) for row in selection["trials"]
                               if row["device"] == selection["profile"] and row["success"]} if stage == "training" else None)
                elapsed, failed = run_queue(output, manifest, stage, stage_jobs, lambda job: location(output, *job),
                                            lambda job: stage_file(location(output, *job), stage).exists(),
                                            module="falling_blocks.phase4", initial_peak=peak, on_update=progress,
                                            protect_single=True, factor_peaks=per_factor,
                                            profile=selection["profile"] if stage == "training" else None)
                save(output / f"{stage}.json", {"elapsed_s": elapsed, "failed": failed})
                failures[stage] = failed
            if any(failures.values()):
                raise RuntimeError(f"Some Phase 4 jobs exhausted the guarded recovery budget: {failures}")
            status.write("4.1", "集計とテスト")
            args = [sys.executable, "-m", "falling_blocks.phase4_report", "--output", str(output)]
            if publish:
                args.append("--publish")
            subprocess.run(args, check=True, cwd=ROOT)
            status.write("4.0–4.1", END, ended=load(completion)["ended"])
        except Exception as error:
            status.write("4.0–4.1", "異常停止", error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["all", "worker"], nargs="?", default="all")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--job", choices=["training", "evaluation", "pilot"])
    parser.add_argument("--factor", choices=list("BCD"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=PROFILES)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--no-monitor", action="store_true")
    collection = parser.add_mutually_exclusive_group()
    collection.add_argument("--inline-resume", action="store_true", help="Validate inline collection on the same CUDA backend")
    collection.add_argument("--parallel-collectors", action="store_true", help="Resume the original collector processes if they fit")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT / "artifacts" or not output.name.startswith("phase4"):
        parser.error("Use a dedicated Phase 4 artifact directory under artifacts/")
    if args.command == "worker":
        worker(output, args.job, args.factor, args.seed, args.device)
    else:
        run(output, args.previous.resolve(), args.publish, not args.no_monitor, args.inline_resume, args.parallel_collectors)


if __name__ == "__main__":
    main()
