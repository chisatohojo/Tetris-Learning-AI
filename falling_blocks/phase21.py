"""Reproduce the frozen Phase 2 protocol across five independent training roots."""

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter, sleep

import psutil

from .atomic import replace


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    replace(temporary, path)


def seed_directory(output, seed):
    return output / f"seed-{seed}"


def inputs(settings, output, original):
    base = load(ROOT / "configs/phase2.json")
    execution = load(ROOT / "configs/phase2-execution.json")["selected"]
    seed = settings["original_seed"]
    other = settings["additional_seeds"]
    if base["seed"] != seed or len(other) != 4 or len({seed, *other}) != 5:
        raise ValueError("Expected one original and four distinct additional roots")
    for condition in base["conditions"]:
        done = load(original / condition / "done.json")
        if done["placements"] != base["pieces"] or done["metadata"]["config"] != base:
            raise ValueError(f"Original model does not match the frozen protocol: {condition}")
        if any(done["metadata"][key] != execution[key] for key in execution):
            raise ValueError(f"Original execution settings differ: {condition}")
    original_evaluation = load(original / "comparison/done.json")
    if original_evaluation["episodes"] < 250 * len(base["conditions"]):
        raise ValueError("Missing original formal evaluation")
    source_paths = ("configs/phase2.json", "configs/phase2-execution.json", "configs/phase1.json",
                    "falling_blocks/env.py", "falling_blocks/q_collection.py",
                    "falling_blocks/q_learning.py", "falling_blocks/q_training.py",
                    "falling_blocks/q_analysis.py", "falling_blocks/evaluation.py")
    manifest = {
        "settings": settings, "phase2": base, "execution": execution,
        "protocol": load(ROOT / "configs/phase1.json"),
        "source_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in source_paths},
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists() and load(path) != manifest:
        raise ValueError("Experiment configuration or inherited Phase 2 sources changed")
    save(path, manifest)
    for new_seed in other:
        folder = seed_directory(output, new_seed)
        folder.mkdir(exist_ok=True)
        save(folder / "config.json", {**base, "seed": new_seed})
    return manifest


def hardware():
    ram = psutil.virtual_memory().available / 2**30
    command = ["nvidia-smi", "--query-gpu=name,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, check=True, text=True, timeout=10,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    gpu, vram, usage = (part.strip() for part in result.stdout.splitlines()[0].split(","))
    if "RTX 4060" not in gpu:
        raise ValueError(f"Expected the original RTX 4060, found {gpu}")
    return ram, int(vram), int(usage)


def schedule(pending, settings, output, launch):
    """Run resumable subprocesses and postpone additional launches under memory pressure."""
    active = {}
    attempts = {}
    started = perf_counter()
    cap = settings["concurrent_runs"]
    while pending or active:
        for job, (process, stdout, stderr) in list(active.items()):
            status = process.poll()
            if status is None:
                continue
            stdout.close()
            stderr.close()
            del active[job]
            if status != 0:
                if attempts[job] == settings["maximum_job_attempts"]:
                    raise RuntimeError(f"{job} failed after {attempts[job]} attempts; consult driver logs")
                pending.append(job)
            print(json.dumps({"job": job, "exit": status, "attempt": attempts[job]}), flush=True)
        if pending and len(active) < cap:
            ram, vram, usage = hardware()
            with (output / "scheduler-hardware.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"available_ram_gib": ram, "available_vram_mib": vram,
                                         "gpu_pct": usage, "active": len(active)}) + "\n")
            if ram >= settings["minimum_available_ram_gib"] and vram >= settings["minimum_available_vram_mib"]:
                job = pending.pop(0)
                attempts[job] = attempts.get(job, 0) + 1
                active[job] = launch(job)
                print(json.dumps({"start": job, "active": len(active)}), flush=True)
                continue
        if pending or active:
            sleep(8)
    return perf_counter() - started


def launch_phase2(output, seed, stage, condition=None):
    folder = seed_directory(output, seed)
    label = condition or "evaluate"
    argv = [sys.executable, "-u", "-m", "falling_blocks.phase2", stage,
            "--config", str(folder / "config.json"), "--output", str(folder)]
    if condition:
        argv.extend(("--condition", condition))
    stdout = (folder / f"driver-{label}.log").open("ab")
    stderr = (folder / f"driver-{label}.err").open("ab")
    try:
        process = subprocess.Popen(argv, cwd=ROOT, stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    except BaseException:
        stdout.close()
        stderr.close()
        raise
    return process, stdout, stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate", "analyze", "all"])
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/phase21.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase21")
    parser.add_argument("--original", type=Path, default=ROOT / "artifacts/phase2-formal")
    args = parser.parse_args()
    output, original = args.output.resolve(), args.original.resolve()
    if output == original or original in output.parents or output in original.parents:
        parser.error("Use a separate output tree for the additional training runs")
    settings = load(args.settings)
    from .q_training import exclusive

    with exclusive(output):
        manifest = inputs(settings, output, original)
        domains = settings["additional_seeds"]
        runtime_path = output / "runtime.json"
        runtime = load(runtime_path) if runtime_path.exists() else {}
        if args.stage in {"train", "all"}:
            pending = [(seed, condition) for condition, seed in
                       itertools.product(manifest["phase2"]["conditions"], domains)
                       if not (seed_directory(output, seed) / condition / "done.json").exists()]
            if pending:
                elapsed = schedule(pending, settings, output,
                                   lambda job: launch_phase2(output, job[0], "train", job[1]))
                runtime["training_scheduler_s"] = runtime.get("training_scheduler_s", 0) + elapsed
                save(runtime_path, runtime)
        if args.stage in {"evaluate", "all"}:
            pending = [(seed,) for seed in domains
                       if not (seed_directory(output, seed) / "comparison/done.json").exists()]
            if pending:
                elapsed = schedule(pending, settings, output,
                                   lambda job: launch_phase2(output, job[0], "evaluate"))
                runtime["evaluation_scheduler_s"] = runtime.get("evaluation_scheduler_s", 0) + elapsed
                save(runtime_path, runtime)
        if args.stage in {"analyze", "all"}:
            from .q_reproducibility import analyze
            analyze(output, original, manifest, runtime)


if __name__ == "__main__":
    main()
