"""Run the Phase 2.2 high-discount experiment without touching prior run trees."""

import argparse
import hashlib
import itertools
import subprocess
import sys
from pathlib import Path
from time import sleep

from .phase21 import ROOT, launch_phase2, load, save, schedule, seed_directory


def manifest_for(settings, previous):
    inherited = load(previous / "manifest.json")
    if inherited["phase2"] != load(ROOT / "configs/phase2.json"):
        raise ValueError("Frozen Phase 2.1 learning settings differ")
    if inherited["execution"] != load(ROOT / "configs/phase2-execution.json")["selected"]:
        raise ValueError("Frozen Phase 2.1 execution settings differ")
    if inherited["protocol"] != load(ROOT / "configs/phase1.json"):
        raise ValueError("Frozen Phase 2.1 evaluation protocol differs")
    for name, digest in inherited["source_hashes"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen Phase 2.1 source differs: {name}")
    base = inherited["phase2"]
    additional = settings["conditions"]
    expected = {"DQN-D": ["DQN", 0.9975], "DQN-E": ["DQN", 0.999]}
    if settings["schema"] != 1 or additional != expected or set(base["conditions"]) & set(additional):
        raise ValueError("Unexpected high-discount conditions")
    protocol = inherited["protocol"]
    holdout = settings["reserved_evaluation"]
    lower, upper = holdout["seed_range"]
    if holdout["status"] != "reserved_unrun" or lower < 0 or upper < lower:
        raise ValueError("The independent seed panel must remain reserved")
    for start, end in protocol["seeds"].values():
        if max(lower, start) <= min(upper, end):
            raise ValueError("The independent seed panel overlaps a used range")
    for split, budget in protocol["conditions"].items():
        plan = holdout[split]
        if plan != {"seed_range": [lower, lower + budget["episodes"] - 1],
                    "episodes": budget["episodes"], "piece_limit": budget["piece_limit"]}:
            raise ValueError("Reserved S/L must preserve the existing evaluation budgets")
        if plan["seed_range"][1] > upper:
            raise ValueError("Reserved S/L exceeds the reserved range")
    old_settings = inherited["settings"]
    seeds = [old_settings["original_seed"], *old_settings["additional_seeds"]]
    done = load(previous / "analysis/done.json")
    if done["training_seeds"] != seeds or done["models"] != 30 or done["additional_placements"] != 24_000_000:
        raise ValueError("Phase 2.1 comparison is incomplete")
    return {
        "schema": 1, "settings": settings, "base": base, "training_seeds": seeds,
        "training": {**base, "conditions": {**base["conditions"], **additional}},
        "inherited": {"execution": inherited["execution"], "source_hashes": inherited["source_hashes"],
                      "protocol": protocol, "settings": old_settings},
    }


def previous_root(previous, original, seed, manifest):
    return original if seed == manifest["training_seeds"][0] else seed_directory(previous, seed)


def prepare(output, manifest):
    path = output / "manifest.json"
    if path.exists() and load(path) != manifest:
        raise ValueError("Phase 2.2 configuration changed after execution started")
    save(path, manifest)
    for seed in manifest["training_seeds"]:
        folder = seed_directory(output, seed)
        folder.mkdir(exist_ok=True)
        config = {**manifest["training"], "seed": seed}
        target = folder / "config.json"
        if target.exists() and load(target) != config:
            raise ValueError(f"Run configuration changed: {seed}")
        if not target.exists():
            save(target, config)


def launch_evaluation(output, task, seed):
    folder = seed_directory(output, seed)
    argv = [sys.executable, "-u", "-m", "falling_blocks.phase22", task,
            "--output", str(output), "--seed", str(seed)]
    stdout = (folder / f"driver-{task}.log").open("ab")
    stderr = (folder / f"driver-{task}.err").open("ab")
    try:
        process = subprocess.Popen(argv, cwd=ROOT, stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    except BaseException:
        stdout.close()
        stderr.close()
        raise
    return process, stdout, stderr


def train_job(output, job):
    handles = launch_phase2(output, job[0], "train", job[1])
    # Let the context initialize before another CUDA job starts.
    sleep(3)
    return handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "train", "evaluate", "analyze", "validate-run", "formal-run"])
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/phase22.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase22")
    parser.add_argument("--previous", type=Path, default=ROOT / "artifacts/phase21")
    parser.add_argument("--original", type=Path, default=ROOT / "artifacts/phase2-formal")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    output, previous, original = args.output.resolve(), args.previous.resolve(), args.original.resolve()
    if any(output == prior or prior in output.parents or output in prior.parents for prior in (previous, original)):
        parser.error("Use a separate output tree")

    if args.stage in {"validate-run", "formal-run"}:
        from .q_high_discount import evaluate_formal_run, evaluate_validation_run
        manifest = load(output / "manifest.json")
        if args.seed not in manifest["training_seeds"]:
            parser.error("Expected a Phase 2.1 training root")
        evaluate = evaluate_validation_run if args.stage == "validate-run" else evaluate_formal_run
        evaluate(output, manifest, args.seed)
        return

    from .q_training import exclusive
    with exclusive(output):
        manifest = manifest_for(load(args.settings), previous)
        prepare(output, manifest)
        new_conditions = manifest["settings"]["conditions"]
        seeds = manifest["training_seeds"]
        limits = manifest["inherited"]["settings"]
        timing_path = output / "runtime.json"
        timing = load(timing_path) if timing_path.exists() else {}

        def run(stage, pending, launch):
            if pending:
                seconds = schedule(pending, limits, output, launch)
                timing[stage] = timing.get(stage, 0.) + seconds
                save(timing_path, timing)

        if args.stage in {"all", "train"}:
            pending = [(seed, name) for name, seed in itertools.product(new_conditions, seeds)
                       if not (seed_directory(output, seed) / name / "done.json").exists()]
            run("training_s", pending, lambda job: train_job(output, job))
        if args.stage in {"all", "evaluate"}:
            from .q_high_discount import freeze_recommendation
            pending = [(seed,) for seed in seeds
                       if not (seed_directory(output, seed) / "selection.json").exists()]
            run("validation_s", pending, lambda job: launch_evaluation(output, "validate-run", job[0]))
            freeze_recommendation(output, previous, original, manifest)
            pending = [(seed,) for seed in seeds
                       if not (seed_directory(output, seed) / "formal/done.json").exists()]
            run("formal_s", pending, lambda job: launch_evaluation(output, "formal-run", job[0]))
        if args.stage in {"all", "analyze"}:
            from .q_high_discount import analyze
            analyze(output, previous, original, manifest, timing)


if __name__ == "__main__":
    main()
