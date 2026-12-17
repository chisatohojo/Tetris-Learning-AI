"""Unattended Phase 2.3–2.6 study. Resume by executing the same command."""

import argparse
import subprocess
import sys
from pathlib import Path

from .phase21 import ROOT, load, save, seed_directory

BASELINE = "DQN-C"


def manifest_for(settings, previous):
    old = load(previous / "manifest.json")
    prior = load(previous / "analysis/done.json")
    if settings["schema"] != 1 or settings["roots"] != prior["training_seeds"] or prior["models"] != 30:
        raise ValueError("Expected the five complete Phase 2.1 baselines")
    base = old["phase2"]
    protocol = old["protocol"]
    if (base != load(ROOT / "configs/phase2.json") or protocol != load(ROOT / "configs/phase1.json")
            or base["conditions"][BASELINE] != ["DQN", 0.995] or base["pieces"] != 1_000_000):
        raise ValueError("The frozen baseline recipe changed")
    if settings["reserved_evaluation"] != [30000, 30199] or any(
        upper >= 30000 for _, upper in protocol["seeds"].values()
    ):
        raise ValueError("Independent evaluation seeds must remain unused")
    if settings["factors"] != {
        "A": {"per": False, "deduplicate": False},
        "B": {"per": True, "deduplicate": False},
        "C": {"per": False, "deduplicate": True},
        "D": {"per": True, "deduplicate": True},
    } or settings["per"] != {"alpha": .6, "beta_start": .4, "beta_until": 1_000_000, "epsilon": 1e-6}:
        raise ValueError("Expected the fixed 2×2 experiment")
    return {"settings": settings, "base": base, "execution": old["execution"], "protocol": protocol,
            "collapse": old["settings"]["collapse"]}


def config_for(manifest, factor, seed, long=False):
    config = {**manifest["base"], "seed": seed}
    flags = manifest["settings"]["factors"][factor]
    if flags["per"]:
        config["per"] = manifest["settings"]["per"]
    if flags["deduplicate"]:
        config["deduplicate"] = True
    if long:
        settings = manifest["settings"]
        config.update(pieces=settings["long_checkpoints"][-1], checkpoints=settings["long_checkpoints"])
    return config


def location(output, job, long=False):
    factor, seed = job
    return output / ("long" if long else "short") / factor / f"seed-{seed}"


def baseline_root(previous, original, manifest, seed):
    return original if seed == manifest["settings"]["roots"][0] else seed_directory(previous, seed)


def run_worker(output, stage, factor, seed):
    from .q_study_scheduler import paths
    manifest = load(output / "manifest.json")
    inputs = load(output / "inputs.json")
    previous, original = map(Path, (inputs["previous"], inputs["original"]))
    job = (factor, seed)
    long = stage.startswith("long")
    folder = location(output, job, long)
    marker, _, _ = paths(folder, stage)
    config = config_for(manifest, factor, seed, long)
    if stage.endswith("train"):
        from .q_variant_training import train
        source = None
        if long:
            source_folder = baseline_root(previous, original, manifest, seed) / BASELINE if factor == "A" else location(output, job)
            source = source_folder / "recovery/1000000.pt"
        result = train(config, folder, **manifest["execution"], seed_range=manifest["protocol"]["seeds"]["train"],
                       source=source)
    else:
        from .q_study_evaluation import evaluate
        result = evaluate(output, previous, original, manifest, factor, seed, long=long)
    save(marker, result if result.get("paused") else {"complete": True})


def stage_marker(folder, name):
    return (folder / ("done.json" if name.endswith("train") else "evaluation/done.json")).exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["all", "worker", "select"])
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase23-26")
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/phase23-26.json")
    parser.add_argument("--previous", type=Path, default=ROOT / "artifacts/phase21")
    parser.add_argument("--original", type=Path, default=ROOT / "artifacts/phase2-formal")
    parser.add_argument("--job", choices=["short-train", "short-eval", "long-train", "long-eval"])
    parser.add_argument("--factor", choices=list("ABCD"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "worker":
        run_worker(output, args.job, args.factor, args.seed)
        return
    if args.command == "select":
        from .q_study_evaluation import select_long
        inputs = load(output / "inputs.json")
        select_long(output, Path(inputs["previous"]), Path(inputs["original"]), load(output / "manifest.json"))
        return
    previous, original = args.previous.resolve(), args.original.resolve()
    if any(output == path or path in output.parents or output in path.parents for path in (previous, original)):
        parser.error("Use a separate output tree")
    settings = load(args.settings)
    from .q_study_scheduler import run_queue
    from .q_memory import run_lock
    with run_lock(output):
        manifest = manifest_for(settings, previous)
        inputs = {"previous": str(previous), "original": str(original)}
        for key, value in (("manifest", manifest), ("inputs", inputs)):
            file = output / f"{key}.json"
            if file.exists() and load(file) != value:
                raise ValueError(f"Frozen {key} changed")
            if not file.exists():
                save(file, value)
        if (output / "analysis/done.json").exists():
            return
        short = [(factor, seed) for factor in "BCD" for seed in settings["roots"]]

        def run(name, jobs):
            long = name.startswith("long")
            elapsed, failed = run_queue(
                output, manifest, name, jobs, lambda job: location(output, job, long),
                lambda job: stage_marker(location(output, job, long), name),
            )
            save(output / f"{name}.json", {"elapsed_s": elapsed, "failed": failed})
            return failed

        short_failed = run("short-train", short)
        evaluated = [job for job in short if stage_marker(location(output, job), "short-train")]
        short_eval_failed = run("short-eval", evaluated)
        if short_failed or short_eval_failed:
            raise RuntimeError("The short cohort is incomplete; independent successful runs were evaluated")
        selection = output / "long-selection.json"
        if not selection.exists():
            # A separate selector process releases PyTorch's commit before GPU admission.
            subprocess.run([sys.executable, "-m", "falling_blocks.q_study", "select", "--output", str(output)],
                           check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        selected = load(selection)
        if selected["criterion"] != "million.validation100.lines" or len(set(selected["selected"])) != 2:
            raise ValueError("Invalid frozen extension selection")
        long = [(factor, seed) for factor in selected["selected"] for seed in settings["roots"]]
        long_failed = run("long-train", long)
        evaluated = [job for job in long if stage_marker(location(output, job, True), "long-train")]
        long_eval_failed = run("long-eval", evaluated)
        if long_failed or long_eval_failed:
            raise RuntimeError("The long cohort is incomplete; independent successful runs were evaluated")
        from .q_study_report import analyze
        analyze(output, previous, original, manifest)


if __name__ == "__main__":
    main()
