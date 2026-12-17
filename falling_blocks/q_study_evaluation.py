"""Validation-only selection and compatible S/L evaluation for the four variants."""

import torch

from .evaluation import run_episode
from .experiment import representatives, write_csv
from .phase21 import load, save
from .q_analysis import Policy, jobs, load_checkpoint, score_summary
from .q_equivalence import representative_mask
from .q_study import BASELINE, baseline_root, config_for, location
from .q_training import exclusive
from .replay import verify


class StudyPolicy(Policy):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        self.deduplicate = checkpoint["metadata"]["config"].get("deduplicate", False)

    def __call__(self, observation, mask, rng):
        if self.deduplicate:
            mask = representative_mask(observation, mask)
        return super().__call__(observation, mask, rng)


def save_replay(path, actor, job, expected=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        metrics, _ = run_episode(job, actor, stream=stream)
    if expected is not None and any(metrics[key] != expected[key] for key in ("lines", "pieces", "score", "end_reason")):
        raise RuntimeError(f"Replay policy diverged: {path.name}")
    with temporary.open(encoding="utf-8") as stream:
        verify(stream)
    temporary.replace(path)
    return metrics


def checkpoint(folder, step):
    return load_checkpoint(folder / "models" / f"{step:07}.pt")


def best_validation(rows):
    return max(rows, key=lambda r: (r["lines"], r["pieces"], r["score"], -r["placements"]))


def original_validation(previous, original, manifest, seed):
    folder = baseline_root(previous, original, manifest, seed) / BASELINE
    root = folder / "validation20/1000000"
    return load(root / "result.json"), load(root / "validation100.json")


def source_model(output, previous, original, manifest, factor, seed):
    if factor == "A":
        return baseline_root(previous, original, manifest, seed) / BASELINE
    return location(output, (factor, seed))


def first_million_validation(output, previous, original, manifest, factor, seed):
    if factor == "A":
        twenty, full = original_validation(previous, original, manifest, seed)
        return {**score_summary(twenty["rows"]), "placements": 1_000_000}, full
    path = location(output, (factor, seed)) / "evaluation"
    twenty = load(path / "validation-1000000.json")
    return twenty["20"], twenty["100"]


def rank_conditions(records, roots):
    by_condition = {factor: [r for r in records if r["factor"] == factor] for factor in "ABCD"}
    ranking = []
    for factor, rows in by_condition.items():
        if len(rows) != len(roots) or {r["seed"] for r in rows} != set(roots):
            raise ValueError(f"Selection requires the complete validated seed cohort for {factor}")
        ranking.append({
            "factor": factor,
            **{key: sum(row[key] for row in rows) / len(roots) for key in ("lines", "pieces", "score")},
        })
    return sorted(ranking, key=lambda r: (-r["lines"], -r["pieces"], -r["score"], r["factor"]))


def select_long(output, previous, original, manifest):
    roots = manifest["settings"]["roots"]
    entries = []
    for factor in "ABCD":
        for seed in roots:
            _, evaluated = first_million_validation(output, previous, original, manifest, factor, seed)
            # Read 100万 only. Keep the benchmark and all model-choice outputs out of this calculation.
            if evaluated["placements"] != 1_000_000 or sorted(
                row["seed"] for row in evaluated["rows"]
            ) != list(range(10000, 10100)):
                raise ValueError("Expected the fixed 100万 validation panel")
            entries.append({"factor": factor, "seed": seed, **score_summary(evaluated["rows"])})
    ranking = rank_conditions(entries, roots)
    result = {"criterion": "million.validation100.lines",
              "ranking": ranking, "entries": entries, "selected": [r["factor"] for r in ranking[:2]]}
    path = output / "long-selection.json"
    if path.exists() and load(path) != result:
        raise ValueError("Long-learning selection changed after it was frozen")
    if not path.exists():
        save(path, result)
    return result


def validate_step(folder, step, first):
    path = folder / "evaluation" / f"validation-{step:07}.json"
    if path.exists():
        return load(path)
    label = f"{folder.parent.name}@{step}"
    model = checkpoint(folder, step)
    policy = StudyPolicy(model)
    panel = jobs("validation", label, first, 100, 1000)
    rows = [run_episode(job, policy)[0] for job in panel]
    common = rows[:20]
    index = representatives(common)["median"]
    replay = folder / "evaluation/replays" / f"validation-{step:07}-seed{panel[index].seed}.jsonl"
    save_replay(replay, StudyPolicy(model), panel[index], common[index])
    result = {"20": {"placements": step, **score_summary(common)},
              "100": {"placements": step, "rows": rows, **score_summary(rows)},
              "replay": replay.relative_to(folder).as_posix()}
    save(path, result)
    return result


def saved_million_benchmark(output, previous, original, manifest, factor, seed, split):
    if factor == "A":
        root = baseline_root(previous, original, manifest, seed)
        return load(root / "comparison" / f"formal-{split}-{BASELINE}@1000000.json")
    folder = location(output, (factor, seed))
    return load(folder / "evaluation" / f"benchmark-{split}-1000000.json")["rows"]


def benchmark(folder, step, split, budget, first):
    path = folder / "evaluation" / f"benchmark-{split}-{step:07}.json"
    if path.exists():
        return load(path)
    model = checkpoint(folder, step)
    actor = StudyPolicy(model)
    panel = jobs(split, f"{folder.parent.name}@{step}", first, budget["episodes"], budget["piece_limit"])
    rows = [run_episode(job, actor)[0] for job in panel]
    replays = {}
    for role, index in representatives(rows).items():
        replay = folder / "evaluation/replays" / f"{split}-{step:07}-{role}-seed{panel[index].seed}.jsonl"
        save_replay(replay, StudyPolicy(model), panel[index], rows[index])
        replays[role] = replay.relative_to(folder).as_posix()
    result = {"rows": rows, "replays": replays}
    save(path, result)
    return result


def evaluate(output, previous, original, manifest, factor, seed, *, long=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    folder = location(output, (factor, seed), long)
    config = config_for(manifest, factor, seed, long)
    status = load(folder / "done.json")
    if status["placements"] != config["pieces"] or status["metadata"]["config"] != config:
        raise ValueError("Evaluation requires the intended completed run")
    directory = folder / "evaluation"
    with exclusive(directory):
        done = directory / "done.json"
        if done.exists():
            return load(done)
        protocol = manifest["protocol"]
        twenty, full = [], []
        for step in config["checkpoints"]:
            if long and step == 1_000_000:
                small, large = first_million_validation(output, previous, original, manifest, factor, seed)
            else:
                sample = validate_step(folder, step, protocol["seeds"]["validation"][0])
                small, large = sample["20"], sample["100"]
            twenty.append(small)
            full.append({key: value for key, value in large.items() if key != "rows" and key != "condition"})
        selected = best_validation(full)
        write_csv(directory / "validation20.csv", twenty)
        write_csv(directory / "validation100.csv", full)
        selection = directory / "choice.json"
        if selection.exists() and load(selection) != selected:
            raise ValueError("Benchmark model choice must be frozen before evaluation")
        if not selection.exists():
            save(selection, selected)
        fixed = manifest["settings"]["long_benchmarks"] if long else [1_000_000]
        points = sorted({*fixed, selected["placements"]})
        rows = []
        for step in points:
            for split, budget in protocol["conditions"].items():
                if long and step == 1_000_000:
                    episodes = saved_million_benchmark(output, previous, original, manifest, factor, seed, split)
                else:
                    episodes = benchmark(folder, step, split, budget, protocol["seeds"]["final"][0])["rows"]
                rows.extend({**row, "placements": step, "factor": factor, "root_seed": seed} for row in episodes)
        write_csv(directory / "episodes.csv", rows)
        result = {"selected": selected, "evaluated": points, "episodes": len(rows)}
        save(done, result)
        return result
