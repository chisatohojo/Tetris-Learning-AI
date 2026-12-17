"""Reuse saved Phase 2.1 measurements and compare new discount factors by training root."""

import json
from collections import defaultdict
from statistics import mean
from time import perf_counter

import torch

from .experiment import representatives, summarize, survival, write_csv
from .phase21 import load, save, seed_directory
from .phase22 import previous_root
from .q_analysis import (checkpoint_file, episode_rows, evaluate_validation20, jobs,
                         load_checkpoint, read_csv, save_representative, score_summary)
from .q_reproducibility import METRICS, ROLES, aggregate, exact_sign, q_panel, read_inputs
from .q_training import exclusive

DQN = ("DQN-A", "DQN-B", "DQN-C", "DQN-D", "DQN-E")
PAIRS = (("DQN-D", "DQN-C"), ("DQN-E", "DQN-C"), ("DQN-E", "DQN-D"))


def validate_checkpoint_budget(output, manifest, seed):
    folder = seed_directory(output, seed)
    config = {**manifest["training"], "seed": seed}
    work = manifest["inherited"]["execution"]
    for name in manifest["settings"]["conditions"]:
        done = load(folder / name / "done.json")
        expected = (config["pieces"] - config["learning_starts"]) // config["train_frequency"]
        if (done["placements"] != config["pieces"] or done["updates"] != expected
                or done["metadata"]["config"] != config
                or any(done["metadata"][key] != work[key] for key in work)):
            raise ValueError(f"Incomplete or changed Phase 2.2 run: {seed}, {name}")


def evaluate_validation_run(output, manifest, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    validate_checkpoint_budget(output, manifest, seed)
    folder = seed_directory(output, seed)
    protocol = manifest["inherited"]["protocol"]
    with exclusive(folder / "validation"):
        if (folder / "selection.json").exists():
            return
        validation20, validation100, best = [], [], {}
        for name in manifest["settings"]["conditions"]:
            summaries = []
            for placements in manifest["training"]["checkpoints"]:
                result = evaluate_validation20(folder, protocol, name, placements)
                validation20.append({"condition": name, "placements": placements,
                                     **score_summary(result["rows"])})
                destination = folder / name / "validation20" / f"{placements:07}" / "validation100.json"
                if destination.exists():
                    evaluated = load(destination)
                else:
                    checkpoint = load_checkpoint(checkpoint_file(folder, name, placements))
                    remaining = jobs("validation100", f"{name}@{placements}",
                                     protocol["seeds"]["validation"][0] + 20, 80, 1000)
                    rows = result["rows"] + episode_rows(checkpoint, remaining)
                    evaluated = {"condition": name, "placements": placements, "rows": rows,
                                 **score_summary(rows)}
                    save(destination, evaluated)
                summaries.append({key: value for key, value in evaluated.items() if key != "rows"})
            validation100.extend(summaries)
            best[name] = max(summaries, key=lambda row: (
                row["lines"], row["pieces"], row["score"], -row["placements"],
            ))
        comparison = folder / "comparison"
        comparison.mkdir(exist_ok=True)
        write_csv(comparison / "validation20.csv", validation20)
        write_csv(comparison / "validation100.csv", validation100)
        selection = {"per_condition": best}
        save(comparison / "selection.json", selection)
        save(folder / "selection.json", selection)


def validation_ranking(rows):
    """Rank gamma from equal-weight means of the five validation-selected runs."""
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)
    ranking = []
    for name, group in by_condition.items():
        if len(group) != 5 or len({r["seed"] for r in group}) != 5:
            raise ValueError(f"Expected five different training roots: {name}")
        raw = {key: mean(r[key] for r in group) for key in ("lines", "pieces", "score")}
        ranking.append({"condition": name, "gamma": group[0]["gamma"], **raw})
    return sorted(ranking, key=lambda row: (-row["lines"], -row["pieces"], -row["score"], row["gamma"]))


def freeze_recommendation(output, previous, original, manifest):
    entries = []
    for seed in manifest["training_seeds"]:
        inherited = previous_root(previous, original, seed, manifest)
        old = load(inherited / "comparison/selection.json")["per_condition"]
        new = load(seed_directory(output, seed) / "selection.json")["per_condition"]
        for name in DQN:
            row = (old if name in manifest["base"]["conditions"] else new)[name]
            entries.append({"seed": seed, "gamma": manifest["training"]["conditions"][name][1], **row})
    ranking = validation_ranking(entries)
    record = {"metric": "validation100.lines", "entries": entries,
              "ranking": ranking, "recommended": ranking[0]}
    path = output / "recommendation.json"
    if path.exists() and load(path) != record:
        raise ValueError("Validation recommendation changed after it was frozen")
    if not path.exists():
        save(path, record)
    return record


def evaluate_formal_run(output, manifest, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    validate_checkpoint_budget(output, manifest, seed)
    folder = seed_directory(output, seed)
    protocol = manifest["inherited"]["protocol"]
    selection = load(output / "recommendation.json")["entries"]
    chosen = {r["condition"]: r["placements"] for r in selection if r["seed"] == seed}
    final = manifest["training"]["pieces"]
    with exclusive(folder / "formal"):
        marker = folder / "formal/done.json"
        if marker.exists():
            return
        comparison = folder / "comparison"
        data = []
        for name in manifest["settings"]["conditions"]:
            for placements in sorted({final, chosen[name]}):
                label = f"{name}@{placements}"
                checkpoint = load_checkpoint(checkpoint_file(folder, name, placements))
                for split, budget in protocol["conditions"].items():
                    cache = comparison / f"formal-{split}-{label}.json"
                    if cache.exists():
                        evaluated = load(cache)
                    else:
                        panel = jobs(split, label, protocol["seeds"]["final"][0],
                                     budget["episodes"], budget["piece_limit"])
                        evaluated = episode_rows(checkpoint, panel)
                        index = representatives(evaluated)["median"]
                        save_representative(comparison / "replays" / f"{split}-{label}.jsonl",
                                            checkpoint, panel[index], evaluated[index])
                        save(cache, evaluated)
                    data.extend(evaluated)
        write_csv(comparison / "episodes.csv", data)
        groups = defaultdict(list)
        for row in data:
            groups[row["condition"], row["policy"]].append(row)
        write_csv(comparison / "summary.csv", [r for g in groups.values() for r in summarize(g)])
        write_csv(comparison / "survival.csv", [r for g in groups.values() for r in survival(g)])
        finished = {"episodes": len(data)}
        save(comparison / "done.json", finished)
        save(marker, finished)


def import_old(analysis):
    numbers = ("score", "lines", "pieces", "lines_per_100", "budget_reached")
    strings = {"condition", "algorithm", "role", "split"}
    scores = [
        {key: value if key in strings else int(value) if key in ("seed", "placements", "episodes") else float(value)
         for key, value in row.items()}
        for row in read_csv(analysis / "by_seed.csv")
    ]
    curves = [
        {**r, "seed": int(r["seed"]), "placements": int(r["placements"]),
         **{key: float(r[key]) for key in numbers}}
        for r in read_csv(analysis / "validation_curves.csv")
    ]
    return scores, curves, read_csv(analysis / "training.csv"), read_csv(analysis / "q_distribution.csv")


def paired_differences(rows):
    lookup = {(r["seed"], r["condition"], r["split"], r["role"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    if len(seeds) != 5:
        raise ValueError("Paired analysis requires five training roots")
    comparisons = []
    for first, reference in PAIRS:
        for role in ROLES:
            for split in ("S", "L"):
                for metric in METRICS[:4]:
                    field = f"{metric}_mean"
                    deltas = [lookup[seed, first, split, role][field] - lookup[seed, reference, split, role][field]
                              for seed in seeds]
                    comparisons.append({
                        "candidate": first, "reference": reference, "role": role, "split": split,
                        "metric": metric, "n_seeds": len(seeds), "mean_difference": mean(deltas),
                        "deltas_by_seed": json.dumps(dict(zip(seeds, deltas))), **exact_sign(deltas),
                    })
    return comparisons


def analyze(output, previous, original, manifest, timing):
    from .q_high_discount_plots import plot

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    started = perf_counter()
    path = output / "analysis"
    path.mkdir(exist_ok=True)
    inherited = manifest["inherited"]
    model_names = manifest["settings"]["conditions"]
    source = {"phase2": manifest["training"], "settings": inherited["settings"],
              "protocol": inherited["protocol"]}
    roots, fresh, curves, diagnostics, _ = read_inputs(
        output, seed_directory(output, manifest["training_seeds"][0]), source,
        conditions=model_names,
    )
    old_scores, old_curves, old_diagnostics, old_q = import_old(previous / "analysis")
    all_scores = old_scores + fresh
    all_curves = old_curves + curves
    all_diagnostics = old_diagnostics + diagnostics
    values = old_q + q_panel(roots, fresh, inherited["protocol"])
    summary = aggregate(all_scores)
    pairs = paired_differences(all_scores)
    for name, rows in {
        "by_seed": all_scores, "across_seeds": summary, "validation_curves": all_curves,
        "training": all_diagnostics, "q_distribution": values, "paired": pairs,
    }.items():
        write_csv(path / f"{name}.csv", rows)
    recommendation = load(output / "recommendation.json")
    write_csv(path / "validation_ranking.csv", recommendation["ranking"])
    plot(path, manifest, all_scores, all_curves, all_diagnostics, values)
    episodes = sum(load(folder / "formal/done.json")["episodes"] for folder in roots.values())
    save(path / "done.json", {"additional_runs": len(diagnostics),
                              "additional_placements": sum(row["placements"] for row in diagnostics),
                              "new_episodes": episodes,
                              "reference_episodes": sum(load(previous_root(previous, original, seed, manifest)
                                                             / "comparison/done.json")["episodes"]
                                                        for seed in manifest["training_seeds"]),
                              "analysis_s": perf_counter() - started, "runtime": timing,
                              "recommendation": recommendation["recommended"]})
