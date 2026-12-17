"""Paired Phase 4 analysis, survival curves, legal Q diagnostics and replay index."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
import torch

from .experiment import survival, write_csv
from .phase21 import ROOT, load, save
from .phase4 import NAMES, baseline_folder, location
from .q_analysis import jobs
from .q_equivalence import from_encoded, representative_mask
from .q_reproducibility import collapse_events, validation_panel
from .q_study_evaluation import StudyPolicy, checkpoint, save_replay

THRESHOLDS = (50, 100, 200, 500, 1000)
LINES = (1, 2, 5, 10)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def moments(values):
    return {"mean": mean(values), "median": median(values), "sd": stdev(values) if len(values) > 1 else 0.,
            "min": min(values), "max": max(values), "n": len(values)}


def stats(rows):
    def rates(field, thresholds, prefix):
        return {f"{prefix}_{cut}": mean(int(row[field]) >= cut for row in rows) for cut in thresholds}

    total_clears = sum(int(row[f"clears_{i}"]) for row in rows for i in range(1, 5))
    values = {name: mean(float(row[name]) for row in rows) for name in (
        "score", "pieces", "lines", "lines_per_100", "budget_reached", "clears_1", "clears_2", "clears_3", "clears_4",
    )}
    medians = {f"episode_median_{key}": median(float(r[key]) for r in rows) for key in ("score", "lines", "pieces")}
    shares = {f"clear_share_{i}": sum(int(row[f"clears_{i}"]) for row in rows) / max(1, total_clears) for i in range(1, 5)}
    inference = sum(float(r["policy_s"]) for r in rows)
    return values | medians | shares | rates("pieces", THRESHOLDS, "reach") | rates("lines", LINES, "clear") | {
        "inference_pieces_per_s": sum(int(r["pieces"]) for r in rows) / max(inference, 1e-12),
    }


def panel(rows, protocol, split):
    count = protocol["conditions"][split]["episodes"]
    first = protocol["seeds"]["final"][0]
    if sorted(int(r["seed"]) for r in rows) != list(range(first, first + count)):
        raise ValueError(f"Incomplete or unexpected S/L panel: {split}")
    return rows


def contrasts(by_seed):
    indexed = {(r["factor"], r["seed"], r["role"], r["split"]): r for r in by_seed}
    fields = list(by_seed[0])[4:]
    records, rollup = [], []
    roots = sorted({r["seed"] for r in by_seed})
    if len(roots) != 5:
        raise ValueError("Paired effects require five independent learning roots")
    for role in ("million", "selected"):
        for split in "SL":
            for field in fields:
                results = defaultdict(list)
                for seed in roots:
                    a, b, c, d = [indexed[f, seed, role, split][field] for f in "ABCD"]
                    for name, value in {
                        "CNN": ((c - a) + (d - b)) / 2,
                        "Binary": ((b - a) + (d - c)) / 2,
                        "interaction": d - c - b + a,
                        "CNN-Binary vs MLP-Raw": d - a,
                    }.items():
                        records.append({"seed": seed, "role": role, "split": split,
                                        "metric": field, "effect": name, "difference": value})
                        results[name].append(value)
                for name, values in results.items():
                    rollup.append({"role": role, "split": split, "metric": field, "effect": name,
                                   **moments(values), "positive": sum(v > 0 for v in values),
                                   "negative": sum(v < 0 for v in values)})
    return records, rollup


def archive_replays(folder, factor, seed, manifest):
    rows = []
    for path in sorted((folder / "evaluation").glob("benchmark-*.json")):
        benchmark = load(path)
        _, split, point = path.stem.split("-")
        for role, value in benchmark["replays"].items():
            rows.append({"factor": factor, "seed": seed, "kind": f"{split}-{role}", "placements": int(point),
                         "status": "reused" if factor == "A" else "verified",
                         "path": str((folder / value).resolve())})
    done = load(folder / "done.json")
    for name in ("first_clear", "first_multi_clear"):
        event = done.get("events", {}).get(name)
        rows.append({"factor": factor, "seed": seed, "kind": name, "placements": event["placements"] if event else None,
                     "status": ("reused" if factor == "A" else "verified") if event else "not_observed",
                     "path": str((folder / event["replay"]).resolve()) if event else None})
    for point in manifest["base"]["checkpoints"]:
        item = load(folder / "evaluation" / f"validation-{point:07}.json")
        rows.append({"factor": factor, "seed": seed, "kind": "validation-median", "placements": point,
                     "status": "reused" if factor == "A" else "verified", "path": str((folder / item["replay"]).resolve())})
    if any(row["path"] and not Path(row["path"]).is_file() for row in rows):
        raise ValueError(f"Missing replays for {factor}, {seed}")
    return rows


@torch.inference_mode()
def q_statistics(folder, point, boards, legal):
    actor = StudyPolicy(checkpoint(folder, point))
    scores = actor.model(torch.from_numpy(boards)).numpy()
    if not np.isfinite(scores).all() or not legal.any(axis=1).all():
        raise FloatingPointError("Invalid representative-mask Q panel")
    distributions = {"representative_legal": scores[legal], "state_max": np.where(legal, scores, -np.inf).max(axis=1)}
    return [{"kind": kind, "states": len(boards), "n": len(values), "mean": float(np.mean(values, dtype=np.float64)),
             "sd": float(np.std(values, dtype=np.float64)), "min": float(values.min()), "max": float(values.max()),
             **{f"p{p}": float(np.percentile(values, p)) for p in (1, 10, 25, 50, 75, 90, 99)}}
            for kind, values in distributions.items()]


def references():
    from .evolution_report import references as prior

    previous, _ = prior()
    rows = [{"method": r["method"], "budget": r["budget"], "role": "final", "split": r["split"],
             "lines": r["lines"], "score": r["score"], "pieces": r["pieces"], "lines_per_100": r["lines_per_100"]}
            for r in previous if r["method"] in ("H-B3", "DQN-A", "DQN-C")]
    data = csv_rows(ROOT / "artifacts/phase3/analysis/phase31/formal-by-seed.csv")
    for method in sorted({r["method"] for r in data}):
        for role in ("final", "selected"):
            for split in "SL":
                group = [r for r in data if (r["method"], r["split"], r["role"]) == (method, split, role)]
                rows.append({"method": method, "budget": 1_000_000, "role": role, "split": split,
                             **{key: mean(float(r[key]) for r in group) for key in ("lines", "score", "pieces", "lines_per_100")}})
    return rows


def growth_points(config, chosen):
    saved = config["checkpoints"]
    landmarks = (0, 50_000, 300_000, 500_000, config["pieces"])
    return sorted({chosen, *(min(saved, key=lambda point: (abs(point - step), point)) for step in landmarks)})


def analyze(output):
    from .phase4_plots import figures

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    manifest = load(output / "manifest.json")
    protocol = manifest["protocol"]
    previous = Path(manifest["previous"])
    folder = output / "analysis"
    folder.mkdir(exist_ok=True)
    boards, allowed = validation_panel(protocol["seeds"]["validation"][0])
    legal = np.asarray([representative_mask(from_encoded(obs), mask) for obs, mask in zip(boards, allowed)])
    series, histories, training, by_seed, episode_rows, replays, q_table, curves, growth = ([] for _ in range(9))
    for factor in "ABCD":
        models = []
        for seed in manifest["roots"]:
            source = baseline_folder(previous, seed) if factor == "A" else location(output, factor, seed)
            models.append(source)
            identity = {"factor": factor, "seed": seed}
            evaluation = load(source / "evaluation/done.json")
            status = load(source / "done.json")
            if status["placements"] != 1_000_000 or status["updates"] != 247_500:
                raise ValueError("Inconsistent Phase 4 training ledger")
            if factor != "A" and status["metadata"]["model"] != manifest["settings"]["models"][factor]:
                raise ValueError("Unexpected Phase 4 model configuration")
            raw = csv_rows(source / "evaluation/episodes.csv")
            chosen = int(evaluation["selected"]["placements"])
            for role, point in (("million", 1_000_000), ("selected", chosen)):
                for split in "SL":
                    sample = panel([r for r in raw if r["condition"] == split and int(r["placements"]) == point], protocol, split)
                    tag = {**identity, "role": role, "split": split}
                    by_seed.append({**tag, **stats(sample)})
                    episode_rows.extend({**tag, "placements": point, "environment_seed": int(r["seed"]),
                                         **{k: r[k] for k in ("score", "lines", "pieces", "lines_per_100", "policy_s",
                                                              "elapsed_s", "top_out", "budget_reached", "end_reason",
                                                              "clears_1", "clears_2", "clears_3", "clears_4")}} for r in sample)
                    inputs = [{"condition": split, "policy": factor, "pieces": int(r["pieces"]), "top_out": int(r["top_out"])}
                              for r in sample]
                    curves.extend({**tag, **{k: v for k, v in row.items() if k not in {"condition", "policy"}}}
                                  for row in survival(inputs))
            for point in sorted({0, 1_000_000, chosen}):
                q_table.extend({**identity, "placements": point, **r} for r in q_statistics(source, point, boards, legal))
            for row in csv_rows(source / "evaluation/validation100.csv"):
                series.append({**identity, "placements": int(row["placements"]), **{k: float(row[k]) for k in (
                    "lines", "pieces", "score", "lines_per_100", "budget_reached", "hold_rate")}})
            points = [(int(r["placements"]), float(r["lines"])) for r in csv_rows(source / "evaluation/validation20.csv")]
            with (source / "training.jsonl").open(encoding="utf-8") as stream:
                for row in map(json.loads, stream):
                    histories.append({**identity, **{k: row.get(k) for k in (
                        "placements", "updates", "epsilon", "reward_rate", "interval_reward_rate", "buffer_nonzero",
                        "loss", "mean_q", "mean_batch_max_q", "td_error", "gradient_norm", "pieces_per_s")}})
            training.append({**identity, "chosen": chosen, "device": status["metadata"]["device"],
                             "elapsed_s": status["elapsed_s"], "pieces_per_s": status["pieces_per_s"],
                             "reward_rate": status["rewarded"] / status["placements"],
                             "buffer_reward_rate": status["buffer_nonzero"] / status["buffer_count"],
                             "peak_torch_vram_bytes": status["peak_torch_vram_bytes"], **collapse_events(points, manifest["collapse"])})
            replays.extend(archive_replays(source, factor, seed, manifest))
        final_validation = {r["seed"]: r["lines"] for r in series if r["factor"] == factor and r["placements"] == 1_000_000}
        seed = sorted(final_validation, key=lambda k: (final_validation[k], k))[2]
        source = models[manifest["roots"].index(seed)]
        choice = load(source / "evaluation/choice.json")["placements"]
        for point in growth_points(manifest["base"], choice):
            path = folder / "growth" / f"{factor}-{point:07}-seed10000.jsonl"
            # Each growth replay uses the same validation environment seed.
            job = jobs("growth", f"{NAMES[factor]}@{point}", 10000, 1, 1000)[0]
            result = save_replay(path, StudyPolicy(checkpoint(source, point)), job)
            growth.append({"factor": factor, "seed": seed, "placements": point, "environment_seed": job.seed,
                           "lines": result["lines"], "pieces": result["pieces"], "score": result["score"],
                           "path": str(path.resolve())})
    groups = defaultdict(list)
    for r in by_seed:
        groups[r["factor"], r["role"], r["split"]].append(r)
    summary = [{"factor": key[0], "role": key[1], "split": key[2], "metric": field,
                **moments([r[field] for r in values])} for key, values in sorted(groups.items()) for field in list(values[0])[4:]]
    paired, effects = contrasts(by_seed)
    refs = references()
    with (output / "scheduler.jsonl").open(encoding="utf-8") as stream:
        hardware = [{k: v for k, v in row.items() if k != "observed_peak"}
                    for row in map(json.loads, stream) if row["event"] == "memory"]
    data = {"by-seed": by_seed, "summary": summary, "factorial-paired": paired, "factorial-summary": effects,
            "formal-episodes": episode_rows, "training-curves": histories, "validation-curves": series,
            "training-summary": training, "survival": curves, "legal-q": q_table, "reference": refs,
            "replay-index": replays, "growth-replays": growth, "hardware": hardware}
    for name, rows in data.items():
        write_csv(folder / f"{name}.csv", rows)
    figures(folder, summary, histories, series, curves, effects, q_table, refs)
    bytes_used = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    selected = {factor: mean(r["lines"] for r in series if r["factor"] == factor and
                             r["placements"] == next(row["chosen"] for row in training
                                                     if (row["factor"], row["seed"]) == (factor, r["seed"])))
                for factor in "ABCD"}
    elapsed = {stage: load(output / f"{stage}.json")["elapsed_s"] for stage in ("training", "evaluation")}
    independent = output / "independent-evaluation.json"
    if independent.exists():
        elapsed["evaluation"] += load(independent)["elapsed_s"]
    result = {"runs": len(training), "new_placements": 15_000_000, "total_placements": 20_000_000,
              "new_replays": sum(r["status"] == "verified" for r in replays) + len(growth),
              "reused_replays": sum(r["status"] == "reused" for r in replays), "disk_bytes": bytes_used,
              "validation_selected_lines": selected,
              "stages_s": elapsed,
              "max_commit": max(row["committed"] for row in hardware), "min_commit_free": min(row["commit"] for row in hardware),
              "max_parallel": max(row["active"] for row in hardware if row["stage"] == "training")}
    save(folder / "done.json", result)
    return result
