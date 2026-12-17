"""Seed-level aggregation and replay selection for Phase 2.1."""

import json
from collections import defaultdict
from itertools import groupby
from math import comb
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np
import torch
from scipy.stats import rankdata

from .env import FallingBlocks, Settings
from .evaluation import Episode
from .experiment import write_csv
from .phase21 import load, save, seed_directory
from .q_analysis import Policy, checkpoint_file, load_checkpoint, read_csv, save_representative
from .q_collection import encode

METRICS = ("score", "lines", "pieces", "lines_per_100", "budget_reached")
ROLES = ("million", "selected")


def statistics(values):
    return {"mean": mean(values), "median": median(values),
            "sd": stdev(values) if len(values) > 1 else 0.,
            "min": min(values), "max": max(values)}


def typed_episode(row):
    return {**row, **{key: int(row[key]) for key in ("seed", "policy_seed", "score", "lines", "pieces",
                                                    "transitions", "budget_reached")},
            "lines_per_100": float(row["lines_per_100"])}


def by(run, keys):
    return groupby(sorted(run, key=keys), key=keys)


def collapse_events(points, rules):
    """Flag two or more consecutive declines from a qualifying earlier validation peak."""
    peak = 0.
    streak = 0
    events = 0
    first = None
    for step, value in points:
        threshold = max(rules["minimum_drop"], peak * rules["relative_drop"])
        if peak >= rules["minimum_peak"] and peak - value + 1e-12 >= threshold:
            streak += 1
            if streak == rules["consecutive_checkpoints"]:
                events += 1
                if first is None:
                    first = step
        else:
            streak = 0
        peak = max(peak, value)
    return {"validation_peak_lines": peak, "validation_final_lines": points[-1][1],
            "collapse_events": events, "first_collapse_at": first,
            "collapsed_at_million": streak >= rules["consecutive_checkpoints"],
            "improved_from_start": peak - points[0][1] >= rules["minimum_drop"] - 1e-12}


def exact_sign(differences):
    positive = sum(value > 1e-12 for value in differences)
    negative = sum(value < -1e-12 for value in differences)
    n = positive + negative
    return {"positive": positive, "negative": negative, "ties": len(differences) - n,
            "two_sided_sign_p": min(1., 2 * sum(comb(n, i) for i in range(min(positive, negative) + 1))
                                   / 2**n) if n else 1.}


def rank_correlation(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def read_inputs(output, original, manifest, *, conditions=None):
    settings, config, protocol = (manifest[key] for key in ("settings", "phase2", "protocol"))
    seeds = [settings["original_seed"], *settings["additional_seeds"]]
    roots = {seed: original if seed == seeds[0] else seed_directory(output, seed) for seed in seeds}
    charts, diagnostics, seed_rows, evaluations = [], [], [], []
    conditions = config["conditions"] if conditions is None else conditions
    for seed, root in roots.items():
        selection = load(root / "comparison/selection.json")["per_condition"]
        loaded = [typed_episode(r) for r in read_csv(root / "comparison/episodes.csv")]
        grouped_episodes = {key: list(values) for key, values in
                            by(loaded, lambda row: (row["policy"], row["condition"]))}
        for condition in conditions:
            algorithm, gamma = config["conditions"][condition]
            run = root / condition
            status = load(run / "done.json")
            if (status["metadata"]["config"] != (config | {"seed": seed})
                    or status["placements"] != config["pieces"]
                    or status["updates"] != (config["pieces"] - config["learning_starts"]) //
                    config["train_frequency"]):
                raise ValueError(f"Incomplete or changed training: {seed}, {condition}")
            common = {"seed": seed, "condition": condition, "algorithm": algorithm, "gamma": gamma}
            validation = [row for row in read_csv(root / "comparison/validation20.csv")
                          if row["condition"] == condition]
            points = [(int(row["placements"]), float(row["lines"])) for row in validation]
            if [p for p, _ in points] != config["checkpoints"]:
                raise ValueError(f"Missing validation checkpoint: {seed}, {condition}")
            for row in validation:
                charts.append({**row, **common, "placements": int(row["placements"]),
                               **{key: float(row[key]) for key in METRICS}})
            with (run / "training.jsonl").open(encoding="utf-8") as stream:
                history = list(map(json.loads, stream))
            if history[-1]["placements"] != config["pieces"]:
                raise ValueError(f"Missing training history: {seed}, {condition}")
            if any(not np.isfinite(r[key]) for r in history for key in ("loss", "mean_q", "td_error")
                   if r[key] is not None):
                raise FloatingPointError(f"Non-finite training metrics: {seed}, {condition}")
            diagnostic = {
                **common, "placements": status["placements"], "updates": status["updates"],
                "training_s": status["elapsed_s"], "pieces_per_s": status["pieces_per_s"],
                "rewarded": status["rewarded"], "reward_rate": status["rewarded"] / status["placements"],
                "first_clear": status["first_clear"], "buffer_nonzero": status["buffer_nonzero"],
                "peak_torch_vram_bytes": status["peak_torch_vram_bytes"],
                "peak_interval_max_q": max(r["mean_batch_max_q"] for r in history if r["mean_batch_max_q"] is not None),
                **collapse_events(points, settings["collapse"]),
            }
            diagnostics.append(diagnostic)
            chosen = selection[condition]["placements"]
            for role, placement in zip(ROLES, (config["pieces"], chosen)):
                model = f"{condition}@{placement}"
                for split, budget in protocol["conditions"].items():
                    rows = grouped_episodes[model, split]
                    first = protocol["seeds"]["final"][0]
                    if [r["seed"] for r in rows] != list(range(first, first + budget["episodes"])):
                        raise ValueError(f"Mismatched formal seed panel: {seed}, {model}, {split}")
                    if any(r["pieces"] > budget["piece_limit"] for r in rows):
                        raise ValueError(f"Exceeded evaluation cap: {seed}, {model}, {split}")
                    evaluation = {"seed": seed, "condition": condition, "role": role,
                                  "split": split, "placements": placement, "episodes": rows}
                    evaluations.append(evaluation)
                    seed_rows.append({
                        **common, "role": role, "split": split, "placements": placement,
                        "episodes": len(rows), "validation100_lines": selection[condition]["lines"],
                        **{f"{key}_{stat}": value for key in METRICS for stat, value in
                           statistics([row[key] for row in rows]).items()},
                    })
    return roots, seed_rows, charts, diagnostics, evaluations


def aggregate(seed_rows):
    """Use the training-root mean or median as one observation, never individual formal episodes."""
    output = []
    for (condition, role, split), records in by(seed_rows, lambda r: (r["condition"], r["role"], r["split"])):
        rows = list(records)
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError("Duplicate training root")
        for metric in METRICS:
            for within_seed in ("mean", "median"):
                values = [row[f"{metric}_{within_seed}"] for row in rows]
                output.append({"condition": condition, "role": role, "split": split,
                               "metric": metric, "within_seed": within_seed, "n_seeds": len(values),
                               **statistics(values)})
    return output


def contrasts(seed_rows, diagnostics):
    lookup = {(r["seed"], r["condition"], r["split"], r["role"]): r for r in seed_rows}
    seeds = sorted({r["seed"] for r in seed_rows})
    reward = {(r["seed"], r["condition"]): r["reward_rate"] for r in diagnostics}
    comparisons, trends, correlations = [], [], []
    for role in ROLES:
        for split in ("S", "L"):
            for suffix in "ABC":
                pairs = [
                    lookup[seed, f"DQN-{suffix}", split, role]["lines_mean"]
                    - lookup[seed, f"DDQN-{suffix}", split, role]["lines_mean"]
                    for seed in seeds
                ]
                comparisons.append({"split": split, "role": role, "gamma": lookup[
                    seeds[0], f"DQN-{suffix}", split, role]["gamma"],
                    "paired_mean_lines_difference": mean(pairs),
                    "paired_differences": json.dumps(pairs), **exact_sign(pairs)})
            for algorithm in ("DQN", "DDQN"):
                ordered = [[lookup[seed, f"{algorithm}-{suffix}", split, role]["lines_mean"]
                            for suffix in "ABC"] for seed in seeds]
                trends.append({"split": split, "role": role, "algorithm": algorithm,
                               "strictly_increasing": sum(a < b < c for a, b, c in ordered),
                               "nondecreasing": sum(a <= b <= c for a, b, c in ordered),
                               "high_gt_low": sum(c > a for a, _, c in ordered),
                               "mean_high_minus_low": mean(c - a for a, _, c in ordered)})
                for suffix in "ABC":
                    name = f"{algorithm}-{suffix}"
                    outcomes = [lookup[seed, name, split, role]["lines_mean"] for seed in seeds]
                    correlations.append({"split": split, "role": role, "condition": name, "n_seeds": len(seeds),
                                         "spearman_reward_rate_vs_lines": rank_correlation(
                                             [reward[seed, name] for seed in seeds], outcomes)})
    return comparisons, trends, correlations


def validation_panel(first_seed):
    """Common public observations from a fixed random policy, independent of model outputs."""
    env = FallingBlocks(Settings("B"))
    rng = np.random.default_rng(482964)
    observations, masks = [], []
    for seed in range(first_seed, first_seed + 20):
        observation, info = env.reset(seed=seed)
        for _ in range(40):
            mask = info["action_mask"].astype(bool)
            observations.append(encode(observation))
            masks.append(mask)
            action = int(rng.choice(np.flatnonzero(mask)))
            observation, _, terminated, _, info = env.step(action)
            if terminated:
                break
    return np.stack(observations), np.stack(masks)


@torch.inference_mode()
def q_panel(roots, seed_rows, protocol):
    observations, masks = validation_panel(protocol["seeds"]["validation"][0])
    features = torch.from_numpy(observations)
    distributions = []
    complete = set()
    for row in seed_rows:
        key = (row["seed"], row["condition"], row["placements"])
        if key in complete:
            continue
        complete.add(key)
        seed, condition, placements = key
        checkpoint = load_checkpoint(checkpoint_file(roots[seed], condition, placements))
        scores = Policy(checkpoint).model(features).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite Q output: {key}")
        greedy = np.where(masks, scores, -np.inf).max(axis=1)
        for kind, values in (("all_legal", scores[masks]), ("per_state_max", greedy)):
            q1, center, q3 = np.percentile(values, [25, 50, 75])
            distributions.append({
                "seed": seed, "condition": condition, "placements": placements, "kind": kind,
                "states": len(scores), "n": len(values), "mean": float(values.mean()),
                "sd": float(values.std()), "min": float(values.min()), "q1": float(q1),
                "median": float(center), "q3": float(q3), "max": float(values.max()),
            })
    return distributions


def replay_artifacts(path, roots, seed_rows, evaluations, manifest):
    records = []
    conditions = manifest["phase2"]["conditions"]
    for name in conditions:
        all_runs = [r for r in evaluations if r["condition"] == name and r["role"] == "million" and r["split"] == "S"]
        episodes = [(r, episode) for r in all_runs for episode in r["episodes"]]
        ordered = sorted(episodes, key=lambda entry: (
            entry[1]["score"], entry[1]["lines"], entry[1]["pieces"], entry[0]["seed"], entry[1]["seed"],
        ))
        for label, (run, episode) in (("high", ordered[-1]), ("low", ordered[0])):
            tag = f"{name}-{label}-root{run['seed']}-env{episode['seed']}"
            replay = path / "replays" / f"{tag}.jsonl"
            checkpoint = load_checkpoint(checkpoint_file(roots[run["seed"]], name, run["placements"]))
            episode_job = Episode("S", episode["policy"], "B", episode["seed"], episode["policy_seed"],
                                  manifest["protocol"]["conditions"]["S"]["piece_limit"], None)
            save_representative(replay, checkpoint, episode_job, episode)
            records.append({"condition": name, "kind": label, "seed": run["seed"],
                            "environment_seed": episode["seed"], "placements": run["placements"],
                            "score": episode["score"], "lines": episode["lines"], "pieces": episode["pieces"],
                            "replay": replay.relative_to(path).as_posix()})

        roots_for_video = [row["seed"] for row in seed_rows if row["condition"] == name
                           and row["role"] == "selected" and row["split"] == "S"]
        ranked = []
        for seed in roots_for_video:
            row = load(roots[seed] / "comparison/selection.json")["per_condition"][name]
            ranked.append((row["lines"], row["pieces"], row["score"], -seed, seed))
        seed = max(ranked)[-1]
        env_seed = manifest["protocol"]["seeds"]["validation"][0]
        for placements in manifest["settings"]["growth_checkpoints"]:
            validation = load(roots[seed] / name / "validation20" / f"{placements:07}" / "result.json")
            expected = next(row for row in validation["rows"] if row["seed"] == env_seed)
            checkpoint = load_checkpoint(checkpoint_file(roots[seed], name, placements))
            job = Episode("validation20", f"{name}@{placements}", "B", env_seed, 0, 1000, None)
            replay = path / "growth" / name / f"{placements:07}.jsonl"
            save_representative(replay, checkpoint, job, expected)
            records.append({"condition": name, "kind": "growth", "seed": seed,
                            "environment_seed": env_seed, "placements": placements,
                            "score": expected["score"], "lines": expected["lines"], "pieces": expected["pieces"],
                            "replay": replay.relative_to(path).as_posix()})
    return records


def analyze(output, original, manifest, runtime):
    from .q_reproducibility_plots import plot

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    started = perf_counter()
    path = output / "analysis"
    path.mkdir(exist_ok=True)
    roots, seed_rows, curves, diagnostics, evaluations = read_inputs(output, original, manifest)
    summary = aggregate(seed_rows)
    pairs, trends, correlations = contrasts(seed_rows, diagnostics)
    q_values = q_panel(roots, seed_rows, manifest["protocol"])
    videos = replay_artifacts(path, roots, seed_rows, evaluations, manifest)
    for name, rows in {
        "by_seed": seed_rows, "across_seeds": summary, "validation_curves": curves, "training": diagnostics,
        "paired_algorithms": pairs, "gamma_trends": trends, "reward_correlation": correlations,
        "q_distribution": q_values, "representatives": videos,
    }.items():
        write_csv(path / f"{name}.csv", rows)
    plot(path, roots, manifest, seed_rows, curves, diagnostics, q_values)
    save(path / "done.json", {"training_seeds": list(roots), "models": len(diagnostics),
                              "additional_placements": sum(r["placements"] for r in diagnostics if
                                                           r["seed"] != manifest["settings"]["original_seed"]),
                              "summary_rows": len(summary), "extra_replays": len(videos),
                              "analysis_s": perf_counter() - started, "runtime": runtime})
