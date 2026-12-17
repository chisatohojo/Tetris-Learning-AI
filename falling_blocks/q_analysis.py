"""Validation, held-out Phase 1 comparisons and diagnostics for saved Q networks."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .baselines import simulate
from .evaluation import Episode, run_episode
from .experiment import representatives, summarize, survival, write_csv
from .q_collection import encode
from .q_learning import network_for
from .q_training import atomic_json, exclusive
from .replay import verify


class Policy:
    def __init__(self, checkpoint, audit=False):
        metadata = checkpoint.get("metadata", {})
        config = metadata.get("config", {})
        if "model" in metadata and metadata["model"] != config.get("model"):
            raise ValueError("Checkpoint model metadata differs from its configuration")
        self.model = network_for(config).eval()
        self.model.load_state_dict(checkpoint["online"])
        self.audit = audit
        self.samples = []
        self.steps = 0

    @torch.inference_mode()
    def __call__(self, observation, mask, _):
        scores = self.model(torch.from_numpy(encode(observation))[None])[0].numpy()
        if not np.isfinite(scores).all() or not mask.any():
            raise FloatingPointError("Invalid evaluation Q values or mask")
        action = int(np.where(mask, scores, -np.inf).argmax())
        if self.audit and self.steps % 5 == 0:
            self.samples.append(self.describe(observation, mask, scores, action))
        self.steps += 1
        return action

    def describe(self, observation, mask, scores, action):
        legal = np.flatnonzero(mask)
        candidates = simulate(observation, legal)
        board = observation["board"]
        groups = defaultdict(list)
        for i, candidate in enumerate(legal):
            stamped = board.copy()
            stamped[candidates.rows[i], candidates.columns[i]] = candidates.pieces[i]
            retained = stamped[~candidates.full[i]]
            key = (candidate >= 40, retained.shape[0], retained.tobytes())
            groups[key].append(candidate)
        sizes = [len(ids) for ids in groups.values()]
        duplicates = [ids for ids in groups.values() if len(ids) > 1]
        chosen = next(ids for ids in groups.values() if action in ids)
        return {
            "step": self.steps, "legal_ids": len(legal), "outcomes": len(groups),
            "chosen_group_size": len(chosen), "chosen_q": float(scores[action]),
            "chosen_group_q_spread": float(np.ptp(scores[chosen])),
            "mean_duplicate_q_spread": float(np.mean([np.ptp(scores[ids]) for ids in duplicates]))
                if duplicates else 0.0,
            "random_group_probability": len(chosen) / len(legal),
            "uniform_outcome_probability": 1 / len(groups),
            "id_uniform_total_variation": sum(abs(size / len(legal) - 1 / len(groups)) for size in sizes) / 2,
            "max_all_q": float(scores.max()), "max_legal_q": float(scores[legal].max()),
        }


def jobs(condition, model, first_seed, episodes, piece_limit):
    return [Episode(condition, model, "B", seed, 0, piece_limit, None)
            for seed in range(first_seed, first_seed + episodes)]


def checkpoint_file(output, name, placements):
    return output / name / "models" / f"{placements:07}.pt"


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def episode_rows(checkpoint, episodes):
    policy = Policy(checkpoint)
    return [run_episode(job, policy)[0] for job in episodes]


def save_representative(path, checkpoint, job, expected):
    gamma = checkpoint["metadata"]["config"]["conditions"][checkpoint["metadata"]["condition"]][1]
    policy = Policy(checkpoint, audit=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        recorded, _ = run_episode(job, policy, stream=stream)
    for field in ("score", "lines", "pieces", "transitions", "end_reason"):
        if recorded[field] != expected[field]:
            raise ValueError(f"Representative diverged on {field}")
    with temporary.open(encoding="utf-8") as stream:
        verify(stream)
    returns = np.zeros(recorded["pieces"], dtype=np.float64)
    with temporary.open(encoding="utf-8") as stream:
        for index, row in enumerate(line for line in map(json.loads, stream) if line["kind"] == "transition"):
            returns[index] = row["reward"]
    for index in range(len(returns) - 2, -1, -1):
        returns[index] += gamma * returns[index + 1]
    for sample in policy.samples:
        sample["discounted_realized_return"] = float(returns[sample["step"]])
        sample["q_minus_return"] = sample["chosen_q"] - sample["discounted_realized_return"]
        sample["episode_censored"] = recorded["budget_reached"]
    temporary.replace(path)
    return policy.samples


def evaluate_validation20(output, protocol, name, placements):
    torch.set_num_threads(1)
    checkpoint = load_checkpoint(checkpoint_file(output, name, placements))
    destination = output / name / "validation20" / f"{placements:07}"
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "result.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    label = f"{name}@{placements}"
    episodes = jobs("validation20", label, protocol["seeds"]["validation"][0], 20, 1000)
    rows = episode_rows(checkpoint, episodes)
    index = representatives(rows)["median"]
    replay = destination / f"median-seed{episodes[index].seed}.jsonl"
    audit = save_representative(replay, checkpoint, episodes[index], rows[index])
    write_csv(destination / "duplicate_q.csv", audit)
    result = {"condition": name, "placements": placements, "rows": rows,
              "representative_seed": episodes[index].seed, "replay": replay.relative_to(output).as_posix()}
    atomic_json(marker, result)
    return result


def score_summary(rows):
    metrics = ("lines", "pieces", "score", "lines_per_100", "budget_reached", "hold_rate")
    return {name: sum(row[name] for row in rows) / len(rows) for name in metrics}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def evaluate_models(config, protocol, output, baselines):
    for name in config["conditions"]:
        status = json.loads((output / name / "done.json").read_text(encoding="utf-8"))
        if status["placements"] != config["pieces"] or status["metadata"]["config"] != config:
            raise ValueError(f"Training did not complete with the fixed configuration: {name}")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    started = perf_counter()
    summaries20, validation, audits = [], [], []
    with exclusive(output / "comparison"):
        destination = output / "comparison"
        for name in config["conditions"]:
            for placements in config["checkpoints"]:
                result = evaluate_validation20(output, protocol, name, placements)
                summaries20.append({"condition": name, "placements": placements,
                                    **score_summary(result["rows"])})
                path = output / result["replay"]
                audits.extend({"condition": name, "placements": placements, **row}
                              for row in read_csv(path.parent / "duplicate_q.csv"))
                path = path.parent / "validation100.json"
                if path.exists():
                    scores = json.loads(path.read_text(encoding="utf-8"))
                else:
                    checkpoint = load_checkpoint(checkpoint_file(output, name, placements))
                    episodes = jobs("validation100", f"{name}@{placements}",
                                    protocol["seeds"]["validation"][0] + 20, 80, 1000)
                    rows = result["rows"] + episode_rows(checkpoint, episodes)
                    scores = {"condition": name, "placements": placements, "rows": rows,
                              **score_summary(rows)}
                    atomic_json(path, scores)
                validation.append({key: value for key, value in scores.items() if key != "rows"})
            print(name, "100-seed validation complete", flush=True)
        ranking = lambda row: (row["lines"], row["pieces"], row["score"], -row["placements"])
        selected = {name: max((row for row in validation if row["condition"] == name), key=ranking)
                    for name in config["conditions"]}
        winner = max(selected.values(), key=ranking)
        lock = {"per_condition": selected, "best_overall": winner}
        lock_path = destination / "selection.json"
        if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise ValueError("Validation selection differs from the saved formal selection")
        atomic_json(lock_path, lock)
        write_csv(destination / "validation20.csv", summaries20)
        write_csv(destination / "validation100.csv", validation)
        write_csv(destination / "duplicate_q.csv", audits)

        formal_rows, summary, curves = [], [], []
        for name in config["conditions"]:
            for placements in sorted({config["pieces"], selected[name]["placements"]}):
                label = f"{name}@{placements}"
                checkpoint = load_checkpoint(checkpoint_file(output, name, placements))
                for condition, budget in protocol["conditions"].items():
                    episodes = jobs(condition, label, protocol["seeds"]["final"][0],
                                    budget["episodes"], budget["piece_limit"])
                    marker = destination / f"formal-{condition}-{label}.json"
                    if marker.exists():
                        rows = json.loads(marker.read_text(encoding="utf-8"))
                    else:
                        rows = episode_rows(checkpoint, episodes)
                        role = representatives(rows)["median"]
                        save_representative(destination / "replays" / f"{condition}-{label}.jsonl",
                                            checkpoint, episodes[role], rows[role])
                        atomic_json(marker, rows)
                    formal_rows.extend(rows)
                    summary.extend(summarize(rows))
                    curves.extend(survival(rows))
                    print(condition, label, json.dumps(score_summary(rows)), flush=True)
        write_csv(destination / "episodes.csv", formal_rows)
        write_csv(destination / "summary.csv", summary)
        write_csv(destination / "survival.csv", curves)
        baseline_groups = defaultdict(list)
        for row in read_csv(baselines):
            baseline_groups[(row["condition"], row["policy"])].append(row)
        comparison = []
        for (condition, name), rows in baseline_groups.items():
            typed = [{key: float(row[key]) for key in
                      ("lines", "pieces", "score", "lines_per_100", "budget_reached", "hold_rate")}
                     for row in rows]
            comparison.append({"condition": condition, "policy": name, **score_summary(typed)})
        for (condition, label) in sorted({(row["condition"], row["policy"]) for row in formal_rows}):
            rows = [row for row in formal_rows if (row["condition"], row["policy"]) == (condition, label)]
            comparison.append({"condition": condition, "policy": label, **score_summary(rows)})
        write_csv(destination / "comparison.csv", comparison)
        make_plots(output, destination, config, summaries20, comparison)
        atomic_json(destination / "done.json", {"elapsed_s": perf_counter() - started,
                                               "episodes": len(formal_rows), "selection": lock})


def make_plots(output, destination, config, validation, comparison):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = destination / "plots"
    plots.mkdir(exist_ok=True)
    labels = list(config["conditions"])
    history = {label: [json.loads(line) for line in
                      (output / label / "training.jsonl").read_text(encoding="utf-8").splitlines()]
               for label in labels}
    for filename, metrics, rows in (
        ("learning", [("score", "Greedy validation score"), ("lines", "Lines cleared")], validation),
        ("survival", [("pieces", "Placed pieces"), ("budget_reached", "Pr(1,000-piece cap)")], validation),
        ("sparse_reward", [("interval_reward_rate", "Rewarded transition share"),
                           ("buffer_nonzero", "Rewarded replay rows")], None),
        ("optimization", [("loss", "Huber loss"), ("mean_q", "Mean Q"),
                          ("mean_batch_max_q", "Mean batch maximum Q"), ("td_error", "Mean absolute TD error")], None),
        ("terrain", [("height", "Maximum column height"), ("holes", "Holes"),
                     ("bumpiness", "Bumpiness"), ("hold_rate", "HOLD rate")], None),
    ):
        figure, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 4), layout="constrained")
        for axis, (metric, title) in zip(np.atleast_1d(axes), metrics):
            for label in labels:
                samples = history[label] if rows is None else [r for r in rows if r["condition"] == label]
                axis.plot([r["placements"] for r in samples], [r[metric] for r in samples],
                          label=label, linewidth=1)
            axis.set(title=title, xlabel="Training placements")
            axis.grid(alpha=0.25)
        np.atleast_1d(axes)[-1].legend(fontsize=8)
        figure.savefig(plots / f"{filename}.png", dpi=150)
        plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for axis, condition in zip(axes, ("S", "L")):
        rows = [r for r in comparison if r["condition"] == condition]
        axis.barh([r["policy"] for r in rows], [r["lines_per_100"] for r in rows])
        axis.set(title=condition, xlabel="Mean lines per 100 pieces")
        axis.grid(axis="x", alpha=0.25)
    figure.savefig(plots / "baselines.png", dpi=150)
    plt.close(figure)
    for condition in ("S", "L"):
        rows = {r["policy"]: r for r in comparison if r["condition"] == condition}
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, metric in zip(axes, ("lines", "pieces")):
            for algorithm in ("DQN", "DDQN"):
                series = [(config["conditions"][name][1], rows[f"{name}@{config['pieces']}"][metric])
                          for name in labels if config["conditions"][name][0] == algorithm]
                axis.plot(*zip(*series), marker="o", label=algorithm)
            gamma_values = sorted({gamma for _, gamma in config["conditions"].values()})
            axis.set_xticks(gamma_values, [f"{gamma:g}" for gamma in gamma_values])
            axis.set(xlabel="Gamma", ylabel=f"Mean {metric}")
            axis.grid(alpha=0.25)
            axis.legend()
        figure.savefig(plots / f"gamma_{condition}.png", dpi=150)
        plt.close(figure)
