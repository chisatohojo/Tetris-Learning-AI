"""Static five-seed comparisons. Every plotted replication is a training root."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#385987", "#168b7a", "#b7612c", "#933887", "#5e732b")


def plot(path, roots, manifest, seed_rows, curves, diagnostics, q_values):
    images = path / "plots"
    images.mkdir(exist_ok=True)
    conditions = list(manifest["phase2"]["conditions"])
    roots = dict(roots)
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.alpha": 0.22,
    })
    colors = dict(zip(roots, COLORS))
    histories = {}
    for seed, root in roots.items():
        for name in conditions:
            with (root / name / "training.jsonl").open(encoding="utf-8") as stream:
                histories[seed, name] = list(map(json.loads, stream))
    lookup = {(r["seed"], r["condition"], r["role"], r["split"]): r for r in seed_rows}
    flags = {(r["seed"], r["condition"]): r for r in diagnostics}

    def finish(figure, name):
        figure.savefig(images / f"{name}.png", dpi=160, facecolor="white")
        plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")
    figure.suptitle("Learning curves · greedy validation on the same 20 seeds")
    for axis, name in zip(axes.flat, conditions):
        for seed in roots:
            rows = [r for r in curves if r["seed"] == seed and r["condition"] == name]
            axis.plot([r["placements"] for r in rows], [r["lines"] for r in rows],
                      marker=".", color=colors[seed], label=str(seed))
            confirmation = flags[seed, name]["first_collapse_at"]
            if confirmation is not None:
                value = next(r["lines"] for r in rows if r["placements"] == confirmation)
                axis.scatter(confirmation, value, marker="x", color=colors[seed], zorder=5)
        axis.set(title=name, xlabel="Training placements", ylabel="Mean clears per episode", ylim=(0, None))
    axes[0, 2].legend(title="Training root", fontsize=7)
    finish(figure, "learning_curves")

    figure, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")
    figure.suptitle("Growth by training root · survival at the fixed validation checkpoints")
    for axis, name in zip(axes.flat, conditions):
        for seed in roots:
            rows = [r for r in curves if r["seed"] == seed and r["condition"] == name]
            axis.plot([r["placements"] for r in rows], [r["pieces"] for r in rows],
                      marker=".", color=colors[seed], label=str(seed))
        axis.set(title=name, xlabel="Training placements", ylabel="Mean placed pieces")
    axes[0, 2].legend(title="Training root", fontsize=7)
    finish(figure, "growth")

    for metric, label, filename in (
        ("reward_rate", "Cumulative fraction with nonzero reward", "reward"),
        ("buffer_nonzero", "Nonzero reward transitions in replay", "buffer"),
    ):
        figure, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")
        figure.suptitle(label)
        for axis, name in zip(axes.flat, conditions):
            for seed in roots:
                rows = histories[seed, name]
                axis.plot([r["placements"] for r in rows], [r[metric] for r in rows],
                          color=colors[seed], linewidth=0.9, label=str(seed))
            axis.set(title=name, xlabel="Training placements", ylim=(0, None))
        axes[0, 2].legend(title="Training root", fontsize=7)
        finish(figure, filename)

    for role in ("million", "selected"):
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
        figure.suptitle(f"Between-training-seed variation · {role} model")
        for axis, split in zip(axes, ("S", "L")):
            positions = np.arange(len(conditions))
            for i, seed in enumerate(roots):
                axis.scatter(positions + (i - 2) * 0.055,
                             [lookup[seed, name, role, split]["lines_mean"] for name in conditions],
                             color=colors[seed], label=str(seed), zorder=4)
            values = [[lookup[seed, name, role, split]["lines_mean"] for seed in roots] for name in conditions]
            axis.errorbar(positions, np.mean(values, axis=1), yerr=np.std(values, axis=1, ddof=1),
                          linestyle="none", fmt="_", color="#242424", capsize=4, label="Mean ± seed SD")
            axis.set_xticks(positions, conditions, rotation=20)
            axis.set(title=f"Formal {split}", ylabel="Mean clears per episode")
        axes[1].legend(fontsize=7)
        finish(figure, f"seed_spread_{role}")

    figure, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    figure.suptitle("Paired DQN and DDQN outcomes · 1-million-piece models")
    for row, split in zip(axes, ("S", "L")):
        for axis, suffix in zip(row, "ABC"):
            for seed in roots:
                ends = [lookup[seed, f"{algorithm}-{suffix}", "million", split]["lines_mean"]
                        for algorithm in ("DQN", "DDQN")]
                axis.plot(("DQN", "DDQN"), ends, color=colors[seed], marker="o", label=str(seed))
            gamma = manifest["phase2"]["conditions"][f"DQN-{suffix}"][1]
            axis.set(title=f"{split} · γ = {gamma:g}", ylabel="Mean clears")
    axes[0, 2].legend(fontsize=7)
    finish(figure, "dqn_ddqn")

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    figure.suptitle("Discount factor across paired roots · 1-million-piece models")
    for row, split in zip(axes, ("S", "L")):
        for axis, algorithm in zip(row, ("DQN", "DDQN")):
            labels = [f"{algorithm}-{suffix}" for suffix in "ABC"]
            gammas = [manifest["phase2"]["conditions"][name][1] for name in labels]
            for seed in roots:
                axis.plot(gammas, [lookup[seed, n, "million", split]["lines_mean"] for n in labels],
                          color=colors[seed], marker=".", label=str(seed))
            axis.set_xticks(gammas, [f"{gamma:g}" for gamma in gammas])
            axis.set(title=f"{algorithm} · Formal {split}", xlabel="Gamma", ylabel="Mean clears")
    axes[0, 1].legend(fontsize=7)
    finish(figure, "gamma")

    figure, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True, layout="constrained")
    figure.suptitle("Legal Q distribution on a shared validation panel · million-piece models")
    million = manifest["phase2"]["pieces"]
    for axis, name in zip(axes.flat, conditions):
        rows = [r for r in q_values if r["condition"] == name and r["placements"] == million
                and r["kind"] == "all_legal"]
        for i, row in enumerate(rows):
            axis.plot([i, i], [row["min"], row["max"]], color=colors[row["seed"]], alpha=0.3)
            axis.plot([i, i], [row["q1"], row["q3"]], color=colors[row["seed"]], linewidth=5)
            axis.scatter(i, row["median"], color="#161616", zorder=4, s=10)
        axis.set_xticks(range(len(rows)), [str(r["seed"]) for r in rows], rotation=35, fontsize=7)
        axis.set(title=name, ylabel="Q (symlog)", yscale="symlog")
    finish(figure, "legal_q")
