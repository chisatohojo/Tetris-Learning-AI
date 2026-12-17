"""Paired discount plots for 100万 and validation-selected checkpoints."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .q_high_discount import DQN
from .q_reproducibility_plots import COLORS


def plot(path, manifest, scores, curves, diagnostics, q_values):
    plots = path / "plots"
    plots.mkdir(exist_ok=True)
    seeds = manifest["training_seeds"]
    labels = [f"{manifest['training']['conditions'][name][1]:g}" for name in DQN]
    color = dict(zip(seeds, COLORS))
    lookup = {(r["seed"], r["condition"], r["role"], r["split"]): r for r in scores}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.24})

    def finish(figure, name):
        figure.savefig(plots / f"{name}.png", dpi=155, facecolor="white")
        plt.close(figure)

    for role in ("million", "selected"):
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
        figure.suptitle(f"Paired training seeds · {role} DQN models")
        for axis, split in zip(axes, ("S", "L")):
            values = []
            for seed in seeds:
                row = [lookup[seed, name, role, split]["lines_mean"] for name in DQN]
                values.append(row)
                axis.plot(labels, row, marker="o", color=color[seed], label=str(seed), linewidth=1)
            axis.plot(labels, np.mean(values, axis=0), color="#171717", linewidth=2.2,
                      marker="_", label="Mean across seeds")
            axis.set(title=f"Benchmark {split}", xlabel="Gamma", ylabel="Mean cleared lines per episode")
        axes[1].legend(fontsize=7)
        finish(figure, f"gamma_{role}")

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, layout="constrained")
    figure.suptitle("Fixed validation panel · 20 environment seeds at each checkpoint")
    for axis, name in zip(axes, DQN[-3:]):
        for seed in seeds:
            series = [r for r in curves if r["condition"] == name and r["seed"] == seed]
            axis.plot([r["placements"] for r in series], [r["lines"] for r in series],
                      color=color[seed], marker=".", label=str(seed))
        axis.set(title=f"γ = {manifest['training']['conditions'][name][1]:g}",
                 xlabel="Training placements", ylabel="Mean cleared lines")
    axes[-1].legend(fontsize=7)
    finish(figure, "validation_curves")

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, layout="constrained")
    figure.suptitle("Legal Q distribution on the common validation states · million-piece models")
    for axis, name in zip(axes, DQN[-3:]):
        for index, seed in enumerate(seeds):
            row = next(r for r in q_values if r["condition"] == name and int(r["seed"]) == seed
                       and int(r["placements"]) == manifest["training"]["pieces"] and r["kind"] == "all_legal")
            axis.plot([index, index], [float(row["min"]), float(row["max"])], color=color[seed], alpha=0.35)
            axis.plot([index, index], [float(row["q1"]), float(row["q3"])], color=color[seed], linewidth=5)
            axis.scatter(index, float(row["median"]), color="#151515", s=12, zorder=4)
        axis.set_xticks(range(len(seeds)), [str(seed) for seed in seeds], rotation=32, fontsize=8)
        axis.set(title=name, ylabel="Legal Q (symlog)", yscale="symlog")
    finish(figure, "legal_q")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    figure.suptitle("Sparse reward exposure · one point per completed training run")
    measures = (("reward_rate", "Nonzero reward transitions (%)", 100),
                ("buffer_nonzero", "Nonzero reward rows in the final replay buffer", 1))
    for axis, (key, title, scale) in zip(axes, measures):
        for name, shade in zip(DQN, COLORS):
            trials = [r for r in diagnostics if r["condition"] == name]
            axis.scatter([scale * float(r[key]) for r in trials],
                         [lookup[int(r["seed"]), name, "million", "S"]["lines_mean"] for r in trials],
                         color=shade, label=name)
        axis.set(xlabel=title, ylabel="Benchmark S · mean cleared lines")
    axes[1].legend(fontsize=8)
    finish(figure, "reward")
