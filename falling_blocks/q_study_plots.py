"""PNG export for the paired study. Source data accompany each figure as CSV."""

from itertools import groupby

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = dict(zip("ABCD", ("#344955", "#176989", "#ac5628", "#74609a")))


def export(directory, figure, name):
    figure.savefig(directory / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def curves(axis, rows, field, *, shade=False):
    for (factor, seed), series in groupby(sorted(rows, key=lambda r: (r["factor"], r["seed"], r["placements"])),
                                          key=lambda r: (r["factor"], r["seed"])):
        run = [r for r in series if r[field] is not None]
        if run:
            axis.plot([r["placements"] / 1e6 for r in run], [r[field] for r in run], color=COLORS[factor],
                      alpha=.38, linewidth=.9)
    if shade:
        for (factor, point), group in groupby(sorted(rows, key=lambda r: (r["factor"], r["placements"])),
                                              key=lambda r: (r["factor"], r["placements"])):
            values = [float(r[field]) for r in group if r[field] is not None]
            if len(values) == 5:
                axis.errorbar(point / 1e6, np.mean(values), yerr=np.std(values, ddof=1), color=COLORS[factor],
                              fmt=".", markersize=2, alpha=.58, capsize=1)
    axis.set_xlabel("Training placements (million)")
    axis.grid(alpha=.2)
    for factor in sorted({r["factor"] for r in rows}):
        axis.plot([], [], color=COLORS[factor], label=factor)
    axis.legend(title="Condition", ncol=4, frameon=False)


def plot(directory, rows, contrasts, history, validation, q_values, hardware, selected):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, phase in zip(axes, ("short", "long")):
        panel = [r for r in validation if r["phase"] == phase]
        if phase == "long":
            panel += [r for r in validation if r["phase"] == "short" and r["factor"] in selected
                      and r["placements"] == 1_000_000]
        curves(axis, panel, "lines", shade=True)
        axis.set(title=f"{'Initial' if phase == 'short' else 'Extended'} learning", ylabel="Validation lines / episode")
    export(directory, fig, "validation-learning-curves")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    short = [r for r in rows if r["phase"] == "short" and r["role"] == "million"]
    for axis, field, label in zip(axes.flat, ("lines", "pieces", "score", "lines_per_100"),
                                  ("Lines", "Placements", "Score", "Lines per 100 placements")):
        for split, offset in (("S", -.12), ("L", .12)):
            for i, factor in enumerate("ABCD"):
                values = [r[f"{field}_mean"] for r in short if r["factor"] == factor and r["split"] == split]
                axis.scatter(np.linspace(-.03, .03, len(values)) + i + offset, values,
                             color=COLORS[factor], marker="o" if split == "S" else "x", alpha=.8)
        for split, marker in (("S", "o"), ("L", "x")):
            axis.scatter([], [], color="#344955", marker=marker, label=split)
        axis.set(xticks=range(4), xticklabels=list("ABCD"), ylabel=label)
        axis.grid(axis="y", alpha=.2)
        axis.legend(frameon=False)
    export(directory, fig, "million-between-seed-comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    effects = ("PER", "dedup", "interaction", "combined_vs_base")
    for axis, split in zip(axes, "SL"):
        panel = {r["effect"]: r for r in contrasts if r["metric"] == "lines" and r["split"] == split
                 and r["role"] == "million"}
        estimates = [panel[key]["mean"] for key in effects]
        axis.errorbar(estimates, range(len(effects)), xerr=[panel[key]["sd"] for key in effects],
                      fmt="o", color="#176989", capsize=4)
        axis.axvline(0, color="#344955", alpha=.5)
        axis.set(yticks=range(len(effects)), yticklabels=["PER", "Dedup", "Interaction", "D − A"],
                 title=f"Benchmark {split}", xlabel="Paired change in lines/episode (mean ± sample SD)")
    export(directory, fig, "paired-factorial-effects")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for axis, split in zip(axes, "SL"):
        panel = [r for r in rows if r["phase"] == "long" and r["split"] == split and r["role"] != "selected"]
        curves(axis, panel, "lines_mean", shade=True)
        axis.set(title=f"Benchmark {split}", ylabel="Lines / episode")
    export(directory, fig, "growth-to-five-million")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    reduced = [r for r in history if int(r["placements"]) % 25_000 == 0]
    for axis, field, label in zip(axes.flat, ("height", "holes", "bumpiness", "reward_rate", "td_error", "pieces_per_s"),
                                  ("Board height", "Holes", "Bumpiness", "Nonzero reward rate", "Absolute TD error", "Placements/s")):
        curves(axis, reduced, field)
        axis.set_ylabel(label)
    export(directory, fig, "training-diagnostics")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    priority = [r for r in reduced if r["sampled_reward_rate"] is not None]
    sample = [{**r, "buffer_reward_rate": r["buffer_nonzero"] / r["buffer_count"]} for r in priority]
    curves(axes[0], sample, "sampled_reward_rate")
    axes[0].set_ylabel("Sampled nonzero rewards (interval)")
    curves(axes[1], sample, "buffer_reward_rate")
    axes[1].set_ylabel("Buffered nonzero rewards")
    q = [{**r, "median": float(r["median"])} for r in q_values if r["kind"] == "per_state_max"
         and (r["phase"] == "long" or r["factor"] not in selected)]
    curves(axes[2], q, "median")
    axes[2].set_ylabel("Median of max legal Q")
    export(directory, fig, "replay-sampling-and-q")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for axis, field, label in ((axes[0], "priority_percentiles", "Buffer priority"),
                               (axes[1], "importance_percentiles", "Importance weight")):
        median = [{**r, "value": r[field][2]} for r in priority if r[field]]
        upper = [{**r, "value": r[field][4]} for r in priority if r[field]]
        curves(axis, median, "value")
        for _, runs in groupby(sorted(upper, key=lambda r: (r["factor"], r["seed"], r["placements"])),
                               key=lambda r: (r["factor"], r["seed"])):
            series = list(runs)
            axis.plot([r["placements"] / 1e6 for r in series], [r["value"] for r in series],
                      color=COLORS[series[0]["factor"]], alpha=.28, linestyle="--", linewidth=.8)
        axis.set(yscale="log", ylabel=f"{label} (median, dashed p99)")
    export(directory, fig, "priority-and-importance-distributions")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for axis, keys, ylabel, unit in ((axes[0], ("ram", "commit"), "Available RAM and commit (GiB)", 2**30),
                                     (axes[1], ("committed", "commit_limit"), "Windows commit (GiB)", 2**30),
                                     (axes[2], ("vram",), "Available VRAM (MiB)", 2**20)):
        for key in keys:
            axis.plot([r[key] / unit for r in hardware], label=key, linewidth=.8)
        axis.set(xlabel="Monitor sample", ylabel=ylabel)
        axis.legend(frameon=False)
    export(directory, fig, "windows-resource-monitor")
