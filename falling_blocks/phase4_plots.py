"""Phase 4 figures whose underlying data are published as adjacent CSV tables."""

from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = dict(zip("ABCD", ("#42658a", "#e58941", "#3c987f", "#9471ab")))


def export(directory, fig, name):
    fig.savefig(directory / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def learning_curve(axis, rows, field):
    groups = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            groups[row["factor"], row["seed"]].append(row)
    for (factor, _), values in groups.items():
        axis.plot([r["placements"] / 1e6 for r in values], [r[field] for r in values], color=COLORS[factor], alpha=.52)
    for factor in COLORS:
        axis.plot([], [], color=COLORS[factor], label=factor)
    axis.legend(ncol=4, frameon=False, fontsize=8)
    axis.set_xlabel("Training placements (million)")
    axis.grid(alpha=.2)


def figures(folder, summary, history, validation, curves, effects, q_table, references):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, label, key in zip(axes, ("Lines per episode", "Score per episode", "Placements per episode"), ("lines", "score", "pieces")):
        learning_curve(ax, validation, key)
        ax.set_ylabel(f"Validation: {label}")
    export(folder, fig, "validation-curves")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, (label, key) in zip(axes.flat, (("Nonzero reward rate", "reward_rate"), ("Batch max Q", "mean_batch_max_q"),
                                          ("Absolute TD error", "td_error"), ("Placements per second", "pieces_per_s"))):
        learning_curve(ax, [r for r in history if r["placements"] % 10000 == 0], key)
        ax.set_ylabel(label)
    export(folder, fig, "training-diagnostics")

    findings = {(r["factor"], r["role"], r["split"], r["metric"]): r for r in summary}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, metric in zip(axes.flat, ("lines", "score", "pieces", "lines_per_100")):
        for split, shift, marker in (("S", -.14, "o"), ("L", .14, "x")):
            for i, factor in enumerate(COLORS):
                sample = findings[factor, "million", split, metric]
                ax.errorbar(i + shift, sample["mean"], yerr=sample["sd"], fmt=marker, capsize=3, color=COLORS[factor])
            ax.plot([], [], marker, color="#444444", label=split)
        ax.set(xticks=range(4), xticklabels=list(COLORS), ylabel=metric)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    export(folder, fig, "million-comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    selection = ("CNN", "Binary", "interaction", "CNN-Binary vs MLP-Raw")
    for ax, split in zip(axes, "SL"):
        estimates = {r["effect"]: r for r in effects if (r["role"], r["split"], r["metric"]) == ("million", split, "lines")}
        ax.errorbar([estimates[e]["mean"] for e in selection], range(len(selection)),
                    xerr=[estimates[e]["sd"] for e in selection], fmt="o", capsize=4, color="#42658a")
        ax.axvline(0, color="#555555", alpha=.5)
        ax.set(yticks=range(len(selection)), yticklabels=selection, xlabel="Paired difference in lines / episode",
               title=f"Benchmark {split}: mean and sample SD")
    export(folder, fig, "paired-factorial-effects")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for ax, (role, split) in zip(axes.flat, ((r, s) for r in ("million", "selected") for s in "SL")):
        boundary = 1000 if split == "S" else 10000
        groups = defaultdict(lambda: defaultdict(list))
        for row in curves:
            if (row["role"], row["split"]) == (role, split):
                groups[row["factor"]][row["seed"]].append(row)
        t = np.arange(1, boundary + 1)
        for factor, panels in groups.items():
            lines = []
            for panel in panels.values():
                knots = [0, *[r["pieces"] for r in panel]]
                values = np.asarray([1., *[r["survival"] for r in panel]])
                lines.append(values[np.searchsorted(knots, t, side="right") - 1])
            result = np.asarray(lines)
            center = result.mean(axis=0)
            ax.step(t, center, where="post", color=COLORS[factor], label=factor)
            ax.fill_between(t, result.min(axis=0), result.max(axis=0), step="post", color=COLORS[factor], alpha=.08)
        ax.set(xscale="log", ylim=(-.02, 1.02), title=f"{role} / {split}", xlabel="Placements", ylabel="Survival probability")
        ax.grid(alpha=.18)
        ax.legend(frameon=False)
    export(folder, fig, "survival-curves")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, keys, title in ((axes[0], (1, 2, 5, 10), "Cumulative lines cleared"),
                            (axes[1], (50, 100, 200, 500, 1000), "Placements reached")):
        prefix = "clear" if ax is axes[0] else "reach"
        for factor in COLORS:
            values = [findings[factor, "million", "S", f"{prefix}_{n}"]["mean"] for n in keys]
            ax.plot(keys, values, "o-", color=COLORS[factor], label=factor)
        ax.set(xscale="log", xticks=keys, xticklabels=keys, ylabel="Fraction of episodes", xlabel=title)
        ax.legend(frameon=False)
    export(folder, fig, "achievement-rates")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for i, factor in enumerate(COLORS):
        rows = [r for r in q_table if (r["factor"], r["placements"], r["kind"]) == (factor, 1_000_000, "representative_legal")]
        ax.scatter(i + np.linspace(-.10, .10, len(rows)), [r["p50"] for r in rows], color=COLORS[factor])
        ax.vlines(i + np.linspace(-.10, .10, len(rows)), [r["p10"] for r in rows], [r["p90"] for r in rows],
                  color=COLORS[factor], alpha=.55)
    ax.set(xticks=range(4), xticklabels=list(COLORS), ylabel="Legal Q, p10–p90 (median marked)", yscale="symlog")
    export(folder, fig, "legal-q-values")

    fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
    ref = [r for r in references if r["split"] == "S" and r["role"] == "final"]
    labels = [f"{r['method']} ({int(r['budget']) // 1000000}M)" if r["method"].startswith("DQN") else r["method"] for r in ref]
    values = [r["lines"] for r in ref]
    shade = ["#89919a"] * len(values)
    for factor in COLORS:
        labels.append(f"Phase 4 {factor}")
        values.append(findings[factor, "million", "S", "lines"]["mean"])
        shade.append(COLORS[factor])
    ax.bar(range(len(labels)), values, color=shade)
    ax.set(yscale="symlog", xticks=range(len(labels)), xticklabels=labels, ylabel="S: mean lines / episode")
    ax.tick_params(axis="x", rotation=45)
    export(folder, fig, "reference-comparison")
