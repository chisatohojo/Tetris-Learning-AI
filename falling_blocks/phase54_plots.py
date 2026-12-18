"""Reward study figures. Points and bands use training roots, never pooled games."""

from collections import defaultdict
from statistics import mean

import numpy as np

from .evolution_plots import write
from .phase5_plots import canvas
from .q_rewards import RECIPES

COLORS = dict(zip(RECIPES, ("#1b2941", "#6da9dd", "#1974be", "#337555", "#08a490",
                            "#e7a22f", "#d15334", "#a84e9b", "#7355b0")))
FAMILIES = ("ABCDE", "AFGHI")


def average_paths(rows, x, y):
    groups = defaultdict(list)
    for r in rows:
        if r[y] is not None:
            groups[r["factor"], r[x]].append(r[y])
    return {name: sorted((i, mean(v)) for (f, i), v in groups.items() if f == name) for name in COLORS}


def overlay(ax, data, family, scale=1):
    for name in family:
        points = data[name]
        if points:
            x, y = zip(*points)
            ax.plot(np.array(x)/scale, y, color=COLORS[name], label=name, lw=2)
    ax.legend(frameon=False, ncol=5, fontsize=8)


def figures(dest, roots, geometry, km, validation, training, curves, diagnostics):
    fixed = [r for r in roots if r["split"] == "S" and r["role"] == "million"]
    for title, fields, series, filename in (
            ("Validation  /  100 games per root", ("lines", "pieces"), validation, "learning"),
            ("Training  /  cumulative undiscounted sums", ("delta", "total"), curves, "returns"),
            ("Optimization  /  trailing 10k placements", ("loss", "td_error", "mean_q"), curves, "optimization")):
        fig, axes = canvas(title, len(fields), 2)
        for i, field in enumerate(fields):
            series_mean = average_paths(series, "placements", field)
            if filename == "optimization":
                for k, points in series_mean.items():
                    values = np.convolve([p[1] for p in points], np.ones(10)/10, "valid")
                    series_mean[k] = list(zip([p[0] for p in points[9:]], values))
            for j, family in enumerate(FAMILIES):
                ax = axes[j*len(fields)+i]
                overlay(ax, series_mean, family, 1000)
                labels = {"delta": "Game score", "total": "Training reward"}
                ax.set(xlabel="Training placements (thousands)", ylabel=labels.get(field, field.replace("_", " ")))
        write(dest / f"{filename}.png", fig)
    fig, axes = canvas("Survival bonus per placement  /  S at 1M")
    for ax, metric in zip(axes, ("lines", "pieces")):
        for i, name in enumerate("ABCDE"):
            y = [r[metric] for r in fixed if r["factor"] == name]
            ax.scatter(np.arange(-2, 3)*.045 + i, y, color=COLORS[name], s=25)
            ax.plot([i-.22, i+.22], [mean(y)]*2, color=COLORS[name], lw=3)
        ax.set_xticks(range(5), [str(RECIPES[name][0]) for name in "ABCDE"])
        ax.set(xlabel="Alpha (categorical)", ylabel=f"Mean {metric} per episode")
    write(dest / "alpha.png", fig)

    fig, axes = canvas("Clearance vs survival  /  S at 1M")
    for family, ax in zip(FAMILIES, axes):
        for name in family:
            xy = np.array([[r["lines"], r["pieces"]] for r in fixed if r["factor"] == name])
            ax.scatter(*xy.T, color=COLORS[name], alpha=.5, s=32)
            ax.scatter(*xy.mean(axis=0), color=COLORS[name], s=85, marker="D", label=name)
        ax.set(xlabel="Lines per game", ylabel="Placements per game")
        ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0))
    write(dest / "tradeoff.png", fig)
    for anchor in ("pieces", "after"):
        paths = defaultdict(dict)
        for r in km:
            if r["role"] == "million" and r["split"] == "S" and r["anchor"] == anchor:
                paths[r["factor"], r["root"]][r["pieces"]] = r["survival"]
        fig, axes = canvas("S at 1M  /  " + ("from reset" if anchor == "pieces" else "conditional on first clear"))
        for family, ax in zip(FAMILIES, axes):
            for name in family:
                samples = []
                steps = range(0, min(1000, max(max(d) for d in paths.values()))+1)
                for (key, _), values in paths.items():
                    if key == name:
                        p = 1.
                        ys = []
                        for step in steps:
                            p = values.get(step, p)
                            ys.append(p)
                        samples.append(ys)
                if samples:
                    ax.step(list(steps), np.mean(samples, axis=0), where="post", color=COLORS[name], label=name)
            ax.set(xlabel="Placements since origin", ylabel="Survival probability")
            ax.legend(frameon=False, ncol=5)
        write(dest / f"survival-{anchor}.png", fig)
    for anchor in ("placement", "first"):
        selected = [r for r in geometry if r["role"] == "million" and r["split"] == "S" and r["anchor"] == anchor
                    and r["step"] <= 45]
        fig, axes = canvas("Board state  /  S at 1M, " + ("from reset" if anchor == "placement" else "relative to first clear"), 4, 2)
        for i, field in enumerate(("holes", "height", "bumpiness", "games")):
            data = average_paths(selected, "step", field)
            for j, family in enumerate(FAMILIES):
                ax = axes[4*j+i]
                overlay(ax, data, family)
                ax.set(xlabel="Lock index", ylabel=field if field != "games" else "Games per contributing root")
        write(dest / f"board-{anchor}.png", fig)

    fig, axes = canvas("Final replay  /  mean root quantiles, 5th to 95th percentile", 2, 2)
    for ax, (metric, group) in zip(axes, [(m, g) for m in ("q", "td") for g in ("nonterminal", "terminal")]):
        for i, name in enumerate(COLORS):
            subset = [r for r in diagnostics if r["factor"] == name and r["source"] == "final_replay"
                      and r["group"] == group and r["metric"] == metric]
            lo, a, mid, b, hi = [mean(r[k] for r in subset) for k in ("p05", "p25", "median", "p75", "p95")]
            ax.vlines(i, lo, hi, color=COLORS[name])
            ax.vlines(i, a, b, color=COLORS[name], linewidth=9)
            ax.scatter(i, mid, color="#101820", s=13, zorder=3)
        ax.set_xticks(range(9), list(COLORS))
        ax.set_ylabel(("Chosen Q" if metric == "q" else "Signed TD error") + f" ({group})")
    write(dest / "q-td.png", fig)

    fig, axes = canvas("Computation  /  five roots per condition")
    for ax, metric, label in zip(axes, ("elapsed_s", "pps"), ("Training minutes", "Placements per second")):
        for i, name in enumerate(COLORS):
            y = [r[metric]/(60 if metric == "elapsed_s" else 1) for r in training if r["factor"] == name]
            ax.bar(i, mean(y), color=COLORS[name], alpha=.8)
            ax.scatter(np.linspace(i-.16, i+.16, 5), y, color="#142335", s=15)
        ax.set_xticks(range(9), list(COLORS))
        ax.set_ylabel(label)
    write(dest / "runtime.png", fig)
