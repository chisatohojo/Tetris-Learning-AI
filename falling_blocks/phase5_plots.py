"""Shared figures for the four longitudinal cohorts."""

from collections import defaultdict
from statistics import mean

import numpy as np

from .evolution_plots import plt, write
from .phase5 import M, METHODS, ROOTS
from .phase5_behavior import FEATURES
from .phase5_catalog import LONG

COLORS = dict(zip(LONG, ("#3556A3", "#009087", "#DF6734", "#893B92")))


def canvas(title, n=2, rows=1):
    fig, axs = plt.subplots(rows, n, figsize=(6.4*n, 4.3*rows+.6), layout="constrained")
    fig.suptitle(title, fontsize=16, weight="bold", color="#192A42")
    for ax in axs.flat:
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axs.flatten()


def longitudinal(rows):
    return [r for r in rows if r["role"] == "fixed" and r["split"] == "S" and r["method"] in LONG]


def figures(folder, seeds, structures, curves, traces):
    data = longitudinal(seeds)
    for x, factor, label, filename in (("budget", M, "Training budget (million placements)", "learning"),
                                       ("train_s", 60, "Cumulative training (minutes)", "time")):
        fig, axes = canvas("Growth on S   /   final models, five training roots")
        for ax, metric, title in zip(axes, ("lines", "pieces"), ("Lines per episode", "Placements per episode")):
            for name, color in COLORS.items():
                by_budget = [[r for r in data if r["method"] == name and r["budget"] == i*M] for i in range(1, 6)]
                for root in ROOTS:
                    points = [r for group in by_budget for r in group if r["root"] == root]
                    ax.plot([r[x]/factor for r in points], [r[metric] for r in points], color=color, alpha=.18)
                ax.plot([mean(r[x] for r in g)/factor for g in by_budget],
                        [mean(r[metric] for r in g) for g in by_budget], "o-", lw=2.4, color=color, label=name)
            ax.set(xlabel=label, ylabel=title)
        axes[0].legend(frameon=False, ncol=2)
        write(folder / f"{filename}.png", fig)

    fig, axes = canvas("Clearance and survival   /   one point per training root on S")
    for ax, budget in zip(axes, (M, 5*M)):
        for name, color in COLORS.items():
            group = [r for r in data if r["method"] == name and r["budget"] == budget]
            ax.scatter([r["lines"] for r in group], [r["pieces"] for r in group], color=color, label=name, s=50)
        ax.set(title=f"{budget//M}M placements", xlabel="Mean lines", ylabel="Mean placements")
    axes[0].legend(frameon=False)
    write(folder / "clear-survival.png", fig)

    for anchor in ("pieces", "after"):
        fig, axes = canvas("Survival on S   /   " + ("from reset" if anchor == "pieces" else "conditional on first clear"))
        paths = defaultdict(dict)
        for r in longitudinal(curves):
            if r["anchor"] == anchor:
                paths[r["method"], r["budget"], r["root"]][r["pieces"]] = r["survival"]
        for ax, budget in zip(axes, (M, 5*M)):
            for name, color in COLORS.items():
                samples = []
                for seed in ROOTS:
                    km = paths[name, budget, seed]
                    if km:
                        p = 1.
                        sample = []
                        for i in range(61):
                            p = km.get(i, p)
                            sample.append(p)
                        samples.append(sample)
                if samples:
                    ax.step(range(61), np.mean(samples, axis=0), where="post", label=name, color=color, lw=2.2)
            ax.set(title=f"{budget//M}M placements", xlabel="Placements since origin", ylabel="Survival probability")
        axes[0].legend(frameon=False)
        write(folder / f"survival-{anchor}.png", fig)

    for anchor, title in (("terminal", "Last ten locks at top-out"), ("first", "First clear at lock zero"),
                          ("placement", "From reset, among games reaching each lock")):
        fig, axes = canvas(f"{title}   /   5M, S", 3, 2)
        grouped = defaultdict(list)
        for r in longitudinal(traces):
            if r["anchor"] == anchor and r["budget"] == 5*M and r["step"] <= 40:
                grouped[r["method"], r["step"]].append(r)
        for ax, field in zip(axes, FEATURES):
            for method, color in COLORS.items():
                steps = sorted(k for name, k in grouped if name == method)
                ax.plot(steps, [mean(r[field] for r in grouped[method, k]) for k in steps], color=color,
                        label=method, linewidth=2.1)
            ax.set(ylabel=field.replace("_", " ").title(), xlabel="Lock index")
        axes[0].legend(frameon=False)
        write(folder / f"board-{anchor}.png", fig)

    fig, axes = canvas("Population structure   /   five roots per method")
    for ax, field in zip(axes, ("nodes", "connections")):
        for name in METHODS:
            for seed in ROOTS:
                group = [r for r in structures if r["root"] == seed and r["method"] == name]
                ax.plot([r["placements"]/M for r in group], [r[field] for r in group],
                        color=COLORS[name], alpha=.7, label=name if seed == ROOTS[0] else None)
        ax.set(xlabel="Training placements (million)", ylabel=f"Mean {field} (input nodes excluded)")
        ax.legend(frameon=False)
    axes[1].set_yscale("log")
    write(folder / "networks.png", fig)
