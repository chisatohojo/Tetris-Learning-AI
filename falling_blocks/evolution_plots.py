"""Static figures for the evolutionary experiments and common benchmarks."""

from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write(path, fig):
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves(ax, rows, field, colors):
    grouped = defaultdict(list)
    for r in rows:
        if r[field] not in (None, ""):
            grouped[r["method"], r["seed"]].append(r)
    for (method, _), values in grouped.items():
        ordered = sorted(values, key=lambda r: int(r["placements"]))
        ax.plot([int(r["placements"]) / 1e6 for r in ordered], [float(r[field]) for r in ordered],
                linewidth=.9, alpha=.5, color=colors[method])
    for method in sorted({m for m, _ in grouped}):
        ax.plot([], [], color=colors[method], label=method)
    ax.set_xlabel("Training placements (million)")
    ax.grid(alpha=.2)
    ax.legend(frameon=False, ncol=3, fontsize=8)


def figures(folder, seed_rows, history, validation, reference, fitness):
    methods = sorted({r["method"] for r in seed_rows})
    colors = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(methods)}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, rows, field, title in ((axes[0], history, "best_score", "Best training fitness"),
                                  (axes[1], history, "mean_score", "Population mean fitness"),
                                  (axes[2], validation, "lines", "Validation lines per episode")):
        curves(ax, rows, field, colors)
        ax.set_ylabel(title)
    write(folder / "learning-curves.png", fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    for ax, field, label in zip(axes.flat, ("score", "lines", "pieces", "clear_episode"),
                                ("Score", "Lines", "Placements", "Episodes with a line clear")):
        for split, offset, marker in (("S", -.14, "o"), ("L", .14, "x")):
            for i, method in enumerate(methods):
                values = [r[field] for r in seed_rows if (r["method"], r["split"], r["role"]) == (method, split, "final")]
                ax.scatter(np.linspace(-.04, .04, len(values)) + i + offset, values, marker=marker,
                           color=colors[method], alpha=.85)
            ax.scatter([], [], marker=marker, color="#344955", label=split)
        ax.set(xticks=range(len(methods)), xticklabels=methods, ylabel=label)
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False)
    write(folder / "formal-distributions.png", fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4), layout="constrained")
    for ax, split in zip(axes, "SL"):
        rows = [r for r in reference if r["split"] == split]
        labels = [r["method"] if r["budget"] == "Phase 1" else f"{r['method']} ({int(r['budget']) // 1000000}M)" for r in rows]
        values = [r["lines"] for r in rows]
        bar_colors = ["#788394"] * len(rows)
        for method in methods:
            labels.append(method)
            values.append(np.mean([r["lines"] for r in seed_rows if (r["method"], r["split"], r["role"])
                                   == (method, split, "final")]))
            bar_colors.append(colors[method])
        ax.bar(range(len(labels)), values, color=bar_colors)
        ax.set(yscale="symlog", xticks=range(len(labels)), xticklabels=labels, ylabel="Mean lines per episode", title=f"Benchmark {split}")
        ax.tick_params(axis="x", rotation=55)
    write(folder / "baseline-comparison.png", fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, field, label in zip(axes, ("nonzero_rate", "all_tied", "pieces_per_s"),
                                ("Nonzero fitness fraction", "All fitness values tied", "Run placements/s")):
        if field == "pieces_per_s":
            rates = defaultdict(lambda: [0., 0.])
            for r in history:
                key = (r["method"], r["seed"])
                rates[key] = [r["placements"], r["elapsed_s"]]
            for i, method in enumerate(methods):
                values = [p / seconds for (m, _), (p, seconds) in rates.items() if m == method]
                ax.scatter(np.linspace(-.09, .09, len(values)) + i, values, color=colors[method])
            ax.set(xticks=range(len(methods)), xticklabels=methods)
        else:
            curves(ax, [r for r in history if r["full"]], field, colors)
        ax.set_ylabel(label)
    write(folder / "training-diagnostics.png", fig)

    structure = [r for r in history if r["method"].startswith("NEAT") and r["full"]]
    if structure:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
        for ax, key, label in zip(axes, ("species", "mean_nodes", "mean_connections"),
                                  ("Species", "Mean nodes per genome", "Mean connections per genome")):
            curves(ax, structure, key, colors)
            ax.set_ylabel(label)
        write(folder / "neat-structure.png", fig)

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for method in methods:
        values = [r["score"] for r in fitness if r["method"] == method and r["full"]]
        upper = max(values)
        edge = np.linspace(0, max(1, upper), 21)
        counts, _ = np.histogram(values, bins=edge)
        ax.stairs(counts / len(values), edge, label=method, color=colors[method])
    ax.set(xlabel="Individual mean game score", ylabel="Fraction of evaluated individuals", yscale="log")
    ax.legend(frameon=False, ncol=3)
    write(folder / "fitness-distribution.png", fig)
