"""Static Phase 1 plots from the same rows exported to CSV."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .baselines import POLICIES

COLORS = ("#516486", "#278783", "#ae6138", "#8a5083", "#355c31")
CONDITIONS = ("S", "L")


def plot_results(output, episodes, timing, survival, trajectory):
    figures = output / "plots"
    figures.mkdir()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.18,
                         "grid.linestyle": "--", "font.size": 10})

    def grouped(rows):
        return {(condition, policy): [
            row for row in rows if row["condition"] == condition and row["policy"] == policy
        ] for condition in CONDITIONS for policy in POLICIES}

    def plot(name, title, draw):
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        figure.suptitle(title, fontsize=16, fontweight="bold")
        for condition, axis in zip(CONDITIONS, axes):
            axis.set_title(f"Condition {condition}")
            draw(axis, condition)
        figure.savefig(figures / f"{name}.png", dpi=160)
        plt.close(figure)

    episode_groups = grouped(episodes)
    for field, title, log in (
        ("score", "Episode score", True),
        ("lines", "Lines cleared per episode", True),
        ("pieces", "Pieces placed per episode", True),
        ("lines_per_100", "Lines cleared per 100 placed pieces", False),
        ("hold_rate", "HOLD uses per 100 placed pieces", False),
    ):
        def draw_distribution(axis, condition):
            scale = 100 if field == "hold_rate" else 1
            distribution = [[scale * row[field] for row in episode_groups[condition, policy]]
                            for policy in POLICIES]
            artists = axis.boxplot(distribution, tick_labels=list(POLICIES), patch_artist=True)
            for box, color in zip(artists["boxes"], COLORS):
                box.set_facecolor(color)
                box.set_alpha(0.55)
            for median in artists["medians"]:
                median.set_color("#191919")
            if log:
                axis.set_yscale("symlog", linthresh=5)
                axis.set_ylabel("Value (symlog scale)")
            else:
                axis.set_ylabel("Uses / 100 pieces" if field == "hold_rate" else "Lines / 100 pieces")
        plot(field, title, draw_distribution)

    survival_groups = grouped(survival)

    def draw_survival(axis, condition):
        for policy, color in zip(POLICIES, COLORS):
            samples = survival_groups[condition, policy]
            axis.step([0, *[row["pieces"] for row in samples]],
                      [1, *[row["survival"] for row in samples]],
                      where="post", color=color, label=policy)
            stopped = [row for row in samples if row["censored"]]
            axis.scatter([row["pieces"] for row in stopped], [row["survival"] for row in stopped],
                         color=color, marker="+", zorder=4)
        axis.set_xscale("symlog", linthresh=10)
        axis.set(xlabel="Placed pieces (symlog scale)", ylabel="Survival probability", ylim=(-0.03, 1.06))
        axis.legend(title="+ budget stop", loc="lower left", ncol=2)

    plot("survival", "Survival by placed pieces", draw_survival)

    def draw_clears(axis, condition):
        bottom = np.zeros(len(POLICIES))
        totals = np.asarray([[sum(row[f"clears_{n}"] for row in episode_groups[condition, policy])
                              for n in range(1, 5)] for policy in POLICIES])
        denominator = np.maximum(totals.sum(axis=1), 1)
        for n, color in enumerate(("#d5ba72", "#65a597", "#6785ad", "#9a537e")):
            percentage = 100 * totals[:, n] / denominator
            axis.bar(list(POLICIES), percentage, bottom=bottom, color=color, label=str(n + 1))
            bottom += percentage
        axis.set(ylabel="Share of line-clear events (%)", ylim=(0, 105))
        axis.legend(title="Lines cleared at once", ncol=4, loc="lower center")

    plot("clear_composition", "Composition of line-clear events", draw_clears)

    trajectory_groups = grouped(trajectory)
    for key, label in (("mean_height", "Tallest column"), ("mean_holes", "Holes")):
        def draw_trajectory(axis, condition):
            for policy, color in zip(POLICIES, COLORS):
                samples = trajectory_groups[condition, policy]
                axis.plot([row["pieces"] for row in samples], [row[key] for row in samples],
                          color=color, label=policy, linewidth=1.3)
            axis.set_xscale("symlog", linthresh=10)
            axis.set(xlabel="Placed pieces (symlog scale)", ylabel=f"Mean {label.lower()}")
            axis.legend(ncol=2)
        plot(key, f"{label} at each placement among observed episodes", draw_trajectory)

    def draw_columns(axis, condition):
        for policy, color in zip(POLICIES, COLORS):
            samples = episode_groups[condition, policy]
            counts = np.asarray([sum(row[f"column_{i}"] for row in samples) for i in range(10)])
            axis.plot(range(10), 100 * counts / max(int(counts.sum()), 1),
                      marker="o", markersize=4, color=color, label=policy)
        axis.set(xticks=range(10), xlabel="Leftmost occupied column at lock (0-based)",
                 ylabel="Share of placements (%)")
        axis.legend(ncol=2)

    plot("placement_columns", "Placement frequency by column", draw_columns)

    timing_groups = grouped(timing)

    def draw_speed(axis, condition):
        groups = [timing_groups[condition, policy][0] for policy in POLICIES]
        x = np.arange(len(groups))
        for index, (key, label, color) in enumerate((
            ("pieces_per_s", "Pieces/s", "#278783"), ("transitions_per_s", "Transitions/s", "#516486"),
        )):
            axis.bar(x + (index - 0.5) * 0.36, [row[key] for row in groups], width=0.36,
                     color=color, label=label)
        axis.set_xticks(x, [f"{row['policy']}\n{row['workers']} worker(s)" for row in groups])
        axis.set_ylabel("Per wall-clock second")
        axis.legend()

    plot("speed", "Evaluation throughput", draw_speed)
