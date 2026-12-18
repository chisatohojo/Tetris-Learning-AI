"""Phase 5.6 figures. Averages weight each training root equally."""
from collections import defaultdict
from statistics import mean

import numpy as np

from .evolution_plots import write
from .phase5_plots import canvas
from .phase5_catalog import csv_rows
from .phase56 import FACTORS

COLORS = dict(zip(FACTORS, ("#3057A6", "#E57D28", "#00826D", "#933D81")))


def paths(ax, data, x, y, scale=1):
    groups = defaultdict(list)
    for r in data:
        if r[y] is not None:
            groups[r["factor"], r[x]].append(r[y])
    for f in FACTORS:
        pairs = sorted((i/scale, mean(v)) for (k,i), v in groups.items() if k == f)
        if pairs:
            ax.plot(*zip(*pairs), color=COLORS[f], label="AS-"+f)
    ax.set_ylabel(y.replace("_"," "))
    ax.legend(ncol=2, frameon=False, fontsize=8)


def figures(dest, roots, geometry, km, validation, training, curves, pairs):
    for name, title, data, keys in (
        ("learning","Validation per checkpoint  /  100 games per root",validation,("lines","pieces","score")),
        ("optimization","Training  /  1k windows",curves,("loss","td_error","mean_value")),
        ("returns","Cumulative game score and training reward",curves,("delta","total"))):
        fig, axes = canvas(title, len(keys))
        for ax, key in zip(axes, keys):
            paths(ax, data, "placements", key, 1e6)
            ax.set_xlabel("Placements (millions)")
        write(dest / f"{name}.png", fig)
    fixed = [r for r in roots if r["role"] == "million"]
    fig, axes = canvas("Survival and clearance at 1M  /  one point per training root")
    for ax, split in zip(axes, "SL"):
        for f in FACTORS:
            xy = np.array([[r["pieces"],r["lines"]] for r in fixed if r["factor"] == f and r["split"] == split])
            ax.scatter(*xy.T, color=COLORS[f], alpha=.65)
            ax.scatter(*xy.mean(0), color=COLORS[f], marker="D", s=75, label="AS-"+f)
        ax.legend(frameon=False)
        ax.set(title=split, xlabel="Placements per game", ylabel="Lines per game")
    write(dest / "tradeoff.png", fig)
    fig, axes = canvas("Paired effects at 1M  /  S")
    labels = ["pieces_info","survival_bonus","interaction"]
    for ax, metric in zip(axes, ("lines","pieces")):
        ax.axhline(0, color="#758097", lw=1)
        for i, label in enumerate(labels):
            y = [r[metric] for r in pairs if r["role"]=="million" and r["split"]=="S" and r["factor"]==label]
            ax.scatter(i+np.linspace(-.1,.1,5), y, color="#345795")
            ax.plot([i-.18,i+.18], [mean(y)]*2, color="#E57D28", lw=3)
        ax.set_xticks(range(3), ["Piece info", "+1 reward", "Interaction"])
        ax.set_ylabel("Change in "+metric)
    write(dest / "effects.png", fig)
    for split in "SL":
        fig, axes = canvas(f"Survival at 1M  /  {split}")
        for ax, anchor in zip(axes, ("pieces","after")):
            groups = defaultdict(dict)
            for r in km:
                if r["role"] == "million" and r["split"] == split and r["anchor"] == anchor:
                    groups[r["factor"],r["root"]][r["pieces"]] = r["survival"]
            steps = range(max((max(d) for d in groups.values()), default=0)+1)
            for f in FACTORS:
                series = []
                for (factor, _), d in groups.items():
                    if factor == f:
                        y = [1.]
                        for t in steps:
                            y.append(d.get(t,y[-1]))
                        series.append(y[1:])
                if series:
                    ax.step(steps,np.mean(series,0),where="post",label="AS-"+f,color=COLORS[f])
            ax.set(xlabel="Placements from reset" if anchor=="pieces" else "Placements after first clear",
                   ylabel="Survival probability", xscale="symlog", xlim=(0,None))
            ax.legend(frameon=False)
        write(dest / f"survival-{split}.png", fig)
    for anchor in ("placement","first","terminal"):
        subset = [r for r in geometry if r["anchor"] == anchor and r["role"]=="million"
                  and r["split"]=="S" and r["step"]<=100]
        fig, axes = canvas(f"Board trajectories  /  {anchor}  /  S at 1M", 3, 2)
        for ax, key in zip(axes, ("holes","height","bumpiness","center_peak","well","games")):
            paths(ax, subset, "step", key)
            ax.set_xlabel("Placement relative to "+anchor)
        write(dest / f"board-{anchor}.png", fig)
    fig, axes = canvas("Timing  /  measured on the training machine", 3)
    for ax, key in zip(axes, ("elapsed_s","generation_us","inference_us")):
        data = training if key=="elapsed_s" else [r for r in fixed if r["split"]=="S"]
        for f in FACTORS:
            y = [r[key] for r in data if r["factor"] == f]
            ax.bar("AS-"+f, mean(y), yerr=np.std(y,ddof=1), color=COLORS[f], capsize=5)
        ax.set_ylabel(key.replace("_"," "))
    write(dest / "timing.png", fig)
    fig, axes = canvas("Clearance opportunities  /  S at 1M")
    for ax, field in zip(axes, ("opportunity","conversion")):
        for i,f in enumerate(FACTORS):
            data = [r for r in fixed if r["factor"]==f and r["split"]=="S"]
            for j, prefix in enumerate(("", "post_")):
                y = [r[prefix+field] for r in data if r[prefix+field] is not None]
                if y:
                    ax.bar(i-.2+.4*j, mean(y), width=.38, color=("#3057A6","#E57D28")[j],
                           label=("All","After first clear")[j] if i==0 else None)
        ax.set_xticks(range(4), ["AS-"+f for f in FACTORS])
        ax.set_ylabel(field)
        ax.legend(frameon=False)
    write(dest / "opportunities.png", fig)
    comparisons(dest)


def comparisons(dest):
    archived = csv_rows(dest / "references.csv")
    ordered = [("R-B", 0), ("H-B1", 0), ("immediate", 0),
               ("GA-A", 1), ("NEAT-C", 1), ("DQN-A", 1), ("DQN-E", 1),
               ("DQN-G", 1), ("DQN-dedup", 5), *(("AS-"+f, 1) for f in FACTORS),
               ("H-B2", 0), ("H-B3", 0)]
    for split in "SL":
        fig, axes = canvas(f"Benchmark {split}   /   fixed budgets, log(1 + result) scale")
        for ax, metric in zip(axes, ("lines", "pieces")):
            for i, (name, budget) in enumerate(ordered):
                y = [float(r[metric]) for r in archived if r["method"] == name
                     and r["split"] == split and int(r["budget"]) == budget*1000000
                     and r["role"] in ("baseline", "fixed", "control", "million")]
                color = COLORS[name[-1]] if name.startswith("AS-") else "#8A9AB1"
                ax.scatter(y, [i]*len(y), color=color, s=13)
                ax.scatter(mean(y), i, marker="D", color=color, s=50)
            ax.set_yticks(range(len(ordered)), [f"{n} {b}M" if b else n for n,b in ordered])
            # Extend below zero for the axis margin around the R-B point.
            ax.set_xscale("function", functions=(lambda x: np.sign(x)*np.log1p(abs(x)),
                                                 lambda x: np.sign(x)*np.expm1(abs(x))))
            ticks = [0,1,5,20,100,500,1000] if split == "S" else [0,1,5,20,100,500,2000,10000]
            ax.set_xticks(ticks, list(map(str, ticks)))
            ax.set_xlabel("Mean "+metric+" per game")
        write(dest / f"benchmark-{split}.png", fig)

    rows = csv_rows(dest / "distributions.csv")
    fig, axes = canvas("Training samples   /   root-averaged 5th, 50th and 95th percentiles", 2, 2)
    for ax, (metric, group) in zip(axes, [(m,g) for m in ("value","td") for g in ("nonterminal","terminal")]):
        for i, f in enumerate(FACTORS):
            subset = [r for r in rows if r["factor"] == f and r["group"] == group and r["metric"] == metric]
            low, mid, high = (mean(float(r[field]) for r in subset) for field in ("p05","median","p95"))
            ax.plot([i,i], [low,high], lw=3, color=COLORS[f])
            ax.scatter(i, mid, color=COLORS[f], s=50)
        ax.set_xticks(range(4), ["AS-"+f for f in FACTORS])
        ax.set_title(("V(x)" if metric == "value" else "TD error")+"  /  "+group)
    write(dest / "distributions.png", fig)
