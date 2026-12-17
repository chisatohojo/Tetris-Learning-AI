"""Post-hoc action audit. Reconstruct public alternatives, never feed them to a policy."""

from collections import defaultdict
from time import monotonic

import numpy as np

from .baselines import simulate
from .env import FallingBlocks, Settings
from .experiment import write_csv
from .phase21 import load, save
from .phase5 import M, OUT, guarded
from .phase5_catalog import LONG

FIELDS = ("legal_ids", "opportunity", "converted", "more_holes", "excess_holes", "hold", "repeat_column")


def inspect_game(seed, frames):
    env = FallingBlocks(Settings("B"))
    obs, info = env.reset(seed=seed)
    cleared = False
    previous = None
    for i, frame in enumerate(frames):
        action, column, lines = map(int, frame[:3])
        legal = np.flatnonzero(info["action_mask"])
        options = simulate(obs, legal)
        chosen = np.flatnonzero(legal == action).item()
        possible = bool(options.lines.max())
        holes = options.features()[2]
        extra = int(holes[chosen] - holes.min())
        obs, _, _, _, info = env.step(action)
        if (lines != info["lines_cleared"] or lines != options.lines[chosen]
                or not np.array_equal(frame[3:], np.packbits(obs["board"] != 0))):
            raise ValueError("Action audit diverged from the archived board")
        yield ("after" if cleared else "through_first", i + 1,
               (len(legal), int(possible), int(lines > 0), int(extra > 0), extra,
                int(action >= 40), int(previous == column)))
        cleared |= lines > 0
        previous = column


def inspect_model(item):
    folder = OUT / "panels" / item["key"]
    path = folder / "actions-S.json"
    if path.exists():
        return load(path)
    with np.load(folder / "S.npz") as archive:
        frames = archive["boards"]
    samples = defaultdict(list)
    offset = 0
    for row in load(folder / "S.json")["rows"]:
        end = offset + row["pieces"]
        for stage, step, values in inspect_game(row["seed"], frames[offset:min(end, offset+30)]):
            samples[stage].append(values)
            samples[f"locks_{(step-1)//10+1}"].append(values)
        offset = end
    results = []
    for stage, values in samples.items():
        group = np.array(values, dtype=float)
        rates = dict(zip(FIELDS, group.mean(axis=0).tolist()))
        rates["converted"] = float(group[:, 2].sum()/group[:, 1].sum()) if group[:, 1].sum() else None
        results.append(dict(method=item["method"], root=item["root"], budget=item["budget"],
                            stage=stage, locks=len(values), **rates))
    save(path, results)
    return results


def audit(progress):
    from .phase5_analysis import DEST, grouped
    from .phase5_plots import canvas, write, COLORS
    from .evolution_monitor import directory_bytes

    started = monotonic()
    models = [r for r in load(OUT / "catalog.json") if
              (r["role"] == "fixed" and r["budget"] in (M, 5*M) and r["method"] in LONG)
              or r["method"] in ("H-B3", "R-B")]

    def collect(pool):
        result = []
        for start in range(0, len(models), pool.workers):
            result.extend(pool.map(inspect_model, models[start:start + pool.workers]))
        return result

    rows = [r for group in guarded(progress, 8, collect) for r in group]
    write_csv(DEST / "actions.csv", rows)
    summary = list(grouped(rows, ("method", "budget", "stage"), FIELDS))
    write_csv(DEST / "action-summary.csv", summary)
    fig, axes = canvas("First 30 locks on S   /   5M models and rule reference", 3)
    for ax, key, label in zip(axes, ("opportunity", "converted", "more_holes"),
                              ("Clear possible", "Cleared when possible", "More holes than minimum")):
        for name, color in {**COLORS, "H-B3": "#555555"}.items():
            stages = [r for r in summary if r["method"] == name and r["budget"] in (0, 5*M)
                      and r["metric"] == key and r["stage"].startswith("locks_")]
            stages.sort(key=lambda r: r["stage"])
            ax.plot(["1–10", "11–20", "21–30"], [100*r["mean"] if r["mean"] is not None else np.nan
                                                  for r in stages], "o-", label=name, color=color)
        ax.set(xlabel="Placement index", ylabel=label + " (%)", ylim=(-3, 103))
    axes[0].legend(frameon=False)
    write(DEST / "actions.png", fig)
    path = DEST / "done.json"
    save(path, load(path) | dict(action_audit_s=monotonic()-started, bytes=directory_bytes(OUT)))
