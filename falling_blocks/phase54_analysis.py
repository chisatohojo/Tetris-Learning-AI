"""Paired Phase 5.4/5.5 analyses with learning roots as independent units."""

import json
from collections import defaultdict
from statistics import mean

import numpy as np

from .evolution_monitor import directory_bytes
from .experiment import write_csv
from .phase21 import load, save
from .phase54 import OUTPUT, RECIPES, location
from .phase54_evaluation import key_for, panel_root, source
from .phase5_analysis import grouped, moments
from .phase5_behavior import FEATURES, inspect_panel
from .phase5_catalog import csv_rows
from .replay import verify

DEST = OUTPUT / "analysis"
ROLES = ("million", "clearance", "survival")


def paired(rows, fields):
    baseline = {(r["root"], r["role"], r["split"]): r for r in rows if r["factor"] == "A"}
    for row in rows:
        if row["factor"] == "A":
            continue
        ref = baseline[row["root"], row["role"], row["split"]]
        record = {k: row[k] for k in ("factor", "root", "role", "split")}
        for key in fields:
            x, y = row[key], ref[key]
            record[key] = x-y if x is not None and y is not None else None
        yield record


def contrasts(pairs, fields):
    groups = defaultdict(list)
    for row in pairs:
        groups[row["factor"], row["role"], row["split"]].append(row)
    for (factor, role, split), group in groups.items():
        if len(set(r["root"] for r in group)) != 5:
            raise ValueError("Five matched learning roots required")
        for field in fields:
            values = [r[field] for r in group if r[field] is not None]
            yield dict(factor=factor, role=role, split=split, metric=field, **moments(values),
                       greater=sum(v > 0 for v in values), equal=sum(v == 0 for v in values),
                       lower=sum(v < 0 for v in values))


def action_metrics(games, counts):
    for game, values in zip(games, counts, strict=True):
        if game["pieces"] != values[0] or sum(game[f"clears_{n}"] for n in range(1, 5)) != values[2]:
            raise ValueError("Action log differs from episode")
        game.update(zip(("locks", "possible", "converted", "after_locks", "after_possible", "after_converted"), values))
    locks, possible, converted, after, available, taken = np.sum(counts, axis=0).tolist()
    return dict(opportunity=possible/locks, conversion=converted/possible if possible else None,
                post_opportunity=available/after if after else None,
                post_conversion=taken/available if available else None,
                clear_50=mean(r["lines"] >= 50 for r in games), clear_100=mean(r["lines"] >= 100 for r in games))


def risk_counts(games, horizon):
    """Include games ending at the lock in at_risk, but not in still_playing."""
    for anchor in ("pieces", "after"):
        valid = [r for r in games if r[anchor] is not None]
        totals = np.bincount([r[anchor] for r in valid], minlength=horizon+1)
        deaths = np.bincount([r[anchor] for r in valid if r["top_out"]], minlength=horizon+1)
        n = len(valid)
        for step, count in enumerate(totals):
            yield dict(anchor=anchor, step=step, eligible=len(valid), at_risk=n,
                       top_out=int(deaths[step]), censored=int(count-deaths[step]), still_playing=n-int(count))
            n -= int(count)


def training_rows(manifest):
    curves, validation, diagnostics, training = [], [], [], []
    for factor in RECIPES:
        for seed in manifest["roots"]:
            orig = source(factor, seed)
            evaluation = location(OUTPUT, factor, seed) / "evaluation"
            common = dict(factor=factor, root=seed)
            audit = load(evaluation / "diagnostics.json")
            diagnostics.extend(common | r for r in audit["distributions"])
            validation.extend(common | {k: float(v) for k, v in row.items()}
                              for row in csv_rows(evaluation / "validation.csv"))
            done = load(orig / "done.json")
            with (orig / "training.jsonl").open(encoding="utf-8") as stream:
                records = list(map(json.loads, stream))
            if [r["placements"] for r in records] != list(range(1000, 1000001, 1000)):
                raise ValueError("Unexpected learning journal cadence")
            names = ("placements", "elapsed_s", "pieces_per_s", "loss", "mean_q", "td_error", "gradient_norm",
                     "mean_batch_max_q", "interval_reward_rate", "epsilon", "height", "holes", "bumpiness")
            for i, record in enumerate(records):
                curves.append(common | {k: record[k] for k in names} |
                              {k: series[i] for k, series in audit["cumulative"].items()})
            training.append(common | dict(elapsed_s=done["elapsed_s"], pps=done["pieces_per_s"],
                updates=done["updates"], score=curves[-1]["delta"], learning_return=curves[-1]["total"],
                loss_tail=mean(r["loss"] for r in records[-100:]),
                td_tail=mean(r["td_error"] for r in records[-100:]),
                q_tail=mean(r["mean_q"] for r in records[-100:])))
    write_csv(DEST / "training.csv", training)
    fields = list(training[0])[2:]
    write_csv(DEST / "training-summary.csv", grouped(training, ("factor",), fields))
    changes = list(paired([r | dict(role="training", split="train") for r in training], fields))
    write_csv(DEST / "training-paired.csv", changes)
    write_csv(DEST / "training-paired-summary.csv", contrasts(changes, fields))
    write_csv(DEST / "training-curves.csv", curves)
    write_csv(DEST / "validation.csv", validation)
    write_csv(DEST / "distributions.csv", diagnostics)
    write_csv(DEST / "distribution-summary.csv", grouped(diagnostics, ("factor", "source", "group", "metric"),
              ("mean", "sd", "mean_abs", "negative", "min", "p05", "median", "p95", "max")))
    return curves, validation, diagnostics, training


def analyze(manifest):
    DEST.mkdir(exist_ok=True)
    curves, validation, diagnostics, training = training_rows(manifest)
    roots, episodes, km, geometry, videos, risks = [], [], [], [], [], []
    panel_count = fresh = reused = 0
    for factor in RECIPES:
        for seed in manifest["roots"]:
            folder = location(OUTPUT, factor, seed) / "evaluation"
            done = load(folder / "done.json")
            common = dict(factor=factor, root=seed)
            if set(done["choice"]) != set(ROLES):
                raise ValueError("Expected both independent rankings and the million model")
            for video in done["videos"]:
                file = folder / video["file"]
                with file.open(encoding="utf-8") as stream:
                    verify(stream)
                tags = [role for role, point in done["choice"].items() if point == video["step"]]
                videos.append(common | dict(placements=video["step"], seed=video["seed"],
                              roles=" ".join(tags), path=file.relative_to(OUTPUT).as_posix()))
            for point in sorted(set(done["choice"].values())):
                key = key_for(factor, seed, point)
                panel_count += 1
                for split in "SL":
                    root = panel_root(key, split)
                    _, games, stats, traces, survival = inspect_panel(key, split, output=root, all_steps=True)
                    if root == OUTPUT:
                        fresh += len(games)
                    else:
                        reused += len(games)
                    stats.update(action_metrics(games, load(OUTPUT / "panels" / key / f"opportunities-{split}.json")))
                    episodes.extend(common | dict(point=point) | r for r in games)
                    for role in ROLES:
                        if done["choice"][role] != point:
                            continue
                        identity = common | dict(role=role, split=split, point=point)
                        roots.append(identity | stats | dict(first_games=sum(r["first"] is not None for r in games)))
                        geometry.extend(identity | r for r in traces)
                        km.extend(identity | r for r in survival)
                        risks.extend(identity | r for r in risk_counts(games, max(50, max(g["pieces"] for g in games))))
    if len(roots) != 9*5*3*2 or len(episodes) != 250*panel_count:
        raise ValueError("Incomplete comparative evaluation grid")
    keys = ("factor", "role", "split")
    pairs = list(paired(roots, stats))
    write_csv(DEST / "formal-episodes.csv", episodes)
    write_csv(DEST / "by-root.csv", roots)
    write_csv(DEST / "summary.csv", grouped(roots, keys, stats))
    write_csv(DEST / "paired.csv", pairs)
    write_csv(DEST / "paired-summary.csv", contrasts(pairs, stats))
    write_csv(DEST / "survival.csv", km)
    write_csv(DEST / "risk-counts.csv", risks)
    write_csv(DEST / "board.csv", geometry)
    write_csv(DEST / "board-summary.csv", grouped(geometry, (*keys, "anchor", "step"), FEATURES))
    write_csv(DEST / "replay-index.csv", videos)
    from .phase54_plots import figures
    figures(DEST, roots, geometry, km, validation, training, curves, diagnostics)
    save(DEST / "done.json", dict(panels=panel_count, new=fresh, reused=reused, verified=len(videos),
                                  runs=40, placements=40000000, updates=40*247500, bytes=directory_bytes(OUTPUT)))
