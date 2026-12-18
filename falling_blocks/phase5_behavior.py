"""Offline measurements on completed lock histories only."""

from collections import defaultdict
from statistics import mean

import numpy as np

from .experiment import survival
from .phase21 import load
from .phase5 import OUT, PROTOCOL

FEATURES = ("height", "mean_height", "holes", "bumpiness", "well", "occupancy", "center_peak")
LINES = (1, 2, 5, 10, 20)
PIECES = (50, 100, 200, 500, 1000)


def geometry(boards):
    occupied = np.unpackbits(boards[:, 3:], axis=1).reshape(-1, 20, 10)
    h = np.where(occupied.any(axis=1), 20 - occupied.argmax(axis=1), 0)
    walls = np.pad(h, ((0, 0), (1, 1)), constant_values=20)
    well = np.maximum(0, np.minimum(walls[:, :-2], walls[:, 2:]) - h).max(axis=1)
    blocks = occupied.sum(axis=(1, 2))
    return np.column_stack((h.max(axis=1), h.mean(axis=1), h.sum(axis=1) - blocks,
                            np.abs(np.diff(h)).sum(axis=1), well, blocks / 200, h[:, 3:7].max(axis=1)))


def events(boards):
    idx = np.flatnonzero(boards[:, 2])
    return dict(first=int(idx[0] + 1) if idx.size else None,
                after=int(len(boards) - idx[0] - 1) if idx.size else None,
                second=int(idx.size >= 2) if idx.size else None)


def average(values):
    valid = [v for v in values if v is not None]
    return mean(valid) if valid else None


def summarize(rows):
    totals = [sum(r[f"clears_{n}"] for r in rows) for n in range(1, 5)]
    result = {key: average(r[key] for r in rows) for key in
              ("score", "lines", "pieces", "lines_per_100", "hold_rate", "first", "after", "second",
               "top_out", "transitions", "lock_mode_share", "column_mode_share", "clears_1", "clears_2",
               "clears_3", "clears_4", *FEATURES)}
    result.update({f"share_{n}": total / sum(totals) if sum(totals) else None for n, total in enumerate(totals, 1)})
    result.update({f"clear_{n}": mean(r["lines"] >= n for r in rows) for n in LINES})
    result.update({f"reach_{n}": mean(r["pieces"] >= n for r in rows) for n in PIECES})
    result["inference_pps"] = sum(r["pieces"] for r in rows) / sum(r["policy_s"] for r in rows)
    return result


def inspect_panel(key, split, *, output=OUT, all_steps=False):
    path = output / "panels" / key
    data = load(path / f"{split}.json")
    rows = data["rows"]
    count = PROTOCOL["conditions"][split]["episodes"]
    if [r["seed"] for r in rows] != list(range(20000, 20000 + count)):
        raise ValueError("Invalid panel")
    with np.load(path / f"{split}.npz") as archive:
        all_boards = archive["boards"]
        if len(all_boards) != sum(r["pieces"] for r in rows) or len(archive["actions"]) != sum(r["transitions"] for r in rows):
            raise ValueError("Action or lock archive has the wrong length")
    offset = 0
    states = defaultdict(list)
    for row in rows:
        n = row["pieces"]
        boards = all_boards[offset:offset+n]
        offset += n
        feats = geometry(boards)
        row.update(events(boards), policy=key, hold_rate=row["hold_count"]/n, lines_per_100=100*row["lines"]/n,
                   lock_mode_share=float(np.bincount(boards[:, 0]).max()/n),
                   column_mode_share=float(np.bincount(boards[:, 1]).max()/n),
                   **dict(zip(FEATURES, feats.mean(axis=0).tolist())))
        indices = range(n) if all_steps else [*range(min(n, 60)), *(k-1 for k in
                  (100, 200, 500, 1000, 2000, 5000, 10000) if k <= n)]
        for idx in indices:
            states["placement", idx+1].append(feats[idx])
        if row["top_out"]:
            for idx in range(max(0, n-10), n):
                states["terminal", idx-n+1].append(feats[idx])
        if row["first"]:
            first = row["first"] - 1
            for idx in range(max(0, first-10), n if all_steps else min(n, first+11)):
                states["first", idx-first].append(feats[idx])
            if first > 0:
                # Paired contrast has the same episodes on both sides.
                states["clear_delta", 0].append(feats[first] - feats[first-1])
    traces = [dict(anchor=anchor, step=step, games=len(group),
                   **dict(zip(FEATURES, np.mean(group, axis=0).tolist()))) for (anchor, step), group in states.items()]
    km = []
    for field in ("pieces", "after"):
        sample = [r | {"pieces": r[field]} for r in rows if r[field] is not None]
        if sample:
            km.extend(dict(anchor=field, **row) for row in survival(sample))
    return data["archive"], rows, summarize(rows), traces, km
