"""Resolve read-only, versioned benchmark sources and budget/selection labels."""

import csv
import json
from functools import lru_cache
from pathlib import Path

from .baselines import POLICIES
from .evolution_study import directory
from .phase21 import load
from .phase5 import ART, CONFIG, M, METHODS, OLD, OUT, ROOTS

STUDY = ART / "phase23-26"
LONG = ("DQN", "DQN-dedup", *METHODS)
Q = ("DQN", "DDQN", "DQN-PER", "DQN-dedup", "MLP-Binary", "CNN-Raw", "CNN-Binary")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=4)
def clocks(folder):
    with (folder / "training.jsonl").open(encoding="utf-8") as stream:
        return {row["placements"]: row["elapsed_s"] for row in map(json.loads, stream)}


def record(method, seed, budget, role, actual, model, elapsed, source, generation=None):
    return dict(method=method, root=seed, budget=budget, role=role, actual=actual,
                model=model.relative_to(ART).as_posix() if model else "", train_s=elapsed,
                source=source.relative_to(ART).as_posix(), generation=generation,
                key=f"{method}-{seed}-{actual}")


def q_records(method, seed):
    original = ART / ("phase2-formal" if seed == ROOTS[0] else f"phase21/seed-{seed}")
    name = method + "-C"
    suffix = f"seed-{seed}"
    if method in ("DQN", "DDQN"):
        folder = original / name
        chosen = load(original / "comparison/selection.json")["per_condition"][name]["placements"]
    else:
        if method.startswith("DQN"):
            folder = STUDY / "short" / ("B" if method == "DQN-PER" else "C") / suffix
        else:
            folder = ART / "phase4/runs" / "BCD"[Q.index(method)-4] / suffix
        chosen = load(folder / "evaluation/done.json")["selected"]["placements"]
    if load(folder / "done.json")["metadata"]["config"]["seed"] != seed:
        raise ValueError("Q model training seed differs")
    for role, step in (("fixed", M), ("selected", chosen), ("initial", 0)):
        yield record(method, seed, M if step or role == "selected" else 0, role, step,
                     folder / f"models/{step:07}.pt", clocks(folder)[step] if step else 0, folder)
    if method in LONG:
        other = STUDY / "long" / ("A" if method == "DQN" else "C") / suffix
        chosen = load(other / "evaluation/done.json")["selected"]["placements"]
        for role, step in [*(("fixed", m*M) for m in range(2, 6)), ("selected", chosen)]:
            path = folder if step == M else other
            yield record(method, seed, 5*M if role == "selected" else step, role, step,
                         path / f"models/{step:07}.pt", clocks(path)[step], path)


def evo_records(method, seed):
    source = directory(OLD, method, seed)
    prior = load(source / "evaluation/done.json")
    extended = method in METHODS
    new = directory(OUT, method, seed)
    generations = load((new if extended else source) / "done.json")["generations"]
    full = [r for r in generations if r["full"]]
    final = prior["final"]["generation"]

    def make(budget, role, row):
        g = row["generation"]
        path = source if g <= final else new
        return record(method, seed, budget, role, row["placements"], path / f"models/g{g:06}.pkl",
                      row["elapsed_s"], path, g)

    yield make(0, "initial", full[0])
    for level in range(1, 6 if extended else 2):
        last = max((r for r in full if r["placements"] <= level*M), key=lambda r: r["generation"])
        if level == 1 and last["generation"] != final:
            raise ValueError("Phase 3 final generation changed")
        yield make(level*M, "fixed", last)
    yield make(M, "selected", full[prior["selected"]["generation"]])
    if extended:
        selected = load(new / "choice.json")
        yield make(5*M, "selected", full[selected["generation"]])


def catalog():
    for method in POLICIES:
        yield record(method, 0, 0, "baseline", 0, None, 0, ART / "phase1-formal")
    for method in (*CONFIG["conditions"], *Q):
        for seed in ROOTS:
            yield from (q_records if method in Q else evo_records)(method, seed)


@lru_cache(maxsize=1)
def baselines():
    return csv_rows(ART / "phase1-formal/episodes.csv")


def existing(item, split):
    folder = ART / item["source"]
    method, step = item["method"], item["actual"]
    if method in POLICIES:
        return [r for r in baselines() if r["policy"] == method and r["condition"] == split]
    if item["generation"] is not None:
        if folder.is_relative_to(OUT):
            return None
        path = folder / "evaluation" / f"{split}-{item['generation']:06}.json"
    elif folder.name in ("DQN-C", "DDQN-C"):
        return load(folder.parent / "comparison" / f"formal-{split}-{folder.name}@{step}.json")
    else:
        path = folder / "evaluation" / f"benchmark-{split}-{step:07}.json"
    return load(path)["rows"]
