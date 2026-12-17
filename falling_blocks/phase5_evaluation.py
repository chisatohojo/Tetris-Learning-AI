"""Validation-only choice, formal panel reconciliation and compact action logs."""

from functools import partial
from time import perf_counter

import numpy as np

from .atomic import replace
from .baselines import POLICIES, choose_action
from .env import FallingBlocks, Input, Settings
from .evaluation import jobs_for
from .evolution_evaluation import panel, replay, validate
from .evolution_policy import actor
from .evolution_study import directory
from .evolution_training import restore
from .experiment import write_csv
from .phase21 import load, save
from .phase5 import ART, METHODS, OLD, OUT, PROTOCOL, ROOTS, guarded
from .phase5_catalog import Q, catalog, existing
from .replay import versions


def select(rows):
    return max(rows, key=lambda r: (r["lines"], r["pieces"], r["score"], -r["generation"]))


def validate_runs(progress, pool):
    pending = sum(len(list((directory(OUT, m, s) / "models").glob("g*.pkl"))) - 1
                  for m in METHODS for s in ROOTS if not (directory(OUT, m, s) / "choice.json").exists())
    started, tested, placements = perf_counter(), 0, 0
    for method in METHODS:
        for seed in ROOTS:
            folder = directory(OUT, method, seed)
            if (folder / "choice.json").exists():
                continue
            prior = directory(OLD, method, seed) / "evaluation/validation"
            validation = folder / "validation"
            validation.mkdir(exist_ok=True)
            rows = [load(path) for path in sorted(prior.glob("g*.json"))]
            done = load(folder / "done.json")
            tasks = [(folder / f"models/g{g:06}.pkl", validation / f"g{g:06}.json", 10000, 100, 1000)
                     for g, row in enumerate(done["generations"]) if row["full"] and g >= len(rows)]
            for start in range(0, len(tasks), pool.workers):
                progress.update(method=method, seed=seed, stage="検証100 seed", generation=len(rows))
                batch = pool.map(validate, tasks[start:start + pool.workers])
                rows.extend(batch)
                tested += len(batch)
                placements += sum(r["pieces"] * 100 for r in batch)
                elapsed = perf_counter() - started
                progress.update(remaining_s=max(0, pending-tested)*elapsed/tested, pieces_per_s=placements/elapsed,
                                mean_score=round(batch[-1]["score"], 2), max_score=round(max(r["score"] for r in rows), 2),
                                max_lines=round(max(r["lines"] for r in rows), 2))
            if [r["generation"] for r in rows] != [r["generation"] for r in done["generations"] if r["full"]]:
                raise ValueError("Validation must cover exactly all complete generations")
            write_csv(folder / "validation.csv", rows)
            save(folder / "choice.json", select(rows))


def policy_for(item):
    if item["method"] in POLICIES:
        return partial(choose_action, item["method"])
    model = ART / item["model"]
    if item["generation"] is not None:
        return partial(actor, restore(model)["model"])
    import torch
    from .q_analysis import load_checkpoint
    from .q_study_evaluation import StudyPolicy

    torch.set_num_threads(1)
    return StudyPolicy(load_checkpoint(model))


def play(job, policy):
    env = FallingBlocks(Settings(job.mode, "score", job.operation_limit))
    obs, info = env.reset(seed=job.seed)
    rng = np.random.default_rng(job.policy_seed)
    actions = bytearray()
    locks = []
    holds = 0
    policy_s = 0.
    while True:
        start = perf_counter()
        action = policy(obs, info.get("action_mask"), rng)
        policy_s += perf_counter() - start
        actions.append(action)
        holds += int(action >= 40 if job.mode == "B" else action == Input.HOLD and obs["can_hold"])
        obs, _, _, _, info = env.step(action)
        if info["placed_delta"]:
            # No board diagnostics are passed to the agent. Each row contains
            # the lock action, left edge, clear count, then a 200-bit board.
            locks.append(bytes((action, env.engine.last_lock_column, info["lines_cleared"])) +
                         np.packbits(obs["board"] != 0).tobytes())
        if info["end_reason"] or info["placed"] >= job.piece_limit:
            break
    placed = info["placed"]
    boards = np.frombuffer(b"".join(locks), dtype=np.uint8).reshape(-1, 28)
    clears = np.bincount(boards[:, 2], minlength=5)
    reason = info["end_reason"] or "piece_limit"
    if reason == "step_limit":
        reason = "operation_limit"
    row = dict(seed=job.seed, condition=job.condition, score=info["score"], pieces=placed, lines=info["lines"],
               transitions=len(actions), end_reason=reason, top_out=int(reason == "top_out"),
               hold_count=holds, policy_s=policy_s, **{f"clears_{i}": int(clears[i]) for i in range(1, 5)})
    if placed != len(boards) or int(boards[:, 2].sum()) != row["lines"]:
        raise ValueError("Invalid lock log")
    return row, boards, bytes(actions)


def match(actual, prior):
    if prior is None:
        return
    for name, value in actual.items():
        if name == "policy_s":
            continue
        if value != type(value)(prior[name]):
            raise ValueError(f"Archive mismatch, seed {actual['seed']}: {name}={value}, saved={prior[name]}")
    actual["policy_s"] = float(prior["policy_s"])


def jobs(item, split):
    if item["method"] in POLICIES:
        return list(jobs_for(PROTOCOL, split, item["method"]))
    limits = PROTOCOL["conditions"][split]
    return panel(split, item["key"], 20000, limits["episodes"], limits["piece_limit"])


def trace_chunk(task):
    item, batch, prior = task
    policy = policy_for(item)
    results = []
    for job in batch:
        row, boards, actions = play(job, policy)
        match(row, prior.get(job.seed))
        results.append((row, boards, actions))
    return results


def trace_model(pool, item, split):
    dest = OUT / "panels" / item["key"]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{split}.json"
    if path.exists():
        return load(path)["rows"]
    old = existing(item, split)
    prior = {int(r["seed"]): r for r in old or []}
    panel_jobs = jobs(item, split)
    if old is not None and sorted(int(r["seed"]) for r in old) != [job.seed for job in panel_jobs]:
        raise ValueError("Formal panel differs from the expected seed set")
    chunk = 1 if item["method"] in ("H-B2", "H-B3") else 10
    tasks = [(item, panel_jobs[i:i+chunk], {j.seed: prior[j.seed] for j in panel_jobs[i:i+chunk]} if prior else {})
             for i in range(0, len(panel_jobs), chunk)]
    records = []
    for start in range(0, len(tasks), pool.workers):
        for group in pool.map(trace_chunk, tasks[start:start+pool.workers]):
            records.extend(group)
    rows, boards, actions = zip(*records)
    tmp = dest / f"{split}.tmp"
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, boards=np.concatenate(boards),
                            actions=np.frombuffer(b"".join(actions), dtype=np.uint8))
    replace(tmp, path.with_suffix(".npz"))
    save(path, dict(archive=old is not None, rows=rows))
    return rows


def evaluate_group(progress, pool, items):
    completed = set()
    total = len({r["key"] for r in items})
    start = perf_counter()
    processed = 0
    for item in items:
        key = item["key"]
        if key in completed:
            continue
        progress.update(method=item["method"], seed=item["root"], stage="S/L評価・行動照合",
                        generation=item["generation"] if item["generation"] is not None else "—")
        is_initial = item["role"] == "initial"
        expected = None
        if not is_initial:
            rows = trace_model(pool, item, "S")
            expected = rows[0]
            processed += sum(r["pieces"] for r in rows + trace_model(pool, item, "L"))
            progress.update(mean_score=round(sum(r["score"] for r in rows)/len(rows), 2),
                            max_score=max(r["score"] for r in rows), max_lines=max(r["lines"] for r in rows))
        video = OUT / "replays" / f"{key}-20000.jsonl"
        if not video.exists():
            replay(video, jobs(item, "S")[0], policy_for(item), expected)
        completed.add(key)
        elapsed = perf_counter() - start
        progress.update(remaining_s=(total-len(completed))*elapsed/len(completed),
                        pieces_per_s=processed/elapsed)


def evaluate_all(progress):
    if versions() != load(ART / "phase1-formal/manifest.json")["environment"]:
        raise ValueError("Phase 1 environment changed")
    guarded(progress, 12, partial(validate_runs, progress))
    items = sorted(catalog(), key=lambda r: r["role"] == "initial")
    save(OUT / "catalog.json", items)
    for is_q in (False, True):
        group = [r for r in items if (r["method"] in Q) == is_q]
        guarded(progress, 1 if is_q else 12, lambda pool: evaluate_group(progress, pool, group))
