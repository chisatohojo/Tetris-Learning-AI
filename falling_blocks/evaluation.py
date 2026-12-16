"""Episode evaluation, isolated policy RNGs, and fixed-seed job construction."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from .baselines import POLICIES, choose_action, simulate
from .env import WIDTH, FallingBlocks, Input, Settings, board_features
from .replay import Recorder


@dataclass(frozen=True)
class Episode:
    condition: str
    policy: str
    mode: str
    seed: int
    policy_seed: int
    piece_limit: int
    operation_limit: int | None


def read_protocol(path):
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol["schema"] != 1 or protocol["reward"] != "score":
        raise ValueError("Expected protocol schema 1 and the score reward")
    splits = protocol["seeds"]
    if set(splits) != {"train", "validation", "final"}:
        raise ValueError("Expected train, validation and final seed ranges")
    ranges = []
    for start, end in splits.values():
        if start < 0 or end < start:
            raise ValueError("Invalid seed range")
        ranges.append((start, end))
    ranges.sort()
    if any(end >= next_start for (_, end), (next_start, _) in zip(ranges, ranges[1:])):
        raise ValueError("Seed ranges must be disjoint")
    if set(protocol["conditions"]) != {"S", "L"}:
        raise ValueError("Expected conditions S and L")
    for limit, split in [*((v, "final") for v in protocol["conditions"].values()),
                         (protocol["pilot"], "validation")]:
        start, end = splits[split]
        if not 1 <= limit["episodes"] <= end - start + 1:
            raise ValueError(f"Episode count exceeds the {split} seed range")
        if min(limit["piece_limit"], limit["a_operation_limit"]) < 1:
            raise ValueError("Budgets must be positive")
    return protocol


def jobs_for(protocol, condition, policy):
    pilot = condition == "pilot"
    limits = protocol["pilot"] if pilot else protocol["conditions"][condition]
    start = protocol["seeds"]["validation" if pilot else "final"][0]
    mode = POLICIES[policy]
    index = tuple(POLICIES).index(policy)
    for seed in range(start, start + limits["episodes"]):
        # Keep the same policy RNG start for paired S/L seeds, separate from the game RNG.
        policy_seed = int(np.random.SeedSequence(
            [protocol["policy_seed_root"], index, seed]
        ).generate_state(1, dtype=np.uint64)[0])
        yield Episode(condition, policy, mode, seed, policy_seed, limits["piece_limit"],
                      limits["a_operation_limit"] if mode == "A" else None)


def run_episode(job, action_fn=None, *, stream=None, audit_duplicates=False):
    """Run a baseline or a supplied (observation, mask, rng) policy in Phase 0."""
    start = perf_counter()
    env = FallingBlocks(Settings(job.mode, "score", job.operation_limit))
    observation, info = env.reset(seed=job.seed)
    env_s = perf_counter() - start
    rng = np.random.default_rng(job.policy_seed)
    if action_fn is None:
        action_fn = partial(choose_action, job.policy)
    recorder = None if stream is None else Recorder(stream, env, observation, info, {
        "policy": job.policy, "policy_seed": job.policy_seed,
        "evaluation": {"condition": job.condition, "piece_limit": job.piece_limit},
    })
    trajectory = np.zeros((job.piece_limit + 1, 2), dtype=np.int16)
    column_counts = [0] * WIDTH
    clears = [0] * 5
    holds = 0
    policy_s = 0.0
    audit_states = audit_with_duplicates = audit_ids = audit_outcomes = audit_max = 0
    audit_tv = 0.0
    while True:
        mask = info.get("action_mask")
        if audit_duplicates:
            candidates = simulate(observation, np.flatnonzero(mask))
            counts = candidates.outcome_counts(observation["board"])
            total, distinct = len(candidates.actions), len(counts)
            audit_states += 1
            audit_with_duplicates += int(total != distinct)
            audit_ids += total
            audit_outcomes += distinct
            audit_max = max(audit_max, max(counts))
            audit_tv += sum(abs(count / total - 1 / distinct) for count in counts) / 2
        before = perf_counter()
        action = action_fn(observation, mask, rng)
        policy_s += perf_counter() - before
        if job.mode == "A":
            holds += int(action == Input.HOLD and observation["can_hold"])
        else:
            holds += int(action >= 40)
        before = perf_counter()
        result = env.step(action)
        env_s += perf_counter() - before
        observation, _, _, _, info = result
        if recorder:
            recorder.step(action, result)
        placed = info["placed"]
        if info["placed_delta"]:
            column_counts[env.engine.last_lock_column] += 1
            clears[info["lines_cleared"]] += 1
            features = board_features(observation["board"])
            trajectory[placed] = (features[-5], features[-3])
        reason = info["end_reason"]
        if reason is not None or placed >= job.piece_limit:
            break
    if reason is None:
        reason = "piece_limit"
    if recorder:
        recorder.finish(reason, info["steps"])
    if reason == "step_limit":
        reason = "operation_limit"
    trajectory = trajectory[:placed + 1]
    clear_events = sum(clears[1:])
    metrics = {
        "condition": job.condition, "policy": job.policy, "mode": job.mode,
        "seed": job.seed, "policy_seed": job.policy_seed,
        "score": info["score"], "lines": info["lines"], "pieces": placed,
        "lines_per_100": 100 * info["lines"] / placed if placed else 0.0,
        **{f"clears_{count}": clears[count] for count in range(1, 5)},
        "four_line_rate": clears[4] / clear_events if clear_events else 0.0,
        "transitions": info["steps"], "game_time_s": info["game_time_s"],
        "max_height": int(trajectory[:, 0].max()), "final_holes": int(trajectory[-1, 1]),
        "max_holes": int(trajectory[:, 1].max()), "hold_count": holds,
        "hold_rate": holds / placed if placed else 0.0,
        **{f"column_{column}": count for column, count in enumerate(column_counts)},
        "end_reason": reason, "top_out": int(reason == "top_out"),
        "budget_reached": int(reason != "top_out"),
        "piece_limit_reached": int(reason == "piece_limit"),
        "operation_limit_reached": int(reason == "operation_limit"),
        "elapsed_s": perf_counter() - start, "policy_s": policy_s, "env_s": env_s,
        "duplicate_states": audit_with_duplicates, "audit_states": audit_states,
        "audit_ids": audit_ids, "audit_outcomes": audit_outcomes,
        "audit_max_multiplicity": audit_max, "audit_tv_sum": audit_tv,
    }
    return metrics, trajectory.copy()


def evaluate(jobs, workers, *, audit_duplicates=False):
    """Yield results in seed order with a whole independent episode per worker."""
    worker = partial(run_episode, audit_duplicates=audit_duplicates)
    if workers == 1:
        yield from map(worker, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            yield from pool.map(worker, jobs)
