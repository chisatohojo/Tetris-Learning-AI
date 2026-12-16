import copy
import csv
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from falling_blocks.baselines import POLICIES, candidate_values, choose_action, simulate
from falling_blocks.env import FallingBlocks, Input, Settings, board_features
from falling_blocks.evaluation import Episode, evaluate, jobs_for, read_protocol, run_episode
from falling_blocks.experiment import representatives, summarize, survival, write_csv
from falling_blocks.replay import verify

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "phase1.json"


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_reproducible_and_legal(policy):
    mode = POLICIES[policy]
    env = FallingBlocks(Settings(mode))
    observation, info = env.reset(seed=10014)
    first, second = np.random.default_rng(9), np.random.default_rng(9)
    for _ in range(30):
        mask = info.get("action_mask")
        action = choose_action(policy, observation, mask, first)
        assert action == choose_action(policy, observation, mask, second)
        assert env.action_space.contains(action)
        if mask is not None:
            assert mask[action] == 1
        observation, _, terminated, _, info = env.step(action)
        if terminated:
            observation, info = env.reset(seed=10014)


def test_random_distribution_keeps_action_ids():
    generator = np.random.default_rng(20)
    mask = np.zeros(80)
    mask[[24, 55, 56]] = 1
    a = np.bincount([choose_action("R-A", None, None, generator) for _ in range(8000)])
    b = np.bincount([choose_action("R-B", None, mask, generator) for _ in range(3000)])
    assert np.all(abs(a - 1000) < 125)
    assert np.all(abs(b[[24, 55, 56]] - 1000) < 125) and b.sum() == 3000


def test_simulation_matches_phase0_and_leaves_full_state_unchanged():
    env = FallingBlocks(Settings("B"))
    observation, info = env.reset(seed=10014)
    rng = np.random.default_rng(118)
    for _ in range(12):
        before = pickle.dumps(env)
        legal = np.flatnonzero(info["action_mask"])
        candidates = simulate(observation, legal)
        aggregate, maximum, holes, bumpiness = candidates.features()
        for index, action in enumerate(legal):
            shadow = copy.deepcopy(env)
            result, _, _, _, after = shadow.step(action)
            features = board_features(result["board"])
            assert candidates.lines[index] == after["lines_cleared"]
            assert candidates.columns[index].min() == shadow.engine.last_lock_column
            assert (maximum[index], aggregate[index], holes[index], bumpiness[index]) == tuple(features[-5:-1])
            predicted = observation["board"].copy()
            predicted[candidates.rows[index], candidates.columns[index]] = candidates.pieces[index]
            retained = predicted[~candidates.full[index]]
            np.testing.assert_array_equal(result["board"][-len(retained):], retained)
            assert np.count_nonzero(result["board"][:after["lines_cleared"]]) == 0
        assert pickle.dumps(env) == before
        observation, _, terminated, _, info = env.step(choose_action("H-B3", observation, info["action_mask"], rng))
        assert not terminated


def test_uses_only_first_next_when_hold_is_empty():
    env = FallingBlocks(Settings("B"))
    observation, info = env.reset(seed=10032)
    legal = np.flatnonzero(info["action_mask"])
    old = simulate(observation, legal)
    changed = {**observation, "next": observation["next"].copy()}
    changed["next"][1:] = 255
    # Alter hidden bag state independently of the already exposed visible queue.
    env.engine.randomizer.rng.integers(100_000, size=300)
    new = simulate(changed, legal)
    np.testing.assert_array_equal(old.occupied, new.occupied)
    np.testing.assert_array_equal(old.pieces, new.pieces)
    hold_action = np.flatnonzero(info["action_mask"][40:])[0] + 40
    observation, _, _, _, info = env.step(hold_action)
    assert observation["hold"].any()
    legal = np.flatnonzero(info["action_mask"])
    new_hold = simulate({**observation, "next": np.full(4, 255)}, legal)
    np.testing.assert_array_equal(simulate(observation, legal).occupied, new_hold.occupied)


def test_features_formula_and_duplicate_outcomes():
    env = FallingBlocks(Settings("B"))
    observation, _ = env.reset(seed=10025)
    observation["board"][:] = 0
    observation["board"][-1] = 3
    observation["board"][-1, :4] = 0
    observation["current"] = np.asarray(2, dtype=np.uint8)
    candidates = simulate(observation, np.asarray([0, 20]))
    assert candidates.lines.tolist() == [1, 1]
    assert [values.tolist() for values in candidates.features()] == [[0, 0]] * 4
    assert candidates.outcome_counts(observation["board"]) == (2,)
    assert candidate_values("H-B1", candidates).tolist() == [1, 1]
    assert candidate_values("H-B2", candidates).tolist() == [0, 0]
    assert candidate_values("H-B3", candidates).tolist() == [760666, 760666]
    candidates = simulate(observation, np.asarray([1]))
    aggregate, maximum, holes, bumpiness = (int(values[0]) for values in candidates.features())
    assert (aggregate, maximum, holes, bumpiness) == (13, 2, 3, 3)
    assert candidate_values("H-B2", candidates).item() == -21
    assert candidate_values("H-B3", candidates).item() == -510066 * 13 - 356630 * 3 - 184483 * 3


def test_protocol_fixed_splits_and_common_seeds(tmp_path):
    protocol = read_protocol(CONFIG)
    for policy in POLICIES:
        short = list(jobs_for(protocol, "S", policy))
        long = list(jobs_for(protocol, "L", policy))
        pilot = list(jobs_for(protocol, "pilot", policy))
        assert [job.seed for job in short] == list(range(20000, 20200))
        assert [job.seed for job in long] == list(range(20000, 20050))
        assert [job.seed for job in pilot] == list(range(10000, 10016))
        assert [job.policy_seed for job in short[:50]] == [job.policy_seed for job in long]
        assert len({job.policy_seed for job in short}) == 200
    protocol["seeds"]["train"] = [0, 10000]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="disjoint"):
        read_protocol(path)


def test_caps_top_out_and_representative_replay():
    piece_cap = Episode("S", "H-B3", "B", 10000, 42, 4, None)
    stream = io.StringIO()
    metrics, trajectory = run_episode(piece_cap, stream=stream)
    assert metrics["pieces"] == metrics["transitions"] == 4
    assert metrics["piece_limit_reached"] == 1 and metrics["top_out"] == 0
    assert sum(metrics[f"column_{i}"] for i in range(10)) == 4
    assert trajectory.shape == (5, 2)
    stream.seek(0)
    assert verify(stream)["reason"] == "piece_limit"
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    rows[0]["experiment"]["evaluation"]["piece_limit"] = 5
    with pytest.raises(ValueError, match="footer"):
        verify(io.StringIO("\n".join(map(json.dumps, rows))))
    a = Episode("S", "R-A", "A", 10000, 42, 1, 2)
    capped, _ = run_episode(a, lambda *_: Input.NOOP)
    assert capped["pieces"] == 0 and capped["transitions"] == 2
    assert capped["end_reason"] == "operation_limit" and capped["budget_reached"] == 1
    b = Episode("S", "R-A", "A", 10000, 42, 1000, 100)
    dead, _ = run_episode(b, lambda *_: Input.HARD_DROP)
    assert dead["end_reason"] == "top_out" and dead["budget_reached"] == 0


def test_csv_summary_survival_and_rank(tmp_path):
    rows = [
        {"condition": "S", "policy": "R-A", "score": 10 * i, "lines": i, "pieces": i + 3,
         "seed": 10000 + i, "top_out": int(i != 1)} for i in range(3)
    ]
    path = tmp_path / "stats.csv"
    write_csv(path, summarize(rows))
    with path.open(newline="", encoding="utf-8") as stream:
        score = next(row for row in csv.DictReader(stream) if row["metric"] == "score")
    assert [float(score[key]) for key in ("mean", "median", "std", "q1", "q3", "min", "max")] == [
        10, 10, 10, 5, 15, 0, 20,
    ]
    assert representatives(rows[::-1]) == {"low": 2, "median": 1, "high": 0}
    km = list(survival(rows))
    assert [row["at_risk"] for row in km] == [3, 2, 1]
    assert [row["survival"] for row in km] == pytest.approx([2 / 3, 2 / 3, 0])
    assert km[1]["censored"] == 1


def test_parallel_and_serial_agree():
    jobs = [Episode("S", "H-B3", "B", seed, seed + 55, 20, None) for seed in range(10000, 10004)]
    serial, parallel = list(evaluate(jobs, 1)), list(evaluate(jobs, 2))
    for (first, path1), (second, path2) in zip(serial, parallel):
        assert {k: v for k, v in first.items() if not k.endswith("_s")} == {
            k: v for k, v in second.items() if not k.endswith("_s")
        }
        np.testing.assert_array_equal(path1, path2)
