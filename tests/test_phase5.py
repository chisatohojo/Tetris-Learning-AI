import numpy as np
import pytest

from falling_blocks.phase5 import CONFIG, GIB, NEAT, PROTOCOL, capacity
from falling_blocks.evolution_training import Evaluators, restore, train
from falling_blocks.phase5_restore import extend, verify_population
from falling_blocks.phase5_analysis import moments, paired
from falling_blocks.phase5_behavior import events, geometry
from falling_blocks.phase5_actions import inspect_game
from falling_blocks.phase5_evaluation import jobs, match, play, policy_for, select
from falling_blocks.evaluation import run_episode
from falling_blocks.env import board_features
from falling_blocks.evolution_evaluation import replay
from falling_blocks.phase5 import M, Pool, Emergency


@pytest.mark.parametrize("method", ["GA-A", "NEAT-C"])
def test_unclip_matches_continuous(tmp_path, method):
    short = CONFIG | dict(pieces=1217, episodes=2, population=8, episode_cap=80)
    long = short | dict(pieces=2519)
    pool = Evaluators(1, guard=False)

    def run(path, settings):
        return train(path, settings, PROTOCOL, method, 88, NEAT, pool)

    old, new, direct = (tmp_path / name for name in ("old", "extended", "direct"))
    first = run(old, short)
    assert not first["generations"][-1]["full"]
    spec = first["specification"] | {"settings": long}
    with pytest.raises(ValueError):
        extend(old, new, spec | dict(seed=42), pool, legacy=False)
    record = extend(old, new, spec, pool, legacy=False)
    assert record["resume_at"] + record["replaced"] == short["pieces"]
    a, b = run(new, long), run(direct, long)
    assert a["episodes"] == b["episodes"]
    assert [r["fitness"] for r in a["generations"]] == [r["fitness"] for r in b["generations"]]
    x, y = (restore(folder / "recovery/complete.pkl")["state"] for folder in (new, direct))
    for name in ("rng", "env"):
        assert x[name].bit_generator.state == y[name].bit_generator.state
    assert x["results"] == y["results"] and x["order"] == y["order"]
    if method.startswith("NEAT"):
        assert str(x["population"].species.indexer) == str(y["population"].species.indexer)
    verify_population(x, y)


def test_phase5_guard_uses_two_gib_and_preserves_ram_vram():
    hw = dict(commit_free=2.31 * GIB, ram_free=6 * GIB, vram_total=8000, vram_used=1200)
    assert capacity(hw, 12) == 2
    for field, value in (("commit_free", 2 * GIB), ("ram_free", 2 * GIB), ("vram_used", 6600)):
        assert capacity(hw | {field: value}, 12) == 0


def test_emergency_before_batch(monkeypatch):
    monkeypatch.setattr("falling_blocks.phase5.windows_commit", lambda: (10 * GIB, 11 * GIB - 1))
    with pytest.raises(Emergency):
        Pool(1, None).map(int, ["42"])


def test_clear_events_are_distinct_locks():
    locks = np.zeros((7, 28), dtype=np.uint8)
    assert events(locks) == dict(first=None, after=None, second=None)
    locks[1, 2] = 2
    assert events(locks) == dict(first=2, after=5, second=0)
    locks[6, 2] = 1
    assert events(locks)["second"] == 1


def test_packed_geometry_matches_board_features():
    board = np.zeros((20, 10), dtype=np.uint8)
    board[-4:, 0] = board[-3:, 2] = board[-1, 1] = 1
    board[-2, 2] = 0
    frame = np.r_[np.zeros(3, dtype=np.uint8), np.packbits(board)]
    height, avg, holes, bump, well, filled, center = geometry(frame[None])[0]
    expected = board_features(board)
    assert (height, avg, holes, bump) == (expected[-5], expected[-4] / 10, 1, expected[-2])
    assert (well, filled, center) == (2, 7/200, 0)


@pytest.mark.parametrize("method", ["R-A", "R-B", "H-B1"])
def test_offline_history_and_verified_replay(method, tmp_path):
    item = dict(method=method)
    job = jobs(item, "S")[0]
    assert job.seed == 20000 and jobs(item, "L")[-1].seed == 20049
    policy = policy_for(item)
    row, frames, actions = play(job, policy)
    match(row, run_episode(job)[0])
    assert len(frames) == row["pieces"] and len(actions) == row["transitions"]
    if job.mode == "B":
        audit = list(inspect_game(job.seed, frames))
        assert len(audit) == len(frames)
        assert all(available >= cleared for _, _, (_, available, cleared, *_) in audit)
        if method == "H-B1":
            assert all(values[1] == values[2] for _, _, values in audit)
    replay(tmp_path / "game.jsonl", job, policy, row)
    with pytest.raises(ValueError, match="mismatch"):
        match(row, row | dict(lines=row["lines"] + 1))


def test_validation_selection_and_paired_unit():
    base = dict(lines=1, pieces=34, score=10, generation=7)
    assert select([base, base | dict(generation=8), base | dict(lines=.9, pieces=42)]) == base
    rows = [dict(method="DQN-dedup", root=root, budget=point, role="fixed", split="S", lines=value)
            for root in (1, 2) for point, value in ((M, root), (5*M, 2*root))]
    values = [r["lines"] for r in paired(rows, ["lines"])]
    assert values == [1, 2] and moments(values)["sd"] == pytest.approx(2 ** -.5)
    assert moments([None, 1])["n"] == 1 and moments([None, 1])["sd"] is None
