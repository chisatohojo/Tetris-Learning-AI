import numpy as np
import pytest
import torch

from falling_blocks.q_learning import Replay
from falling_blocks.q_rewards import RECORD, components, recipe
from falling_blocks.q_variant_training import load_recovery, train
from falling_blocks.phase54_evaluation import select, check_panel
from falling_blocks.phase54_analysis import paired, contrasts, action_metrics, risk_counts
from falling_blocks.phase54_diagnostics import running_scores
from test_q_learning import short_config
from test_q_study import equal_state


@pytest.mark.parametrize("key", "FGHI")
@pytest.mark.parametrize("terminated", (False, True))
def test_telescoping_and_truncation(key, terminated):
    spec = recipe(key)
    gamma = .995
    stats = np.zeros((4, 8), dtype=int)
    stats[:, 1:4] = [[3, 5, 12], [7, 13, 8], [12, 25, 19], [20, 49, 32]]
    phi = stats[:, 1:4] @ [spec["height"], spec["holes"], spec["bumpiness"]]
    start = -3.5
    rows, _ = components(spec, gamma, np.r_[start, phi[:-1]], stats, np.zeros(4),
                         np.array([False]*3 + [terminated]), np.array([False]*3 + [not terminated]), 1)
    expected = -start + gamma**4 * (0 if terminated else phi[-1])
    assert np.dot(gamma**np.arange(4), rows["shaping"]) == pytest.approx(expected, abs=4e-6)
    assert not rows["survival"].any()


def test_survival_bonus_only_for_real_locks_including_top_out():
    rows, _ = components(recipe("B"), .995, [0.]*3, np.zeros((3, 8)), np.array([10, 0, 0]),
                         np.array([False, True, True]), np.zeros(3, bool), np.array([1, 1, 0]))
    np.testing.assert_allclose(rows["total"], [10.01, .01, 0])
    assert not rows["shaping"].any()


def test_validation_choices_are_independent_and_early():
    rows = [dict(lines=2, pieces=25, score=20, placements=t) for t in [900000, 600000]]
    rows.append(dict(lines=1, pieces=44, score=10, placements=700000))
    assert select(rows) == dict(million=1000000, clearance=600000, survival=700000)
    for start, size in [(10000, 100), (20000, 200), (20000, 50)]:
        check_panel([dict(seed=start+i) for i in range(size)], start, size)
    with pytest.raises(ValueError):
        check_panel([dict(seed=30000)], 30000, 1)


def test_matching_by_learning_root_counts_increases():
    rows = [dict(factor=key, role="million", root=i, split="S", lines=i if key=="A" else 2)
            for key in "AB" for i in range(5)]
    summary = list(contrasts(list(paired(rows, ["lines"])), ["lines"]))[0]
    assert (summary["greater"], summary["equal"], summary["lower"]) == (2, 1, 2)
    assert summary["mean"] == 0


def test_archived_scores_reset_per_lane_only():
    rows = np.zeros(24, RECORD)
    rows["delta"] = 10
    rows["terminal"][0] = True
    score = running_scores(rows)
    assert (score[0], score[8], score[9], score[16], score[17]) == (10, 10, 20, 20, 30)


def test_no_opportunity_or_first_clear_is_missing():
    row = dict(lines=0, pieces=12, clears_1=0, clears_2=0, clears_3=0, clears_4=0)
    metrics = action_metrics([row], [[12, 0, 0, 0, 0, 0]])
    assert metrics["opportunity"] == 0
    assert metrics["conversion"] is None and metrics["post_opportunity"] is None


def test_conditional_counts_include_zero_duration_and_censoring():
    games = [dict(pieces=8, after=0, top_out=1), dict(pieces=9, after=None, top_out=1),
             dict(pieces=10, after=2, top_out=0)]
    rows = [r for r in risk_counts(games, 10) if r["anchor"] == "after"]
    assert rows[0]["eligible"] == 2 and rows[0]["still_playing"] == 1
    assert rows[2]["at_risk"] == rows[2]["censored"] == 1
    assert rows[3]["at_risk"] == 0


def test_fractional_signed_ring_and_recovery():
    replay = Replay(3, "cpu", float_rewards=True)
    for values in ([.01, -1.2345], [-7.25, 300.3]):
        replay.append(board=np.zeros((2, 222)), next_board=np.zeros((2, 222)), mask=np.ones((2, 80)),
                      action=[0, 1], reward=[10, 0], training_reward=values,
                      terminated=np.zeros(2, bool), truncated=np.zeros(2, bool))
    new = Replay(3, "cpu", float_rewards=True)
    new.restore(replay.snapshot())
    np.testing.assert_allclose(new.gather(torch.arange(3))["reward"], [300.3, -1.2345, -7.25])
    assert new.storage[:, -3].tolist() == [0, 0, 10]


@pytest.mark.parametrize("key", ("A", "I", "B"))
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA"))])
def test_reward_resume_and_legacy_standard(tmp_path, key, device):
    base = short_config() | dict(deduplicate=True, pieces=128, checkpoints=[0, 64, 128])
    config = base | dict(reward_experiment=recipe(key))
    opts = dict(workers=2, inference=device, seed_range=(0, 9999), collector_processes=False,
                device_name=device, retain_full_milestones=False)
    left, right = tmp_path/"direct", tmp_path/"resume"
    train(config, left, **opts)
    train(config, right, until=64, **opts)
    train(config, right, **opts)
    a, b = (load_recovery(p/"recovery") for p in (left, right))
    for field in ("online", "optimizer", "target", "replay", "updates", "sampler", "exploration"):
        equal_state(a[field], b[field])
    for file in ("rewards.bin", "diagnostics.bin"):
        assert (left/file).read_bytes() == (right/file).read_bytes()
    log = np.fromfile(left/"rewards.bin", RECORD)
    assert len(log) == 128 and log["terminal"].any()
    if key == "A":
        train(base, tmp_path/"standard", **opts)
        original = load_recovery(tmp_path/"standard/recovery")
        for field in ("online", "target", "optimizer", "sampler"):
            equal_state(a[field], original[field])
        np.testing.assert_array_equal(log["total"], log["delta"])
    elif key == "I":
        assert log["total"].min() < 0 and log["shaping"][log["terminal"]].max() > 0
