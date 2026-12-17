import numpy as np
import pytest
import torch

from falling_blocks.env import FallingBlocks, Settings
from falling_blocks.phase4_analysis import contrasts, growth_points, panel, stats
from falling_blocks.q_analysis import Policy, load_checkpoint
from falling_blocks.q_collection import Collector, Lane
from falling_blocks.q_learning import QNetwork, network_for, network_inputs
from falling_blocks.q_study_evaluation import StudyPolicy, save_replay
from falling_blocks.q_variant_training import load_recovery, train
from falling_blocks.evaluation import Episode
from falling_blocks.replay import verify
from test_q_learning import short_config
from test_q_study import equal_state


def test_binary_normalizes_only_auxiliary_and_occupancy_once():
    values = torch.full((3, 222), 8, dtype=torch.uint8)
    values[:, :3] = torch.tensor([0, 3, 7])
    values[:, 200:] = torch.arange(22, dtype=torch.uint8)
    binary = network_inputs(values, "binary")
    raw = network_inputs(values, "raw")
    torch.testing.assert_close(binary[0, :4], torch.tensor([0., 1., 1., 1.]))
    torch.testing.assert_close(raw[0, :4], torch.tensor([0., .375, .875, 1.]))
    torch.testing.assert_close(binary[:, 200:], raw[:, 200:])


@pytest.mark.parametrize(("architecture", "count"), [("mlp", 288720), ("cnn", 289824)])
@pytest.mark.parametrize("board", ["raw", "binary"])
def test_parameter_counts_output_and_no_pooling(architecture, count, board):
    model = network_for({"model": {"architecture": architecture, "board": board}})
    assert sum(p.numel() for p in model.parameters()) == count
    assert model(torch.zeros((4, 222), dtype=torch.uint8)).shape == (4, 80)
    assert model(torch.zeros(222, dtype=torch.uint8)).shape == (80,)
    activations = model.spatial(torch.zeros((4, 1, 20, 10))) if architecture == "cnn" else None
    if activations is not None:
        assert activations.shape == (4, 8, 20, 10)


def test_unversioned_legacy_mlp_checkpoint_uses_the_same_weights_and_actions(tmp_path):
    raw = QNetwork()
    legacy = {"online": raw.state_dict(), "metadata": {"config": {"deduplicate": True}}}
    target = tmp_path / "legacy.pt"
    torch.save(legacy, target)
    saved = load_checkpoint(target)
    actor = Policy(saved)
    inputs = torch.randint(0, 9, (2, 222), dtype=torch.uint8)
    torch.testing.assert_close(actor.model(inputs), raw(inputs), atol=0, rtol=0)
    env = FallingBlocks(Settings("B"))
    observation, info = env.reset(seed=120)
    action = StudyPolicy(saved)(observation, info["action_mask"], None)
    assert info["action_mask"][action]


@pytest.mark.parametrize(("architecture", "board", "device"), [
    ("mlp", "binary", "cpu"), ("cnn", "raw", "cpu"),
    pytest.param("cnn", "binary", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_recovery_rewind_retains_two_generations_and_restores_direct_run(tmp_path, architecture, board, device):
    config = short_config() | {"model": {"architecture": architecture, "board": board}, "deduplicate": True,
                               "checkpoints": list(range(0, 49, 8)), "recovery_interval": 8}
    runtime = {"workers": 1, "inference": device, "device_name": device, "seed_range": (0, 9999),
               "retain_full_milestones": False, "collector_processes": False}
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    train(config, direct, **runtime)
    train(config, resumed, until=24, **(runtime | {"collector_processes": True}))
    train(config, resumed, allow_collector_change=True, **runtime)
    a, b = (load_recovery(source / "recovery") for source in (direct, resumed))
    for key in ("online", "target", "optimizer", "sampler", "exploration", "replay", "updates"):
        equal_state(a[key], b[key])
    assert b["updates"] == 10
    assert sorted(path.stem for path in (resumed / "recovery").glob("*.pt")) == ["0000048", "r-0000032", "r-0000040"]
    assert sorted(int(p.stem) for p in (resumed / "models").glob("*.pt")) == config["checkpoints"]
    model = load_checkpoint(resumed / "models/0000048.pt")
    assert model["metadata"]["model"] == config["model"]
    path = tmp_path / "played.jsonl"
    result = save_replay(path, StudyPolicy(model), Episode("test", architecture, "B", 113, 0, 100, None))
    with path.open(encoding="utf-8") as stream:
        assert verify(stream)["reason"] == result["end_reason"]


def test_inline_environment_lane_order_matches_spawned_collection():
    def make():
        return [Lane(seed, (0, 9999)) for seed in (1, 2)]
    with Collector(make()) as spawned, Collector(make(), use_processes=False) as inline:
        models = inline.lanes
        for _ in range(5):
            acts = [int(np.flatnonzero(lane.mask)[0]) for lane in models]
            for left, right in zip(spawned.step(acts), inline.step(acts)):
                equal_state(left, right)


def test_thresholds_and_factorial_differences_use_learning_roots():
    episodes = [dict(seed=20000 + i, score=10 * lines, lines=lines, pieces=pieces, lines_per_100=100 * lines / pieces,
                     budget_reached=int(pieces == 1000), clears_1=lines, clears_2=0, clears_3=0, clears_4=0,
                     policy_s=.5) for i, (pieces, lines) in enumerate([(45, 0), (100, 2), (1000, 10)])]
    protocol = {"seeds": {"final": [20000, 20199]}, "conditions": {"S": {"episodes": 3}}}
    data = stats(panel(episodes, protocol, "S"))
    assert data["clear_2"] == data["reach_100"] == 2 / 3
    assert data["clear_10"] == data["reach_1000"] == 1 / 3
    assert data["clear_share_1"] == 1
    rows = [{"factor": factor, "seed": seed, "role": role, "split": split, "lines": offset + seed}
            for factor, offset in zip("ABCD", (0, 2, 3, 9)) for seed in range(5)
            for role in ("million", "selected") for split in "SL"]
    _, summary = contrasts(rows)
    first = {r["effect"]: r for r in summary if (r["role"], r["split"]) == ("million", "S")}
    assert [first[key]["mean"] for key in ("CNN", "Binary", "interaction")] == [5, 4, 4]
    assert first["CNN"]["n"] == 5 and first["CNN"]["sd"] == 0


def test_growth_video_points_are_real_saved_checkpoints():
    protocol = {"pieces": 1_000_000, "checkpoints": [0, 50_000, 200_000, 300_000, 500_000, 800_000, 1_000_000]}
    assert growth_points(protocol, 800_000) == [0, 50_000, 300_000, 500_000, 800_000, 1_000_000]
