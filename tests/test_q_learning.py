import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from falling_blocks.env import FallingBlocks, Settings
from falling_blocks.evaluation import read_protocol
from falling_blocks.q_analysis import evaluate_validation20
from falling_blocks.q_collection import ACTIONS, INPUTS, Collector, Lane, encode
from falling_blocks.q_learning import QNetwork, Replay, greedy, td_target
from falling_blocks.q_training import seeds_for, train
from falling_blocks.replay import verify

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs" / "phase2.json").read_text(encoding="utf-8"))


def short_config():
    return {**config(), "pieces": 48, "checkpoints": [0, 24, 48],
            "learning_starts": 8, "batch_size": 8, "log_interval": 8,
            "recovery_interval": 16, "capacity": 32, "target_interval": 16}


def test_encoding_and_network_use_published_fields():
    env = FallingBlocks(Settings("B"))
    observation, _ = env.reset(seed=10000)
    vector = encode(observation)
    sentinel = np.arange(20)
    extra = {**observation, "future_bag": sentinel, "holes": sentinel, "score": sentinel}
    np.testing.assert_array_equal(vector, encode(extra))
    np.testing.assert_array_equal(vector[:200], observation["board"].ravel())
    assert vector.shape == (INPUTS,) and vector.dtype == np.uint8
    assert vector[200] == observation["current"]
    np.testing.assert_array_equal(vector[201:205], observation["next"])
    np.testing.assert_array_equal(vector[205:221], observation["hold"].ravel())
    assert vector[221] == observation["can_hold"]
    model = QNetwork()
    assert model(torch.from_numpy(np.tile(vector, (3, 1)))).shape == (3, ACTIONS)
    assert sum(p.numel() for p in model.parameters()) == 288720


def test_mask_targets_and_terminal_vs_truncated():
    target = torch.tensor([[1., 999., 8.], [2., 3., 4.], [7., 20., 1.]])
    online = torch.tensor([[9., 888., 4.], [4., 5., 6.], [3., 2., 1.]])
    mask = torch.tensor([[True, False, True], [False, False, False], [True, True, True]])
    rewards = torch.tensor([10., 40., 0.])
    # Third sample is truncated with a valid final observation and must bootstrap.
    terminated = torch.tensor([False, True, False])
    assert greedy(target[[0]], mask[[0]]).tolist() == [2]
    torch.testing.assert_close(td_target(rewards, terminated, mask, target, 0.5),
                               torch.tensor([14., 40., 10.]))
    torch.testing.assert_close(td_target(rewards, terminated, mask, target, 0.5, online),
                               torch.tensor([10.5, 40., 3.5]))
    with pytest.raises(ValueError, match="Non-terminal"):
        td_target(rewards, torch.zeros_like(terminated), mask, target, 0.5)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_scores_fail(value):
    scores = torch.tensor([[value, 0.]])
    masks = torch.tensor([[True, True]])
    with pytest.raises(FloatingPointError):
        greedy(scores, masks)
    with pytest.raises(FloatingPointError):
        td_target(torch.zeros(1), torch.zeros(1, dtype=torch.bool), masks, scores, 0.99)


def batch(actions, rewards):
    n = len(actions)
    return {
        "board": np.tile(np.arange(INPUTS, dtype=np.uint8), (n, 1)),
        "next_board": np.zeros((n, INPUTS), dtype=np.uint8),
        "mask": np.ones((n, ACTIONS), dtype=bool),
        "action": np.asarray(actions), "reward": np.asarray(rewards),
        "terminated": np.zeros(n, dtype=bool), "truncated": np.ones(n, dtype=bool),
    }


def test_replay_wrap_restore_and_invalid_action():
    replay = Replay(3, torch.device("cpu"))
    replay.append(**batch([79, 0], [10, 0]))
    replay.append(**batch([1, 2], [40, 0]))
    assert (replay.count, replay.cursor, replay.nonzero) == (3, 1, 1)
    with pytest.raises(ValueError, match="Action"):
        replay.append(**batch([80], [10]))
    with pytest.raises(ValueError, match="reward"):
        replay.append(**batch([0], [1.5]))
    invalid = batch([0], [0])
    invalid["mask"][:] = False
    with pytest.raises(ValueError, match="mask"):
        replay.append(**invalid)
    copy = Replay(3, torch.device("cpu"))
    copy.restore(replay.snapshot())
    actual = replay.sample(8, np.random.default_rng(3))
    restored = copy.sample(8, np.random.default_rng(3))
    for key in actual:
        torch.testing.assert_close(actual[key], restored[key])
    assert restored["truncated"].all() and not restored["terminated"].any()


def test_parallel_lane_uses_terminal_observation_before_reset():
    lanes = [Lane(i, (10000, 10099)) for i in (33, 47)]
    serial = [Lane(i, (10000, 10099)) for i in (33, 47)]
    terminal_examples = 0
    with Collector(lanes) as collector:
        for _ in range(30):
            actions = [int(np.flatnonzero(lane.mask)[0]) for lane in serial]
            expected = [lane.step(action) for lane, action in zip(serial, actions)]
            actual = collector.step(actions)
            for a, b in zip(actual, expected):
                for left, right in zip(a, b):
                    np.testing.assert_array_equal(left, right)
                if a[3]:
                    terminal_examples += 1
                    assert not a[1].any() and a[5].any()
        snapshot = collector.snapshot()
    assert terminal_examples > 0
    for restored, lane in zip(snapshot, serial):
        np.testing.assert_array_equal(restored.observation, lane.observation)
        assert restored.rng.bit_generator.state == lane.rng.bit_generator.state


def test_seed_domains_and_predefined_budgets():
    settings = config()
    protocol = read_protocol(ROOT / "configs" / "phase1.json")
    ranges = protocol["seeds"]
    assert ranges["train"][1] < ranges["validation"][0] <= ranges["validation"][1] < ranges["final"][0]
    domains = [seeds_for(settings, name, 8) for name in settings["conditions"]]
    assert len({entry[0] for entry in domains}) == 6
    assert len({entry[1] for entry in domains}) == len({entry[2] for entry in domains}) == 1
    assert len({*domains[0][:3]}) == 3
    assert sum(settings["pieces"] for _ in settings["conditions"]) == 6_000_000


def test_training_resume_matches_continuous_and_replays(tmp_path):
    settings = short_config()
    protocol = read_protocol(ROOT / "configs" / "phase1.json")
    common = {"device_name": "cpu", "monitor": False}
    out_a, out_b = (tmp_path / name / "DQN-A" for name in ("continuous", "resumed"))
    direct = train(settings, "DQN-A", out_a, 1, "cpu", ranges := protocol["seeds"]["validation"], **common)
    partial = train(settings, "DQN-A", out_b, 1, "cpu", ranges, until=24, **common)
    restored = train(settings, "DQN-A", out_b, 1, "cpu", ranges, **common)
    assert partial["placements"] == 24
    assert restored["placements"] == direct["placements"] == 48
    assert restored["updates"] == direct["updates"] == 10
    first = torch.load(out_a / "recovery/0000048.pt", weights_only=False)
    second = torch.load(out_b / "recovery/0000048.pt", weights_only=False)
    torch.testing.assert_close(first["replay"]["storage"], second["replay"]["storage"], rtol=0, atol=0)
    for name in first["online"]:
        torch.testing.assert_close(first["online"][name], second["online"][name], rtol=0, atol=0)
    assert first["exploration"] == second["exploration"] and first["sampler"] == second["sampler"]
    result = evaluate_validation20(out_b.parent, protocol, "DQN-A", 48)
    assert len(result["rows"]) == 20
    with (out_b.parent / result["replay"]).open(encoding="utf-8") as stream:
        assert verify(stream)["reason"] in {"top_out", "piece_limit"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_graph_updates_and_resumes(tmp_path):
    settings = short_config()
    out = tmp_path / "cuda"
    first = train(settings, "DDQN-A", out, 1, "cuda", (10000, 10099), until=24, monitor=False)
    second = train(settings, "DDQN-A", out, 1, "cuda", (10000, 10099), monitor=False)
    direct_path = tmp_path / "cuda-direct"
    train(settings, "DDQN-A", direct_path, 1, "cuda", (10000, 10099), monitor=False)
    assert first["updates"] == 4 and second["updates"] == 10
    assert second["peak_torch_vram_bytes"] > 0
    final = torch.load(out / "models/0000048.pt", map_location="cpu", weights_only=True)
    initial = torch.load(out / "models/0000000.pt", map_location="cpu", weights_only=True)
    direct = torch.load(direct_path / "models/0000048.pt", map_location="cpu", weights_only=True)
    assert all(torch.isfinite(parameter).all() for parameter in final["online"].values())
    assert any(not torch.equal(parameter, initial["online"][key]) for key, parameter in final["online"].items())
    for key, parameter in final["online"].items():
        torch.testing.assert_close(parameter, direct["online"][key], atol=0, rtol=0)
