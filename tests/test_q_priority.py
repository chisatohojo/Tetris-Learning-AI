import numpy as np
import pytest
import torch

from falling_blocks.q_collection import ACTIONS, INPUTS
from falling_blocks.q_priority import PriorityLearner, PriorityReplay, PriorityTree, importance_huber
from test_q_learning import short_config


def batch(count):
    return dict(board=np.zeros((count, INPUTS), np.uint8), next_board=np.zeros((count, INPUTS), np.uint8),
                mask=np.ones((count, ACTIONS), bool), action=np.arange(count), reward=np.zeros(count, int),
                terminated=np.ones(count, bool), truncated=np.zeros(count, bool))


def test_priority_distribution_active_max_and_duplicate_rule():
    tree = PriorityTree(7, .6)
    tree.update([0, 1, 1, 2], [1, 4, 2, 9])
    expected = np.array([1, 4, 9]) ** .6
    indices, weights = tree.draw(70_000, np.random.default_rng(19), .4)
    np.testing.assert_allclose(np.bincount(indices) / len(indices), expected / expected.sum(), atol=.007)
    np.testing.assert_allclose(weights, (expected[0] / expected[indices]) ** .4, rtol=1e-7)
    assert tree.max[1] == 9
    tree.update([2], [2])
    assert tree.max[1] == 4
    assert np.all(tree.draw(32, np.random.default_rng(1), 0)[1] == 1)


def test_priority_replay_wrap_and_restore():
    replay = PriorityReplay(5, torch.device("cpu"), .6)
    replay.append(**batch(4))
    replay.priorities.update([2], [8])
    replay.append(**batch(3))
    tree = replay.priorities
    np.testing.assert_array_equal(tree.max[tree.offset:tree.offset + 5], [8, 8, 8, 1, 8])
    second = PriorityReplay(5, torch.device("cpu"), .6)
    second.restore(replay.snapshot())
    for left, right in zip(tree.draw(80, np.random.default_rng(3), 1),
                           second.priorities.draw(80, np.random.default_rng(3), 1)):
        np.testing.assert_array_equal(left, right)


def test_importance_loss_is_weighted_batch_mean():
    predictions = torch.tensor([0., 0., 0.], requires_grad=True)
    target = torch.tensor([.5, 2., 3.])
    weights = torch.tensor([1., .5, .25])
    loss = importance_huber(predictions, target, weights)
    assert loss.item() == pytest.approx((.125 + .75 + .625) / 3)
    loss.backward()
    torch.testing.assert_close(predictions.grad, -torch.tensor([.5, .5, .25]) / 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_graph_uses_external_per_samples_and_importance_weights(monkeypatch):
    config = short_config() | {"per": {"alpha": .6, "beta_start": .4, "beta_until": 1_000_000, "epsilon": 1e-6}}
    learner = PriorityLearner(config, "DQN", .995, torch.device("cuda"), "cuda", (1, 2, 3))
    experiences = batch(8)
    experiences["reward"][2] = 90
    experiences["reward"][6] = 10
    learner.replay.append(**experiences)
    chosen = (2, 2, 2, 2, 6, 2)
    calls = []

    def sample(size, rng, beta):
        index = chosen[len(calls)]
        calls.append((index, beta))
        return np.full(size, index), np.full(size, .5, dtype=np.float32)

    monkeypatch.setattr(learner.replay.priorities, "draw", sample)
    for count, index in enumerate(chosen, 1):
        learner.update(count * 4)
        assert learner.indices.tolist() == [index] * 8
        assert learner.weights.tolist() == [.5] * 8
        assert learner.errors[0].item() == pytest.approx(experiences["reward"][index], abs=1)
    assert learner.graph is not None
    assert learner.beta(5_000_000) == 1.
    assert learner.metrics(6)["sampled_reward_rate"] == 1.
