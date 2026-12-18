from copy import deepcopy

import numpy as np
import pytest
import torch

from falling_blocks.afterstate import options, best
from falling_blocks.after_learning import Decoder, ValueNet, ValueLearner, reward_spec
from falling_blocks.phase56_analysis import behavior, comparisons
from falling_blocks.phase56_evaluation import Policy, TRACE, explain
from falling_blocks.evolution_evaluation import panel, replay
from falling_blocks.baselines import choose_action
from falling_blocks.env import FallingBlocks, Settings
from falling_blocks.q_collection import encode
from falling_blocks.q_equivalence import representative_mask
from falling_blocks.q_variant_training import train, load_recovery
from test_q_learning import short_config
from test_q_study import equal_state


def test_every_legal_landing_and_spawn():
    rng = np.random.default_rng(946)
    branches = set()
    flags = set()
    count = 0
    decoder = Decoder("D", "cpu")
    for seed in range(10000, 10007):
        env = FallingBlocks(Settings("B"))
        obs, info = env.reset(seed=seed)
        for _ in range(32):
            mask = info["action_mask"]
            state = deepcopy(env.engine.randomizer.rng.bit_generator.state)
            all_moves = options(obs, mask, deduplicate=False)
            reps = options(obs, mask)
            equal_state(state, env.engine.randomizer.rng.bit_generator.state)
            np.testing.assert_array_equal(reps.actions, np.flatnonzero(representative_mask(obs, mask)))
            batch = torch.from_numpy(reps.pack(encode(obs))[None])
            x, rewards, ids, valid = decoder.expand(batch)
            k = len(reps.actions)
            assert valid.sum() == k
            np.testing.assert_array_equal(x[0, :k], reps.inputs(True))
            np.testing.assert_array_equal(rewards[0, :k], reps.score+1)
            np.testing.assert_array_equal(ids[0, :k] >= 128, reps.terminal)
            lines = all_moves.lines
            scores = all_moves.score
            for i, action in enumerate(all_moves.actions):
                after, score, terminal, _, result = deepcopy(env).step(int(action))
                count += 1
                branches.add((action >= 40, obs["hold"].any()))
                flags.add((terminal, lines[i] > 0))
                assert np.array_equal(after["board"], all_moves.boards[i])
                assert score == scores[i] and lines[i] == result["lines_cleared"]
                assert terminal == all_moves.terminal[i]
                aux = all_moves.aux[int(action >= 40)]
                assert np.array_equal(after["hold"].ravel(), aux[:16])
                assert after["current"] == aux[16]
                n = 2 if action >= 40 and not obs["hold"].any() else 3
                assert np.array_equal(after["next"][:n], aux[17:17+n])
                assert not aux[17+n:21].any() and not aux[21+n:].any() and (aux[21:21+n] == 8).all()
            policy = "H-B3" if seed % 2 else "R-B"
            obs, _, terminal, _, info = env.step(choose_action(policy, obs, mask, rng))
            if terminal:
                break
    assert count > 5000 and len(branches) == 4 and {(False, True), (True, False)} <= flags


def test_four_rows_and_future_leak():
    env = FallingBlocks(Settings("B"))
    obs, info = env.reset(seed=10001)
    assert obs["current"] == 2
    board = env.engine.crop_padding(env.engine.board)
    board[-4:, 1:] = 3
    board[-5, 3] = 7
    obs = env.engine._get_obs()
    c = options(obs, info["action_mask"])
    i = list(c.actions).index(10)
    after, reward, *_ = env.step(10)
    assert reward == 160 and c.lines[i] == 4
    assert np.array_equal(after["board"], c.boards[i])
    assert not c.boards[i, :4].any() and c.boards[i, -1, 3] == 7
    extra = options(dict(obs, hidden=[8, 4]), info["action_mask"])
    np.testing.assert_array_equal(c.inputs(True), extra.inputs(True))


def test_time_and_tie_rules():
    config = dict(short_config(), afterstate="B", reward_experiment=reward_spec("B"))
    learner = ValueLearner(config, "DQN", .995, torch.device("cpu"), "cpu", [1, 2, 3])
    for p in learner.target.parameters():
        p.data.zero_()
    learner.target[-1].bias.data.fill_(20)
    obs, info = FallingBlocks(Settings("B")).reset(seed=10002)
    packed = options(obs, info["action_mask"]).pack(encode(obs))
    rows = torch.zeros((3, learner.replay.WIDTH), dtype=torch.uint8)
    rows[:, :len(packed)] = torch.from_numpy(packed)
    rows[:, -3] = 160
    rows[0, -1] = 1
    rows[1, -2] = 1
    rows[2, 278:len(packed):7] |= 128
    torch.testing.assert_close(learner.targets(rows), torch.tensor([20.9, 0., 1.]))
    for order in ([0, 1, 2], [1, 2, 0]):
        assert best(np.array([7, 2, 1])[order], np.array([3, 3, 1])[order]) == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_after_resume(tmp_path, device):
    c = dict(short_config(), deduplicate=True, afterstate="D", reward_experiment=reward_spec("D"),
             epsilon_decay=12)
    def run(name, until=None):
        train(c, tmp_path/name, 4, device, [0, 9999], until=until, device_name=device,
              collector_processes=False, retain_full_milestones=False)
        return load_recovery(tmp_path/name/"recovery")
    direct = run("direct")
    run("split", 24)
    split = run("split")
    for key in ("online", "target", "replay", "optimizer", "exploration", "sampler", "updates"):
        equal_state(direct[key], split[key])
    assert (tmp_path/"direct/rewards.bin").read_bytes() == (tmp_path/"split/rewards.bin").read_bytes()


def test_growth_decision_reconstruction(tmp_path):
    torch.set_num_threads(1)
    model = tmp_path/"models/0000000.pt"
    model.parent.mkdir()
    config = {"afterstate":"C"}
    torch.save(dict(online=ValueNet(config).state_dict(), metadata=dict(config=config)), model)
    path = tmp_path/"evaluation/replays/C-777-0-growth.jsonl"
    replay(path, panel("validation","example",10000,1,12)[0], Policy(model))
    result = explain(path, 3)
    assert result["ranking"][0]["action"] == result["action"]
    for item in result["ranking"]:
        assert item["q"] == pytest.approx(item["reward"]+item["discounted_future"])


def test_public_inputs_and_no_extra_features():
    obs, info = FallingBlocks(Settings("B")).reset(seed=10003)
    c = options(obs, info["action_mask"])
    assert c.inputs(False).shape[1] == 200 and c.inputs(True).shape[1] == 225
    for f in "ABCD":
        net = ValueNet({"afterstate": f})
        x = torch.from_numpy(c.inputs(f in "CD"))
        assert net(x).shape == (len(c.actions),)


def test_control_ties_and_skips_do_not_cross_reset():
    obs, info = FallingBlocks(Settings("B")).reset(seed=10003)
    legal = np.flatnonzero(representative_mask(obs, info["action_mask"]))
    rng = np.random.default_rng(19)
    assert Policy()(obs, info["action_mask"], rng) == np.random.default_rng(19).choice(legal)
    trace = np.zeros(8, TRACE)
    trace["max_score"][[1, 2, 7]] = 10
    boards = np.zeros((8, 28), np.uint8)
    boards[7, 2] = 1
    games = [dict(pieces=2), dict(pieces=6)]
    stats = behavior(games, trace, boards)
    assert stats["pass_clear5"] == .5 and stats["pass_remaining"] == 2.5


def test_factor_interaction_and_dqn_pairs():
    rows = [dict(factor=f,root=1,role="million",split="S",lines=v) for f,v in zip("ABCD",[1,2,3,6])]
    old = {(f,1,"million","S"): {"lines":"1.5"} for f in "AEG"}
    data = {r["factor"]:r["lines"] for r in comparisons(rows, ["lines"], old)}
    assert data["interaction"] == 2 and data["pieces_info"] == 3 and data["survival_bonus"] == 2
    assert data["AS-D minus DQN-E"] == 4.5


def test_realized_next_differs_from_predicted_tail(tmp_path):
    from falling_blocks.phase56_audit import check_links
    c = dict(short_config(), deduplicate=True, afterstate="C", reward_experiment=reward_spec("C"),
             capacity=48)
    train(c, tmp_path, 4, "cpu", [0, 9999], device_name="cpu", collector_processes=False)
    rows = load_recovery(tmp_path/"recovery")["replay"]["storage"].numpy()
    assert check_links(rows, 4, 0) >= 40
    # True s(t+1) includes the newly drawn tail, x(t) must not.
    assert (rows[:, 204] >= 2).all()
    assert not rows[:, -5].any() and not rows[:, -9].any()
    rows[4, -3] = 255
    with pytest.raises(AssertionError):
        check_links(rows, 4, 0)


def test_panels_are_disjoint_from_reserved_seeds():
    from falling_blocks.evaluation import jobs_for, read_protocol
    from falling_blocks.phase56 import ROOT
    protocol = read_protocol(ROOT/"configs/phase1.json")
    assert protocol["seeds"]["train"] == [0, 9999]
    assert protocol["seeds"]["validation"] == [10000, 10099]
    for split, count, cap in (("S", 200, 1000), ("L", 50, 10000)):
        jobs = list(jobs_for(protocol, split, "H-B1"))
        assert [job.seed for job in jobs] == list(range(20000, 20000+count))
        assert all(job.piece_limit == cap for job in jobs)
