from copy import deepcopy

import numpy as np
import pytest
import torch

from falling_blocks.after_learning import reward_spec
from falling_blocks.q_variant_training import train, load_recovery, extend_replay
from test_q_learning import short_config
from test_q_study import equal_state


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("factor", ["C", "D"])
def test_full_extension(tmp_path, device, factor):
    c = dict(short_config(), afterstate=factor, deduplicate=True, reward_experiment=reward_spec(factor),
             epsilon_decay=32, pieces=80, checkpoints=[0, 80])
    def run(name, config, **kw):
        train(config, tmp_path/name, 4, device, [0, 9999], device_name=device,
              collector_processes=False, retain_full_milestones=False, **kw)
        return load_recovery(tmp_path/name/"recovery")

    start = run("base", c)
    source = tmp_path/"base/recovery/0000080.pt"
    old = source.read_bytes()
    full = dict(c, pieces=160, checkpoints=[0, 80, 160])
    extended = dict(full, checkpoints=[80, 160])
    direct = run("full", full)
    run("continued", extended, source=source, until=120)
    resumed = run("continued", extended, source=source)
    assert old == source.read_bytes()
    for key in ("online", "target", "replay", "optimizer", "exploration", "sampler", "updates", "torch", "cuda"):
        equal_state(direct[key], resumed[key])
    for a,b in zip(direct["lanes"], resumed["lanes"]):
        equal_state(a.state(), b.state())
        equal_state(a.rng.bit_generator.state, b.rng.bit_generator.state)
        equal_state(a.env.engine.randomizer.rng.bit_generator.state, b.env.engine.randomizer.rng.bit_generator.state)
    for k in ("diagnostic_batches", "placements", "rewarded", "potentials", "events", "last_logged_updates"):
        equal_state(direct["counters"][k], resumed["counters"][k])
    for file in ("rewards.bin","diagnostics.bin"):
        tail = (tmp_path/"continued"/file).read_bytes()
        assert (tmp_path/"full"/file).read_bytes().endswith(tail)
    invalid = deepcopy(resumed["metadata"])
    invalid["config"]["epsilon_end"] = .2
    with pytest.raises(ValueError):
        extend_replay(start, start["metadata"], invalid)
    original = start["replay"]["storage"]
    terminal = original[:, -2].clone()
    extend_replay(start, start["metadata"], resumed["metadata"])
    assert torch.equal(terminal, original[:, -2]) and not original[:, -1].any()


def test_intervention_forks_and_return():
    from falling_blocks.phase57_branches import reset, forks, extract, compare, rollout
    from falling_blocks.phase57_evaluation import episode
    from falling_blocks.phase56_evaluation import Policy
    from falling_blocks.after_learning import ValueNet
    env,obs,info = reset(10000)
    a,b = forks(env)
    assert a.engine.queue is not b.engine.queue
    assert a.engine.randomizer.rng is not b.engine.randomizer.rng
    assert [a.engine.queue.get_next_tetromino() for _ in range(70)] == [
        b.engine.queue.get_next_tetromino() for _ in range(70)]
    torch.set_num_threads(1)
    policy = Policy()
    policy.extended = True
    policy.net = ValueNet({"afterstate":"C"})
    # Fixed public policy for exercising the skip sampler, no private features.
    def score(c):
        values = -2*c.score.astype(float)
        return c.score, values/.995, values, c.score+values
    policy.score = score
    games = {}
    for seed in range(10000,10100):
        data,done = episode(policy,seed,1000)
        passes = np.flatnonzero(data["possible"] & (data["frame"][:,2]==0)).tolist()
        if passes:
            games[seed] = dict(actions=data["frame"][:,0].tobytes().hex(),passes=passes,follow="")
        if len(games)>=3:
            break
    samples = extract(games,3)
    assert samples == extract(games,3) and len(samples)>0
    assert len({r["digest"] for r in samples}) == len(samples)
    sample = samples[0]
    game = games[sample["seed"]]
    result = compare(policy,sample,game)
    assert result["A"]["actions"] == game["actions"][2*sample["index"]:]
    assert result["B"]["actions"][:2] != result["A"]["actions"][:2]
    assert result["B"]["results"][0]["score"]>=10
    assert result["A"]["results"][-1]["top_out"] == 1
    assert result["A"]["results"][-1]["score"] == 0
    with pytest.raises(ValueError):
        reset(20000)
    with pytest.raises(ValueError):
        episode(policy,30000,5)


def test_validation_roles_and_monitor():
    from falling_blocks.phase57 import MAJOR,M,POINTS,STAGES
    from falling_blocks.phase57_evaluation import rank
    from falling_blocks.phase57_monitor import progress
    rows = [dict(point=p,panel="extended",pieces=40,lines=2,score=20) for p in MAJOR]
    assert rank(rows,True)=={"long":M}
    rows[-1]["pieces"]=41
    assert rank(rows,True)=={"long":5*M}
    rows[0]["panel"]="L"
    with pytest.raises(ValueError):
        rank(rows,True)
    assert len(POINTS)==17
    bars = {k:dict(total=1,weight=10,elapsed=10,count=int(k=="training"),complete=k=="training")
            for k in STAGES}
    assert progress(dict(bars=bars))["all"][0] == pytest.approx(1/6)


def test_efficiency_and_censoring():
    from falling_blocks.phase57_evaluation import LOCK,summarize_game
    from falling_blocks.phase57_analysis import metrics
    data = np.zeros(1000,LOCK)
    data["frame"][4,2]=1
    data["possible"][4]=True
    games = [summarize_game(data,False,20000),summarize_game(data[:10],True,20001)]
    value = metrics(games,1000)
    assert value["lines_per_100"]==5.05 and value["lines_pooled"]==pytest.approx(200/1010)
    assert value["reach_1000"]==.5 and value["reach_2000"] is None and value["capped"]==.5


def test_short_long_audit_at_boundary():
    from falling_blocks.phase57_verify import check_panel, same_prefix
    short = dict(seed=20000, pieces=1000, score=100, lines=10, capped=1, top_out=0)
    check_panel([short], 20000, 1, 1000)
    same_prefix([short], [short | dict(pieces=1001, capped=0, top_out=1)])
    with pytest.raises(ValueError):
        same_prefix([short], [short | dict(capped=0, top_out=1)])
    with pytest.raises(ValueError):
        check_panel([short | dict(pieces=999)], 20000, 1, 1000)


def test_intervention_original_trace_and_horizon_audit():
    from falling_blocks.phase57_verify import check_trace
    from falling_blocks.phase57_branches import HORIZONS
    results = [dict(horizon=h, pieces=min(h, 10), reach=int(h <= 10)) for h in HORIZONS]
    sample = dict(index=1, A=dict(actions="02"*10, results=results),
                  B=dict(actions="03"*10, results=results))
    check_trace(sample, bytes([7, 2, 2]))
    with pytest.raises(ValueError):
        check_trace(sample, bytes([7, 2, 3]))
    results[1]["reach"] = 0
    with pytest.raises(ValueError):
        check_trace(sample, bytes([7, 2, 2]))
