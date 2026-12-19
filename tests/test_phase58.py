from types import SimpleNamespace

import numpy as np
import pytest

from falling_blocks.phase58 import M, THRESHOLDS
from falling_blocks.phase58_play import TRACE, choose, partitions, record
from falling_blocks.phase58_audit import aggregate, replay_branch
from falling_blocks.phase58_analysis import values
from falling_blocks.phase58_selection import select
from falling_blocks.phase58_errors import band


@pytest.mark.parametrize("policy,gap",THRESHOLDS.items())
def test_threshold_inclusive_max_lines_then_value_then_id(policy,gap):
    c = SimpleNamespace(codes=np.array([0,1,2,2,2]),score=np.array([0,10,40,40,40]))
    future = np.array([gap+50,35,0,10,10],float)
    q = future+c.score
    assert choose(policy,c,0,q,future)==3
    assert choose("P0",c,0,q,future)==0
    q[0]+=1e-4
    assert choose(policy,c,0,q,future)==0
    assert choose("P1",c,0,q,future)==3
    assert band(gap)!=band(gap+.0001)


def test_already_clearing_and_no_opportunity():
    for codes,g in [([0,1,2],1),([0,0,0],0)]:
        c = SimpleNamespace(codes=np.array(codes))
        for key in ("P1",*THRESHOLDS):
            assert choose(key,c,g,None,None)==g


def test_cap_and_skip_denominators():
    data = np.zeros(1000,TRACE)
    data["possible"][:10]=True
    data["frame"][:7,2]=1
    data["changed"][:2]=True
    row = record(data,False,20000,1.)
    v = values([row],1000)
    assert v["intervention_rate"]==.4 and v["skip_rate"]==.3
    assert v["reach_1000"]==v["capped"]==1 and v["reach_2000"] is None
    assert record(data,True,20000,1.)["capped"]==0


def test_validation_only_one_global_threshold():
    roots = list(range(5))
    grid = {p:[dict(root=s,factor="D",point=5*M,policy=p,split="long",n=50,
                    pieces=1000,lines=3,score=30) for s in roots] for p in THRESHOLDS}
    assert select(grid,roots)["policy"]=="P2"
    grid["P4"][0]["score"]+=10
    assert select(grid,roots)["policy"]=="P4"
    grid["P5"][3]["lines"]+=1
    assert select(grid,roots)["policy"]=="P5"
    grid["P6"][1]["pieces"]+=1
    assert select(grid,roots)["policy"]=="P6"
    grid["P6"][1]["split"]="L"
    with pytest.raises(ValueError):
        select(grid,roots)
    for s in (20000,30000,9999):
        with pytest.raises(ValueError):
            partitions("validation",s)
    with pytest.raises(ValueError):
        partitions("formal",30199)
    assert partitions("formal",20049)==[("S",1000),("L",10000)]
    assert partitions("validation",10050)==[("short",1000)]


def test_audit_weights_games_equally():
    source = [dict(game=g,root=0,q=v) for g,v in [(0,1),(0,3),(1,10)]]
    games = aggregate(source,("root","game"),("q",))
    assert next(aggregate(games,("root",),("q",)))["q"]==6


def test_true_terminal_excludes_raw_prediction_and_preserves_immediate_bonus():
    class LastLock:
        def step(self,action):
            return {"board":np.zeros((20,10))},10,True,False,{"lines_cleared":1}
    from falling_blocks.phase57_branches import rollout
    result = rollout(LastLock(),SimpleNamespace(alpha=1),3,(11,0))
    assert replay_branch(LastLock(),result,3,True,10,1,900,11)==0
    with pytest.raises(ValueError):
        replay_branch(LastLock(),result,3,False,10,1,900,11)
    result["results"][1]["realized_v"]=900
    with pytest.raises(ValueError):
        replay_branch(LastLock(),result,3,True,10,1,900,11)


def test_short_game_p0_action_parity_and_replay(tmp_path):
    from falling_blocks.phase56_evaluation import Policy
    from falling_blocks.phase57_evaluation import episode
    from falling_blocks.phase58_play import play
    from falling_blocks.phase58_clips import inspect
    from falling_blocks.phase57_branches import reset
    policy = Policy()
    trace,terminal,_ = play(policy,"P0",10001,100)
    reference,done = episode(policy,10001,100)
    np.testing.assert_array_equal(trace["frame"],reference["frame"])
    assert done==terminal and not trace["changed"].any()
    _,obs,info = reset(10001)
    assert inspect(policy,"P0",obs,info["action_mask"])["action"]==trace["frame"][0,0]
    pause = tmp_path/"pause.request"
    pause.touch()
    assert play(policy,"P1",10001,100,pause) is None


def test_index_for_dual_role_checkpoint(tmp_path,monkeypatch):
    from falling_blocks import phase58_clips as clips
    info = dict(factor="D",root=1,point=5*M,roles=["final","selected"],
                seed=10001,step=1,delta_score=0)
    monkeypatch.setattr(clips,"choose_examples",lambda spec,key: [("multi",info)])
    monkeypatch.setattr(clips,"path_for",lambda stage,m: tmp_path)
    monkeypatch.setattr(clips,"load",lambda path: [dict(actions="00" if path.name.startswith("P0") else "01")])
    monkeypatch.setattr(clips,"explain",lambda path,step: dict(action=int(not path.stem.endswith("P0")),
                        board=[],ranking=[],gap=1))
    index = clips.generate(tmp_path,{}, "P4")
    assert len(index)==4 and all(item["roles"]=="final+selected" for item in index)
