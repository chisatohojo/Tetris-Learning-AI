import numpy as np
import pytest

from falling_blocks.afterstate import options
from falling_blocks.baselines import choose_action
from falling_blocks.phase513 import unpack
from falling_blocks.phase513_play import (initial,advance,play,history,seek,identity,replay_steps,TRACE)
from falling_blocks.phase513_stats import (describe,streak,risk,units,statistics,balanced)
from falling_blocks.phase57_monitor import progress


@pytest.mark.parametrize("seed",[10000,10001])
def test_restarted_hb3_and_fast_candidates(tmp_path,seed):
    key = ("H",0)
    pause = tmp_path/"pause.request"
    pause.touch()
    assert play(tmp_path,key,seed,None,False,cap=230)["paused"]
    pause.unlink()
    completed = play(tmp_path,key,seed,None,False,cap=230)
    assert completed["count"]==230
    a = history(tmp_path)
    state = initial(key,seed)
    env,obs,info,rng = state
    for i,r in enumerate(a):
        if i==79:
            restored = seek(tmp_path,key,seed,i)
            assert identity(obs,info)==identity(*restored[1:3])
            assert restored[3].bit_generator.state==rng.bit_generator.state
        mask = info["action_mask"]
        reference = options(obs,mask)
        fast = options(obs,mask,vectorized=True)
        for k in vars(fast):
            np.testing.assert_array_equal(getattr(reference,k),getattr(fast,k))
        action = choose_action("H-B3",obs,mask,rng)
        assert action==r["frame"][0]
        obs,_,_,_,info = env.step(action)
    replay = replay_steps(initial(key,seed),a)
    assert identity(obs,info)==identity(*replay[1:3])
    assert rng.bit_generator.state==replay[3].bit_generator.state


def test_censoring_and_reentry():
    x = np.zeros((130,7))
    x[1:3,0]=18
    x[10,6]=16
    x[-1,2]=25
    stats,e = risk(x,False)
    assert (stats["entries"],stats["residence"],stats["unresolved"])==(3,4,1)
    assert [r["delay"] for r in e]==[2,1,None]
    assert stats["recovery"]==1 and stats["failure"]==0
    x[-2,2]=25
    stats,e = risk(x,True)
    assert e[-1]["result"]=="failure" and stats["failure"]==pytest.approx(1/3)
    assert risk(np.zeros((1,7)),True)[0]["recovery"] is None


def test_deadline_and_streak():
    x = np.zeros((101,7))
    x[:100,0]=19
    assert risk(x,False)[0]["delay"]==100
    assert risk(x[:100],False)[0]["unresolved"]==1
    x[-1,0]=16
    assert risk(x,False)[0]["failure"]==1
    assert streak([True,True,False,True,True])==(2,1)
    assert streak([False])==(0,None)


def test_clear_accounting():
    d = np.zeros(5,TRACE)
    d["frame"][:,2] = [0,1,2,3,4]
    d["possible"] = 4
    r = describe(d,np.zeros((5,7)))
    assert r["score"]==300 and r["lines"]==10 and r["skip"]==pytest.approx(.2)
    assert r["share4"]==.25 and r["contribution4"]==.4


def test_roots_and_survivors():
    rows = [dict(method=m,root=s,seed=e,pieces=v) for m,s,e,v in
            [("B",1,1,5),("B",1,2,15),("B",2,1,40),("H",0,1,1),("H",0,2,4)]]
    b,h = statistics(units(rows))
    assert b["n"]==2 and b["mean"]==25
    assert h["kind"]=="environment" and h["n"]==2 and h["mean"]==2.5
    block = [dict(method=r["method"],root=r["root"],seed=r["seed"],section=1,pieces=r["pieces"]) for r in rows]
    first = balanced(block,["section"])[0]
    assert first["pieces"]==25 and first["complete"]==0 and first["games"]==3


def test_corrected_rate_and_completion():
    bars = {"games":dict(count=100,actual=60,total=100,complete=True,elapsed=20,weight=20)}
    result = progress(dict(bars=bars),("games",))
    assert result["all"][0]==1 and result["games"][3]==3 and result["games"][-1]==0
