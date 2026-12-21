"""Contract tests use validation seeds and small synthetic histories, no model files."""
import numpy as np
import pytest

from falling_blocks.phase513_play import initial,advance,TRACE as LOCK
from falling_blocks.phase514_replay import compare
from falling_blocks.phase515_sample import heights
from falling_blocks.phase516 import jobs,ROOTS,guests,LENGTHS
from falling_blocks.phase516_play import TRACE,clone,rollout,strata,stratified,switches
from falling_blocks.phase516_history import auc,pairs,well_age,deep_wells
from falling_blocks.phase516_spin import pockets
from falling_blocks.phase516_tables import balance,stats
from falling_blocks.phase516_analysis import endpoints,marginal,collapse,differences


def test_cohort_and_directions():
    assert len(jobs())==25 and {j[1] for j in jobs()}==set(range(20000,20005))
    assert sum(len(guests(s)) for s in ROOTS)==8
    assert all(s in guests(m) for s in ROOTS for m in guests(s))
    assert LENGTHS==(1,3,5,10,20)


def test_prospective_without_replacement():
    w = np.tile([0,2,0,3,4],200000)
    possible = np.tile([0,1,2,2,3],200000)
    result = list(stratified(strata(w,possible),[55],np.random.default_rng(7)))
    assert len(set(i for _,_,i in result))==100
    assert all(30<=i<=999500 for _,_,i in result)
    assert all(strata(w[:5],possible[:5])[label][i%5] for label,_,i in result)
    assert ("A",0,55) in result


def test_rng_and_restore_follow_factual_actions():
    state = initial(("D",1),10000)
    other = clone(state)
    assert state[0].engine.randomizer is not other[0].engine.randomizer
    a = np.empty(10,LOCK)
    for row in a:
        action = int(np.flatnonzero(other[2]["action_mask"])[-1 if other[2]["placed"]%2 else 0])
        obs,_,_,_,info = other[0].step(action)
        other = other[0],obs,info,None
        row["frame"][0] = action
    full,end = rollout(state,None,False,factual=a["frame"][:,0].tobytes(),n=10)
    first,mid = rollout(state,None,False,prefix=full["action"][:3].tobytes(),n=3)
    rest,end2 = rollout(mid,None,False,prefix=full["action"][3:].tobytes(),n=7)
    np.testing.assert_array_equal(full,np.r_[first,rest])
    compare(other,end)
    compare(end,end2)
    assert state[2]["placed"]==0


def test_shared_prefix_only(monkeypatch):
    own = np.zeros(500,TRACE)
    guest = own.copy()
    guest["action"][[2,9]]=7
    def runner(state,net,fast,prefix):
        out = own.copy()
        out[:len(prefix)] = guest[:len(prefix)]
        return out,None
    monkeypatch.setattr("falling_blocks.phase516_play.rollout",runner)
    d = switches(None,None,None,own,guest)
    assert d["routes"]=={1:0,3:3,5:3,10:10,20:10}
    assert sorted(d["extra"])==[3,10]


def test_rank_auc_ties_and_missing():
    assert auc(np.array([1,2,2,4]),np.array([False,False,True,True]))==.875
    assert auc(np.zeros(2,int),np.ones(2,bool)) is None


def test_two_row_ids_against_live_candidates():
    state = initial(("H",0),10001)
    checks = 0
    for _ in range(300):
        _,obs,_,_ = state
        state,detail = advance(state,None)
        c = detail[0]
        if c.lines.max()!=2:
            continue
        h,_ = heights(obs["board"])
        bits = pairs(obs["board"][None]!=0,h[None],np.array([[int(obs["current"]),
                   int(obs["hold"].max() or obs["next"][0])]]))
        target = 0
        for mask in c.full[c.lines==2]:
            a,b = np.flatnonzero(mask)
            target |= 1<<int(3*a+b-a-1)
        assert int(bits[0])==target
        checks += 1
    assert checks>0


def test_deep_entry_and_censor():
    w = np.zeros((50,10),int)
    w[:3,1]=4
    w[10:,0]=5
    w[-5:,3]=4
    assert list(well_age(w)[:4])==[1,2,3,0]
    d = np.zeros(50,LOCK)
    d["frame"][3,1:3]=[1,4]
    after = np.ones(50,int)
    rows = deep_wells(w,after,d["frame"][:,2],d,np.zeros(50,int),np.zeros((50,4),int))
    totals = {r["column"]:r for r in rows if r["access"]==0}
    assert set(totals)=={1,2}
    assert totals[2]["success_wait"]==3 and totals[1]["timeout"]==1
    assert totals[2]["holes_before"]==0


def test_terminal_windows_and_wells():
    data = np.zeros(3,TRACE)
    data["lines"]=[1,4,0]
    data["h"][0,1]=4
    data["end"][-1]=True
    a,b = endpoints(data,[0,4]+[0]*8,(2,5),1)
    assert a["age"]==1 and a["first"]==2 and a["at_origin"]==1
    assert b["score"]==170 and b["prefix"]==10 and b["post"]==160
    assert a["alive"] and not b["alive"] and b["locks"]==3 and b["n4"]==1
    assert b["block100"]==0
    data["end"][-1]=False
    with pytest.raises(ValueError):
        list(endpoints(data,[0]*10,(5,)))


def test_balanced_matching():
    rows = [dict(root=1,seed=2,goal=3,height=h,possible=2,success=s,n=n,depth=3,holes=x,
                 current_L=0,hold_I=0,next_I=0,skip_two=0)
            for h,s,n,x in [(2,0,3,0),(2,1,2,1),(3,0,1,3),(3,1,10,4),(4,1,8,6)]]
    a,b = balance(rows)
    assert a["matched"]==b["matched"]==3 and a["holes"]==1 and b["holes"]==2


def test_pair_signs_and_effects():
    x = stats([1,2,3,None])
    assert x["missing"]==1 and x["sd"]==1 and x["median"]==2
    assert differences({"a":4},{"a":7},["a"])==dict(diff_a=-3)
    r = next(collapse([dict(x=i) for i in (1,0,-1,None)],(),["x"]))
    assert r["positive"]==r["negative"]==r["ties"]==r["missing"]==1
    from falling_blocks.phase516_analysis import MAIN
    matrix = [dict(source=s,receiver=m,horizon=20,**dict.fromkeys(MAIN,i+2*j))
              for i,s in enumerate(ROOTS) for j,m in enumerate(ROOTS)]
    assert all(r["interaction"]==0 for r in marginal(matrix))


def test_three_corner_shape_and_inaccessible_pocket():
    board = np.zeros((3,20,10),np.uint8)
    board[1:,-1,[3,5]]=1
    board[1:,-3,3]=1
    board[2,-4,4]=1
    count,drop = pockets(board)
    assert count[0]==0 and count[1]>0 and drop[1]>0 and count[2]>drop[2]


def test_hole_exposure_excludes_current_clear_and_censored_run():
    from falling_blocks.phase516_holes import describe
    w = np.zeros((24,10),int)
    w[20,0]=4
    holes = np.zeros(24,int)
    holes[0:2]=1
    holes[20:]=2
    lines = np.zeros(24,int)
    lines[20]=4
    row = describe(holes,w,lines)
    assert row["duration"]==2 and row["censored"]==1
    assert row["share_near4"]==.2 and row["share_deep"]==.2
    assert row["outside_both"]==2
