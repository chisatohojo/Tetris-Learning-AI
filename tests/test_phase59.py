import numpy as np
import pytest

from falling_blocks.phase59 import STREAMS, MATCH, M
from falling_blocks.phase59_panels import collapse, curve, dominates, source
from falling_blocks.phase59_play import Gate, danger, features, safe
from falling_blocks.phase59_risk import outcomes
from falling_blocks.phase59_select import quantile, validation


def test_intervention_target_equal_weight_despite_different_exposures():
    rule = quantile([np.array([10]*9),np.array([20])],.6)
    assert rule["threshold"]==10
    assert rule["fraction"]==pytest.approx(.2)
    gate = Gate("R2",{"rules":{"R2":rule}},10000)
    assert gate.accept(11,0,0,0)
    assert not gate.accept(9,0,0,0)
    assert sum(gate.accept(10,0,0,0) for _ in range(100))==20
    with pytest.raises(ValueError):
        quantile([np.array([])],.5)


@pytest.mark.parametrize("tag",MATCH)
def test_matched_direction_and_ties(tag):
    gate = Gate(tag,{"rules":{tag:dict(threshold=4,fraction=.25)}},10000)
    data = [0]*4
    data[MATCH.index(tag)]=5
    assert gate.accept(*data)
    data[MATCH.index(tag)]=4
    assert sum(gate.accept(*data) for _ in range(12))==3


def test_random_streams_are_nested_and_reproducible():
    def draws(tag):
        gate = Gate(tag,{"target":.6},10000)
        return tuple(gate.accept(1,0,0,0) for _ in range(50))
    np.random.seed(4)
    a = {tag:draws(tag) for tag in STREAMS}
    np.random.seed(9)
    assert a=={tag:draws(tag) for tag in STREAMS} and len(set(a.values()))==3
    rows = [dict(root=r,mean=i+r) for i in range(3) for r in range(5)]
    assert collapse(rows,["root"],["mean"])==[dict(root=r,mean=r+1) for r in range(5)]


def test_combo_and_public_geometry():
    board = np.zeros((20,10),np.uint8)
    board[4,6]=7
    board[3,7]=3
    assert features(board)==(17,16,31)
    gate = Gate("H4",{"combo":10},10000)
    assert gate.accept(100,*features(board))
    assert gate.accept(10,0,0,0)
    assert not gate.accept(10.01,17,15,24)
    assert danger(18,1,1) and danger(1,16,0) and danger(0,0,25)
    assert safe(14,12,16) and not safe(15,12,0)


def test_censored_risk_and_recovery_window():
    x = np.zeros((110,7))
    x[9:109,0]=18
    event,hist = outcomes(x,False,110)
    assert event["first"]==10 and event["eligible"] and event["recovered"]
    assert hist["height"][0].sum()==10 and not hist["height"][1].any()
    event,hist = outcomes(x,True,110)
    assert not event["recovered"] and hist["height"][1].sum()==1
    assert hist["height"][1,-1]==1
    x[9,0]=0
    for term in (True,False):
        event,_ = outcomes(x,term,110)
        assert event["exposed"] and not event["eligible"] and event["recovered"] is None
    with pytest.raises(ValueError):
        outcomes(x,False,111)


def test_terminal_board_not_a_decision_and_danger_entries():
    x = np.zeros((15,7))
    x[[2,3,9,14],2] = 25
    event,hist = outcomes(x,True)
    assert event["entries"]==2 and event["dangerous"]==3 and event["recovered"]
    assert hist["holes"][1].sum()==14
    x[:] = 0
    x[-1,0]=20
    assert outcomes(x,True)[0]["exposed"]==0


def test_validation_scope_and_transfer():
    m = dict(factor="D",point=5*M,root=1)
    with pytest.raises(ValueError):
        validation("formal",m,"H1")
    with pytest.raises(ValueError):
        validation("validation",dict(m,factor="C"),"H2")
    assert source(m,"H4",dict(combo_tag="H4c"))==("validation","H4c")
    assert source(dict(m,factor="C"),"H4",{})==("transfer","H4")


def test_pareto_and_censoring():
    a = dict(pieces=1000,score_per_100=40,capped=1)
    b = dict(a,capped=0)
    assert not dominates(a,b)
    assert dominates(dict(a,pieces=1001),b)
    assert not dominates(dict(a,pieces=1001,score_per_100=39),b)
    assert list(curve([a,b],1000))[-1]==dict(lock=1000,at_risk=2,survival=.5)
