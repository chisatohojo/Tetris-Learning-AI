from contextlib import ExitStack
import numpy as np
import pytest
import torch

from falling_blocks.after_learning import Decoder, ValueLearner
from falling_blocks.afterstate import options
from falling_blocks.phase511_probe import start
from falling_blocks.phase56_evaluation import Policy
from falling_blocks.phase517 import choose
from falling_blocks.q_rewards import LINE_TOTALS, Journal, RECORD, line_lut
from falling_blocks.q_variant_training import train, load_recovery
from test_phase512 import setup_model
from test_q_study import equal_state


def config(m):
    return dict(setup_model("D",False),line_rewards=list(LINE_TOTALS[m]),batch_size=128)


def test_slope_audit_matches_autograd():
    from falling_blocks.phase517_audit import compare_errors
    base = torch.tensor([0.,.5,1.,2.,-2.,-2.,10.])
    other = torch.tensor([0.,.7,11.,32.,-1.,2.,170.])
    def gradient(target):
        pred = torch.zeros_like(target,requires_grad=True)
        torch.nn.functional.smooth_l1_loss(pred,target,reduction="sum").backward()
        return pred.grad
    row = compare_errors(base.numpy(),other.numpy())
    assert row["changed"]==6 and row["saturated"]==3
    assert row["derivative_changes"]==int((gradient(base)!=gradient(other)).sum())==2
    assert compare_errors(base.numpy(),base.numpy())["min_original"] is None


def test_selection():
    r = dict(point=5,pieces=990,reach=.95,points100=720,score=7140)
    other = dict(r,point=1,reach=.94,points100=999)
    assert choose([r,other,dict(r,point=4)])==dict(point=4,eligible=True)
    assert choose([other])==dict(point=1,eligible=False)


def test_shared_panels_and_auxiliary_roles():
    from falling_blocks.phase517 import KEYS,panel,M
    from falling_blocks.phase517_analysis import roles
    choices = {f"{m}-{s}":dict(point=M) for m,s in KEYS}
    keys = list(panel(choices))
    assert len(keys)==25 and len(set(keys))==25
    assert list(roles(keys[0],choices))==["final","selected","common"]
    assert sum(len(list(roles(k,choices))) for k in keys)==45


def test_validation_gate_and_denominators():
    from falling_blocks.phase517_play import curve_row,simulate
    games = [dict(short=dict(seed=i,pieces=10,score=40,lines=2),actions="00"*10)
             for i in range(10000,10100)]
    assert curve_row(10,games)["points100"]==pytest.approx(400)
    games[0]["short"]["seed"]=20000
    with pytest.raises(ValueError):
        curve_row(10,games)
    with pytest.raises(ValueError):
        simulate(None,20050,10000,None)
    with pytest.raises(ValueError):
        simulate(None,30000,1000,None)


def test_opportunity_and_real_points():
    from falling_blocks.phase517_play import strategy,TRACE
    from falling_blocks.phase517_analysis import rates
    d = np.zeros(25,TRACE)
    d["frame"][0,3:]=np.packbits(np.tile([0,1]+[0]*8,(20,1)))
    d["current"]=d["piece"]=2
    d["possible"][:3]=[2,3,4]
    d["frame"][2,2]=4
    row = strategy(d,True,20000)
    assert row["skip2"]==row["skip3"]==1 and row["skip4"]==0
    assert row["score"]==160 and row["points100"]==640
    result = rates([row|dict(split="L")])
    assert result["share4"]==result["points4"]==1
    assert result["capped"]==0 and result["height"]==.8


def test_a_unchanged_and_out_of_range_table_rejected():
    with pytest.raises(ValueError):
        line_lut((1,11,41,91,65))
    assert np.array_equal(line_lut(LINE_TOTALS["A"])[[0,10,40,90,160]],
                          1+10*np.arange(5)**2)


@pytest.mark.parametrize("m", "ABC")
def test_reward_file(tmp_path,m):
    points = np.array([0,10,40,90,160])
    totals = LINE_TOTALS[m]
    with ExitStack() as stack:
        journal = Journal(stack,tmp_path,dict(placements=0),config(m),5)
        stats = np.zeros((5,8))
        stats[:,5] = points+900
        x = journal.append(stats,points,np.array([0,0,0,0,1],bool),np.zeros(5,bool))
        np.testing.assert_array_equal(x,totals)
    f = np.fromfile(tmp_path/"rewards.bin",RECORD)
    np.testing.assert_array_equal(f["delta"],points)
    np.testing.assert_array_equal(f["score"],points+900)
    np.testing.assert_array_equal(f["total"],totals)
    assert (f["survival"]==1).all() and not f["shaping"].any()


def fixture():
    _,obs,info = start(10000,[])
    obs["current"] = np.array(2,np.uint8)
    obs["board"][-4:,:9]=3
    mask = np.zeros(80,np.int8)
    mask[:7]=1
    mask[10:20]=1
    return options(obs,mask)


@pytest.mark.parametrize("m","ABC")
def test_actor_target_checkpoint_and_graph(tmp_path,m):
    c = fixture()
    assert c.lines.max()==4
    packed = c.pack(np.zeros(222,np.uint8))[None]
    cfg = config(m)
    for device in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
        learner = ValueLearner(cfg,"DQN",.995,torch.device(device),device,(1,2,3))
        for net in (learner.online,learner.target):
            for param in net.parameters():
                param.data.zero_()
        f = tmp_path/"policy.pt"
        torch.save(dict(metadata=dict(config=cfg),online=learner.online.state_dict()),f)
        policy = Policy(f)
        q = policy.score(c)[-1]
        assert q.max()==LINE_TOTALS[m][-1]
        expected = line_lut(LINE_TOTALS[m])[c.score]
        np.testing.assert_array_equal(q,expected)
        x = torch.as_tensor(packed,device=device)
        with torch.no_grad():
            actual,_ = learner.decoder.scores(x,learner.online,.995)
        np.testing.assert_array_equal(actual[0,:len(q)].detach().cpu().numpy(),q)
        if m=="A":
            assert torch.equal(actual,Decoder("D",device).scores(x,learner.online,.995)[0])
        learner.exploration = np.random.default_rng(3)
        a = learner.actions(packed,np.ones((1,80),bool),1000000)
        assert a[0]==c.actions[q.argmax()]
        for end in (False,True):
            learner.replay.append(board=packed,next_board=packed,action=a,mask=np.ones((1,80),bool),
                reward=np.array([160]),training_reward=np.array([q.max()]),
                terminated=np.array([end]),truncated=np.array([not end]))
        storage = learner.replay.storage[:2]
        assert storage[0,-3]==160 and learner.targets(storage).tolist()==[float(q.max()),0.]
        learner.replay.count=1
        if device=="cuda":
            for _ in range(5):
                learner.update()
            assert learner.graph is not None
            torch.testing.assert_close(learner.diagnostic[0]+learner.diagnostic[1],
                                       torch.full_like(learner.diagnostic[0],q.max().item()))


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA unavailable"))])
@pytest.mark.parametrize("m","BC")
def test_resume(tmp_path,m,device):
    c = config(m)
    def run(name,**kwargs):
        train(c,tmp_path/name,8,device,[0,9999],device_name=device,collector_processes=False,
              retain_full_milestones=False,**kwargs)
        return load_recovery(tmp_path/name/"recovery")
    direct = run("direct")
    run("split",until=80)
    split = run("split")
    for k in ("online","target","replay","optimizer","exploration","sampler","updates","torch","cuda"):
        equal_state(direct[k],split[k])
    for a,b in zip(direct["lanes"],split["lanes"]):
        equal_state(a.state(),b.state())
    for file in ("rewards.bin","diagnostics.bin"):
        assert (tmp_path/"direct"/file).read_bytes()==(tmp_path/"split"/file).read_bytes()
