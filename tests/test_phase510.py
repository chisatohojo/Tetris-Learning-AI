import numpy as np
import pytest
import torch

from falling_blocks.after_learning import reward_spec
from falling_blocks.after_td import HistoryReplay, TDLearner, WIDTH
from falling_blocks.q_variant_training import train, load_recovery
from test_q_learning import short_config
from test_q_study import equal_state


def config(method, lanes):
    return dict(short_config(), afterstate="D", after_td=method, td_lanes=lanes,
                deduplicate=True, reward_experiment=reward_spec("D"),
                epsilon_decay=80, pieces=160, checkpoints=[0,80,160],
                learning_starts=48, capacity=128, cuda_graph=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("method", list("BCDE"))
def test_td_resume(tmp_path, device, method):
    c = config(method,4)
    def run(name, **kwargs):
        train(c,tmp_path/name,4,device,[0,9999],device_name=device,
              collector_processes=False,retain_full_milestones=False,**kwargs)
        return load_recovery(tmp_path/name/"recovery")
    direct = run("direct")
    middle = run("split",until=80)
    if method!="E":
        assert any(middle["replay"]["pending"])
    resumed = run("split")
    assert resumed["updates"]==28 and resumed["replay"]["cursor"]==32
    for key in ("online","target","replay","optimizer","exploration","sampler","updates","torch","cuda"):
        equal_state(direct[key],resumed[key])
    for a,b in zip(direct["lanes"],resumed["lanes"]):
        equal_state(a.state(),b.state())
    for file in ("rewards.bin","diagnostics.bin"):
        assert (tmp_path/"direct"/file).read_bytes()==(tmp_path/"split"/file).read_bytes()


def learner(method):
    return TDLearner(config(method,2),"DQN",.995,torch.device("cpu"),"cpu",(1,2,3))


def test_lane_delays_flush_and_live_bootstrap():
    agent = learner("B")
    replay = agent.replay
    def insert(lane,value,delta,end=False,cut=False):
        row = np.full((1,WIDTH),value,np.uint8)
        replay.append(board=row,next_board=row+1,mask=np.ones((1,80),bool),
                      action=np.array([0]),reward=np.array([delta]),terminated=np.array([end]),
                      truncated=np.array([cut]),training_reward=np.array([delta+1]),lane_offset=lane)
    insert(0,1,160)
    insert(1,2,40)
    insert(0,3,10)
    assert replay.count==0
    insert(1,4,90,end=True)
    insert(0,5,40)
    insert(0,6,0,cut=True)
    assert replay.audit(6)==dict(full=[0,0,1],terminal=[1,1,0],truncated=[1,1,1])
    batch = replay.storage[:6]
    assert agent.selected_input(batch)[:,0].tolist()==[3,5,2,4,6,7]
    assert batch[:,0].tolist()==[5,5,6,7,7,7]
    agent.decoder.scores=lambda b,*_: (torch.full((len(b),1),20.),None)
    g = .995
    np.testing.assert_allclose(agent.targets(batch),[91,0,11+g*41+g*g*20,
                               41+g+g*g*20,1+g*20,20],rtol=1e-6)


def test_double_uses_online_selection_and_terminal_mask():
    agent = learner("E")
    x = torch.tensor([[[9.,1.],[0.,90.],[99.,99.]]]*3)
    flags = torch.tensor([[1,2,3],[129,2,3],[1,2,3]])
    agent.decoder.expand=lambda _: (x,torch.tensor([[1.,2.,1.],[11.,2.,1.],[1.,2.,1.]]),
                                    flags,torch.tensor([[True,True,False]]*3))
    agent.online=lambda x:x[...,0]
    agent.target=lambda x:x[...,1]
    batch = torch.zeros((3,4),dtype=torch.uint8)
    batch[2,-2]=1
    np.testing.assert_allclose(agent.targets(batch),[1+.995,11,0])
