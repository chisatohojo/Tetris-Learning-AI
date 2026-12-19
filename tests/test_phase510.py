import numpy as np
import pytest
import torch

from falling_blocks.after_learning import reward_spec
from falling_blocks.after_td import TDLearner, WIDTH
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


def test_ring_schedule_and_no_cross_lane(tmp_path):
    from falling_blocks.phase510_audit import check_ring
    from falling_blocks.q_rewards import RECORD
    cfg = config("D",4)
    result = train(cfg,tmp_path,4,"cpu",[0,9999],device_name="cpu",collector_processes=False)
    data = load_recovery(tmp_path/"recovery")["replay"]["storage"].numpy()
    rewards = np.fromfile(tmp_path/"rewards.bin",RECORD)
    _,cuts = check_ring(rewards,data,10,4)
    assert cuts==sum(result["flush"]["truncated"])
    data[0,-3] += 1
    with pytest.raises(AssertionError):
        check_ring(rewards,data,10,4)


def test_gap_audit_and_reserved_seeds():
    from falling_blocks.phase58_play import play
    from falling_blocks.phase510_play import record
    from falling_blocks.phase56_evaluation import Policy
    from falling_blocks.after_learning import ValueNet
    net = Policy()
    net.extended,net.alpha,net.net = True,1.,ValueNet({"afterstate":"D"})
    with pytest.raises(ValueError):
        play(net,"P4",30000,1)
    for tag in ("P0","P4"):
        gaps = []
        trace,end,t = play(net,tag,10000,100,gaps=gaps)
        r = record(trace,end,10000,t)
        assert len(gaps)==r["skips"]+r["interventions"]
        assert r["interventions"]==sum(g<=20 and tag=="P4" for _,g in gaps)


def test_common_action_pair_is_fixed_across_networks():
    from falling_blocks.phase510_branches import pair, reset, fingerprint, decision, contrasts
    from falling_blocks.phase56_evaluation import Policy
    from falling_blocks.phase57_branches import HORIZONS
    net = Policy()
    net.alpha=1
    net.net = object()
    def score(c):
        q = -c.score.astype(float)
        return c.score+1,(2*q-1)/.995,2*q-1,q
    net.score = score
    for seed in range(10000,10100):
        env,obs,info = reset(seed)
        actions = bytearray()
        for i in range(100):
            c,g,q,v,future = decision(net,obs,info["action_mask"])
            actions.append(int(c.actions[g]))
            if not c.score[g] and c.score.any():
                item = dict(seed=seed,index=i,digest=fingerprint(obs,info))
                game = dict(actions=actions.hex())
                own = pair(net,item,game)
                net.score = lambda c:(c.score+1,c.score*0.,c.score*0.,c.score.astype(float)+1)
                shared = pair(net,item,game,own)
                assert all(own[k]["actions"][:2]==shared[k]["actions"][:2] for k in "AB")
                assert next(contrasts(own))["q"]>0>next(contrasts(shared))["q"]
                assert tuple(d["horizon"] for d in contrasts(shared))==HORIZONS
                return
            obs,_,end,_,info = env.step(actions[-1])
            if end:
                break
    pytest.fail("No test opportunity")


def test_game_then_root_weighting():
    from falling_blocks.phase510_analysis import reduce_rows
    source = [dict(seed=s,root=0,q=q) for s,q in [(1,1.),(1,3.),(2,8.)]]
    games = list(reduce_rows(source,["root","seed"],["q"]))
    assert next(reduce_rows(games,["root"],["q"]))["q"]==5
