import numpy as np
import pytest
import torch

from falling_blocks.after_cut import CutLearner, PROBE, cut_generator
from falling_blocks.after_td import WIDTH
from falling_blocks.q_variant_training import train,load_recovery
from test_phase510 import config,learner
from test_q_study import equal_state


@pytest.mark.parametrize("device", ["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA unavailable"))])
@pytest.mark.parametrize("method",["F","G"])
def test_cut_resume(tmp_path,device,method):
    c = dict(config("B",4),cut=method)
    def run(name,**kwargs):
        train(c,tmp_path/name,4,device,[0,9999],device_name=device,
              collector_processes=False,retain_full_milestones=False,**kwargs)
        return load_recovery(tmp_path/name/"recovery")
    direct = run("full")
    middle = run("split",until=80)
    assert any(middle["replay"]["pending"])
    resumed = run("split")
    for k in ("online","target","replay","optimizer","exploration","sampler","updates","torch","cuda"):
        equal_state(direct[k],resumed[k])
    equal_state(direct["counters"]["cut_rng"],resumed["counters"]["cut_rng"])
    for name in ("rewards.bin","diagnostics.bin","cut.bin","probes.bin"):
        assert (tmp_path/"full"/name).read_bytes()==(tmp_path/"split"/name).read_bytes()
    flags = np.fromfile(tmp_path/"split/cut.bin",np.uint8)
    assert len(flags)==160 and len(np.fromfile(tmp_path/"split/probes.bin",PROBE))==80
    expected = flags&1 if method=="F" else cut_generator(c["seed"]).random(160)<[
        1-.95*min(i/80,1) for i in range(160)]
    np.testing.assert_array_equal(flags>>1,expected)


@pytest.mark.parametrize("cut", [1,2,3])
@pytest.mark.parametrize("terminal",[True,False])
def test_admission_and_bootstrap_before_cut(cut,terminal):
    agent = learner("B")
    replay = agent.replay
    for i,r in enumerate([40,10,0]):
        done = terminal and i==2
        board = np.full((1,WIDTH),i+1,np.uint8)
        replay.append(board=board,next_board=board+1,action=np.array([0]),reward=np.array([r]),
                      mask=np.array([[not done]]),terminated=np.array([done]),
                      truncated=np.array([i==2 and not done]),training_reward=np.array([r+1]),
                      cuts=[i==0 or i==cut],lane_offset=0)
        if i<2:
            assert replay.count==0
    rows = replay.storage[:3]
    assert rows[0,0]==cut+1 and rows[0,-6]==cut-1 and rows[0,-3]==40
    assert rows[0,-5]==(terminal and cut==3)
    agent.decoder.scores=lambda b,*_: (b[:,:1].float()*10,None)
    y = agent.targets(rows)
    expected = [20,11+.995*30,11+.995+.995**2*(0 if terminal else 40)]
    assert float(y[0])==pytest.approx(expected[cut-1])
    assert float(y[2])==(0 if terminal else 40)


def test_flag_overrides_greedy_coincidence():
    c = dict(config("B",2),cut="F",epsilon_start=1.,epsilon_end=1.)
    a = CutLearner(c,"DQN",.995,torch.device("cpu"),"cpu",(1,2,3))
    mask = np.array([[True,False]]*2)
    a.decoder.scores=lambda *args:(torch.ones((2,1)),torch.zeros((2,1),dtype=torch.long))
    ids = a.actions(np.zeros((2,WIDTH),np.uint8),mask,6)
    assert not ids.any() and a.cuts.all()
    assert not np.frombuffer(a.probes,PROBE)["greedy"].any()


def test_unrelated_rng_and_same_epsilon_actions(tmp_path):
    traces = []
    for method in ("B","F","G"):
        c = dict(config("B",4),learning_starts=160)
        if method!="B":
            c["cut"]=method
        train(c,tmp_path/method,4,"cpu",[0,9999],device_name="cpu",collector_processes=False)
        state = load_recovery(tmp_path/method/"recovery")
        traces.append(state)
    for state in traces[1:]:
        for k in ("exploration","sampler","online"):
            equal_state(traces[0][k],state[k])
        for a,b in zip(traces[0]["lanes"],state["lanes"]):
            equal_state(a.state(),b.state())
        np.testing.assert_array_equal(traces[0]["replay"]["storage"][:,-4:],state["replay"]["storage"][:,-4:])
    f,g = (np.fromfile(tmp_path/m/"cut.bin",np.uint8) for m in "FG")
    assert np.array_equal(f&1,g&1) and not np.array_equal(f>>1,g>>1)


def test_recovered_draws_match_ring_and_terminal_history(tmp_path):
    from falling_blocks.phase511_audit import timeline,origins
    from falling_blocks.phase510_audit import check_ring
    from falling_blocks.q_rewards import RECORD
    from falling_blocks.q_training import seeds_for
    c = dict(config("B",4),cut="G")
    train(c,tmp_path,4,"cpu",[0,9999],device_name="cpu",collector_processes=False)
    state = load_recovery(tmp_path/"recovery")
    flags = np.fromfile(tmp_path/"cut.bin",np.uint8)
    rewards = np.fromfile(tmp_path/"rewards.bin",RECORD)
    ready,last,k,mixed = timeline(rewards,3,flags,4)
    assert (ready>=last).all() and (mixed<=k).all()
    assert (last%4==np.arange(160)%4).all()
    check_ring(rewards,state["replay"]["storage"].numpy(),3,4,flags>=2)
    rng = np.random.default_rng(seeds_for(c,"DQN-C",4)[2])
    idx = origins(ready,c,rng)
    assert rng.bit_generator.state==state["sampler"]
    np.testing.assert_array_equal(rewards["terminal"][idx],
        np.fromfile(tmp_path/"diagnostics.bin",np.float32).reshape(-1,3,8)[:,2])


def test_probe_sample_excludes_reserved_seeds():
    from falling_blocks.phase511_probe import start
    with pytest.raises(ValueError):
        start(30000,[])
