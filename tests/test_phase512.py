import pytest
import numpy as np
import torch

from falling_blocks.after_learning import value_network
from falling_blocks.q_learning import network_inputs
from falling_blocks.q_variant_training import train, load_recovery
from test_phase510 import config
from test_q_study import equal_state


def setup_model(method, layout=True, graph=True, chunk=128):
    c = config("B", 4)
    for k in ("after_td", "td_lanes"):
        del c[k]
    c.update(model=dict(architecture="mlp" if method in "AB" else "cnn",
                        board="raw" if method in "AC" else "binary", channels_last=layout),
             cuda_graph=graph, target_chunk=chunk)
    return c


@pytest.mark.parametrize("raw,binary,count", [("A","B",280065), ("C","D",280231)])
def test_representation(raw,binary,count):
    torch.manual_seed(1)
    a = value_network(setup_model(raw))
    torch.manual_seed(1)
    b = value_network(setup_model(binary))
    equal_state(a.state_dict(),b.state_dict())
    assert sum(p.numel() for p in a.parameters()) == count
    x = torch.randint(9,(3,68,225),dtype=torch.uint8)
    before = x.clone()
    changed = x.clone()
    changed[...,:200].masked_fill_(x[...,:200]!=0, 7)
    assert b(x).shape == (3,68)
    assert torch.equal(b(x),b(changed)) and not torch.equal(a(x),a(changed))
    assert torch.equal(x,before)
    binary_inputs = network_inputs(x,"binary")
    assert torch.equal(binary_inputs[...,:200],x[...,:200]!=0)
    assert torch.equal(binary_inputs[...,200:],x[...,200:].float()/8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA unavailable"))])
@pytest.mark.parametrize("method,layout,graph,chunk", [
    ("B",False,True,128), ("C",True,True,128), ("D",True,True,128),
    ("C",False,True,128), ("D",False,True,128), ("C",True,False,128), ("C",True,True,4)])
def test_restore(tmp_path,device,method,layout,graph,chunk):
    c = setup_model(method,layout,graph,chunk)
    if not layout:
        c["batch_size"] = 128
    def run(name, **kwargs):
        train(c,tmp_path/name,8,device,[0,9999],device_name=device,collector_processes=False,
              retain_full_milestones=False,**kwargs)
        return load_recovery(tmp_path/name/"recovery")
    direct = run("direct")
    run("split",until=80)
    resumed = run("split")
    assert resumed["updates"]==28 and resumed["replay"]["cursor"]==32
    for key in ("online","target","replay","optimizer","exploration","sampler","updates","torch","cuda"):
        equal_state(direct[key],resumed[key])
    for a,b in zip(direct["lanes"],resumed["lanes"]):
        equal_state(a.state(),b.state())
    for file in ("rewards.bin","diagnostics.bin"):
        assert (tmp_path/"direct"/file).read_bytes()==(tmp_path/"split"/file).read_bytes()


def test_rank_and_id_shift():
    from falling_blocks.phase512_repr import rank,cyclic
    x = torch.tensor([[0,2,3,8]*50+[8]*25],dtype=torch.uint8)
    y = cyclic(x)
    assert y[0,:4].tolist()==[0,3,4,2]
    assert torch.equal(y[:,200:],x[:,200:])
    assert rank(np.array([1,2,2]),np.array([11,5,3])).tolist()==[2,1,0]


def test_factorial_contrasts():
    from falling_blocks.phase512_analysis import effects
    assert effects(5,8,15,18)==(10,3,0)
    assert effects(5,8,15,24)==(13,6,6)


@pytest.mark.parametrize("method", list("BCD"))
def test_policy_roundtrip(tmp_path,method):
    from falling_blocks.phase56_evaluation import Policy
    from falling_blocks.phase511_probe import start
    from falling_blocks.afterstate import options
    from falling_blocks.after_learning import Decoder
    c = setup_model(method)
    net = value_network(c)
    file = tmp_path/"test.pt"
    torch.save(dict(metadata=dict(config=c),online=net.state_dict()),file)
    _,obs,info = start(10000,[])
    choices = options(obs,info["action_mask"])
    packed = choices.pack(np.zeros(222,np.uint8))
    q,ids = Decoder("D","cpu").scores(torch.from_numpy(packed[None,:]),net,.995)
    r,v,future,estimate = Policy(file).score(choices)
    n = len(r)
    np.testing.assert_array_equal(ids[0,:n],choices.actions)
    np.testing.assert_allclose(q[0,:n].detach(),estimate,atol=1e-6)
    assert torch.isneginf(q[0,n:]).all()
