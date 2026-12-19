import pytest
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
    ("C",False,True,128), ("C",True,False,128), ("C",True,True,4)])
def test_restore(tmp_path,device,method,layout,graph,chunk):
    c = setup_model(method,layout,graph,chunk)
    def run(name, **kwargs):
        train(c,tmp_path/name,4,device,[0,9999],device_name=device,collector_processes=False,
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
