"""Diagnostics on the shared validation panel. No perturbation enters a game."""
from itertools import combinations

import numpy as np
import torch
from torch import nn

from . import phase512 as study
from .after_learning import value_network
from .afterstate import options
from .experiment import write_csv
from .phase510_audit import distribution
from .phase510_play import model
from .phase511_probe import start
from .phase512 import METHODS, M, configuration, directory, load
from .phase5_analysis import grouped
from .phase5_plots import canvas, write
from .q_training import seeds_for


def panel():
    reference = load(directory("validation",("A",726215))/f"{M}.json")
    for i,row in enumerate(reference):
        actions = bytes.fromhex(row["actions"])
        _,obs,info = start(10000+i,actions[:10])
        c = options(obs,info["action_mask"])
        yield c,np.flatnonzero(c.actions==actions[10]).item()


def rank(q,actions):
    return np.lexsort((actions,-q)).argsort()


def cyclic(x):
    y = x.clone()
    board = y[:,:200]
    board.copy_(torch.where(board==0,0,2+(board-1)%7))
    return y


def activations(net,x,meta,maps):
    rows,handles = [],[]
    def record(name):
        def observe(module,args,out):
            a = out.numpy()
            relu = isinstance(module,nn.ReLU)
            rows.append(meta|dict(layer=name,kind=type(module).__name__,
                      zero=float((a==0).mean()) if relu else None,
                      silent=float((a==0).all(0).mean()) if relu else None,
                      sd=float(a.std()),**distribution(a.ravel())))
            if relu and a.ndim==4:
                maps[name] = a[0].copy()
        return observe
    for name,module in net.named_modules():
        if isinstance(module,(nn.Linear,nn.Conv2d,nn.ReLU)):
            handles.append(module.register_forward_hook(record(name)))
    try:
        net(x)
    finally:
        for h in handles:
            h.remove()
    return rows


def sensitivity(net,x):
    baseline = net(x)
    change = (net(cyclic(x))-baseline).abs().numpy()
    flip = []
    for i in range(200):
        y = x.clone()
        y[:,i] = 2*(x[:,i]==0)
        flip.append((net(y)-baseline).abs().numpy())
    delta = np.stack(flip,axis=1)
    return delta,change


def maps_figure(path,meta,maps):
    name = f"maps-{meta['method']}-{meta['root']}"
    np.savez_compressed(path/(name+".npz"),**maps)
    fig,axes = canvas(f"{name}    /    validation 10000, fixed move 11",n=3)
    for ax,(layer,a) in zip(axes,maps.items()):
        image = a.reshape(-1,4,20,10).transpose(0,2,1,3).reshape(-1,40)
        im = ax.imshow(image,cmap="inferno",interpolation="nearest")
        ax.set_title(f"{layer}   /   {len(a)} channels")
        ax.set_axis_off()
        fig.colorbar(im,ax=ax,shrink=.72)
    write(path/(name+".png"),fig)


def heatmaps(path,fields):
    fig,axes = canvas("Absolute change in V   /   one cell flipped at a time",n=4)
    for ax,m in zip(axes,METHODS):
        data = np.mean(fields[m],axis=0).reshape(20,10)
        im = ax.imshow(data,cmap="viridis",interpolation="nearest",vmin=0)
        ax.set_title(m)
        ax.grid(False)
        fig.colorbar(im,ax=ax,shrink=.72)
    write(path/"sensitivity.png",fig)


def check_initial(key):
    c = configuration(key)
    torch.manual_seed(seeds_for(c,"DQN-C",8)[0])
    fresh = value_network(c)
    saved = model(key,0,study).net.state_dict()
    if any(not torch.equal(v,saved[k]) for k,v in fresh.state_dict().items()):
        raise ValueError(f"Initialization mismatch {key}")
    return sum(p.numel() for p in fresh.parameters())


@torch.inference_mode()
def diagnose(path,seeds,progress):
    states = list(panel())
    x = torch.from_numpy(np.stack([c.inputs(True)[i] for c,i in states]))
    layers,summary,positions,agreement,by_game = [],[],[],[],[]
    fields = {m:[] for m in METHODS}
    for j,s in enumerate(seeds):
        ranks = {}
        for m in METHODS:
            key = m,s
            params = check_initial(key)
            meta = dict(method=m,root=s)
            policy = model(key,M,study)
            probe = load(directory("probe",key)/f"{M}.json")
            ranks[m] = []
            for i,(c,ref) in enumerate(states):
                q = policy.score(c)[-1]
                order = rank(q,c.actions)
                if (c.actions[order.argmin()]!=probe[i]["greedy_id"] or
                        q[ref]!=probe[i]["fixed"]["q"]):
                    raise ValueError("Common action reconstruction mismatch")
                ranks[m].append(order)
            maps = {}
            layers.extend(activations(policy.net,x,meta,maps))
            if maps:
                maps_figure(path,meta,maps)
            delta,change = sensitivity(policy.net,x)
            if m in "BD" and change.any():
                raise ValueError("Binary model responded to changed cell IDs")
            occupied = x[:,:200].numpy()!=0
            fields[m].append(delta.mean(0))
            summary.append(meta|dict(parameters=params,flip=delta.mean(),mask=delta[occupied].mean(),
                                     id_shift=change.mean(),id_max=change.max()))
            for i in range(200):
                obs = occupied[:,i]
                positions.append(meta|dict(row=i//10,column=i%10,flip=delta[:,i].mean(),
                                 n_mask=int(obs.sum()),mask=delta[obs,i].mean() if obs.any() else None))
        for a,b in combinations(METHODS,2):
            meta = dict(pair=a+b,root=s)
            sample = []
            for seed,(u,v) in enumerate(zip(ranks[a],ranks[b]),10000):
                sample.append(meta|dict(seed=seed,rho=float(np.corrcoef(u,v)[0,1]),
                                        top=int(u.argmin()==v.argmin())))
            by_game.extend(sample)
            agreement.append(meta|{k:np.mean([r[k] for r in sample]) for k in ("rho","top")})
        if progress(74+j):
            return False
    heatmaps(path,fields)
    write_csv(path/"cells.csv",positions)
    write_csv(path/"rank-games.csv",by_game)
    for name,rows,keys,metrics in (
        ("representation",summary,["method"],["parameters","flip","mask","id_shift","id_max"]),
        ("activations",layers,["method","layer","kind"],["zero","silent","mean","sd","p01","p10","p50","p90","p99"]),
        ("rank",agreement,["pair"],["rho","top"])):
        write_csv(path/f"{name}.csv",rows)
        write_csv(path/f"{name}-summary.csv",grouped(rows,keys,metrics))
    return True
