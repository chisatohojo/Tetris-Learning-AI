"""Reconstruct ring membership and uniform samples independently of training."""
import numpy as np
import torch

from . import phase511 as study
from .after_cut import PROBE, cut_generator
from .after_learning import Decoder
from .phase510_audit import audit, distribution
from .phase510_play import model
from .phase511 import configuration,directory,M,load
from .q_rewards import RECORD
from .q_training import seeds_for
from .q_variant_training import load_recovery


def timeline(records,steps,flags,lanes=8):
    # Work backwards from boundaries; no mutable training queues here.
    stop = records["terminal"] | records["truncated"]
    idx = np.arange(len(stop))
    next_end = np.where(stop,idx,len(stop)).reshape(-1,lanes)
    end = np.minimum.accumulate(next_end[::-1],axis=0)[::-1].ravel()
    if end.max()>=len(idx):
        raise ValueError("Unclosed lane")
    ready = np.minimum(end,idx+(steps-1)*lanes)
    actual = ready.copy()
    for lag in range(steps-1,0,-1):
        live = np.flatnonzero(idx+lag*lanes<=ready)
        cut = live[flags[live+lag*lanes]>=2]
        actual[cut] = cut+(lag-1)*lanes
    length = (actual-idx)//lanes
    mixed = np.zeros(len(idx),np.int8)
    for lag in range(1,steps):
        included = np.flatnonzero(length>=lag)
        mixed[included] += flags[included+lag*lanes]&1
    return ready,actual,length,mixed


def origins(ready,c,rng):
    # Reproduce every RNG draw, retaining only the final update of each log window.
    order = np.argsort(ready,kind="stable")
    ticks = np.arange(c["learning_starts"]+4,c["pieces"]+1,4)
    counts = np.searchsorted(ready[order],ticks)
    batches = []
    cap = c["capacity"]
    for tick,total in zip(ticks,counts):
        slots = rng.integers(min(cap,total),size=c["batch_size"])
        if tick%c["log_interval"]==0:
            absolute = slots+((total-1-slots)//cap)*cap
            batches.append(order[absolute])
    return np.stack(batches)


def check_flags(flags,key,state):
    if len(flags)!=M or flags.max()>3:
        raise ValueError("Invalid cut journal")
    if key[0]=="F":
        np.testing.assert_array_equal(flags>>1,flags&1)
    else:
        rng = cut_generator(key[1])
        eps = 1.-.95*np.minimum(np.arange(M)/500000,1.)
        np.testing.assert_array_equal(flags>>1,rng.random(M)<eps)
        if rng.bit_generator.state!=state["counters"]["cut_rng"]:
            raise ValueError("Independent stream mismatch")


def stats(prefix,data):
    flat = np.asarray(data,dtype=float).ravel()
    values = distribution(flat)
    values["sd"] = float(flat.std(ddof=1)) if flat.size>1 else None
    return {prefix+"_"+k:v for k,v in values.items()}


@torch.inference_mode()
def probe_drift(key,point,probes,flags):
    # Fixed collection snapshots compared with later CPU greedy choices.
    decoder = Decoder("D","cpu")
    net = model(key,point,study).net
    first = max(0,point-200000)//1000
    rows = probes[first*8:point//1000*8]
    current = []
    for start in range(0,len(rows),64):
        batch = torch.from_numpy(rows["state"][start:start+64].copy())
        q,ids = decoder.scores(batch,net,.995)
        current.extend(ids.gather(1,q.argmax(1,keepdim=True)).flatten().tolist())
    seen = rows[-800:]
    random = (flags[point-100000:point].reshape(-1,1000)[:,-8:].ravel()&1).astype(bool)
    greedy = seen["greedy"]==seen["action"]
    return dict(random_n=int(random.sum()),coincidence=greedy[random].mean() if random.any() else None,
                diagnostic_disagreement=int((~greedy & ~random).sum()),
                drift=np.mean(current!=rows["greedy"]),action_drift=np.mean(current!=rows["action"]),
                **stats("online_q",seen["chosen_q"]))


def training(key,study=study):
    path = study.directory("training",key)
    c = study.configuration(key)
    summary,logs,samples = audit(key,study)
    state = load_recovery(path/"recovery")
    known = "cut" in c
    flags = np.zeros(M,np.uint8)
    if known:
        flags = np.fromfile(path/"cut.bin",np.uint8)
        check_flags(flags,key,state)
        probes = np.fromfile(path/"probes.bin",PROBE)
        if len(probes)!=8000:
            raise ValueError("Missing collection probes")
    steps = 3 if c.get("after_td")=="B" else 1
    records = np.memmap(path/"rewards.bin",RECORD,"r")
    ready,last,k,mixed = timeline(records,steps,flags)
    if known:
        for reason,which in (("terminal",records["terminal"][ready]),("truncated",records["truncated"][ready]),
                             ("full",~(records["terminal"]|records["truncated"])[ready])):
            np.testing.assert_array_equal(np.bincount(k[which],minlength=3),state["replay"]["lengths"][reason])
    rng = np.random.default_rng(seeds_for(c,"DQN-C",8)[2])
    origins_ = origins(ready,c,rng)
    if rng.bit_generator.state!=state["sampler"]:
        raise ValueError("Uniform sampler recovery failed")
    np.testing.assert_array_equal(records["terminal"][origins_],samples[:,2])
    ages = np.arange(11000,M+1,1000)[:,None]-1-origins_
    predicted = samples[:,0].astype(float)
    targets = predicted+samples[:,1]
    q = records["total"][origins_]+.995*np.where(samples[:,2],0.,predicted)
    np.testing.assert_allclose(targets[records["terminal"][origins_]],0.,atol=1e-6)
    clipped = (ready-np.arange(M)<8*(steps-1))
    terminal = clipped & records["terminal"][ready]
    reports = []
    for j in range(10):
        end = (j+1)*100000
        w = slice(end-100000,end)
        batch = slice(max(0,j*100-10),(j+1)*100-10)
        selected = origins_[batch]
        length = k[selected]
        count = mixed[selected]
        td = samples[batch,1]
        log = [r for r in logs[100*j:100*j+100] if r["loss"] is not None]
        row = dict(point=end,explore=(flags[w]&1).mean() if known else None,
                   cuts=(flags[w]>>1).mean() if known else None,
                   contaminated=(count>0).mean() if known or steps==1 else None,
                   random_share=count.sum()/length.sum() if known and length.sum() else None,
                   effective=1+length.mean(),terminal_short=terminal[selected].mean(),
                   terminal_used=(terminal[selected] & (last[selected]==ready[selected])).mean(),
                   budget_short=(clipped[selected]&records["truncated"][ready[selected]]).mean(),
                   loss=np.mean([r["loss"] for r in log]),gradient=np.mean([r["gradient_norm"] for r in log]),
                   td_mae=np.abs(td.astype(float)).mean(),
                   **stats("age",ages[batch]),**stats("target",targets[batch]),
                   **stats("td",td),**stats("replay_q",q[batch]))
        for n in range(3):
            row[f"step_{n+1}"] = np.mean(length==n)
            row[f"collected_{n+1}"] = np.mean(k[w]==n)
        if known:
            row.update(probe_drift(key,end,probes,flags))
        reports.append(row)
    return summary,reports
