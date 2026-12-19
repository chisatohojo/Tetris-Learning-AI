"""Check the stored replay against an independent vectorized lane timeline."""
import json

import numpy as np
import torch

from .after_td import REWARDS, STEPS
from .experiment import write_csv
from . import phase510
from .phase510 import M, load
from .phase5_analysis import grouped
from .q_rewards import RECORD
from .q_variant_training import load_recovery


def check_ring(rewards,data,n,lanes,cuts=None):
    idx = np.arange(len(rewards))
    stopped = rewards["terminal"] | rewards["truncated"]
    ends = np.where(stopped,idx,len(idx)).reshape(-1,lanes)
    next_end = np.minimum.accumulate(ends[::-1],axis=0)[::-1].ravel()
    if next_end.max()>=len(idx):
        raise ValueError("Incomplete lane")
    ready = np.minimum(next_end,idx+lanes*(n-1))
    # Entries completed on the same tick come from one lane in original order.
    original = np.argsort(ready,kind="stable")[-len(data):]
    original = np.roll(original,len(rewards)%len(data))
    last = ready[original]
    if cuts is not None:
        for offset in range(1,n):
            eligible = np.flatnonzero(original+offset*lanes<=last)
            hit = eligible[cuts[original[eligible]+offset*lanes]]
            last[hit] = original[hit]+(offset-1)*lanes
    k = (last-original)//lanes
    for i,key in enumerate(("delta","terminal","truncated"),-3):
        np.testing.assert_array_equal(data[:,i],rewards[key][original])
    if n>1:
        np.testing.assert_array_equal(data[:,-6],k)
        np.testing.assert_array_equal(data[:,-5],rewards["terminal"][last])
        for offset in range(1,n):
            expected = np.zeros(len(data),np.uint8)
            live = k>=offset
            expected[live] = rewards["total"][original[live]+lanes*offset]
            np.testing.assert_array_equal(data[:,REWARDS+offset-1],expected)
    return int((ready[:10000]<10000).sum()),int((rewards["truncated"][ready]).sum())


def audit(key,study=phase510):
    path = study.directory("training",key)
    done = load(path/"done.json")
    config = study.configuration(key)
    state = load_recovery(path/"recovery")
    replay = state["replay"]
    if (state["updates"]!=247500 or state["counters"]["placements"]!=M or replay["cursor"]!=0
            or replay["count"]!=200000 or any(replay.get("pending",[]))
            or sorted(int(f.stem) for f in (path/"models").glob("*.pt"))!=config["checkpoints"]
            or key[0]!="A" and len(list((path/"recovery").glob("*.pt")))!=3):
        raise ValueError("Invalid training budget or recovery")
    first = "C" if config.get("model",{}).get("architecture")=="cnn" else "A"
    for point,reference in [(0,study.directory("training",(first,key[1]))),(M,None)]:
        file = f"models/{point:07}.pt"
        model = torch.load(path/file,map_location="cpu",weights_only=True)["online"]
        match = (torch.load(reference/file,map_location="cpu",weights_only=True)["online"]
                 if reference else state["online"])
        if not all(torch.equal(v,match[k]) for k,v in model.items()):
            raise ValueError("Initial pairing or final weights mismatch")
    rewards = np.memmap(path/"rewards.bin",RECORD,"r")
    if (len(rewards)!=M or rewards["truncated"][:-8].any()
            or not np.all(rewards["truncated"][-8:]==~rewards["terminal"][-8:])):
        raise ValueError("Unexpected budget truncation")
    np.testing.assert_array_equal(rewards["total"],rewards["delta"]+1)
    cuts = np.fromfile(path/"cut.bin",np.uint8)>=2 if "cut" in config else None
    ready,short = check_ring(rewards,replay["storage"].numpy(),STEPS.get(config.get("after_td"),1),8,cuts)
    logs = list(map(json.loads,(path/"training.jsonl").read_text().splitlines()))
    if (len(logs)!=1000 or logs[9]["buffer_count"]!=ready or any(
            r["placements"]!=i*1000 or r["updates"]!=max(0,250*i-2500)
            for i,r in enumerate(logs,1))):
        raise ValueError("Update schedule mismatch")
    samples = np.fromfile(path/"diagnostics.bin",np.float32).reshape(990,3,128)
    if not np.isfinite(samples).all():
        raise ValueError("Invalid diagnostic")
    stats = dict(ready=ready,budget_ends=short,elapsed=done["elapsed_s"],rate=done["pieces_per_s"],
                 peak_MiB=done["peak_torch_vram_bytes"]/2**20,updates=done["updates"])
    return stats,logs,samples


def distribution(data):
    q = np.quantile(data,[.01,.1,.5,.9,.99]) if len(data) else [None]*5
    return dict(n=len(data),mean=float(np.mean(data)) if len(data) else None,
                **dict(zip(("p01","p10","p50","p90","p99"),q)))


def collect(path,keys,progress):
    training,validation,windows,errors = [],[],[],[]
    for i,key in enumerate(keys):
        meta = dict(method=key[0],root=key[1])
        stats,logs,samples = audit(key)
        training.append(meta|stats)
        validation.extend(meta|row|dict(seconds=logs[row["placements"]//1000-1]["elapsed_s"]
                          if row["placements"] else 0.) for row in load(phase510.directory("validation",key)/"done.json")["curve"])
        for row in logs:
            windows.append(meta|{k:row[k] for k in ("placements","elapsed_s","epsilon","buffer_count","updates",
                           "loss","td_error","mean_value","interval_reward_rate","pieces_per_s")})
        for j in range(10):
            block = samples[max(0,j*100-10):(j+1)*100-10]
            errors.append(meta|dict(point=(j+1)*100000,mae=float(np.abs(block[:,1]).mean()),
                          **distribution(block[:,1].ravel())))
        if progress(i+1):
            return
    write_csv(path/"training.csv",training)
    write_csv(path/"training-summary.csv",grouped(training,["method"],list(training[0])[2:]))
    write_csv(path/"validation.csv",validation)
    write_csv(path/"learning.csv",windows)
    write_csv(path/"td.csv",errors)
    return validation,errors
