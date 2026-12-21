"""Audit all training rewards, initial weights, selections and representative games."""
import gzip
import json

import numpy as np
import torch

from .atomic import replace
from .experiment import write_csv
from .phase5_catalog import csv_rows
from .phase517 import (OUT,KEYS,M,LINE_TOTALS,directory,configuration,choose,check,save,load)
from .phase517_play import validation_file,curve_row,trace
from .q_rewards import RECORD,line_lut
from .env import FallingBlocks,Settings
from .replay import Recorder,verify as playback


def initial(key):
    path = directory("training",key)
    return torch.load(path/"models/0000000.pt",map_location="cpu",weights_only=True)["online"]


def audit_run(key):
    m,s = key
    path = directory("training",key)
    elapsed = check(key)
    baseline = initial(("A",s))
    other = initial(key)
    if set(other)!=set(baseline) or any(not torch.equal(v,other[k]) for k,v in baseline.items()):
        raise ValueError("Different initialization")
    rows = np.memmap(path/"rewards.bin",dtype=RECORD,mode="r")
    if (len(rows)!=M or not np.all(rows["survival"]==1) or rows["shaping"].any()
            or not np.array_equal(rows["total"],line_lut(LINE_TOTALS[m])[rows["delta"]])
            or rows["truncated"][:-8].any() or not np.all(rows["truncated"][-8:]!=rows["terminal"][-8:])):
        raise ValueError("Misaligned reward stream")
    if not np.array_equal(rows["score"][8:],rows["delta"][8:]+
                          np.where(rows["terminal"][:-8],0,rows["score"][:-8])):
        raise ValueError("Game points were modified")
    log = list(map(json.loads,(path/"training.jsonl").read_text().splitlines()))
    hist = np.stack([(rows["delta"]==10*i*i).reshape(-1,1000).sum(1) for i in range(1,5)],axis=1)
    if (len(log)!=1000 or not np.array_equal(hist,[r["clears"] for r in log])
            or log[-1]["updates"]!=247500):
        raise ValueError("Journal and training logs diverged")
    expected = [curve_row(p,load(validation_file(key,p))) for p in configuration(key)["checkpoints"]]
    if (expected!=load(directory("validation",key)/"done.json")["curve"] or
            choose(expected)!=load(OUT/"selection.json")[f"{m}-{s}"]):
        raise ValueError("Choice mismatch")
    return dict(method=m,root=s,elapsed=elapsed,placements=len(rows),total=int(rows["total"].sum(dtype=float)),
        score=int(rows["delta"].sum()),max_reward=int(rows["total"].max()),
        **{f"clear{i}":int(hist[:,i-1].sum()) for i in range(1,5)})


def candidates():
    dest = OUT/"analysis"
    roots = [r for r in csv_rows(dest/"roots.csv") if r["role"]=="final" and r["split"]=="L"]
    games = [r for r in csv_rows(dest/"games.csv") if r["method"]==r["reward"] and
             r["split"]=="L" and int(r["point"])==M]
    for m,s in KEYS:
        for p in (0,500000,M):
            yield "growth",m,s,p,10000
    for stat in ("score","points100","share4","share3"):
        r = max(roots,key=lambda v:float(v[stat]))
        pool = [g for g in games if g["method"]==r["method"] and g["root"]==r["root"]]
        metric = stat.replace("share","clear")
        game = max(pool,key=lambda g:float(g[metric]))
        yield "best_"+stat,r["method"],int(r["root"]),M,int(game["seed"])
    for stat in ("repeat","adjacent","failure"):
        g = next((g for g in games if int(g[stat]) and (stat!="failure" or g["method"]!="A")),None)
        if g:
            yield stat,g["method"],int(g["root"]),M,int(g["seed"])
        else:
            yield stat,None,None,None,None


def example(path,label,m,s,p,seed):
    row = dict(label=label,method=m,root=s,point=p,seed=seed,file=None,locks=None,score=None)
    if m is None:
        return row
    if seed==10000:
        data = load(validation_file((m,s),p))[0]
        actions = bytes.fromhex(data["actions"])
        score = data["short"]["score"]
        limit = 1000
    else:
        d,_ = trace((f"{m}_{p}_{m}",s),seed,"L")
        actions = d["frame"][:,0].tobytes()
        score = 10*int((d["frame"][:,2].astype(int)**2).sum())
        limit = 10000
    file = path/f"{m}-{s}-{p}-{seed}.jsonl.gz"
    if not file.exists():
        tmp = file.with_suffix(".tmp")
        env = FallingBlocks(Settings("B"))
        obs,info = env.reset(seed=seed)
        with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as stream:
            log = Recorder(stream,env,obs,info,dict(method=m,root=s,point=p,policy="P0",
                                                      evaluation=dict(piece_limit=limit)))
            for a in actions:
                transition = env.step(a)
                log.step(a,transition)
                info = transition[-1]
            log.finish(info["end_reason"] or "piece_limit",info["steps"])
        if info["score"]!=score:
            raise ValueError("Example score mismatch")
        replace(tmp,file)
    with gzip.open(file,"rt",encoding="utf8") as stream:
        playback(stream)
    with gzip.open(file,"rt",encoding="utf8") as stream:
        records = map(json.loads,stream)
        header = next(records)
        actual = bytearray()
        for record in records:
            if record["kind"]=="transition":
                actual.append(record["action"])
                last = record["info"]
        if header["seed"]!=seed or actions!=actual or last["score"]!=score:
            raise ValueError("Replay archive mismatch")
    return row|dict(file=file.name,locks=len(actions),score=score)


def verify(path):
    audit,clips = [],[]
    for n,k in enumerate(KEYS):
        audit.append(audit_run(k))
        save(path/"progress.json",dict(count=2*(n+1)))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=n)
    write_csv(path/"audit.csv",audit)
    items = list(candidates())
    for i,args in enumerate(items):
        clips.append(example(path,*args))
        save(path/"progress.json",dict(count=30+int(69*(i+1)/len(items))))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=i)
    write_csv(path/"examples.csv",clips)
    return dict(count=100,verified=len({r["file"] for r in clips if r["file"]}),
                absent=[r["label"] for r in clips if not r["file"]])
