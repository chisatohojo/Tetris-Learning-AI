"""Validation-only ranking and shared S/L prefixes with pre-intervention gaps."""
import numpy as np
import torch

from . import phase510
from .phase510 import M, OLD, load, save
from .phase54_evaluation import check_panel, select
from .phase56_evaluation import Policy
from .phase57_evaluation import basics, summarize, snapshot, check_old
from .phase58_play import play, partitions, record
from .phase59_risk import outcomes, geometry


def model(key,point,study=phase510):
    torch.set_num_threads(1)
    if point not in study.configuration(key)["checkpoints"]:
        raise ValueError("Not a study checkpoint")
    return Policy(study.directory("training",key)/f"models/{point:07}.pt")


def validation(path,key,study=phase510):
    curve = []
    count = 0
    original = study.directory("training",key)/"evaluation"
    for point in study.configuration(key)["checkpoints"]:
        policy = model(key,point,study)
        file = path/f"{point}.json"
        games = load(file) if file.exists() else []
        for i in range(len(games),100):
            seed = 10000+i
            data,terminal,_ = play(policy,"P0",seed,1000)
            item = dict(short=basics(data,terminal,seed),actions=data["frame"][:,0].tobytes().hex())
            if point==M:
                item.update(passes=np.flatnonzero(data["possible"] & (data["frame"][:,2]==0)).tolist(),
                            follow="")
            games.append(item)
            pause = (path/"pause.request").exists()
            if i%10==9 or pause:
                save(file,games)
                snapshot(path,count+i+1,point,[g["short"] for g in games])
            if pause:
                return dict(paused=True,placements=count+i+1)
        rows = [g["short"] for g in games]
        check_panel(rows,10000,100)
        if key[0]=="A":
            for r,old in zip(rows,load(original/f"validation-{point:07}.json"),strict=True):
                check_old(r,old)
        count += len(rows)
        curve.append(dict(placements=point,**summarize(rows)))
    choices = select(curve)
    if key[0]=="A" and choices!=load(original/"choice.json"):
        raise ValueError("Reference ranking changed")
    return dict(choices=choices,curve=curve,count=count)


def formal(path,key,study=phase510):
    code,root = key
    method,step,tag = code.split("_")
    point = int(step)
    choices = load(study.directory("validation",(method,root))/"done.json")["choices"]
    if point not in choices.values() or tag not in ("P0","P4"):
        raise ValueError("Unselected checkpoint or policy")
    policy = model((method,root),point,study)
    rows = {"S":[],"L":[]}
    count = 0
    for seed in range(20000,20200):
        file = path/f"{seed}.json"
        limits = partitions("formal",seed)
        if not file.exists():
            gaps = []
            result = play(policy,tag,seed,limits[-1][1],path/"pause.request",gaps=gaps)
            if result is None:
                return dict(paused=True,placements=count)
            data,terminal,elapsed = result
            games = []
            for split,cap in limits:
                trace = data[:cap]
                end = terminal and len(trace)==len(data)
                row = record(trace,end,seed,elapsed if cap==limits[-1][1] else 0.)
                risk,_ = outcomes(geometry(trace["frame"]),end,cap)
                risk["danger_first"] = risk.pop("first")
                values = [g for i,g in gaps if i<cap]
                games.append(dict(split=split,gaps=values,**risk,**row))
            save(file,games)
        for (split,_),row in zip(limits,load(file),strict=True):
            if row["split"]!=split or row["seed"]!=seed or len(row["gaps"])!=row["interventions"]+row["skips"]:
                raise ValueError("Gap ledger or seed mismatch")
            rows[split].append(row)
            count += 1
        if seed%5==4:
            snapshot(path,count,point,rows["S"])
        if (path/"pause.request").exists():
            return dict(paused=True,placements=count)
    for split,n in (("S",200),("L",50)):
        check_panel(rows[split],20000,n)
        if method=="A" and tag=="P0":
            archive = OLD/f"panels/D-{root}-{point}/{split}.json"
            for row,old in zip(rows[split],load(archive)["rows"],strict=True):
                check_old(row,old)
    return dict(count=count,locks=sum(r["pieces"] for r in rows["L"]+rows["S"][50:]))


def evaluate(path,stage,key,study=phase510):
    return {"validation":validation,"formal":formal}[stage](path,key,study)
