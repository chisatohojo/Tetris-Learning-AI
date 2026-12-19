"""Verified public-state replays. Decision numbers in the index start at one."""
import json
import numpy as np

from .env import FallingBlocks, Settings
from .experiment import write_csv
from . import phase510
from .phase510 import M, load, save
from .phase510_play import model
from .phase510_branches import branch
from .phase58_clips import inspect
from .replay import Recorder, verify


def explain(path,step,study=phase510):
    with path.open(encoding="utf8") as stream:
        verify(stream)
        stream.seek(0)
        rows = list(map(json.loads,stream))
    if not 1<=step<len(rows)-1:
        raise ValueError("Decision outside replay")
    meta = rows[0]["experiment"]
    policy = model((meta["method"],meta["root"]),meta["point"],study)
    state = rows[step-1]
    result = inspect(policy,"P0",{k:np.asarray(v,np.uint8) for k,v in state["observation"].items()},
                     np.asarray(state["info"]["action_mask"]))
    forced = meta["side"]=="B" and step==meta["step"]
    expected = result["alternative"] if forced else result["greedy"]
    if expected!=rows[step]["action"]:
        raise ValueError("Decision diverged")
    return dict(result,forced=forced,action=expected,reason="forced clear" if forced else result["reason"])


def clip(path,key,point,label,seed,actions,step=1,side="",study=phase510):
    target = path/f"{key[0]}-{key[1]}-{point}-{label}{side}.jsonl"
    meta = dict(method=key[0],root=key[1],point=point,seed=seed,label=label,step=step,side=side)
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=seed)
    with target.open("w",encoding="utf8") as stream:
        rec = Recorder(stream,env,obs,info,meta)
        for action in actions:
            result = env.step(action)
            info = result[-1]
            rec.step(action,result)
        rec.finish(info["end_reason"] or "user_quit",info["steps"])
    event = explain(target,step,study)
    save(target.with_suffix(".json"),event)
    return dict(meta,file=target.name,action=event["action"])


def produce(path,seeds,details,progress,study=phase510,methods="ABCDE"):
    home = path/"replays"
    home.mkdir(exist_ok=True)
    index = []
    for i,m in enumerate(methods):
        key = m,seeds[0]
        src = study.directory("validation",key)
        choices = load(src/"done.json")["choices"]
        for point in sorted({0,100000,500000,M,*choices.values()}):
            row = load(src/f"{point}.json")[0]
            index.append(clip(home,key,point,"growth",10000,bytes.fromhex(row["actions"]),study=study))
        games = load(src/f"{M}.json")
        for label,fn in (("high",max),("low",min)):
            row = fn(games,key=lambda g:g["short"]["score"])
            index.append(clip(home,key,M,label,row["short"]["seed"],bytes.fromhex(row["actions"]),study=study))
        cohort = [r for r in details if r["method"]==m and r["scope"]=="own" and r["horizon"]==100]
        for label,fn in (("advantage",max),("loss",min)):
            row = fn(cohort,key=lambda r:r["score"])
            job = m,row["root"]
            data = branch(job,"own",row["sample"],study)
            source = load(study.directory("validation",job)/f"{M}.json")[row["seed"]-10000]
            prefix = bytes.fromhex(source["actions"])[:row["step"]-1]
            for side in "AB":
                actions = prefix+bytes.fromhex(data[side]["actions"])
                index.append(clip(home,job,M,label,row["seed"],actions,row["step"],side,study))
        if progress(80+i*4):
            return
    write_csv(home/"index.csv",index)
    return index
