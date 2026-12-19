"""Matched intervention and recovery clips from validation only."""
import json
from pathlib import Path
import sys
import numpy as np

from .phase59 import OUT, M, directory, job, load, save
from .phase58_selection import path_for
from .phase59_panels import source
from .phase59_play import Gate, features
from .phase59_risk import states
from .phase58_clips import inspect, paired
from .phase57_evaluation import model
from .phase5_behavior import geometry
from .experiment import write_csv
from .replay import Recorder, verify
from .env import FallingBlocks, Settings


def validation(m,choice,seed):
    if not 10000<=seed<10100:
        raise ValueError("Expected validation seed")
    stage,t = source(m,choice["winner"],choice)
    path = directory(stage,job(m,t))
    baseline = path_for("validation",m)
    a = load(baseline/f"P0-{seed}.json")[0]
    b = load(path/f"{seed}.json")[0]
    return bytes.fromhex(a["actions"]),bytes.fromhex(b["actions"])


def recovery(actions,seed):
    env = FallingBlocks(Settings("B"))
    env.reset(seed=seed)
    frame = np.zeros((len(actions),28),np.uint8)
    for i,a in enumerate(actions):
        obs,_,term,_,_ = env.step(a)
        frame[i,3:] = np.packbits(obs["board"]!=0)
    risk,ok = states(geometry(frame[:len(frame)-int(term)]))
    first = np.flatnonzero(risk)
    if len(first) and first[0]<900:
        r = int(first[0])+1
        valid = np.flatnonzero(ok[r:r+100])
        if len(valid):
            return r,r+1+int(valid[0])


def explain(path,step):
    with path.open(encoding="utf8") as stream:
        verify(stream)
        stream.seek(0)
        data = list(map(json.loads,stream))
    meta = data[0]["experiment"]
    if not 1<=step<len(data)-1:
        raise ValueError("Step outside replay")
    net = model(("D",meta["root"]),5*M)
    tag = meta["policy"]
    gate = Gate(tag,load(OUT/"choice.json"),data[0]["seed"])
    # Rebuild fractional cutoff state from the start, without hidden engine data.
    for i in range(1,step+1):
        row = data[i-1]
        obs = {k:np.asarray(v,np.uint8) for k,v in row["observation"].items()}
        result = inspect(net,"P0",obs,np.asarray(row["info"]["action_mask"]))
        board = features(obs["board"])
        changed = tag!="P0" and result["gap"] is not None and gate.accept(result["gap"],*board)
        expected = result["alternative"] if changed else result["greedy"]
        if data[i]["action"]!=expected:
            raise ValueError("Unreproducible clip decision")
    return dict(result,policy=tag,action=expected,changed=bool(changed),pre_features=board,
                threshold=gate.settings["combo"] if tag=="H4" else gate.settings["rules"].get(tag),
                reason="intervention" if changed else "greedy",balance=gate.balance)


def clip(path,meta,actions,step):
    target = path/f"{meta['label']}-{meta['policy']}.jsonl"
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=meta["seed"])
    with target.open("w",encoding="utf8") as stream:
        rec = Recorder(stream,env,obs,info,meta)
        for action in actions:
            result = env.step(action)
            info = result[-1]
            rec.step(action,result)
        rec.finish(info["end_reason"] or "user_quit",info["steps"])
    event = explain(target,step)
    save(target.with_suffix(".json"),event)
    return dict(meta,step=step,file=target.name,action=event["action"]),event


def produce(path,spec,choice):
    home = path/"replays"
    home.mkdir(exist_ok=True)
    examples = []
    restored = None
    for root in spec["roots"]:
        m = dict(factor="D",point=5*M,root=root)
        for seed in range(10000,10100):
            a,b = validation(m,choice,seed)
            pair = paired(seed,a,b)
            if pair:
                examples.append((pair["delta_score"],root,seed,pair["step"],a,b))
            if restored is None:
                result = recovery(b,seed)
                if result:
                    restored = root,seed,b,result
    index = []
    for label,fn in (("success",max),("failure",min)):
        score,root,seed,step,a,b = fn(examples)
        if score==0 or (score>0)!=(label=="success"):
            continue
        events = []
        for tag,actions in zip(("P0",choice["winner"]),(a,b)):
            meta = dict(label=label,policy=tag,seed=seed,root=root,score_delta=score,entry=None,recovered=None)
            r,e = clip(home,meta,actions[:step+99],step)
            events.append(e)
            index.append(r)
        if events[0]["ranking"]!=events[1]["ranking"] or not events[1]["changed"]:
            raise ValueError("Different fork candidates")
    if restored:
        root,seed,actions,(entry,end) = restored
        meta = dict(label="recovery",policy=choice["winner"],seed=seed,root=root,
                    score_delta=None,entry=entry,recovered=end)
        r,_ = clip(home,meta,actions[:end],entry+1)
        index.append(r)
    write_csv(path/"replay-index.csv",index)
    return len(index)


if __name__=="__main__":
    print(json.dumps(explain(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False))
