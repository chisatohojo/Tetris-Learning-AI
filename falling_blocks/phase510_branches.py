"""Matched public positions and on-policy skips are separate estimands."""
import numpy as np

from . import phase510
from .phase510 import load, save, M
from .phase510_play import model
from .phase57 import folder
from .phase57_branches import extract, reset, forks, fingerprint, rollout, HORIZONS
from .phase57_evaluation import decision
from .phase58 import directory as audited
from .phase58_play import alternative
from .phase59_play import features, danger


def source(root,index):
    name = f"{M}-{index:03}.json"
    row = load(folder("branches",("D",root))/name)
    check = load(audited("audit",("D",root))/name)
    row.update(risk=bool(danger(check["height"],check["center_peak"],check["holes"])),
               terminal_a=check["terminal_A"],terminal_b=check["terminal_B"])
    return row


def game_for(key,seed):
    return load(folder("validation",("D",key[1]))/f"{M}-{seed}.json")


def branch(key,scope,index,study=phase510):
    if key[0]=="A":
        return source(key[1],index)
    return load(study.directory("branches",key)/f"{scope}-{index}.json")


def pair(net,item,game,reference=None):
    env,obs,info = reset(item["seed"])
    actions = bytes.fromhex(game["actions"])
    i = item["index"]
    for action in actions[:i]:
        obs,_,end,_,info = env.step(action)
        if end:
            raise ValueError("Decision after terminal")
    if fingerprint(obs,info)!=item["digest"]:
        raise ValueError("Mismatched state")
    c,greedy,q,v,future = decision(net,obs,info["action_mask"])
    if reference is None:
        a,b = greedy,alternative(c.score,future)
    else:
        if reference["digest"]!=item["digest"]:
            raise ValueError("Reference mismatch")
        a,b = (int(np.flatnonzero(c.actions==bytes.fromhex(reference[side]["actions"])[0]).item())
               for side in "AB")
    if c.score[a] or not c.score[b] or actions[i]!=c.actions[a]:
        raise ValueError("Expected skip and immediate clear")
    result = dict(**item,risk=bool(danger(*features(obs["board"]))),terminal_a=int(c.terminal[a]),
                  terminal_b=int(c.terminal[b]))
    for side,j,copy in zip("AB",(a,b),forks(env)):
        prediction = float(q[j]),0. if c.terminal[j] else float(v[j])
        follow = actions[i:] if side=="A" and reference is None else None
        result[side] = rollout(copy,net,int(c.actions[j]),prediction,follow)
    return result


def intervene(path,key,study=phase510):
    shared = load(folder("branches",("D",key[1]))/f"{M}.json")
    games = {r["short"]["seed"]:r for r in load(study.directory("validation",key)/f"{M}.json")}
    if len(shared)!=200 or sorted(games)!=list(range(10000,10100)):
        raise ValueError("Expected validation panel and audited reference")
    own = shared if key[0]=="A" else extract(games)
    save(path/"samples.json",dict(own=own,common=shared))
    net = model(key,M,study)
    count = 0
    for scope,items in (("own",own),("common",shared)):
        for index,item in enumerate(items):
            file = path/f"{scope}-{index}.json"
            if key[0]!="A" and not file.exists():
                common = scope=="common"
                game = game_for(key,item["seed"]) if common else games[item["seed"]]
                ref = source(key[1],index) if common else None
                save(file,pair(net,item,game,ref))
            row = branch(key,scope,index,study)
            if row["digest"]!=item["digest"]:
                raise ValueError("Unexpected branch")
            count += 1
            if count%5==0:
                save(path/"progress.json",dict(count=count,point=M))
            if (path/"pause.request").exists():
                return dict(paused=True,placements=count)
    return dict(own=len(own),common=len(shared))


def contrasts(row):
    for h,a,b in zip(HORIZONS,row["A"]["results"],row["B"]["results"],strict=True):
        if a["horizon"]!=h or b["horizon"]!=h:
            raise ValueError("Mismatched horizons")
        d = {f:a[f]-b[f] for f in ("q","score","lines","pieces","reach","top_out","realized_q")}
        error = d["q"]-d["realized_q"]
        yield dict(horizon=h,**d,error=error,absolute_error=abs(error),
                   reversal=int(d["q"]*d["realized_q"]<0),predicted_tie=int(d["q"]==0),
                   won=int(d["realized_q"]>0),tied=int(d["realized_q"]==0))
