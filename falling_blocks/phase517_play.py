"""Run the frozen P0 policy and store one compact per-lock trace per environment."""
from time import perf_counter

import numpy as np

from .afterstate import options
from .env import FallingBlocks,Settings
from .phase510_play import model
from .phase57_evaluation import basics,snapshot
from .phase58_play import play
from .phase513_play import read
from .phase514_strategy import context
from .phase515_ledger import runs,board_series
from .phase515_sample import write_part
from .phase59_play import danger
from .q_rewards import line_lut,LINE_TOTALS
from . import phase517 as study
from .phase517 import M,load,save,directory,prior

TRACE = np.dtype([("frame","u1",28),("current","u1"),("piece","u1"),("possible","u1")])


def validation_file(key,point):
    m,s = key
    folder = prior.directory("validation",("D",s)) if m=="A" else directory("validation",key)
    return folder/f"{point}.json"


def curve_row(point,games):
    if [g["short"]["seed"] for g in games]!=list(range(10000,10100)):
        raise ValueError("Not a validation panel")
    rows = [g["short"] for g in games]
    if any(len(bytes.fromhex(g["actions"]))!=g["short"]["pieces"] or
           not 0<g["short"]["pieces"]<=1000 for g in games):
        raise ValueError("Wrong validation budget")
    return dict(point=point,score=sum(r["score"] for r in rows)/100,
                pieces=sum(r["pieces"] for r in rows)/100,
                lines=sum(r["lines"] for r in rows)/100,
                reach=sum(r["pieces"]==1000 for r in rows)/100,
                points100=sum(r["score"]/r["pieces"] for r in rows))


def validate(path,key):
    curve = []
    count = 0
    for point in study.configuration(key)["checkpoints"]:
        file = validation_file(key,point)
        games = load(file) if file.exists() else []
        if key[0]=="A" and len(games)!=100:
            raise ValueError("Missing validation archive")
        if len(games)<100:
            policy = model(key,point,study)
            for i in range(len(games),100):
                seed = 10000+i
                result = play(policy,"P0",seed,1000,path/"pause.request")
                if result is None:
                    save(file,games)
                    return dict(paused=True,placements=count+i)
                d,end,_ = result
                games.append(dict(short=basics(d,end,seed),actions=d["frame"][:,0].tobytes().hex()))
                if i%5==4 or (path/"pause.request").exists():
                    save(file,games)
                    snapshot(path,count+i+1,point,[g["short"] for g in games])
                    if (path/"pause.request").exists():
                        return dict(paused=True,placements=count+i+1)
        curve.append(curve_row(point,games))
        count += len(games)
    return dict(curve=curve,count=count)


def decode(key):
    code,s = key
    m,p,reward = code.split("_")
    return m,s,int(p),reward


def old_row(key,seed,stage):
    m,s,p,_ = decode(key)
    if m=="A":
        file = prior.directory("formal",(f"D_{p}_P0",s))/f"{seed}.json"
        if file.exists():
            split = "L" if stage=="long" else "S"
            return next(r for r in load(file) if r["split"]==split)
        if p==M:
            raise ValueError("Missing reference")
    return None


def simulate(policy,seed,cap,pause,stored=None):
    if not 20000<=seed<20200 or cap not in (1000,10000) or (cap==10000 and seed>=20050):
        raise ValueError("Invalid formal panel")
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=seed)
    data = np.empty(cap,TRACE)
    actions = bytes.fromhex(stored["actions"]) if stored else None
    for i,r in enumerate(data):
        if i%128==0 and pause.exists():
            return None
        c = options(obs,info["action_mask"])
        if actions is None or i%1000==0:
            j = int(policy.score(c)[-1].argmax())
        else:
            j = int(np.searchsorted(c.actions,actions[i]))
        a = int(c.actions[j])
        if actions is not None and a!=actions[i]:
            raise ValueError("Archive and P0 disagree")
        r["piece"],r["current"],r["possible"] = c.pieces[j],int(obs["current"]),c.lines.max()
        obs,delta,end,cut,info = env.step(a)
        if cut or info["placed_delta"]!=1 or delta!=int(c.score[j]) or end!=bool(c.terminal[j]):
            raise ValueError("Unexpected score or transition")
        r["frame"][:3] = a,env.engine.last_lock_column,info["lines_cleared"]
        r["frame"][3:] = np.packbits(obs["board"]!=0)
        if end:
            break
    return data[:i+1],end


def trace_path(key,seed):
    stage = "long" if seed<20050 else "short"
    return directory(stage,key)/f"{seed}.trace"


def trace(key,seed,split):
    d,end = read(trace_path(key,seed))
    if split=="S":
        return d[:1000],end and len(d)<=1000
    return d,end


def summary(d,end,seed):
    l = d["frame"][:,2].astype(int)
    return dict(seed=seed,pieces=len(l),score=int(10*l.dot(l)),lines=int(l.sum()),top_out=int(end))


def formal(path,key,stage):
    if key not in study.panel(load(study.OUT/"selection.json")):
        raise ValueError("Unselected checkpoint")
    m,s,point,reward = decode(key)
    policy = model((m,s),point,study)
    if reward!=m:
        policy.lut = line_lut(LINE_TOTALS[reward])
    long = stage=="long"
    cap = 10000 if long else 1000
    rows = []
    start = perf_counter()
    for seed in range(20000,20050 if long else 20200):
        stored = old_row(key,seed,stage)
        file = trace_path(key,seed)
        if not file.exists():
            if path!=file.parent:
                raise ValueError("Missing shared long prefix")
            result = simulate(policy,seed,cap,path/"pause.request",stored)
            if result is None:
                return dict(paused=True,placements=len(rows))
            write_part(file,result)
        d,end = trace(key,seed,"L" if long else "S")
        row = summary(d,end,seed)
        if not 0<len(d)<=cap or (len(d)<cap and not end):
            raise ValueError("Incomplete game")
        if stored and (any(row[k]!=stored[k] for k in row) or
                       d["frame"][:,0].tobytes().hex()!=stored["actions"]):
            raise ValueError("Original game mismatch")
        rows.append(row)
        snapshot(path,len(rows),point,rows)
        if (path/"pause.request").exists():
            return dict(paused=True,placements=len(rows))
    return dict(count=len(rows),rows=rows,seconds=perf_counter()-start)


def strategy(d,end,seed):
    h,holes,w = board_series(d)
    held,before,_ = context(d)
    action,col,l = d["frame"][:,:3].T
    possible = d["possible"]
    row = summary(d,end,seed)
    start,finish = runs(holes>0)
    closed = finish<len(d)
    row.update(points100=100*row["score"]/len(d),lines100=100*row["lines"]/len(d),
        holes=float(holes.mean()),height=float(h.max(1).mean()),center=float(h[:,3:7].max(1).mean()),
        danger=int(danger(h.max(1),h[:,3:7].max(1),holes)[:len(d)-int(end)].any()),
        hole_runs=len(start),hole_closed=int(closed.sum()),hole_duration=int((finish-start)[closed].sum()),
        current_i=int((d["current"]==2).sum()),held_i=int((held==2).sum()),
        store_i=int(((d["current"]==2)&(action>=40)).sum()),
        use_i=int((d["piece"]==2).sum()),take_i=int(((before==2)&(action>=40)).sum()),
        triple_l=int(((l==3)&(d["piece"]==8)).sum()),entries=0,observed=0,success=0,closed=0,duration=0)
    for k in range(1,5):
        row[f"clear{k}"] = int((l==k).sum())
        row[f"op{k}"] = int((possible==k).sum())
        row[f"skip{k}"] = int(((possible==k)&(l==0)).sum())
        row[f"lower{k}"] = int(((possible==k)&(l<k)).sum())
    for j in range(10):
        a,b = runs(w[:,j]>=4)
        row["entries"] += len(a)
        closed = b<len(w)
        row["closed"] += int(closed.sum())
        row["duration"] += int((b-a)[closed].sum())
        keep = a+20<len(d)
        a,b = a[keep],b[keep]
        events = np.flatnonzero((l==4)&(col==j))
        first = np.r_[events,len(w)][events.searchsorted(a+1)]
        row["observed"] += len(a)
        row["success"] += int((first<=np.minimum(b,a+20)).sum())
    # Indices for deterministic examples. Consecutive scoring events needn't be adjacent locks.
    clears = np.flatnonzero(l)
    pair = np.flatnonzero((l[clears[:-1]]==4)&(l[clears[1:]]==4))
    row["repeat"] = int(clears[pair[0]+1]+1) if len(pair) else 0
    row["adjacent"] = int(((l[:-1]==4)&(l[1:]==4)).any())
    row["failure"] = int(end and (l[-501:-1]>=3).any())
    return row


def evaluate(path,stage,key):
    if stage=="validation":
        return validate(path,key)
    if stage in ("short","long"):
        return formal(path,key,stage)
    if stage!="strategy":
        raise ValueError(stage)
    rows = []
    for split,name in (("L","long"),("S","short")):
        for actual in load(directory(name,key)/"done.json")["rows"]:
            seed = actual["seed"]
            d,end = trace(key,seed,split)
            row = strategy(d,end,seed)
            if any(row[k]!=actual[k] for k in actual):
                raise ValueError("Strategy metrics inconsistent")
            rows.append(dict(split=split,**row))
            if (path/"pause.request").exists():
                return dict(paused=True,placements=0)
    return dict(rows=rows,count=1)
