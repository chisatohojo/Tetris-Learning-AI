"""Closed-loop decisions and compact lock traces. The learner and weights stay unchanged."""
from time import perf_counter
import numpy as np

from .env import FallingBlocks, Settings
from .phase57_evaluation import decision, model, snapshot
from .phase57_analysis import panel_rows
from .phase58_play import TRACE, alternative, record, partitions, check
from .phase58_selection import path_for, panel
from .phase59 import OUT, STREAMS, MATCH, COMBO, load, save
from .atomic import replace


def features(board):
    occupied = board!=0
    heights = np.where(occupied.any(0),20-occupied.argmax(0),0)
    return int(heights.max()),int(heights[3:7].max()),int(heights.sum()-occupied.sum())


def danger(height,center,holes):
    return (height>=18)|(center>=16)|(holes>=25)


def safe(height,center,holes):
    return (height<=14)&(center<=12)&(holes<=16)


class Gate:
    def __init__(self,tag,settings,seed):
        self.tag = tag
        self.settings = settings
        self.balance = .5
        if tag in STREAMS:
            self.rng = np.random.default_rng([STREAMS[tag],seed])

    def accept(self,gap,height,center,holes):
        tag = self.tag
        if tag in STREAMS:
            return self.rng.random()<self.settings["target"]
        if tag=="P4":
            return gap<=20
        if tag in COMBO or tag=="H4":
            threshold = COMBO[tag] if tag in COMBO else self.settings["combo"]
            return danger(height,center,holes) or gap<=threshold
        rule = self.settings["rules"][tag]
        x = (gap,height,center,holes)[MATCH.index(tag)]
        if x!=rule["threshold"]:
            return x>rule["threshold"]
        self.balance += rule["fraction"]
        if self.balance>=1:
            self.balance-=1
            return True
        return False


def play(policy,tag,settings,seed,cap,pause):
    gate = Gate(tag,settings,seed)
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=seed)
    trace = np.empty(cap,TRACE)
    opportunities = []
    start = perf_counter()
    for i,r in enumerate(trace):
        tick = perf_counter()
        c,g,q,v,future = decision(policy,obs,info["action_mask"])
        possible = bool(c.codes.any())
        j = g
        if possible and not c.codes[g]:
            b = alternative(c.score,future)
            gap = float(q[g])-float(q[b])
            board = features(obs["board"])
            if gate.accept(gap,*board):
                j=b
            opportunities.append((gap,*board))
        action = int(c.actions[j])
        r["policy_us"] = (perf_counter()-tick)*1e6
        r["q"],r["v"],r["possible"],r["changed"] = q[j],v[j],possible,g!=j
        obs,_,term,_,info = env.step(action)
        r["frame"][:3] = action,env.engine.last_lock_column,info["lines_cleared"]
        r["frame"][3:] = np.packbits(obs["board"]!=0)
        if term:
            break
        if i%256==0 and pause.exists():
            return None
    return trace[:i+1],term,perf_counter()-start,np.asarray(opportunities,float).reshape(-1,4)


def restore(actions,seed):
    env = FallingBlocks(Settings("B"))
    env.reset(seed=seed)
    data = np.empty((len(actions),28),np.uint8)
    for i,a in enumerate(actions):
        obs,_,term,_,info = env.step(a)
        data[i,:3] = a,env.engine.last_lock_column,info["lines_cleared"]
        data[i,3:] = np.packbits(obs["board"]!=0)
    return data,term


def persist(file,array):
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.save(stream,array,allow_pickle=False)
    replace(tmp,file)


def history(path,m,tag,pause):
    rows = panel(path_for("formal",m),tag,"L")
    old = panel_rows((m["factor"],m["root"]),m["point"],"L") if tag=="P0" else None
    for i,row in enumerate(rows):
        seed = row["seed"]
        file = path/f"{seed}.npy"
        actions = bytes.fromhex(row["actions"])
        if old is not None:
            prior,trace = next(old)
            check(row,prior)
            frame = trace["frame"]
            term = prior["top_out"]
        elif not file.exists():
            frame,term = restore(actions,seed)
        if not file.exists():
            lines = frame[:,2].astype(int)
            if (frame[:,0].tobytes()!=actions or row["score"]!=10*lines.dot(lines)
                    or row["lines"]!=lines.sum() or row["top_out"]!=term):
                raise ValueError("Old L trace mismatch")
            persist(file,frame)
        if pause.exists():
            return dict(paused=True,placements=i+1)
        if i%5==0:
            snapshot(path,i+1,m["point"],rows[:i+1])
    return dict(count=len(rows))


def evaluate(path,stage,key):
    name,tag = key[0].split("_")
    m = dict(root=key[1],factor=name[0],point=int(name[1:]))
    pause = path/"pause.request"
    if stage=="history":
        return history(path,m,tag,pause)
    policy = model((m["factor"],m["root"]),m["point"])
    calibration = stage=="calibrate"
    formal = stage=="formal"
    if calibration:
        original = panel(path_for("validation",m),"P4","long")
        settings = {}
    else:
        source = {"validation":"initial","adjust":"adjust","formal":"choice","transfer":"choice"}[stage]
        settings = load(OUT/f"{source}.json")
    first,n = (20000,200) if formal else (10000,50 if calibration else 100)
    count = locks = 0
    games = []
    for i in range(n):
        seed = first+i
        file = path/f"{seed}.json"
        limits = partitions("formal" if formal else "validation",seed)
        if calibration:
            limits = limits[1:]
        if not file.exists():
            result = play(policy,tag,settings,seed,limits[-1][1],pause)
            if result is None:
                return dict(paused=True,placements=count)
            data,term,seconds,samples = result
            rows = []
            for split,cap in limits:
                row = record(data[:cap],term and len(data)<=cap,seed,seconds if cap==limits[-1][1] else 0.)
                rows.append(dict(policy=tag,split=split,**row))
            if calibration:
                check(rows[0],original[i])
                if any(rows[0][k]!=original[i][k] for k in ("actions","skips","interventions")):
                    raise ValueError("P4 did not reproduce the reference decisions")
            if calibration or stage=="validation" and tag in MATCH and i<50:
                persist(path/f"{seed}-eligible.npy",samples)
            if formal and i<50 and name=="D5000000":
                persist(path/f"{seed}.npy",data["frame"])
            save(file,rows)
        else:
            rows = load(file)
        games.append(rows[0])
        count += len(rows)
        locks += rows[-1]["pieces"]
        if i%5==0 or i==n-1:
            snapshot(path,count,m["point"],games)
        if pause.exists():
            return dict(paused=True,placements=count)
    return dict(count=count,locks=locks)
