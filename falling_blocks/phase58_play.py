"""Repeated interventions on complete games. Only public candidates reach this selector."""
from time import perf_counter, sleep, time
import numpy as np

from .env import FallingBlocks, Settings
from .phase57_evaluation import decision, model, summarize_game, snapshot, LOCK
from .phase57_analysis import panel_rows
from .phase58 import ALL, M, THRESHOLDS, OUT, folder, load, save

TRACE = np.dtype(LOCK.descr + [("changed","?"),("policy_us","f4")])


def alternative(scores,future):
    # Candidates arrive in strictly increasing representative ID order.
    candidates = np.flatnonzero(scores == scores.max())
    return int(candidates[future[candidates].argmax()])


def choose(key,c,g,q,future):
    if key=="P0" or c.codes[g] or not c.codes.any():
        return g
    b = alternative(c.score,future)
    return b if key=="P1" or float(q[g])-float(q[b]) <= THRESHOLDS[key] else g


def play(policy,key,seed,limit,pause=None,*,gaps=None):
    if not (10000<=seed<10100 or 20000<=seed<20200) or key not in ALL:
        raise ValueError("Unexpected policy or seed")
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=seed)
    trace = np.empty(limit,TRACE)
    start = perf_counter()
    for i,r in enumerate(trace):
        t = perf_counter()
        c,g,q,v,future = decision(policy,obs,info["action_mask"])
        j = choose(key,c,g,q,future)
        action = int(c.actions[j])
        r["policy_us"] = (perf_counter()-t)*1e6
        if gaps is not None and not c.codes[g] and c.codes.any():
            gaps.append((i,float(q[g])-float(q[alternative(c.score,future)])))
        r["changed"] = g!=j
        r["possible"] = c.codes.any()
        r["q"],r["v"] = q[j],v[j]
        obs,_,terminal,_,info = env.step(action)
        r["frame"][:3] = action,env.engine.last_lock_column,info["lines_cleared"]
        r["frame"][3:] = np.packbits(obs["board"]!=0)
        if terminal:
            break
        if i%256==0 and pause and pause.exists():
            return None
    return trace[:i+1],terminal,perf_counter()-start


def benchmark(path,width,slot):
    policy = model(("D",load(OUT/"manifest.json")["roots"][0]),5*M)
    play(policy,"P3",10000,100)
    (path/"ready").touch()
    deadline = time()+45
    while len(list(path.parent.glob("*/ready")))<width and time()<deadline:
        sleep(.2)
    start = time()
    locks = 0
    while time()-start<10:
        result = play(policy,"P3",10000+slot,1000,path/"pause.request")
        if not result:
            return dict(paused=True,placements=locks)
        locks += len(result[0])
    return dict(start=start,end=time(),locks=locks)


def partitions(stage,seed):
    if stage not in ("validation","formal"):
        raise ValueError(stage)
    formal = stage=="formal"
    start = 20000 if formal else 10000
    if not start<=seed<start+(200 if formal else 100):
        raise ValueError("Wrong panel")
    short = [("S" if formal else "short",1000)]
    return short+([("L" if formal else "long",10000)] if seed<start+50 else [])


def record(data,terminal,seed,elapsed):
    row = summarize_game(data,terminal,seed)
    active = elapsed is not None
    row.update(actions=data["frame"][:,0].tobytes().hex(),
               interventions=int(data["changed"].sum()) if active else 0,
               policy_s=float(data["policy_us"].sum(dtype=float)*1e-6) if active else None,
               elapsed=elapsed,tail=data["frame"][-30:].tobytes().hex() if terminal else "")
    return row


def check(row,expected):
    for k in ("pieces","score","lines","seed","top_out","capped"):
        if row[k]!=expected[k]:
            raise ValueError(f"Phase 5.7 mismatch at {row['seed']} / {k}")


def reuse(job,point,policy):
    # Check archived S/L records against their frames and a fresh P0 game per model.
    prefix = {}
    for split in ("S","L"):
        for old,data in panel_rows(job,point,split):
            seed = old["seed"]
            row = record(data,old["top_out"],seed,None)
            check(row,old)
            if split=="S":
                if seed==20000:
                    live,terminal,_ = play(policy,"P0",seed,1000)
                    np.testing.assert_array_equal(data["frame"],live["frame"])
                    if terminal!=bool(old["top_out"]):
                        raise ValueError("Wrong P0 end")
                prefix[seed]=row["actions"]
            elif not row["actions"].startswith(prefix[seed]):
                raise ValueError("P0 S/L mismatch")
            yield dict(policy="P0",split=split,**row)


def evaluate(path,stage,key):
    job = key[0][0],key[1]
    point = int(key[0][1:])
    policy = model(job,point)
    formal = stage=="formal"
    policies = ("P0","P1",load(OUT/"choice.json")["policy"]) if formal else ALL
    first = 20000 if formal else 10000
    n = 200 if formal else 100
    count = locks = 0
    short = []
    pause = path/"pause.request"
    for tag in policies:
        if formal and tag=="P0":
            cache = path/"archive.json"
            if not cache.exists():
                save(cache,list(reuse(job,point,policy)))
            rows = load(cache)
            count += len(rows)
            continue
        for seed in range(first,first+n):
            file = path/f"{tag}-{seed}.json"
            limits = partitions(stage,seed)
            if file.exists():
                rows = load(file)
            else:
                result = play(policy,tag,seed,limits[-1][1],pause)
                if result is None:
                    return dict(paused=True,placements=count)
                data,term,seconds = result
                rows = []
                for split,cap in limits:
                    row = record(data[:cap],term and len(data)<=cap,seed,seconds if cap==limits[-1][1] else 0.)
                    if tag=="P0":
                        original = load(folder("validation",job)/f"{point}-{seed}.json")
                        if cap==1000 or "extended" in original:
                            check(row,original["short" if cap==1000 else "extended"])
                        if cap==1000 and "actions" in original and original["actions"]!=row["actions"]:
                            raise ValueError("P0 validation trajectory mismatch")
                    rows.append(dict(policy=tag,split=split,**row))
                save(file,rows)
            count += len(rows)
            short.append(rows[0])
            locks += rows[-1]["pieces"]
            if seed%4==0:
                snapshot(path,count,point,short[-100:])
            if pause.exists():
                return dict(paused=True,placements=count)
    return dict(count=count,locks=locks,policies=list(policies),projected=locks*2/len(policies)+200000)
