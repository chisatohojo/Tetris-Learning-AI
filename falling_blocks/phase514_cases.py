"""Reconstruct danger peaks and test single substitutions at natural exits."""
from copy import deepcopy
import pickle
import numpy as np

from .afterstate import options
from .phase514 import BASE, CAP, directory, source, unpack, load, save
from .phase514_replay import restore, tape
from .phase513_play import chunks, read, policy, select
from .phase513_fork import severity, rollout
from .phase513_stats import FEATURES, WINDOWS, PIECES, describe
from .phase513_analysis import endpoint
from .experiment import write_csv
from .phase57_branches import forks
from .phase59_risk import states
from .phase5_behavior import geometry


def window(job,start,stop):
    blocks = []
    offset = 0
    for f in chunks(directory("games",job),source(job)):
        end = int(f.stem)
        if end>start and offset<stop:
            rows,_ = read(f)
            if len(rows)!=end-offset:
                raise ValueError("Gap in case history")
            blocks.append(rows[max(0,start-offset):stop-offset])
        offset = end
        if offset>=stop:
            break
    result = np.concatenate(blocks)
    if len(result)!=stop-start:
        raise ValueError("Window length")
    return result


def peak(job,meta,row):
    step = row["peak_step"]
    start = max(0,step-31)
    stop = min(step+100,row["pieces"]-row["top_out"])
    d = window(job,start,stop)
    x = geometry(d["frame"])
    k = step-start-1
    if severity(x)[k]!=row["peak_risk"]:
        raise ValueError("Peak mismatch")
    rec = np.flatnonzero(states(x)[1][k+1:])
    trajectory = [meta|dict(step=start+i+1,relative=i-k,lines=int(r["frame"][2]),
                      candidates=int(r["count"]),value=float(r["value"]),
                      **dict(zip(FEATURES,x[i].tolist()))) for i,r in enumerate(d)]
    summary = meta|dict(step=step,risk=row["peak_risk"],followed=stop-step,
             delay=int(rec[0])+1 if len(rec) else None,
             **dict(zip(FEATURES,x[k].tolist())))
    return summary,trajectory


def alternatives(c,j,q,terminal):
    # For H-B3 retain all actions in the trace, but skip symmetric outcomes in the search.
    def key(i):
        return bool(c.actions[i]>=40),c.boards[i].tobytes(),int(c.lines[i])
    seen = {key(j)}
    for k in np.lexsort((c.actions,-q)):
        if not terminal[k] and key(k) not in seen:
            seen.add(key(k))
            yield int(k)


def branch(path,job,net,memories,start,actions,levels):
    fallback = found = None
    tried = 0
    for i in reversed(range(len(memories))):
        if (path/"pause.request").exists():
            return None
        env,obs,info,rng = pickle.loads(memories[i])
        c,j,q,lines,_ = select(net,obs,info["action_mask"],rng,True)
        opts = c if net else options(obs,info["action_mask"],deduplicate=False)
        for k in alternatives(opts,j,q,opts.terminal):
            tried += 1
            if i>=len(memories)-100 and (fallback is None or levels[i]>levels[fallback[0]]):
                fallback = i,k
            trial = rollout(deepcopy(env),deepcopy(rng),net,int(c.actions[k]),len(memories)-i)
            if not trial["end"]:
                found = i,k
                break
        if found:
            break
    if not (found or fallback):
        return dict(tried=tried,escaped=0)
    i,k = found or fallback
    env,obs,info,rng = pickle.loads(memories[i])
    c,j,q,lines,_ = select(net,obs,info["action_mask"],rng,True)
    left,right = forks(env)
    horizon = min(500,CAP-start-i)
    a = rollout(left,deepcopy(rng),net,int(c.actions[j]),horizon)
    b = rollout(right,deepcopy(rng),net,int(c.actions[k]),horizon)
    if (bytes.fromhex(a["actions"])!=actions[start+i:] or not a["end"]
            or bool(found)!=(b["steps"]>a["steps"] or not b["end"])):
        raise ValueError("Branch failed to reproduce")
    for play in (a,b):
        check = deepcopy(env)
        for t,action in enumerate(bytes.fromhex(play["actions"]),1):
            _,_,end,_,final = check.step(action)
            if end and t<play["steps"]:
                raise ValueError("Early branch death")
        if end!=play["end"] or final["score"]-info["score"]!=play["score"]:
            raise ValueError("Branch ledger failed")
    save(path/"comparison.json",dict(step=start+i+1,horizon=horizon,chosen=a,alternative=b,
        board=obs["board"].tolist(),actions=c.actions.tolist(),values=q.tolist(),clears=lines.tolist()))
    return dict(tried=tried,escaped=int(bool(found)),step=start+i+1,chosen=int(c.actions[j]),
                alternative=int(c.actions[k]),clear=int(lines[j]),alt_clear=int(lines[k]),
                hold=int(c.actions[j]>=40),alt_hold=int(c.actions[k]>=40),
                steps=a["steps"],alt_steps=b["steps"],alt_end=int(b["end"]),
                score=a["score"],alt_score=b["score"],predicted=float(q[j]-q[k]),
                realized=a["discounted"]-b["discounted"],horizon=horizon)


def inspect(path,job):
    key,seed = unpack(job)
    meta = dict(method=key[0],root=key[1],seed=seed)
    row = load(directory("strategy",job)/"done.json")["game"]
    point,trajectory = peak(job,meta,row)
    result = dict(count=row["pieces"],peak=point,trajectory=trajectory)
    if not row["top_out"]:
        return result
    actions = tape(job)
    n = len(actions)
    start = max(0,n-500)
    env,obs,info,rng = restore(job,start)
    net = policy(key)
    d = window(job,start,n)
    x = geometry(d["frame"])
    before = np.zeros((1,28),np.uint8)
    before[0,3:] = np.packbits(obs["board"]!=0)
    prev = np.vstack([geometry(before),x[:-1]])
    values = np.full((len(d),80),np.nan)
    terminal = np.zeros_like(values,dtype=bool)
    boards = np.empty((len(d),20,10),np.uint8)
    memories,legal = [],[]
    for i,r in enumerate(d):
        memories.append(pickle.dumps((env,obs,info,rng),protocol=5))
        boards[i] = obs["board"]
        c,j,q,lines,_ = select(net,obs,info["action_mask"],rng,True)
        opts = c if net else options(obs,info["action_mask"],deduplicate=False)
        values[i,c.actions] = q
        terminal[i,c.actions] = opts.terminal
        if r["value"]!=q[j] or actions[start+i]!=c.actions[j]:
            raise ValueError("Tail policy mismatch")
        if i==len(d)-1:
            all_ids = options(obs,info["action_mask"],deduplicate=False)
            for k,action in enumerate(all_ids.actions):
                actual = deepcopy(env).step(int(action))[2]
                if actual!=all_ids.terminal[k]:
                    raise ValueError("Spawn collision")
                legal.append(meta|dict(action=int(action),hold=int(action>=40),
                    chosen=int(action==c.actions[j]),survives=int(not actual),
                    evaluated=int(action in c.actions),lines=int(all_ids.lines[k])))
        obs,_,end,_,info = env.step(int(c.actions[j]))
        if end!=bool(r["end"]):
            raise ValueError("Death step")
    np.savez_compressed(path/"tail.npz",boards=boards,q=values,terminal=terminal,records=d,after=x)
    tail = list(endpoint(meta,d,x))
    tail[0]["hole_change"] = float(x[0,2]-prev[0,2])
    for i,record in enumerate(tail):
        record.update(step=start+i+1,danger=int(states(x[i:i+1])[0][0]),
                      safe_ids=int((np.isfinite(values[i])&~terminal[i]).sum()))
    write_csv(path/"tail.csv",tail)
    windows = []
    for size in WINDOWS:
        s = max(0,len(x)-size)
        windows.append(meta|dict(window=size,hole_gain=float(x[-1,2]-prev[s,2]),
            blocked=float((x[s:,6]>=16).mean()),minimum_candidates=int(d["count"][s:].min()),
            skipped=int(((d["possible"][s:]>0)&(d["frame"][s:,2]==0)).sum()))|describe(d[s:],x[s:]))
    death = meta|dict(pieces=n,new=int(n>BASE),first=row["first_risk"],
          spike=int((x[:,2]-prev[:,2]).max()),holes=int(x[-1,2]),center=int(x[-1,6]),
          blocked=int(np.cumprod(x[::-1,6]>=16).sum()),piece=PIECES[int(d["piece"][-1])-2],
          hold=int(actions[-1]>=40),legal=len(legal),survives=sum(a["survives"] for a in legal),
          representatives=len(q),safe_reps=int((~opts.terminal).sum()))
    branch_data = branch(path,job,net,memories,start,actions,severity(prev))
    if branch_data is None:
        return dict(paused=True,placements=n)
    return result|dict(death=death,legal=legal,windows=windows,branch=meta|branch_data)
