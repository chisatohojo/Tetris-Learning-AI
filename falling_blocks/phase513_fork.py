"""Local one-action interventions. Hidden state is used for cloning only."""
from copy import deepcopy
import numpy as np

from .phase513 import CAP,directory,load,save,unpack
from .phase513_play import history,policy,seek,select,alternative
from .phase57_branches import forks
from .phase5_behavior import geometry


def severity(x):
    return np.maximum.reduce((x[:,0]/18,x[:,6]/16,x[:,2]/25))


def decision_indices(data,x):
    risk = np.r_[0.,severity(x[:-1])]
    indices = np.arange(len(data))
    if data[-1]["end"]:
        indices = indices[-100:]
    indices = indices[data["count"][indices]>1]
    if data[-1]["end"]:
        skips = indices[(data["possible"][indices]>0)&(data["frame"][indices,2]==0)]
        if len(skips):
            indices = skips
    return indices[np.argsort(-risk[indices],kind="stable")]


def rollout(env,rng,net,action,horizon):
    scores,actions = [],bytearray()
    for i in range(horizon):
        if i:
            c,j,*_ = select(net,obs,info["action_mask"],rng)
            action = int(c.actions[j])
        actions.append(action)
        obs,r,end,cut,info = env.step(action)
        scores.append(r)
        if end:
            break
    discounted = float(np.dot(np.asarray(scores)+(net is not None),.995**np.arange(len(scores))))
    return dict(steps=len(actions),score=int(sum(scores)),discounted=discounted,end=bool(end),
                actions=actions.hex())


def investigate(path,job):
    key,seed = unpack(job)
    src = directory("games",job)
    data = history(src)
    net = policy(key)
    x = geometry(data["frame"])
    for i in decision_indices(data,x):
        i = int(i)
        env,obs,info,rng = seek(src,key,seed,i)
        c,j,q,lines,_ = select(net,obs,info["action_mask"],rng)
        if c.actions[j]!=data["frame"][i,0] or q[j]!=data["value"][i]:
            raise ValueError("Restored policy mismatch")
        k = alternative(c,j,q,lines)
        if k is not None:
            break
    else:
        raise ValueError("No distinct alternative in window")
    left,right = forks(env)
    horizon = min(500,CAP-i)
    a = rollout(left,deepcopy(rng),net,int(c.actions[j]),horizon)
    b = rollout(right,deepcopy(rng),net,int(c.actions[k]),horizon)
    if (bytes.fromhex(a["actions"])!=data["frame"][i:i+horizon,0].tobytes() or
            a["end"]!=bool(data["end"][i:i+horizon].any())):
        raise ValueError("Factual fork diverged")
    pred = float(q[j]-q[k])
    actual = a["discounted"]-b["discounted"]
    save(path/"comparison.json",dict(step=i+1,horizon=horizon,chosen=a,alternative=b,board=obs["board"].tolist(),
         actions=c.actions.tolist(),values=q.tolist(),clears=lines.tolist()))
    return dict(step=i+1,chosen=int(c.actions[j]),alternative=int(c.actions[k]),value_gap=pred,
        clear=int(lines[j]),alt_clear=int(lines[k]),skip=int(lines.max()>0 and not lines[j]),
        horizon=horizon,steps=a["steps"],alt_steps=b["steps"],score=a["score"],alt_score=b["score"],
        realized_gap=actual,reversal=int(pred*actual<0) if net is not None else None,
        end=int(a["end"]),alt_end=int(b["end"]),risk=float(severity(x[i-1:i])[0]) if i else 0.)
