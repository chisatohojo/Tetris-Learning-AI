"""Compare fixed observations, a fixed action and the policy's own position at lock 11."""
from copy import deepcopy
import numpy as np

from . import phase511 as study
from .phase510_play import model
from .phase57_branches import fingerprint,reset
from .phase57_evaluation import decision
from .phase511 import directory,configuration,load,save,M


def start(seed,prefix):
    env,obs,info = reset(seed)
    for a in prefix:
        obs,_,terminal,_,info = env.step(a)
        if terminal:
            raise ValueError("Prefix crossed episode boundary")
    return env,obs,info


def measure(net,env,action,q,recording=None):
    actual = 0.
    for t in range(500):
        if t:
            action = recording[t] if recording is not None else net(obs,info["action_mask"],None)
        obs,r,end,_,info = env.step(int(action))
        actual += .995**t*(float(r)+1)
        if end:
            break
    return dict(q=float(q),actual=actual,bias=float(q)-actual,mae=abs(float(q)-actual),
                locks=t+1,censored=int(not end))


def point_sample(net,seed,reference,visited):
    env,obs,info = start(seed,reference[:10])
    digest = fingerprint(obs,info)
    c,g,q,_,_ = decision(net,obs,info["action_mask"])
    ref = np.flatnonzero(c.actions==reference[10]).item()
    greedy = measure(net,deepcopy(env),c.actions[g],q[g])
    fixed = greedy if g==ref else measure(net,env,c.actions[ref],q[ref])
    item = dict(seed=seed,digest=digest,fixed_id=reference[10],greedy_id=int(c.actions[g]),
                fixed=fixed,common=greedy)
    if len(visited)>10:
        own,obs,info = start(seed,visited[:10])
        c,j,q,_,_ = decision(net,obs,info["action_mask"])
        if c.actions[j]!=visited[10]:
            raise ValueError("Saved validation action mismatch")
        item["visited"] = measure(net,own,visited[10],q[j],visited[10:])
    return item


def probe(path,key,study=study):
    directory,configuration = study.directory,study.configuration
    reference = load(directory("validation",("A",726215))/f"{M}.json")
    count = 0
    for p in configuration(key)["checkpoints"]:
        net = model(key,p,study)
        visited = load(directory("validation",key)/f"{p}.json")
        file = path/f"{p}.json"
        rows = load(file) if file.exists() else []
        for i in range(len(rows),100):
            if not reference[i]["short"]["seed"]==visited[i]["short"]["seed"]==10000+i:
                raise ValueError("Wrong fixed panel")
            rows.append(point_sample(net,10000+i,bytes.fromhex(reference[i]["actions"]),
                                     bytes.fromhex(visited[i]["actions"])))
            pause = (path/"pause.request").exists()
            if i%5==4 or pause:
                save(file,rows)
                save(path/"progress.json",dict(point=p,count=count+i+1))
            if pause:
                return dict(paused=True,placements=count+i+1)
        count += len(rows)
    return dict(count=count)
