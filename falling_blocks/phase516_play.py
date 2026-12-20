"""Restore one pre-decision state and evaluate alternative controllers with the same bag."""
from copy import deepcopy
import numpy as np

from .phase513_play import history,read,policy,select
from .phase514_replay import compare,tape
from .phase515_sample import Archive,depth,heights,identity,write_part
from .phase515_ledger import board_series
from .phase516 import previous,base,ROOTS,OUT,LENGTHS,guests,directory,load,save

TRACE = np.dtype([("action","u1"),("piece","u1"),("col","u1"),("lines","u1"),
                  ("h","u1",10),("holes","u1"),("end","?")])
QUOTA = dict(A=7,B=7,C=6)


def strata(deep,possible):
    return dict(E=(deep>=4)&(possible<4),D=(deep==3)&(possible<3),C=possible==2,
                B=(deep==2)&(possible<2),A=(deep<2)&(possible<2))


def stratified(masks,shared,rng):
    used = set()
    for label,ok in masks.items():
        pools = []
        for k in range(10):
            start = k*100000
            ids = np.flatnonzero(ok[start:start+100000])+start
            ids = ids[(ids>=30)&(ids<=len(ok)-500)]
            # Two priority queues per time stratum, common states first.
            common = np.array([i for i in shared if start<=i<start+100000 and ok[i] and 30<=i<=len(ok)-500])
            rng.shuffle(common)
            rng.shuffle(ids)
            pools.append(iter(np.r_[common.astype(int),ids]))
        for slot in range(20):
            for j in range(10):
                index = next((i for i in pools[(slot+j)%10] if i not in used),None)
                if index is not None:
                    used.add(index)
                    yield label,slot,int(index)
                    break


def sample(path,job,arc):
    d = history(base.directory("games",job),base.source(job))
    if tape(job)!=d["frame"][:,0].tobytes():
        raise ValueError("Action archive mismatch")
    h,_,w = board_series(d)
    deep = np.r_[0,w[:-1].max(1)]
    candidates = strata(deep,d["possible"])
    if (path/"pause.request").exists():
        return dict(paused=True,placements=0)
    shared = {r["step"]-1:r for k in range(10) for r in read(previous.directory("common",job)/f"{k}.sample")}
    root = arc.key[1]
    rng = np.random.default_rng([516,root,job[1]])
    rows = []
    for label,slot,i in stratified(candidates,shared,rng):
        state,record = arc.get(i)
        _,obs,info,_ = state
        height,holes = heights(obs["board"])
        if (not np.array_equal(height,h[i-1]) or info["placed"]!=i
                or record["possible"]!=d["possible"][i]):
            raise ValueError("Bad initial state")
        digest = identity(obs,info["action_mask"])
        if i in shared and digest!=shared[i]["digest"]:
            raise ValueError("Phase 5.15 state mismatch")
        rows.append(dict(source=root,seed=job[1],kind=label,slot=slot,step=i+1,shared=int(i in shared),
            digest=digest,h=height.tolist(),holes=int(holes),possible=int(record["possible"]),
            initial_score=info["score"],initial_lines=info["lines"],piece=int(obs["current"]),
            short=slot<QUOTA.get(label,0)))
        if len(rows)%10==0:
            save(path/"progress.json",dict(count=len(rows),root=root))
            if (path/"pause.request").exists():
                return dict(paused=True,placements=len(rows))
    return dict(count=100,items=rows)


def clone(state):
    other = deepcopy(state)
    compare(state,other)
    a,b = state[0].engine,other[0].engine
    if (a.randomizer is b.randomizer or b.queue.randomizer is not b.randomizer
            or not np.array_equal(a.board,b.board)):
        raise ValueError("Invalid clone")
    return other


def rollout(state,net,fast,*,prefix=b"",factual=None,n=500):
    env,obs,info,_ = clone(state)
    rows = np.empty(n,TRACE)
    for i,row in enumerate(rows):
        if i<len(prefix):
            a = prefix[i]
        elif factual is not None:
            a = factual[i]
        else:
            c,j,*_ = select(net,obs,info["action_mask"],None,fast)
            a = int(c.actions[j])
        piece = int(obs["current"]) if a<40 else int(obs["hold"].max() or obs["next"][0])
        obs,reward,end,cut,info = env.step(a)
        if cut or info["placed_delta"]!=1 or reward!=10*info["lines_cleared"]**2:
            raise ValueError("Lock mismatch")
        row["action"],row["piece"],row["col"] = a,piece,env.engine.last_lock_column
        row["lines"],row["end"] = info["lines_cleared"],end
        row["h"],row["holes"] = heights(obs["board"])
        if end:
            return rows[:i+1].copy(),(env,obs,info,None)
    return rows,(env,obs,info,None)


def relay(arc,models,actions,item,shared):
    i = item["step"]-1
    state,r = arc.get(i)
    _,obs,info,_ = state
    if identity(obs,info["action_mask"])!=item["digest"]:
        raise ValueError("Different initial state")
    result = {}
    for k,root in enumerate(ROOTS):
        c,j,q,_,_ = select(models[root],obs,info["action_mask"],None,arc.fast)
        if shared and (not np.array_equal(c.actions,shared["actions"]) or
                       not np.array_equal(q,shared["q"][k])):
            raise ValueError("Common candidate ranking changed")
        actual = root==item["source"]
        suffix = actions[i:i+500] if actual else None
        data,last = rollout(state,models[root],arc.fast,factual=suffix)
        if c.actions[j]!=data["action"][0]:
            raise ValueError("First move mismatch")
        if actual:
            expected = arc.get(i+500)[0] if i+500<arc.ends[-1] else read(arc.files[-1])[1]
            if suffix!=data["action"].tobytes() or q[j]!=r["value"]:
                raise ValueError("Self continuation differs")
            compare(last,expected)
        result[root]=data
    return result


def switches(state,net,fast,actual,other):
    # Two intervention lengths producing the same action prefix and policy suffix
    # need only one replay. Never merge paths just because the visible board matches.
    routes,unique = {},{0:actual}
    for n in LENGTHS:
        prefix = other["action"][:n].tobytes()
        match = next((k for k,v in unique.items() if v["action"][:n].tobytes()==prefix),None)
        if match is None:
            data,_ = rollout(state,net,fast,prefix=prefix)
            np.testing.assert_array_equal(data[:n],other[:n])
            unique[n] = data
            match = n
        routes[n]=match
    del unique[0]
    return dict(routes=routes,extra=unique)


def run(path,job,stage):
    arc = Archive(job)
    arc.fast = load(OUT/"pilot.json")["fast"]
    if stage=="sample":
        return sample(path,job,arc)
    source = arc.key[1]
    items = load(directory("sample",job)/"done.json")["items"]
    if stage=="relay":
        tasks = [(v,None) for v in items]
        shared = {r["step"]:r for k in range(10) for r in read(previous.directory("common",job)/f"{k}.sample")}
        actions = tape(job)
        models = {root:policy(("D",root)) for root in ROOTS}
    else:
        tasks = [(v,g) for v in items if v["short"] for g in guests(source)]
        model = policy(("D",source))
    for index,(v,g) in enumerate(tasks):
        step = v["step"]
        file = path/(f"{step}.bin" if g is None else f"{step}-{g}.bin")
        if file.exists():
            continue
        if (path/"pause.request").exists():
            return dict(paused=True,placements=index)
        if g is None:
            result = relay(arc,models,actions,v,shared.get(step))
        else:
            data = read(directory("relay",job)/f"{step}.bin")
            state,_ = arc.get(step-1)
            result = switches(state,model,arc.fast,data[source],data[g])
        write_part(file,result)
        save(path/"progress.json",dict(root=source,count=int(100*(index+1)/len(tasks))))
    return dict(count=100,tasks=len(tasks))
