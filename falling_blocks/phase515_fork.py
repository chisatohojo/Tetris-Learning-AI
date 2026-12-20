"""One-action substitutions. Only public inputs reach the Q function."""
from copy import deepcopy
from itertools import zip_longest

import numpy as np

from .afterstate import options, SHAPES
from .baselines import simulate,SPAWN_CELLS
from .phase513_play import history,policy,select,read
from .phase514_strategy import context
from .phase514_replay import tape
from .phase515 import base,FOCUS,OUT,load,save
from .phase515_ledger import board_series,next_ids
from .phase515_sample import Archive,depth,heights,touch,identity,write_part
from .phase57_branches import forks

HORIZONS = (5,10,20,50,100,500)


def partitions(kind,c,obs,col):
    lines = c.lines
    hold = c.actions>=40
    if kind=="A":
        if depth(heights(obs["board"])[0])[col]<2:
            raise ValueError("Missing starting well")
        keep = depth(heights(c.boards)[0])[:,col]>=2
        return keep,~keep & touch(c)[:,col]
    if kind=="B":
        return lines==0,lines>0
    if kind=="C":
        if int(obs["current"])!=2 or obs["hold"].max()==2:
            raise ValueError("I not interchangeable")
        return ~hold,hold
    if kind=="D":
        return lines>=3,lines==2
    if kind=="E":
        return lines==4,lines!=4
    raise ValueError(kind)


def opposite(masks,j,q):
    a,b = masks
    group = b if a[j] else a if b[j] else np.zeros_like(a)
    if not group.any():
        return None
    return int(np.argmax(np.where(group,q,-np.inf)))


def shuffled(ids,rng):
    blocks = []
    for part in range(10):
        a = ids[(ids>=part*100000)&(ids<(part+1)*100000)]
        rng.shuffle(a)
        blocks.append(a)
    for row in zip_longest(*blocks):
        for i in row:
            if i is not None:
                yield int(i)


def possible_double(d,i,held,nxt):
    # Conservative prefilter for D. Ignore spawn blocking here, then check the real mask.
    if not i:
        return False
    board = np.unpackbits(d["frame"][i-1,3:]).reshape(20,10)
    if board[:4].any():
        return True
    current = d["current"][i]
    other = held[i] or nxt[i,0]
    obs = dict(board=board,current=current,hold=SHAPES[held[i]],next=nxt[i])
    legal = np.concatenate([j*40+r*10+np.arange(10-cells[1].max())
            for j,piece in enumerate((current,other)) for r,cells in enumerate(SPAWN_CELLS[piece-2])])
    sizes = simulate(obs,legal).lines
    return bool((sizes==2).any() and (sizes>=3).any())


def pool(path,job):
    arc = Archive(job)
    root = arc.key[1]
    col = FOCUS[root]
    d = history(base.directory("games",job),base.source(job))
    a,left,lines = d["frame"][:,:3].T
    possible = d["possible"]
    _,before,_ = context(d)
    nxt = next_ids(d)
    well = board_series(d)[2][:,col]>=2
    masks = dict(E=possible==4,D=(possible>=3)&(lines>=2),A=np.r_[False,well[:-1]],
                 B=possible>0,C=(d["current"]==2)&(before!=2))
    rng = np.random.default_rng([5154,root,job[1]])
    used = set()
    result = dict(count=100)
    for idx,(kind,mask) in enumerate(masks.items()):
        ids = np.flatnonzero(mask[:-499])
        ordered = shuffled(ids,rng)
        file = path/f"{kind}.json"
        chosen = load(file) if file.exists() else []
        used.update(r["step"]-1 for r in chosen)
        # Exhaust rare categories if fewer than 25 examples are available.
        for i in ordered:
            if len(chosen)>=25:
                break
            if i in used:
                continue
            if (path/"pause.request").exists():
                save(file,chosen)
                return dict(paused=True,placements=idx*20)
            if kind=="D" and not possible_double(d,i,before,nxt):
                continue
            (_,obs,info,_),r = arc.get(i)
            if not np.array_equal(obs["next"],nxt[i]) or obs["hold"].max()!=before[i]:
                raise ValueError("History reconstruction")
            legal = info["action_mask"]
            c = options(obs,legal,vectorized=arc.fast)
            j = int(np.flatnonzero(c.actions==r["frame"][0])[0])
            sides = partitions(kind,c,obs,col)
            if opposite(sides,j,np.zeros(len(c.actions))) is None:
                continue
            chosen.append(dict(step=i+1,kind=kind,digest=identity(obs,legal)))
            used.add(i)
            if len(chosen)%5==0:
                save(file,chosen)
        save(file,chosen)
        result[kind]=chosen
        save(path/"progress.json",dict(count=20*(idx+1),root=root))
    return result


def follow(env,first,net,fast,observed=None):
    actions = bytearray()
    trace = []
    total = lines = multi = 0
    discounted = 0.
    end = False
    for t in range(1,501):
        if not end:
            if t==1:
                action = first
            elif observed is not None:
                action = observed[t-1]
            else:
                c,j,*_ = select(net,obs,info["action_mask"],None,fast)
                action = int(c.actions[j])
            actions.append(action)
            obs,r,end,cut,info = env.step(action)
            if cut or info["placed_delta"]!=1:
                raise ValueError("Unexpected rollout boundary")
            cleared = info["lines_cleared"]
            total += int(r)
            lines += int(cleared)
            multi += int(cleared>=2)
            discounted += .995**(t-1)*(r+1)
        if t in HORIZONS:
            h,holes = heights(obs["board"])
            w = depth(h)
            trace.append(dict(horizon=t,score=total,lines=lines,multi=multi,holes=int(holes),
                              height=int(h.max()),wells=int((w>=2).sum()),depth=int(w.max()),
                              alive=int(not end),steps=len(actions),discounted=float(discounted)))
    if observed is not None and actions!=observed:
        raise ValueError("Factual action mismatch")
    return trace,actions


def intervention(arc,net,item,actions):
    i = item["step"]-1
    (env,obs,info,_),r = arc.get(i)
    if identity(obs,info["action_mask"])!=item["digest"]:
        raise ValueError("Snapshot mismatch")
    c,j,q,lines,_ = select(net,obs,info["action_mask"],None,arc.fast)
    if c.actions[j]!=actions[i] or q[j]!=r["value"]:
        raise ValueError("Factual policy")
    col = FOCUS[arc.key[1]]
    masks = partitions(item["kind"],c,obs,col)
    k = opposite(masks,j,q)
    if k is None:
        raise ValueError("No intervention")
    sign = 1 if masks[0][j] else -1
    a,b = forks(env)
    actual,taken = follow(a,int(c.actions[j]),net,arc.fast,actions[i:i+500])
    variant,changed = follow(b,int(c.actions[k]),net,arc.fast)
    # The factual branch must match the recorded board and totals after all 500 locks.
    (last,end_obs,end_info,_),_ = arc.get(i+500) if i+500<1000000 else (read(arc.files[-1])[1],None)
    if (not np.array_equal(a.engine.board,last.engine.board) or
            actual[-1]["score"]!=end_info["score"]-info["score"] or
            actual[-1]["lines"]!=end_info["lines"]-info["lines"]):
        raise ValueError("Archived outcome mismatch")
    meta = item|dict(root=arc.key[1],seed=arc.seed,original_left=int(sign==1),
                     chosen=int(c.actions[j]),alternative=int(c.actions[k]),
                     chosen_lines=int(lines[j]),alternative_lines=int(lines[k]),
                     q=float(q[j]),alt_q=float(q[k]),q_gap=float(q[j])-float(q[k]))
    rows = []
    for u,v in zip(actual,variant):
        row = meta|dict(horizon=u["horizon"],oriented_q=sign*meta["q_gap"])
        for key in u:
            if key!="horizon":
                row[key],row["alt_"+key],row["delta_"+key] = u[key],v[key],sign*(u[key]-v[key])
        rows.append(row)
    return dict(rows=rows,alternative=bytes(changed))


def run(path,job):
    plan = load(OUT/"assignment.json")["plans"][f"{job[0]}-{job[1]}"]
    arc = Archive(job)
    net = policy(arc.key)
    actions = tape(job)
    for idx,item in enumerate(plan):
        file = path/f"{item['step']}.pair"
        if file.exists():
            continue
        if (path/"pause.request").exists():
            return dict(paused=True,placements=idx)
        write_part(file,intervention(arc,net,item,actions))
        save(path/"progress.json",dict(root=arc.key[1],count=int(100*(idx+1)/len(plan))))
    return dict(count=100,n=len(plan))
