"""Recompute paired returns from the stored action sequences before threshold selection."""
from collections import defaultdict
import csv
from math import isclose
from statistics import mean,median,stdev

from .phase58 import OUT, PRIOR, M, folder, directory, save, load

FIELDS = ("score","lines","pieces","reach","top_out","discounted","q","v","realized_q","realized_v",
          "q_error","v_error","height","mean_height","holes","bumpiness","well","occupancy","center_peak")
PAIRED = (*FIELDS,"win","loss","tie")
KEYS = ("factor","point","horizon","root","seed")


def close(x,y,field):
    if not isclose(float(x),float(y),abs_tol=1e-7,rel_tol=1e-10):
        raise ValueError(f"Different {field}: {x} vs {y}")


def replay_branch(env,branch,action,terminal,score,alpha,v,q):
    import numpy as np
    from .phase5_behavior import geometry, FEATURES
    actions = bytes.fromhex(branch["actions"])
    if not 1<=len(actions)<=500 or action!=actions[0]:
        raise ValueError("Branch action mismatch")
    effective = 0. if terminal else float(v)
    residual = abs(float(q)-(score+alpha+.995*effective))
    if residual>2e-4:
        raise ValueError("Q identity failed")
    game = learning = 0.
    lines = points = 0
    done = False
    i = 0
    for h,r in zip((5,10,20,50,100,500),branch["results"],strict=True):
        while i<h and not done:
            obs,reward,done,trunc,info = env.step(actions[i])
            n = info["lines_cleared"]
            if trunc or reward!=10*n*n or i==0 and (reward!=score or terminal!=done):
                raise ValueError("Wrong immediate reward or terminal")
            game += .995**i*reward
            learning += .995**i*(reward+alpha)
            points += reward
            lines += n
            i += 1
        board = np.zeros((1,28),np.uint8)
        board[0,3:] = np.packbits(obs["board"]!=0)
        rv = (learning-score-alpha)/.995
        values = dict(horizon=h,score=points,lines=lines,pieces=i,reach=int(i==h),top_out=int(done),
                      discounted=game,q=q,v=effective,realized_q=learning,realized_v=rv,
                      q_error=q-learning,v_error=effective-rv,**dict(zip(FEATURES,geometry(board)[0])))
        for k,x in values.items():
            close(x,r[k],k)
    if i!=len(actions):
        raise ValueError("Trailing actions after terminal")
    return residual


def replay(path,job):
    import numpy as np
    from .phase57_branches import reset, fingerprint, forks
    from .phase57_evaluation import model, decision
    from .phase5_behavior import FEATURES, geometry
    count = 0
    for p in (M,5*M):
        policy = model(job,p)
        src = folder("branches",job)
        roster = load(src/f"{p}.json")
        if len(roster)!=200 or len({x["digest"] for x in roster})!=200:
            raise ValueError("Incomplete branch roster")
        for i,item in enumerate(roster):
            dst = path/f"{p}-{i:03}.json"
            if not dst.exists():
                sample = load(src/dst.name)
                seed,index = item["seed"],item["index"]
                env,obs,info = reset(seed)
                prior = load(folder("validation",job)/f"{p}-{seed}.json")
                original = bytes.fromhex(prior["actions"])
                for a in original[:index]:
                    obs,_,done,_,info = env.step(a)
                    if done:
                        raise ValueError("Past terminal")
                if fingerprint(obs,info)!=item["digest"] or any(sample[k]!=v for k,v in item.items()):
                    raise ValueError("Different decision")
                c,g,q,v,future = decision(policy,obs,info["action_mask"])
                lines = c.lines
                b = min(range(len(lines)),key=lambda j:(-int(lines[j]),-float(future[j]),int(c.actions[j])))
                if int(c.actions[g])!=original[index] or lines[g] or not lines[b]:
                    raise ValueError("Ineligible decision")
                board = np.zeros((1,28),np.uint8)
                board[0,3:] = np.packbits(obs["board"]!=0)
                audit = dict(zip(FEATURES,geometry(board)[0].tolist()))
                for side,j,copy in zip("AB",(g,b),forks(env)):
                    score = int(c.score[j])
                    audit["terminal_"+side] = int(c.terminal[j])
                    audit["reward_"+side] = score+int(job[0]=="D")
                    audit["residual_"+side] = replay_branch(copy,sample[side],c.actions[j],bool(c.terminal[j]),
                                                           score,int(job[0]=="D"),float(v[j]),float(q[j]))
                save(dst,audit)
            count += 1
            if count%5==0:
                save(path/"progress.json",dict(count=count,point=p))
            if (path/"pause.request").exists():
                return dict(paused=True,placements=count)
    return dict(count=count)


def aggregate(rows,keys,fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    for key,group in groups.items():
        yield dict(zip(keys,key),units=len(group)) | {k:mean(r[k] for r in group) for k in fields}


def checked(name,rows,keys,fields):
    lookup = {tuple(str(r[k]) for k in keys):r for r in rows}
    if len(lookup)!=len(rows):
        raise ValueError(f"Repeated {name} keys")
    with (PRIOR/f"analysis/{name}.csv").open(encoding="utf8",newline="") as stream:
        for ref in csv.DictReader(stream):
            r = lookup.pop(tuple(ref[k] for k in keys))
            for k in fields:
                close(r[k],ref[k],name+"."+k)
    if lookup:
        raise ValueError(f"Missing {name} data")


def verify_tables(spec):
    dest = OUT/"audit-summary.json"
    if dest.exists():
        return
    pairs,levels,diagnostics = [],[],[]
    for f in "CD":
        for root in spec["roots"]:
            for point in (M,5*M):
                for i in range(200):
                    name = f"{point}-{i:03}.json"
                    raw = load(folder("branches",(f,root))/name)
                    diagnostics.append(load(directory("audit",(f,root))/name))
                    for a,b in zip(raw["A"]["results"],raw["B"]["results"],strict=True):
                        meta = dict(factor=f,point=point,root=root,seed=raw["seed"],sample=i,
                                    step=raw["index"]+1,horizon=a["horizon"])
                        levels.extend([meta|a|dict(branch="A"),meta|b|dict(branch="B")])
                        d = {k:a[k]-b[k] for k in FIELDS}
                        pairs.append(meta|d|dict(win=int(d["score"]>0),loss=int(d["score"]<0),tie=int(d["score"]==0)))
    checked("branches",levels,(*KEYS,"sample","step","branch"),FIELDS)
    checked("paired-states",pairs,(*KEYS,"sample","step"),PAIRED)
    games = list(aggregate(pairs,KEYS,PAIRED))
    roots = list(aggregate(games,KEYS[:-1],PAIRED))
    checked("paired-games",games,KEYS,(*PAIRED,"units"))
    checked("paired-roots",roots,KEYS[:-1],(*PAIRED,"units"))
    branch = list(aggregate(aggregate(levels,(*KEYS,"branch"),FIELDS),(*KEYS[:-1],"branch"),FIELDS))
    checked("branch-levels",branch,(*KEYS[:-1],"branch"),(*FIELDS,"units"))
    summary = []
    for row in aggregate(roots,KEYS[:3],PAIRED):
        condition = {k:row[k] for k in KEYS[:3]}
        part = [x for x in roots if all(x[k]==v for k,v in condition.items())]
        for field in PAIRED:
            xs = [x[field] for x in part]
            summary.append(dict(**condition,metric=field,n=len(xs),mean=mean(xs),median=median(xs),
                                sd=stdev(xs),minimum=min(xs),maximum=max(xs)))
    checked("interventions",summary,(*KEYS[:3],"metric"),("n","mean","median","sd","minimum","maximum"))
    save(dest,dict(states=len(diagnostics),branched_rows=len(levels),games=len(games)//6,
                   maximum_residual=max(r["residual_"+s] for r in diagnostics for s in "AB"),
                   terminals={s:sum(r["terminal_"+s] for r in diagnostics) for s in "AB"},
                   estimates=[r for r in aggregate(branch,(*KEYS[:3],"branch"),FIELDS) if r["horizon"]==500]))
