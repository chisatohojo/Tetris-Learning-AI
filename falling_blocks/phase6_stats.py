"""Environment-first scoring, crossed bootstrap and source-preserving paired comparisons."""
import csv
import gzip
from statistics import mean,median
import numpy as np

from .phase6_freeze import ROOTS, OUT, DATA, OLD, POINTS, save
from .phase6_play import H, folder, start, roster, policy_seed
from .phase513_play import history, replace
from .phase515_ledger import board_series, runs
from .phase517_play import strategy
from .phase517_analysis import rates, ratio
from .phase516_tables import stats
from .experiment import write_csv
from .replay import Recorder, verify

ROLES = ("final","selected",H)
SIZES = {"S":200,"L":50}


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def games(name,seed):
    d = history(folder(name,seed))
    for split,cap in (("L",10000),("S",1000)):
        if split=="L" and seed>=30050:
            continue
        x = d[:cap]
        r = strategy(x,x[-1]["end"],seed)
        h,_,w = board_series(x)
        action,col,lines = x["frame"][:,:3].T
        clears = np.flatnonzero(lines)
        r.update(holds=int((action>=40).sum()),first=int(clears[0])+1 if len(clears) else None,
                 consecutive=int((np.diff(clears)==1).sum()),gaps=max(0,len(clears)-1))
        for j in range(10):
            well = w[:,j]>=2
            for k,v in (("empty",(h[:,j]==0).sum()),("well",well.sum()),
                        ("formed",len(runs(well)[0])),("left",(col==j).sum())):
                r[f"{k}{j+1}"] = int(v)
        yield dict(model=name,split=split,**r)


def metrics(g):
    r = rates(g)
    def total(k):
        return sum(x[k] for x in g)
    n = total("pieces")
    r.update(reach1000=mean(int(t["pieces"]>=1000) for t in g),
             reach10000=mean(int(t["pieces"]==10000) for t in g) if g[0]["split"]=="L" else None,
             hold=total("holds")/n, skip=ratio(sum(total(f"skip{i}") for i in range(1,5)),
                                            sum(total(f"op{i}") for i in range(1,5))),
             first=stats([t["first"] for t in g])["mean"],consecutive=ratio(total("consecutive"),total("gaps")))
    for i in range(1,5):
        r[f"use{i}"] = ratio(total(f"op{i}")-total(f"lower{i}"),total(f"op{i}"))
    for i in range(1,11):
        for k in ("empty","well","formed","left"):
            r[f"{k}{i}"] = total(f"{k}{i}")/n*(1000 if k=="formed" else 1)
    return r


def names(role):
    if role==H:
        return [H]
    return [f"D{s}_{1000000 if role=='final' else p}" for s,p in zip(ROOTS,POINTS)]


def old_scores():
    result = {}
    for r in rows(OLD/"analysis/games.csv"):
        if r["method"]=="A":
            key = f'D{r["root"]}_{int(r["point"])}'
            result[key,r["split"],int(r["seed"])] = float(r["points100"])
    for r in rows(DATA/"phase1-formal/episodes.csv"):
        if r["policy"]==H:
            result[H,r["condition"],int(r["seed"])] = 100*int(r["score"])/int(r["pieces"])
    return result


def bootstrap(new,old,split,reps=10000):
    # Row weights resample training roots. Column weights are shared across policies.
    rng = np.random.default_rng(601)
    n = SIZES[split]
    def weights(size):
        return rng.multinomial(size,np.full(size,1/size),size=reps)/size
    root = weights(5)
    current,prior = weights(n),weights(n)
    result = {}
    for role in ROLES:
        def sample(x,w):
            env = w@x.T
            return np.stack([env.mean(1), (env*root).sum(1) if role!=H else env[:,0]])
        result[role] = sample(new[role],current)
        result[role+"-old"] = result[role]-sample(old[role],prior)
    comparisons = {role:new[role] for role in ROLES}
    for a,b in (("selected","final"),("final",H),("selected",H)):
        result[a+"-"+b] = result[a]-result[b]
        comparisons[a+"-"+b] = new[a]-new[b]
    for role in ROLES:
        comparisons[role+"-old"] = new[role].mean(1,keepdims=True)-old[role].mean(1,keepdims=True)
    for key,x in comparisons.items():
        env,both = result[key]
        l,u = np.quantile(both,[.025,.975])
        yield dict(split=split,contrast=key,estimate=float(x.mean()),low=l,high=u,
                   environment_se=float(env.std(ddof=1)),combined_se=float(both.std(ddof=1)),
                   root_sd=float(x.mean(1).std(ddof=1)) if len(x)>1 else None,
                   improved=int((x.mean(1)>0).sum()) if len(x)>1 and key not in ROLES else None)


def aggregate(path,records):
    lookup = {(r["model"],r["split"],r["seed"]):r for r in records}
    if len(lookup)!=len(records) or len(records)!=2000:
        raise ValueError("Missing or duplicate records")
    old = old_scores()
    roots,summary,intervals,paired,envs = [],[],[],[],[]
    for split,n in SIZES.items():
        new,previous = {},{}
        for role in ROLES:
            data = [[lookup[m,split,s] for s in range(30000,30000+n)] for m in names(role)]
            new[role] = np.array([[r["points100"] for r in g] for g in data])
            previous[role] = np.array([[old[m,split,s] for s in range(20000,20000+n)] for m in names(role)])
            for i,g in enumerate(data):
                roots.append(dict(split=split,role=role,model=g[0]["model"],root=ROOTS[i] if role!=H else "",
                                  games=n,deaths=sum(r["top_out"] for r in g),**metrics(g)))
            for j in range(n):
                envs.append(dict(split=split,role=role,seed=30000+j,
                    **{k:mean(g[j][k] for g in data) for k in ("points100","pieces","score","lines","lines100")}))
            per = [metrics(g) for g in data]
            units = [metrics([x]) for x in data[0]] if role==H else per
            for k in per[0]:
                summary.append(dict(split=split,role=role,metric=k,unit="environment" if role==H else "root",
                     pooled_estimate=stats([v[k] for v in per])["mean"],**stats([v[k] for v in units])))
        intervals.extend(bootstrap(new,previous,split))
        for i,s in enumerate(ROOTS):
            for a,b in (("selected","final"),("final",H),("selected",H)):
                x = new[a][i]-new[b][0 if b==H else i]
                paired.append(dict(split=split,root=s,pair=a+"-"+b,difference=x.mean(),
                    wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum())))
            for role in ("selected","final"):
                paired.append(dict(split=split,root=s,pair=role+"-old",
                    difference=new[role][i].mean()-previous[role][i].mean(),wins=None,ties=None,losses=None))
    for name,table in (("roots",roots),("summary",summary),("bootstrap",intervals),("paired",paired),("environment",envs)):
        write_csv(path/f"{name}.csv",table)


def examples(path,records):
    index = []
    for name in roster():
        games_l = [r for r in records if r["model"]==name and r["split"]=="L"]
        mid = median(g["points100"] for g in games_l)
        cases = {"median":min(games_l,key=lambda r:(abs(r["points100"]-mid),r["seed"])),
                 "high":max(games_l,key=lambda r:(r["score"],-r["seed"])),
                 "exit":next((g for g in games_l if g["top_out"]),None)}
        for role,g in cases.items():
            if not g:
                index.append(dict(model=name,case=role,seed=None,file=None,pieces=None,score=None))
                continue
            seed = g["seed"]
            target = path/f"{name}-{seed}.jsonl.gz"
            if not target.exists():
                tmp = target.with_suffix(".tmp")
                env,obs,info,_ = start((name[0],0),seed)
                with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as stream:
                    rec = Recorder(stream,env,obs,info,dict(model=name,policy="P0" if name!=H else H,
                        policy_seed=policy_seed(seed) if name==H else None,evaluation=dict(piece_limit=10000)))
                    for a in (folder(name,seed)/"actions.bin").read_bytes():
                        transition = env.step(a)
                        rec.step(a,transition)
                        info = transition[-1]
                    rec.finish(info["end_reason"] or "piece_limit",info["steps"])
                    if info["score"]!=g["score"] or info["lines"]!=g["lines"]:
                        raise ValueError("Example score mismatch")
                replace(tmp,target)
            with gzip.open(target,"rt",encoding="utf8") as stream:
                verify(stream)
            index.append(dict(model=name,case=role,seed=seed,file=target.name,pieces=g["pieces"],score=g["score"]))
    write_csv(path/"examples.csv",index)
    return len({r["file"] for r in index if r["file"]})


def analyze(path):
    records = []
    for i,name in enumerate(roster()):
        for seed in range(30000,30200):
            records.extend(games(name,seed))
            if (path/"pause.request").exists():
                return dict(paused=True,placements=len(records))
        save(path/"progress.json",dict(count=(i+1)*8))
    write_csv(path/"games.csv",records)
    aggregate(path,records)
    save(path/"progress.json",dict(count=80))
    if (path/"pause.request").exists():
        return dict(paused=True,placements=80)
    return dict(count=100,examples=examples(path,records),games=len(records))
