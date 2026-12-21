"""Conservative season ledger. No S prefix or repeated model selection counted twice."""
from collections import defaultdict
from statistics import mean
from .phase6_stats import DATA, OUT, rows, write_csv, ROOTS
from .phase6_freeze import load


def formal():
    # P5 already unifies P1, standard DQN, GA/NEAT and their continuations.
    for r in rows(DATA/"phase5/analysis/episodes.csv"):
        yield "1-5",r["policy"],r
    for pattern in ("phase2-formal/comparison","phase21/seed-*/comparison","phase22/seed-*/comparison"):
        for f in DATA.glob(pattern+"/episodes.csv"):
            for r in rows(f):
                if not r["policy"].split("@")[0].endswith("-C"):
                    yield "2-2.2",str(f.parent.parent.name)+r["policy"],r
    for f in DATA.glob("phase23-26/short/D/*/evaluation/episodes.csv"):
        for r in rows(f):
            yield "2.5",f.parents[1].name+r["policy"],r
    for p in ("54-55","56","57","58","59","510","511","512"):
        name = "formal-episodes" if p in ("54-55","56","57") else "episodes"
        for r in rows(DATA/f"phase{p}/analysis/{name}.csv"):
            factor = r.get("factor",r.get("method"))
            policy = r.get("policy","P0")
            point = r.get("point","")
            if p=="54-55" and factor=="A" or p=="57" and int(point)<=1000000:
                continue
            if p=="58" and policy not in ("P1","P4") or p=="59" and policy in ("P0","P1","P4"):
                continue
            if p in ("510","511","512") and (factor=="A" or p=="511" and factor=="B"):
                continue
            if p=="512" and factor in ("D","B") and point=="1000000" and policy=="P0" and int(r["seed"])<20005:
                continue  # included in endurance below
            identity = (factor,r["root"],point,policy,r.get("stream"))
            yield p,identity,r
    for r in rows(DATA/"phase514/analysis/games.csv"):
        if r["method"]!="H":
            yield "5.13-14",(r["method"],r["root"]),r
        else:
            # Phase 1 common prefix already counted. Add locks only.
            yield "H-extension",r["seed"],r
    if (OUT/"analysis/games.csv").exists():
        for r in rows(OUT/"analysis/games.csv"):
            yield "6",r["model"],r


def ledger():
    unique = {}
    counts = defaultdict(lambda:[0,0])
    for phase,key,r in formal():
        s = int(r["seed"])
        if phase=="6":
            if not 30000<=s<=30199:
                raise ValueError(s)
        elif not 20000<=s<=20199:
            continue
        identity = phase,key,s
        unique[identity] = max(unique.get(identity,0),int(r["pieces"]))
    for (p,_,_),n in unique.items():
        counts[p][0] += int(p!="H-extension")
        counts[p][1] += n-10000 if p=="H-extension" else n
    return [dict(phase=p,paths=g,locks=n) for p,(g,n) in counts.items()]


def overview():
    # Old L, group points / locks; this plot is descriptive, not the primary game-weighted endpoint.
    groups = defaultdict(list)
    for r in rows(DATA/"phase5/analysis/by-root.csv"):
        if r["split"]=="L" and r["role"] in ("baseline","fixed"):
            groups["5",r["method"],int(r["budget"])].append(r)
    for p in ("54-55","56","57","59","510","511","512"):
        prefix = {"54-55":"Reward","56":"AS","57":"AS","59":"AS-D","510":"TD","511":"Cut","512":"Spatial"}[p]
        file = "roots" if p.startswith("51") else "by-root"
        for r in rows(DATA/f"phase{p}/analysis/{file}.csv"):
            if r["split"]!="L" or r["role"] not in ("million","fixed","control","final"):
                continue
            k = r.get("method",r.get("factor"))
            if p=="59":
                if k!="D":
                    continue
                k = r["policy"]
            elif r.get("policy","P0")!="P0":
                continue
            point = 5000000 if p=="59" else int(r["point"] or 0)
            if p=="57" and point<=1000000:
                continue
            if p=="512":
                k = dict(A="MLP-Raw",B="MLP-Binary",C="CNN-Raw",D="CNN-Binary")[k]
            groups[p,prefix+" "+k,point].append(r)
    for r in rows(DATA/"phase23-26/analysis/by_seed.csv"):
        if r["phase"]=="short" and r["role"]=="million" and r["split"]=="L" and r["factor"]=="D":
            groups["2.5","PER+dedup",1000000].append({k:r[k+"_mean"] for k in ("pieces","score","lines")})
    for r in rows(DATA/"phase517/analysis/roots.csv"):
        if r["split"]=="L" and r["role"]=="final":
            groups["517","Line reward "+r["method"],1000000].append(r)
    for p,pat in (("2","phase2-formal/comparison"),("2.1","phase21/seed-*/comparison"),("2.2","phase22/seed-*/comparison")):
        for f in DATA.glob(pat+"/episodes.csv"):
            slots = defaultdict(list)
            for r in rows(f):
                if r["condition"]=="L" and r["policy"].endswith("@1000000"):
                    slots[r["policy"].split("@")[0]].append(r)
            for k,v in slots.items():
                groups["2.x",k,1000000].append({j:mean(float(z[j]) for z in v) for j in ("pieces","lines","score")})
    for r in rows(OUT/"analysis/roots.csv"):
        if r["split"]=="L":
            groups["6",r["role"],0 if r["role"]=="H-B3" else (1000000 if r["role"]=="final" else -1)].append(r)
    for (p,k,b),g in groups.items():
        yield dict(phase=p,name=k,budget=b,units=len(g),cap=10000,
            pieces=mean(float(r["pieces"]) for r in g),lines=mean(float(r["lines"]) for r in g),
            score=mean(float(r["score"]) for r in g),
            pooled=mean(100*float(r["score"])/float(r["pieces"]) for r in g),
            train_s=mean(float(r["train_s"]) for r in g) if p=="5" else None)
