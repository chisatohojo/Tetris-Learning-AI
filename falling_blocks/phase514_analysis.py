"""Reconcile the original cohort, then aggregate per game, per unit and per method."""
from collections import defaultdict

import numpy as np

from .experiment import survival, write_csv
from .phase5_catalog import csv_rows
from .phase57_analysis import groups
from .phase513_stats import METHODS, units, statistics, aggregate, balanced, roster_clips
from .phase514 import BASE, CAP, OUT, old, directory, roster, unpack, load, save
from .phase514_replay import explain, frames
from .phase59_risk import states
from .phase5_behavior import geometry


def check_prefix(section,previous):
    for k in ("pieces","score","lines","points100","lines100","hold","skip","candidates",
              "count1","count2","count3","count4","height","holes","center_peak","bumpiness"):
        if not np.isclose(section[k],float(previous[k]),rtol=0,atol=1e-10):
            raise ValueError(f"Prefix metric mismatch {k}")


def contrasts(path,rows):
    changes = []
    for key,g in groups(rows,["method","root","seed"]).items():
        if len(g)==10 and g[-1]["pieces"]==BASE:
            fields = ("points100","lines100","height","holes","asymmetry","share2","share3",
                      "share4","skip","i_held","interval","consecutive")
            changes.append(dict(zip(("method","root","seed"),key))|{
                k:g[-1][k]-g[0][k] for k in fields})
    if changes:
        write_csv(path/"completers.csv",changes)
        write_csv(path/"change-summary.csv",statistics(units(changes)))


def representatives(path,games,pool,branches,recoveries):
    index = roster_clips(games,pool)
    for m in METHODS:
        better = [r for r in branches if r["method"]==m and r["escaped"]]
        if better:
            best = min(better,key=lambda r:(r["steps"]-r["alt_steps"],r["root"],r["seed"],r["step"]))
            index.append({k:best[k] for k in ("method","root","seed","step")}|
                         dict(label="escape",priority=best["alt_steps"]-best["steps"]))
    for r in index:
        job = f"{r['method']}_{r['root']}",r["seed"]
        decision = explain(job,r["step"])
        r.update(action=decision["chosen"],source=directory("games",job).relative_to(OUT).as_posix())
        if r["label"]=="recovery":
            delay = recoveries[job]["delay"]
            clip = list(frames(job,r["step"],delay+1))
            data = np.zeros((len(clip),28),np.uint8)
            data[:,3:] = np.packbits(np.array([v["after"] for v in clip])!=0).reshape(-1,25)
            danger,safe = states(geometry(data))
            if not danger[0] or not safe[-1] or safe[1:-1].any():
                raise ValueError("Recovery clip")
    write_csv(path/"representatives.csv",index)
    return index


def summarize(path,results):
    games,sections,clears = (results[k] for k in ("games","sections","clears"))
    roots = units(games)
    intervals = balanced(sections,["section"],BASE)
    write_csv(path/"units.csv",roots)
    write_csv(path/"summary.csv",statistics(roots))
    write_csv(path/"environments.csv",aggregate(games,["method","seed"],list(games[0])[3:]))
    contrasts(path,sections)
    write_csv(path/"intervals.csv",intervals)
    for name,rows,field in (("seed-intervals",sections,"section"),("seed-clears",clears,"kind")):
        grouped = []
        for (m,s,k),subset in groups(rows,["method","root",field]).items():
            grouped.append(aggregate(subset,["method","root",field],list(rows[0])[4:])[0]|
                           dict(games=len(subset),complete=sum(r["pieces"]==BASE for r in subset)
                           if field=="section" else None))
        write_csv(path/f"{name}.csv",grouped)
    write_csv(path/"windows.csv",balanced(results["tails"],["window"]))
    write_csv(path/"clear-context.csv",balanced(clears,["kind"]))
    km = [r for m in METHODS for r in survival([dict(g,condition="1M",policy=m) for g in games if g["method"]==m])]
    write_csv(path/"survival.csv",km)
    return roots,intervals,km


def analyze(path):
    from .phase513_plots import figures
    from .phase514_plots import strategy
    results = defaultdict(list)
    pool,recoveries = [],{}
    historical = {(r["method"],int(r["root"]),int(r["seed"])):r
                  for r in csv_rows(old.OUT/"analysis/games.csv")}
    for i,job in enumerate(roster()):
        (m,s),seed = unpack(job)
        meta = dict(method=m,root=s,seed=seed)
        game,check,metrics,case = [load(directory(k,job)/"done.json")
                                   for k in ("games","verify","strategy","cases")]
        row = metrics["game"]
        if (not row["pieces"]==game["count"]==check["count"]==case["count"]<=CAP
                or check["prefix"]!=min(BASE,row["pieces"]) or check["digest"]!=game["digest"]
                or bool(row["top_out"])!=("death" in case)
                or (row["pieces"]<CAP and not row["top_out"])
                or any(sum(v[k] for v in metrics["sections"])!=row[k]
                       for k in ("score","lines","pieces","count1","count2","count3","count4","entries"))):
            raise ValueError(f"Cohort reconciliation {job}")
        check_prefix(metrics["sections"][0],historical[m,s,seed])
        results["games"].append(row)
        results["checks"].append(meta|check|dict(reason=game["end"],inherited=int(game.get("inherited",False))))
        for name in ("curves","sections","clears","events"):
            results[name].extend(metrics[name])
        pool.extend(metrics["candidates"])
        recoveries[job] = metrics["peak_recovery"]
        results["peaks"].append(case["peak"])
        results["peak-traces"].extend(case["trajectory"])
        if "death" in case:
            results["terminal"].append(case["death"])
            results["legal"].extend(case["legal"])
            results["branches"].append(case["branch"])
            results["tails"].extend(case["windows"])
        save(path/"progress.json",dict(count=i+1,root="集計"))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=i+1)
    games = results["games"]
    if len(games)!=55 or sum(r["inherited"] for r in results["checks"])!=6:
        raise ValueError("Unexpected cohort")
    for name,rows in results.items():
        if rows:
            if name=="branches":
                keys = dict.fromkeys(k for r in rows for k in r)
                rows = [keys|r for r in rows]
            write_csv(path/f"{name}.csv",rows)
    roots,intervals,km = summarize(path,results)
    save(path/"progress.json",dict(count=70,root="素材"))
    index = representatives(path,games,pool,results["branches"],recoveries)
    save(path/"progress.json",dict(count=85,root="作図"))
    figures(path,games,roots,results["curves"],intervals,km,index,interval_k=100)
    strategy(path,roots,results,intervals)
    return dict(games=len(games),locks=sum(r["pieces"] for r in games),
                prefix=sum(r["prefix"] for r in results["checks"]),
                restored=sum(r["checked"] for r in results["checks"]),
                clips=len(index),forks=len(results["branches"]),natural=sum(r["top_out"] for r in games))
