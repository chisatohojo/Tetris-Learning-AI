"""One row per actual game. Derive all plots and contrasts from observed locks."""
import numpy as np

from .experiment import survival,write_csv
from .phase5_behavior import geometry,FEATURES
from .phase57_analysis import groups
from .phase513 import CAP,OUT,roster,unpack,directory,load,save
from .phase513_play import history,policy
from .phase513_replay import explain
from .phase513_stats import (METHODS,PIECES,game,units,statistics,aggregate,balanced,
                             situations,clips,roster_clips)


def endpoint(meta,d,x):
    start = max(0,len(d)-500)
    for i in range(start,len(d)):
        r = d[i]
        a,_,lines = r["frame"][:3]
        yield meta|dict(step=i+1,before_end=len(d)-i,end=int(r["end"]),
              current=PIECES[int(r["current"])-2],piece=PIECES[int(r["piece"])-2],hold=int(a>=40),
              action=int(a),lines=int(lines),possible=int(r["possible"]),skip=int(not lines and r["possible"]>0),
              candidates=int(r["count"]),value=float(r["value"]),gap=float(r["gap"]),
              runner_up=int(r["alt"]),hole_change=float(x[i,2]-x[i-1,2]) if i else x[i,2],
              **dict(zip(FEATURES,x[i].tolist())))


def checkpoint_curves(meta,d,x):
    cumulative = np.cumsum(10*d["frame"][:,2].astype(int)**2)
    for n in range(0,len(d),1000):
        last = min(n+1000,len(d))
        yield meta|dict(step=last,score=int(cumulative[last-1]),**dict(zip(FEATURES,x[n:last].mean(0).tolist())))


def representatives(path,games,candidates):
    index = roster_clips(games,candidates)
    cache = {}
    for r in index:
        job = f"{r['method']}_{r['root']}",r["seed"]
        key,_ = unpack(job)
        if key not in cache:
            cache[key] = policy(key)
        decision = explain(job,r["step"],cache[key])
        r.update(action=decision["chosen"],source=directory("games",job).relative_to(OUT).as_posix())
    write_csv(path/"representatives.csv",index)
    return index


def contrasts(path,rows):
    by = groups(rows,["method","root","seed"])
    changes = []
    for m,s,seed in by:
        g = by[m,s,seed]
        if len(g)==10 and g[-1]["pieces"]==10000:
            changes.append(dict(method=m,root=s,seed=seed)|{
                k:g[-1][k]-g[0][k] for k in ("points100","lines100","height","holes","asymmetry","share2")})
    if changes:
        write_csv(path/"completers.csv",changes)
        write_csv(path/"change-summary.csv",statistics(units(changes)))


def analyze(path):
    from .phase513_plots import figures
    games,sections,tails,events,conditioned,pool,curves,details,forks,checks = ([] for _ in range(10))
    for i,job in enumerate(roster()):
        (m,s),seed = unpack(job)
        meta = dict(method=m,root=s,seed=seed)
        folder = directory("games",job)
        done = load(folder/"done.json")
        audit = load(directory("verify",job)/"done.json")
        d = history(folder)
        if (not len(d)==done["count"]==audit["count"] or audit["prefix"]!=min(10000,len(d))
                or d[:-1]["end"].any() or (len(d)!=CAP and not d[-1]["end"])):
            raise ValueError("Replay or duration mismatch")
        x = geometry(d["frame"])
        row,blocks,tail,recoveries = game(meta,d,x)
        if row["score"]!=done["score"] or row["lines"]!=done["lines"]:
            raise ValueError("Score mismatch")
        games.append(row)
        checks.append(meta|audit|dict(digest=done["digest"]))
        sections.extend(blocks)
        tails.extend(tail)
        details.extend(endpoint(meta,d,x))
        curves.extend(checkpoint_curves(meta,d,x))
        events.extend(recoveries)
        conditioned.extend(situations(meta,d,x))
        pool.extend(clips(meta,d,row,recoveries))
        forks.append(meta|dict(outcome="end" if row["top_out"] else "cap")|load(directory("fork",job)/"done.json"))
        save(path/"progress.json",dict(count=i+1))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=i+1)
    for name,rows in (("games",games),("checks",checks),("sections",sections),("tails",tails),
            ("situations",conditioned),("trajectories",curves),("last500",details),("forks",forks)):
        write_csv(path/f"{name}.csv",rows)
    if events:
        write_csv(path/"entries.csv",events)
    roots = units(games)
    write_csv(path/"units.csv",roots)
    write_csv(path/"summary.csv",statistics(roots))
    write_csv(path/"environments.csv",aggregate(games,["method","seed"],list(games[0])[3:]))
    contrasts(path,sections)
    intervals = balanced(sections,["section"])
    write_csv(path/"intervals.csv",intervals)
    write_csv(path/"windows.csv",balanced(tails,["outcome","window"]))
    write_csv(path/"events.csv",balanced(conditioned,["kind"]))
    write_csv(path/"fork-summary.csv",balanced(forks,["outcome"]))
    km = [r for m in METHODS for r in survival([dict(g,condition="100k",policy=m) for g in games if g["method"]==m])]
    write_csv(path/"survival.csv",km)
    save(path/"progress.json",dict(count=75))
    index = representatives(path,games,pool)
    save(path/"progress.json",dict(count=90))
    figures(path,games,roots,curves,intervals,km,index)
    return dict(games=len(games),locks=sum(r["pieces"] for r in games),prefix=sum(r["prefix"] for r in checks),
                restored=sum(r["checked"] for r in checks),clips=len(index),forks=len(forks))
