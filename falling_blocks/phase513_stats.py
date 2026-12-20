"""Post-game summaries. None of these measurements reach a policy."""
from statistics import mean, median, stdev

import numpy as np

from .phase513_fork import severity
from .phase5_behavior import FEATURES
from .phase57_analysis import groups
from .phase59_risk import states

METHODS = ("B","D","H")
REACH = (1000,5000,10000,20000,30000,50000,75000,100000)
WINDOWS = (10,30,50,100,500)
PIECES = "IOTSZJL"


def avg(items):
    sample = [float(x) for x in items if x is not None]
    return mean(sample) if sample else None


def aggregate(rows,keys,fields):
    return [dict(zip(keys,group))|{k:avg(r[k] for r in g) for k in fields}
            for group,g in groups(rows,keys).items()]


def units(rows):
    # H has one observation per environment and no training-root dimension.
    fields = list(rows[0])[3:]
    nn = aggregate([r for r in rows if r["method"]!="H"],["method","root"],fields)
    return [dict(method=r["method"],unit=r["root"],kind="training")|{f:r[f] for f in fields} for r in nn]+[
        dict(method="H",unit=r["seed"],kind="environment")|{f:r[f] for f in fields}
        for r in rows if r["method"]=="H"]


def statistics(rows):
    stats = []
    for (method,),g in groups(rows,["method"]).items():
        for k in list(rows[0])[3:]:
            v = [r[k] for r in g if r[k] is not None]
            stats.append(dict(method=method,kind=g[0]["kind"],metric=k,n=len(v),mean=avg(v),
                              median=median(v) if v else None,sd=stdev(v) if len(v)>1 else None,
                              minimum=min(v,default=None),maximum=max(v,default=None)))
    return stats


def balanced(rows,keys,limit=10000):
    fields = list(rows[0])[3+len(keys):]
    result = []
    for g,subset in groups(rows,["method",*keys]).items():
        by_root = aggregate(subset,["root"],fields)
        result.append(dict(zip(["method",*keys],g),games=len(subset),roots=len(by_root) if g[0]!="H" else None,
                 complete=sum(r["pieces"]==limit for r in subset) if "section" in keys else None)|
                 {k:avg(r[k] for r in by_root) for k in fields})
    return result


def streak(mask):
    change = np.diff(np.r_[0,mask,0].astype(int))
    starts,ends = np.where(change==1)[0],np.where(change==-1)[0]
    if not len(starts):
        return 0,None
    j = np.argmax(ends-starts)
    return int(ends[j]-starts[j]),int(starts[j])+1


def risk(x,terminal):
    live = x[:len(x)-int(terminal)]
    dangerous,safe = states(live)
    firsts = np.flatnonzero(dangerous & ~np.r_[False,dangerous[:-1]]) if len(live) else []
    levels = severity(live)
    events = []
    for i in firsts:
        recover = np.flatnonzero(safe[i+1:i+101])
        outcome = "success" if len(recover) else "failure" if terminal or i+101<=len(live) else "censored"
        events.append(dict(step=int(i)+1,level=float(levels[i]),result=outcome,
                           delay=int(recover[0])+1 if len(recover) else None))
    valid = [e for e in events if e["result"]!="censored"]
    return dict(first_risk=events[0]["step"] if events else None,exposed=int(bool(events)),
                entries=len(events),per_1000=1000*len(events)/max(1,len(live)),
                residence=int(dangerous.sum()),risk_fraction=float(dangerous.mean()) if len(live) else None,
                recovery=avg(e["result"]=="success" for e in valid),
                failure=avg(e["result"]=="failure" for e in valid),delay=avg(e["delay"] for e in valid),
                unresolved=len(events)-len(valid),peak_risk=float(levels.max()) if len(live) else 0,
                peak_step=int(levels.argmax())+1 if len(live) else None),events


def describe(d,x):
    a,col,lines = d["frame"][:,:3].T
    counts = np.bincount(lines,minlength=5)[1:]
    score = int(10*counts@np.arange(1,5)**2)
    n = len(d)
    possible = int((d["possible"]>0).sum())
    total = int(lines.sum())
    r = dict(pieces=n,score=score,lines=total,points100=100*score/n,lines100=100*total/n,
             hold=float((a>=40).mean()),skip=1-float(counts.sum())/possible if possible else None,
             candidates=float(d["count"].mean()),value=float(d["value"].mean()),gap=float(d["gap"].mean()),
             **dict(zip(FEATURES,x.mean(0).tolist())))
    for j,count in enumerate(counts,1):
        r[f"count{j}"] = int(count)
        r[f"share{j}"] = float(count/counts.sum()) if counts.sum() else None
        r[f"contribution{j}"] = j*int(count)/total if total else None
    occupancy = np.unpackbits(d["frame"][:,3:],axis=1).reshape(-1,20,10).mean((0,1))
    for j,v in enumerate(occupancy):
        r[f"column{j}"] = float(v)
        r[f"left_edge{j}"] = float((col==j).mean())
    r["asymmetry"] = float(occupancy[:5].mean()-occupancy[5:].mean())
    return r


def game(meta,d,x):
    lines = d["frame"][:,2]
    end = int(d[-1]["end"])
    risk_data,events = risk(x,end)
    row = meta|describe(d,x)|risk_data|dict(top_out=end,capped=1-end,
              longest_dry=streak(lines==0)[0],max_holes=int(x[:,2].max()),max_height=int(x[:,0].max()),
              **{f"reach{t}":int(len(d)>=t) for t in REACH})
    sections = [meta|dict(section=i//10000+1)|describe(d[i:i+10000],x[i:i+10000])
                for i in range(0,len(d),10000)]
    tail = []
    for length in WINDOWS:
        j = max(0,len(d)-length)
        desc = describe(d[j:],x[j:])
        tail.append(meta|dict(outcome="end" if end else "cap",window=length,
                    hole_gain=float(x[-1,2]-(x[j-1,2] if j else 0)),
                    blocked=float((x[j:,6]>=16).mean()),minimum_candidates=int(d["count"][j:].min()))|desc)
    return row,sections,tail,[meta|e for e in events]


def situations(meta,d,x):
    # Before each lock. Include counts of zero when calculating large-clear rates.
    previous = np.vstack((np.zeros(7),x[:-1]))
    lines = d["frame"][:,2]
    for kind in ("all","3","4","tail"):
        if kind=="tail" and not d[-1]["end"]:
            continue
        subset = np.arange(len(d))
        if kind=="tail":
            subset = subset[-100:]
        elif kind!="all":
            subset = np.flatnonzero(lines==int(kind))
        data = d[subset]
        yield meta|dict(kind=kind,pieces=len(data),events_per_1000=1000*len(data)/len(d),
              hold=float((data["frame"][:,0]>=40).mean()) if len(data) else None,
              **{name:float((data["piece"]==i).mean()) if len(data) else None for i,name in enumerate(PIECES,2)},
              **dict(zip(FEATURES,previous[subset].mean(0).tolist() if len(data) else [None]*7)))


def clips(meta,d,row,events):
    yield meta|dict(label="score",step=len(d),priority=row["score"])
    yield meta|dict(label="longest",step=len(d),priority=len(d))
    if row["top_out"]:
        yield meta|dict(label="end",step=len(d),priority=0)
    if row["peak_step"]:
        yield meta|dict(label="peak",step=row["peak_step"],priority=row["peak_risk"])
    for e in events:
        if e["result"]=="success":
            yield meta|dict(label="recovery",step=e["step"],priority=e["level"])
    for j in (3,4):
        where = np.flatnonzero(d["frame"][:,2]==j)
        if len(where):
            yield meta|dict(label=f"clear{j}",step=int(where[0])+1,priority=0)
    n,at = streak(d["frame"][:,2]>=2)
    if n>=2:
        yield meta|dict(label="consecutive",step=at,priority=n)


def roster_clips(games,candidates):
    selected = []
    for m in METHODS:
        subset = sorted((r for r in games if r["method"]==m),key=lambda r:(r["root"],r["seed"]))
        roots = aggregate(subset,["root"],["pieces"])
        mid = median(r["pieces"] for r in roots)
        root = next(r["root"] for r in roots if r["pieces"]==mid)
        central = sorted((r for r in subset if r["root"]==root),key=lambda r:r["score"])[2]
        for label in ("score","longest","peak","recovery","end","clear3","clear4","consecutive"):
            valid = [r for r in candidates if r["method"]==m and r["label"]==label]
            if valid:
                selected.append(min(valid,key=lambda r:(-r["priority"],r["root"],r["seed"],r["step"])))
        for name,seed in [("typical",central["seed"]),("paired",20000)]:
            selected.append(dict(method=m,root=root,seed=seed,label=name,step=1,priority=0))
    return selected
