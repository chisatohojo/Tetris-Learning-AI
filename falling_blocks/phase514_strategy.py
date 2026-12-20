"""Retrospective measurements only. Keep holds, gaps and risk windows across block boundaries."""
import numpy as np

from .phase514 import BASE, CAP, directory, load, source, unpack
from .phase513_analysis import checkpoint_curves
from .phase513_play import history
from .phase513_stats import FEATURES, PIECES, describe, risk, clips, streak, avg
from .phase513_fork import severity
from .phase59_risk import states
from .phase5_behavior import geometry


def conditional(v,mask):
    return float(v[mask].mean()) if mask.any() else None


def context(d):
    swap = d["frame"][:,0]>=40
    idx = np.arange(1,len(d)+1)
    last = np.maximum.accumulate(np.where(swap,idx,0))
    held = np.r_[np.uint8(0),d["current"]][last]
    before = np.r_[np.uint8(0),held[:-1]]
    if np.any((d["piece"]!=np.where(swap,before,d["current"])) & (~swap | (before!=0))):
        raise ValueError("Held piece disagrees with lock")
    clears = np.flatnonzero(d["frame"][:,2])
    gaps = np.zeros(len(d),int)
    gaps[clears[1:]] = np.diff(clears)
    return held,before,gaps


def metrics(d,x,held,before,gaps):
    row = describe(d,x)
    swap = d["frame"][:,0]>=40
    current = d["current"]==2
    used = d["piece"]==2
    lines = d["frame"][:,2]
    row.update(i_held=float((held==2).mean()),i_stored=conditional(swap,current),
               i_retrieved=conditional(swap & (before==2),used),
               i_clear=conditional(lines>0,used),i_four=conditional(lines==4,used),
               consecutive=conditional(gaps==1,gaps>0),interval=conditional(gaps,gaps>0),
               opportunities=int((d["possible"]>0).sum()),max_holes=int(x[:,2].max()),
               max_height=int(x[:,0].max()),longest_dry=streak(lines==0)[0])
    for j in range(1,5):
        row[f"points_share{j}"] = 10*j*j*row[f"count{j}"]/row["score"] if row["score"] else None
    empty = np.zeros(10,int)
    for i in range(0,len(d),10000):
        occupied = np.unpackbits(d["frame"][i:i+10000,3:],axis=1).reshape(-1,20,10)
        empty += (~occupied.any(axis=1)).sum(0)
    row.update({f"empty{j}":float(e/len(d)) for j,e in enumerate(empty)})
    return row


def clear_context(meta,d,x,before):
    for n in range(1,5):
        ids = np.flatnonzero(d["frame"][:,2]==n)
        data = d[ids]
        prev = x[ids-1].copy()
        if len(ids) and ids[0]==0:
            prev[0]=0
        def proportion(mask):
            return float(mask.mean()) if len(ids) else None
        row = meta|dict(kind=n,pieces=len(ids),hold=proportion(data["frame"][:,0]>=40),
                        held_I=proportion(before[ids]==2))
        for i,k in enumerate(PIECES,2):
            row[k] = proportion(data["piece"]==i)
        for j in range(10):
            row[f"left_edge{j}"] = proportion(data["frame"][:,1]==j)
        for prefix,arr in (("pre",prev),("post",x[ids])):
            for j,k in enumerate(FEATURES):
                row[f"{prefix}_{k}"] = float(arr[:,j].mean()) if len(ids) else None
        yield row


def peak_recovery(live):
    danger,safe = states(live)
    levels = severity(live)
    for i in sorted(np.flatnonzero(danger),key=lambda j:-levels[j]):
        recovery = np.flatnonzero(safe[i+1:i+101])
        if len(recovery):
            return dict(step=int(i)+1,priority=float(levels[i]),delay=int(recovery[0])+1)
    return None


def inspect(path,job):
    key,seed = unpack(job)
    meta = dict(method=key[0],root=key[1],seed=seed)
    directory_game = directory("games",job)
    d = history(directory_game,source(job))
    end = int(d["end"][-1])
    x = np.empty((len(d),7))
    for i in range(0,len(d),BASE):
        if (path/"pause.request").exists():
            return dict(paused=True,placements=i)
        x[i:i+BASE] = geometry(d["frame"][i:i+BASE])
    stats,events = risk(x,end)
    aux = context(d)
    row = meta|metrics(d,x,*aux)|stats|dict(top_out=end,capped=1-end,
             **{f"reach{t}":int(len(d)>=t) for t in range(BASE,CAP+1,BASE)})
    expected = load(directory_game/"done.json")
    if (len(d)!=expected["count"] or end!=(expected["end"]=="top_out")
            or any(row[k]!=expected[k] for k in ("score","lines"))):
        raise ValueError("Strategy totals differ from game")
    sections = []
    for i in range(0,len(d),BASE):
        s = slice(i,i+BASE)
        section = meta|dict(section=i//BASE+1)|metrics(d[s],x[s],*(a[s] for a in aux))
        entries = [e for e in events if i<e["step"]<=i+BASE]
        section.update(entries=len(entries),unresolved=sum(e["result"]=="censored" for e in entries),
                       recovery=avg(e["result"]=="success" for e in entries if e["result"]!="censored"))
        sections.append(section)
    live = x[:len(x)-end]
    pool = list(clips(meta,d,row,[]))
    recovery = peak_recovery(live)
    if recovery:
        pool.append(meta|dict(label="recovery",step=recovery["step"],priority=recovery["priority"]))
    return dict(count=len(d),game=row,sections=sections,events=[meta|e for e in events],
                peak_recovery=recovery,candidates=pool,curves=list(checkpoint_curves(meta,d,x)),
                clears=list(clear_context(meta,d,x,aux[1])))
