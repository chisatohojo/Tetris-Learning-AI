"""Pair each transition with its own historical continuation before aggregation."""
from statistics import mean
import numpy as np

from .experiment import write_csv
from .phase57_analysis import groups
from .phase513_play import read
from .phase516 import TIMES,LENGTHS,ROOTS,guests,directory,jobs,load,save
from .phase516_play import depth
from .phase516_tables import means,stats,archive_tables

ID = ("source","receiver","kind","horizon","duration")
MAIN = ("score","lines","n2","n3","n4","hit3","hit4","holes","height","alive","kept","at_origin")


def endpoints(trace,h,times=TIMES,duration=0):
    if not len(trace) or (len(trace)<max(times) and not trace["end"][-1]) or trace["end"][:-1].any():
        raise ValueError("Invalid trajectory")
    initial = depth(np.array(h))
    col = int(initial.argmax()) if initial.max()>=2 else None
    w = depth(trace["h"])
    main = np.where(w.max(1)>=2,w.argmax(1),-1)
    lines = trace["lines"].astype(int)
    points = 10*lines**2
    start = 0
    for t in times:
        n = min(t,len(lines))
        a = lines[:n]
        multi = np.flatnonzero(a>=2)
        counts = np.bincount(a,minlength=5)
        first = int(multi[0]+1) if len(multi) else None
        end = bool(trace["end"][n-1])
        value = dict(horizon=t,locks=n,score=int(points[:n].sum()),lines=int(a.sum()),
            **{f"n{k}":int(counts[k]) for k in range(1,5)},first=first,has_multi=int(bool(len(multi))),
            hit3=int(counts[3]>0),hit4=int(counts[4]>0),alive=int(not end),
            holes=int(trace["holes"][n-1]),height=int(trace["h"][n-1].max()),
            center=int(trace["h"][n-1,3:7].max()),deep=int(w[n-1].max()),
            kept=None,moved=None,age=None,at_origin=None,
            block100=100*int(points[start:n].sum())/(t-start),
            block3_100=100*int((a[start:n]==3).sum())/(t-start),
            block4_100=100*int((a[start:n]==4).sum())/(t-start))
        if col is not None:
            lost = np.flatnonzero(w[:n,col]<2)
            value.update(kept=int(not len(lost)),age=int(lost[0]) if len(lost) else n,
                         moved=int(((main[:n]>=0)&(main[:n]!=col)).any()),
                         at_origin=int(((a==4)&(trace["col"][:n]==col)).any()))
        if duration:
            value.update(prefix=int(points[:duration].sum()),post=int(points[duration:n].sum()),
                         **{f"prefix{k}":int((a[:duration]==k).sum()) for k in range(1,5)},
                         **{f"post{k}":int((a[duration:]==k).sum()) for k in range(1,5)})
        start = t
        yield value


def differences(v,ref,names,prefix="diff_"):
    return {prefix+k:v[k]-ref[k] if v[k] is not None and ref[k] is not None else None for k in names}


def collapse(rows,keys,metrics):
    """Unit-level paired summaries. W/L are positive/negative signs, not desirability."""
    for key,g in groups(rows,keys).items():
        head = dict(zip(keys,key))
        for k in metrics:
            vals = [r[k] for r in g]
            valid = [x for x in vals if x is not None]
            yield head|dict(metric=k,positive=sum(x>0 for x in valid),negative=sum(x<0 for x in valid),
                            ties=valid.count(0))|stats(vals)


def summarize(path,name,rows):
    write_csv(path/f"{name}.csv",rows)
    fields = [k for k in rows[0] if k not in (*ID,"step","seed")]
    diffs = [k for k in fields if k.startswith(("diff_","vs1_"))]
    paired = diffs+list(MAIN)
    games = list(means(rows,(*ID,"seed"),("step",)))
    write_csv(path/f"{name}-games.csv",games)
    write_csv(path/f"{name}-within.csv",collapse(rows,(*ID,"seed"),paired))
    write_csv(path/f"{name}-between.csv",collapse(games,ID,fields))
    cells = list(means(games,ID,("seed",)))
    write_csv(path/f"{name}-cells.csv",cells)
    # Equal weight for conditions (also for A/B/C in the 7:7:6 subset).
    balanced = list(means(games,("source","receiver","horizon","duration","seed"),("kind",)))
    keys = ("source","receiver","horizon","duration")
    matrix = list(means(balanced,keys,("seed",)))
    write_csv(path/f"{name}-matrix.csv",matrix)
    write_csv(path/f"{name}-paired.csv",collapse(balanced,keys,paired))
    return matrix,cells


def marginal(matrix):
    for (t,),g in groups(matrix,("horizon",)).items():
        if len(g)!=25:
            raise ValueError("Missing source or controller")
        for k in MAIN:
            total = mean(r[k] for r in g)
            src = {s:mean(r[k] for r in g if r["source"]==s)-total for s in ROOTS}
            rec = {s:mean(r[k] for r in g if r["receiver"]==s)-total for s in ROOTS}
            for r in g:
                s,m = r["source"],r["receiver"]
                yield dict(horizon=t,metric=k,source=s,receiver=m,grand=total,
                           origin=src[s],controller=rec[m],interaction=r[k]-total-src[s]-rec[m])


def collect(path):
    samples,relay,swaps = [],[],[]
    unique = 0
    for job in jobs():
        for v in load(directory("sample",job)/"done.json")["items"]:
            samples.append(v)
            meta = {k:v[k] for k in ("source","seed","kind","step")}
            s,i = v["source"],v["step"]
            runs = read(directory("relay",job)/f"{i}.bin")
            own = list(endpoints(runs[s],v["h"]))
            for m in ROOTS:
                for a,b in zip(endpoints(runs[m],v["h"]),own):
                    relay.append(meta|dict(receiver=m,duration=0)|a|differences(a,b,MAIN))
            if not v["short"]:
                continue
            for m in guests(s):
                record = read(directory("swap",job)/f"{i}-{m}.bin")
                unique += len(record["extra"])
                for length in LENGTHS:
                    key = record["routes"][length]
                    trace = record["extra"][key] if key else runs[s]
                    if not np.array_equal(trace[:length],runs[m][:length]):
                        raise ValueError("Different guest interval")
                    test = list(endpoints(trace,v["h"],TIMES[2:],length))
                    control = list(endpoints(runs[s],v["h"],TIMES[2:],length))
                    if length==1:
                        single = test
                    for a,b,c in zip(test,control,single):
                        metrics = MAIN+("prefix","post","prefix2","prefix3","prefix4","post2","post3","post4")
                        swaps.append(meta|dict(receiver=m,duration=length)|a|differences(a,b,metrics)|
                                     differences(a,c,MAIN,"vs1_"))
        save(path/"progress.json",dict(count=10+len(samples)//100,root=s))
        if (path/"pause.request").exists():
            return None
    return samples,relay,swaps,unique


def interpret(path,matrix,cells,swaps):
    write_csv(path/"decomposition.csv",marginal(matrix))
    # Compare other vs own boards as a recipient; separately compare switching vs staying.
    results = []
    for t in TIMES:
        for i in ROOTS:
            own = next(r for r in matrix if r["source"]==r["receiver"]==i and r["horizon"]==t)
            incoming = [r for r in matrix if r["source"]!=i and r["receiver"]==i and r["horizon"]==t]
            outgoing = [r for r in matrix if r["source"]==i and r["receiver"]!=i and r["horizon"]==t]
            for label,g in (("incoming",incoming),("outgoing",outgoing)):
                results.append(dict(root=i,horizon=t,group=label,home=own["score"],
                    home3=own["n3"],home4=own["n4"],other_vs_home=mean(r["score"] for r in g)-own["score"],
                    **{k:mean(r[k] for r in g) for k in (*MAIN,"block100","block3_100","block4_100",
                                                       "diff_score","diff_n3","diff_n4")}))
    write_csv(path/"transfer.csv",results)
    kinds = []
    for kind,root,goal in (("D",ROOTS[2],3),("E",ROOTS[3],4)):
        for r in cells:
            if r["kind"]==kind and r["source"]==root:
                kinds.append(dict(**r,target=r[f"hit{goal}"],gain=r[f"diff_hit{goal}"]))
    write_csv(path/"preparation.csv",kinds)
    # Distinct within-position win/loss counts are descriptive, not replicate counts.
    write_csv(path/"swap-signs.csv",collapse(swaps,("source","receiver","horizon","duration"),
                                            ["diff_score","diff_post3","vs1_score"]))


def analyze(path):
    from .phase516_plots import figures,examples
    history,models = archive_tables(path)
    save(path/"progress.json",dict(count=10,root="履歴"))
    data = collect(path)
    if data is None:
        return dict(paused=True,placements=10)
    samples,relay,swaps,unique = data
    write_csv(path/"panel.csv",samples)
    matrix,cells = summarize(path,"relay",relay)
    save(path/"progress.json",dict(count=55,root="交代"))
    if (path/"pause.request").exists():
        return dict(paused=True,placements=55)
    temporary,_ = summarize(path,"swap",swaps)
    interpret(path,matrix,cells,swaps)
    save(path/"progress.json",dict(count=75,root="図表"))
    figures(path,history,models,matrix,cells,temporary)
    if (path/"pause.request").exists():
        return dict(paused=True,placements=75)
    clips = examples(path,samples,relay,swaps)
    return dict(count=100,locks=sum(r["total"] for r in history["summary"]),states=len(samples),
                reused=sum(r["shared"] for r in samples),relay=len(relay)//6,swap=len(swaps)//4,
                distinct_returns=unique,clips=clips,ends=sum(1-r["alive"] for r in relay+swaps if r["horizon"]==500))
