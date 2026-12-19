"""Validate saved trajectories and compute stream-then-training-root contrasts."""
from statistics import mean
import numpy as np

from .experiment import write_csv
from .phase5_analysis import grouped
from .phase5_catalog import csv_rows
from .phase57_analysis import avg, groups, difference
from .phase58_analysis import values
from .phase58_selection import panel, path_for
from .phase59 import CONTROL, MATCH, STREAMS, OLD, directory, job, primary, load, analysis_roles

KEYS = ["factor","role","split","policy"]
ROOT = KEYS+["root"]
TAGS = (*CONTROL,"R1",*MATCH,"H4")


def policy(tag):
    return "R1" if tag in STREAMS else tag


def source(m,t,choice):
    if not primary(m):
        return "transfer",t
    if t=="H4":
        return "validation",choice["combo_tag"]
    return choice["sources"].get(t,"validation"),t


def fetch(m,t,split,choice):
    formal = split in ("S","L")
    if t in CONTROL:
        return panel(path_for("formal" if formal else "validation",m),t,split)
    stage,tag = ("formal",t) if formal else source(m,t,choice)
    base = directory(stage,job(m,tag))
    start = 20000 if formal else 10000
    result = []
    for seed in range(start,start+{"S":200,"L":50,"short":100,"long":50}[split]):
        items = load(base/f"{seed}.json")
        if seed<start+50:
            s,l = items
            if (s["actions"]!=l["actions"][:2000] or
                    l["pieces"]<=1000 and any(s[k]!=l[k] for k in ("top_out","lines","score"))):
                raise ValueError("Inconsistent shared prefix")
        r = next(r for r in items if r["split"]==split)
        if r["policy"]!=tag or r["seed"]!=seed or r["pieces"]!=len(bytes.fromhex(r["actions"])):
            raise ValueError("Unexpected panel")
        result.append(r)
    return result


def summarize(rows,limit):
    for r in rows:
        clears = [r[f"clears_{n}"] for n in range(1,5)]
        if (r["pieces"]>limit or r["capped"] and r["pieces"]!=limit or
                r["capped"]+r["top_out"]!=1 or sum(clears)+r["skips"]!=r["possible"] or
                r["interventions"]>sum(clears) or sum(10*i*i*n for i,n in enumerate(clears,1))!=r["score"]
                or sum(i*n for i,n in enumerate(clears,1))!=r["lines"]):
            raise ValueError("Inconsistent episode statistics")
    result = values(rows,limit)
    result["multi"] = 1-result["share_1"] if result["share_1"] is not None else None
    for x in range(1000,10001,1000):
        result[f"reach_{x}"] = mean(r["pieces"]>=x for r in rows) if x<=limit else None
    return result


def collapse(rows,keys,fields):
    # For R1, each of three streams contributes one estimate within the root.
    return [dict(zip(keys,key)) | {f:avg(r[f] for r in subset) for f in fields}
            for key,subset in groups(rows,keys).items()]


def dominates(a,b):
    x,y = "pieces","score_per_100"
    return a[x]>=b[x] and a[y]>=b[y] and (a[x]>b[x] or a[y]>b[y])


def compare(path,roots,fields):
    diffs,front = [],[]
    for key,g in groups(roots,["factor","role","split","root"]).items():
        index = {r["policy"]:r for r in g}
        for r in g:
            for base in CONTROL:
                if r["policy"]!=base:
                    diffs.append({k:r[k] for k in ROOT}|dict(base=base)|difference(r,index[base],fields))
    write_csv(path/"paired.csv",diffs)
    keys = KEYS+["base"]
    by = groups(diffs,keys)
    stats = list(grouped(diffs,keys,fields))
    for r in stats:
        xs = [d[r["metric"]] for d in by[tuple(r[k] for k in keys)] if d[r["metric"]] is not None]
        r.update(increased=sum(x>0 for x in xs),equal=sum(x==0 for x in xs),decreased=sum(x<0 for x in xs))
    write_csv(path/"paired-summary.csv",stats)
    averages = collapse(roots,KEYS,["pieces","score_per_100"])
    for g in groups(averages,KEYS[:-1]).values():
        for r in g:
            front.append(dict(r,pareto=int(not any(dominates(other,r) for other in g))))
    write_csv(path/"pareto.csv",front)


def curve(rows,limit):
    # Risk set at each grid point, all censoring at the common administrative end.
    pieces = np.array([r["pieces"] for r in rows])
    capped = np.array([r["capped"] for r in rows],bool)
    for x in range(0,limit+1,10 if limit==1000 else 50):
        yield dict(lock=x,at_risk=int((pieces>=x).sum()),survival=float(((pieces>x)|capped).mean()))


def collect(path,spec,choice,progress):
    old = {(r["factor"],int(r["root"]),int(r["point"]),r["policy"],r["split"]):r
           for r in csv_rows(OLD/"analysis/by-root.csv")}
    records,streams,curves = [],[],[]
    for i,m in enumerate(spec["models"]):
        tags = (*CONTROL,*STREAMS,*MATCH,"H4") if primary(m) else (*CONTROL,choice["winner"])
        for t in tags:
            for split in ("short","long","S","L"):
                panel_data = fetch(m,t,split,choice)
                limit = 1000 if split in ("short","S") else 10000
                vals = summarize(panel_data,limit)
                if t in CONTROL:
                    ref = old[m["factor"],m["root"],m["point"],t,split]
                    for k,v in vals.items():
                        if k in ref and v is not None and abs(float(ref[k])-v)>1e-7:
                            raise ValueError(f"Archive mismatch in {k}")
                meta = dict(factor=m["factor"],point=m["point"],root=m["root"],split=split,
                            policy=policy(t),stream=t,rng=STREAMS.get(t))
                for r in panel_data:
                    records.append({k:v for k,v in r.items() if k not in ("actions","tail","elapsed")}|meta)
                for role in analysis_roles(m,t,choice["winner"]):
                    streams.append(dict(**meta,role=role,**vals))
                    curves.extend(dict(**meta,role=role,**s) for s in curve(panel_data,limit))
        if progress(int(38*(i+1)/len(spec["models"]))):
            return
    fields = list(vals)
    roots = collapse(streams,ROOT,fields)
    if len(roots)!=420 or len(records)!=44400:
        raise ValueError(f"Bad counts {len(roots)} / {len(records)}")
    write_csv(path/"episodes.csv",records)
    write_csv(path/"by-stream.csv",streams)
    write_csv(path/"by-root.csv",roots)
    write_csv(path/"summary.csv",grouped(roots,KEYS,fields))
    survival = collapse(curves,ROOT+["lock"],["at_risk","survival"])
    write_csv(path/"survival.csv",survival)
    compare(path,roots,fields)
    return roots,survival
