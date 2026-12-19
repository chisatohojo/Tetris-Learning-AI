"""Report one observation per training root, with separate censored evaluation panels."""
from time import perf_counter

import numpy as np

from .experiment import write_csv
from .phase5_analysis import grouped
from .phase5_behavior import geometry, FEATURES
from .phase57_analysis import metrics, groups, difference
from .phase58 import OUT, ALL, save, load
from .phase58_selection import panel, path_for, freeze
from .phase58_errors import analyze_errors
from .phase58_clips import generate, primary_clips

KEYS = ["factor","role","split","policy"]


def terminal(rows):
    games = [np.frombuffer(bytes.fromhex(r["tail"]),np.uint8).reshape(-1,28)
             for r in rows if r["top_out"]]
    if not games:
        return
    data = np.concatenate(games)
    offsets = np.concatenate([np.arange(1-len(g),1) for g in games])
    features = geometry(data)
    for off in np.unique(offsets):
        take = offsets==off
        frame = data[take]
        yield dict(offset=int(off),games=len(frame),hold=float((frame[:,0]>=40).mean()),
                   lines=float(frame[:,2].mean()),**dict(zip(FEATURES,features[take].mean(0).tolist())))


def values(rows,limit):
    result = metrics(rows,limit)
    count = sum(r["interventions"] for r in rows)
    eligible = count+sum(r["skips"] for r in rows)
    locks = sum(r["pieces"] for r in rows)
    timed = all(r["policy_s"] is not None for r in rows)
    seconds = sum(r["policy_s"] for r in rows) if timed else None
    return dict(**result,interventions=count/len(rows),eligible=eligible/len(rows),
                intervention_rate=count/eligible if eligible else None,
                interventions_per_lock=count/locks,policy_s=seconds,policy_pps=locks/seconds if seconds else None)


def paired(rows,fields,chosen):
    for key,group in groups(rows,["factor","role","split","root"]).items():
        index = {r["policy"]:r for r in group}
        for tag,r in index.items():
            if tag=="P0":
                continue
            for base in (("P0","P1") if tag==chosen else ("P0",)):
                yield dict(zip(["factor","role","split","root"],key),policy=tag,base=base,
                           **difference(r,index[base],fields))


def summaries(path,rows,chosen):
    fields = [k for k in rows[0] if k not in (*KEYS,"root","point")]
    write_csv(path/"by-root.csv",rows)
    write_csv(path/"summary.csv",grouped(rows,KEYS,fields))
    differences = list(paired(rows,fields,chosen))
    write_csv(path/"paired.csv",differences)
    keys = KEYS+["base"]
    details = groups(differences,keys)
    stats = list(grouped(differences,keys,fields))
    for r in stats:
        vals = [v[r["metric"]] for v in details[tuple(r[k] for k in keys)] if v[r["metric"]] is not None]
        r.update(increased=sum(x>0 for x in vals),decreased=sum(x<0 for x in vals),equal=sum(x==0 for x in vals))
    write_csv(path/"paired-summary.csv",stats)


def analyze(path):
    start = perf_counter()
    spec = load(OUT/"manifest.json")
    chosen = freeze(spec)["policy"]
    # The 80% marker is published only after all tables and figures have closed.
    marker = path/"progress.json"
    if marker.exists() and load(marker)["count"]==80 and (path/"errors-500.png").exists():
        return finish(path,spec,chosen,start)
    seeds,episodes,ends,cost = [],[],[],[]
    def progress(n):
        save(path/"progress.json",dict(count=n))
        return (path/"pause.request").exists()
    for i,m in enumerate(spec["models"]):
        meta = {k:m[k] for k in ("factor","root","point")}
        for stage,tags,splits in [("validation",ALL,("short","long")),("formal",("P0","P1",chosen),("S","L"))]:
            base = path_for(stage,m)
            for tag in tags:
                seconds = n = 0
                for split in splits:
                    rows = panel(base,tag,split)
                    cols = dict(**meta,policy=tag,split=split)
                    for r in rows:
                        episodes.append(cols|{k:v for k,v in r.items() if k not in ("actions","tail","elapsed")})
                        if r["elapsed"]:
                            seconds += r["elapsed"]
                            n += r["pieces"]
                    vals = values(rows,1000 if split in ("short","S") else 10000)
                    last = list(terminal(rows))
                    for role in m["roles"]:
                        seeds.append(dict(**cols,role=role,**vals))
                        ends.extend(dict(**cols,role=role,**v) for v in last)
                cost.append(dict(**meta,policy=tag,stage=stage,locks=n,worker_s=seconds or None,
                                 end_to_end_pps=n/seconds if seconds else None))
        if progress(int(45*(i+1)/len(spec["models"]))):
            return dict(paused=True,placements=i+1)
    if len(episodes)!=1800*len(spec["models"]) or len(seeds)!=400:
        raise ValueError("Missing evaluation results")
    write_csv(path/"episodes.csv",episodes)
    write_csv(path/"cost.csv",cost)
    summaries(path,seeds,chosen)
    write_csv(path/"terminal.csv",ends)
    write_csv(path/"terminal-summary.csv",grouped(ends,KEYS+["offset"],["games","hold","lines",*FEATURES]))
    errors = analyze_errors(path,spec)
    if progress(65):
        return dict(paused=True,placements=65)
    from .phase58_plots import figures
    figures(path,seeds,errors,ends,chosen)
    if progress(80):
        return dict(paused=True,placements=80)
    return finish(path,spec,chosen,start)


def finish(path,spec,chosen,start):
    clips = generate(path,spec,chosen)
    write_csv(path/"replay-index.csv",clips)
    extra = primary_clips(path,spec,chosen)
    return dict(episodes=1800*len(spec["models"]),models=len(spec["models"]),verified=len(clips),primary=extra,
                elapsed=perf_counter()-start,choice=chosen)
