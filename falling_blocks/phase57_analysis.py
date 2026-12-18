"""Root-level growth, game-clustered interventions and verified presentation clips."""
from collections import defaultdict
from statistics import mean, median
from time import perf_counter
import json

from .phase57 import OUT, OLD, M, MAJOR, POINTS, STAGES, load, save, location, folder
import numpy as np
import torch

from .atomic import replace
from .env import FallingBlocks, Settings
from .experiment import write_csv, survival
from .phase5_analysis import grouped
from .phase5_behavior import geometry, FEATURES
from .phase5_catalog import csv_rows
from .phase56_evaluation import explain
from .phase56_audit import check_links
from .phase57_evaluation import batches, legacy, summarize_game, check_old, model, basics, snapshot
from .q_rewards import RECORD
from .q_variant_training import load_recovery
from .replay import Recorder, verify

DEST = OUT/"analysis"
REACH = (50,100,200,500,1000,2000,3000,5000,10000)
LINES = (100,500,1000,2000,3000)


def groups(rows, keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def avg(values):
    data = [v for v in values if v is not None]
    return mean(data) if data else None


def metrics(rows,limit):
    values = {k:avg(r[k] for r in rows) for k in
              ("score","lines","pieces","hold_rate","top_out","capped","q","v","first","after","second",*FEATURES)}
    locks = sum(r["pieces"] for r in rows)
    for field in ("lines","score"):
        values[field+"_per_100"] = mean(100*r[field]/r["pieces"] for r in rows)
        values[field+"_pooled"] = 100*sum(r[field] for r in rows)/locks
    for field in ("pieces","lines"):
        values["median_"+field] = median(r[field] for r in rows)
    for point in REACH:
        values[f"reach_{point}"] = mean(r["pieces"]>=point for r in rows) if point<=limit else None
    for lines in LINES:
        # A lock adds four cells. No game can clear more than 0.4 rows per lock on average.
        values[f"lines_{lines}"] = mean(r["lines"]>=lines for r in rows) if 10*lines<=4*limit else None
    totals = [sum(r[f"clears_{n}"] for r in rows) for n in range(1,5)]
    for n,v in enumerate(totals,1):
        values[f"share_{n}"] = v/sum(totals) if sum(totals) else None
    possible, skips = (sum(r[k] for r in rows) for k in ("possible","skips"))
    return values | dict(skip_rate=skips/possible if possible else None, opportunity=possible/locks,
                         skip_lines5=sum(r["next5"] for r in rows)/skips if skips else None,
                         skip_clear5=sum(r["next5_any"] for r in rows)/skips if skips else None)


def panel_rows(job,point,split):
    if point==M:
        for old,data in legacy(job,split):
            row = summarize_game(data,old["top_out"],old["seed"])
            check_old(row,old)
            yield row,data
        return
    base = folder(split,job)
    for row,(seed,data) in zip(load(base/f"{point}.json"),batches(base,point),strict=True):
        if seed!=row["seed"] or len(data)!=row["pieces"] or row["score"]!=basics(data,row["top_out"],seed)["score"]:
            raise ValueError("Formal history mismatch")
        yield row,data


def terminal_rows(data):
    frame = data["frame"][-30:]
    stats = geometry(frame)
    for i, (action,col,lines) in enumerate(frame[:,:3]):
        yield dict(offset=i-len(frame)+1,hold=int(action>=40),column=int(col),lines=int(lines),
                   skip=int(data["possible"][i-len(frame)] and not lines),
                   **dict(zip(FEATURES,stats[i].tolist())))


def panel(job,point,split):
    n, cap = (200,1000) if split=="S" else (50,10000)
    rows, ending = [], []
    for row,data in panel_rows(job,point,split):
        if row["top_out"]:
            ending.extend(terminal_rows(data))
        elif row["pieces"]!=cap:
            raise ValueError("Unexpected censoring")
        rows.append(row)
    if [r["seed"] for r in rows]!=list(range(20000,20000+n)):
        raise ValueError("Incomplete benchmark")
    km = list(survival([r | dict(policy=job[0],condition=split) for r in rows]))
    trends = [dict(offset=t,games=len(g),**{k:mean(r[k] for r in g) for k in g[0] if k!="offset"})
              for (t,),g in groups(ending,["offset"]).items()]
    return rows,metrics(rows,cap),km,trends


def difference(a,b,fields):
    return {k:a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in fields}


def paired(fixed,fields):
    index = {(r["factor"],r["root"],r["split"],r["point"]):r for r in fixed}
    for (f,s,split,p),r in index.items():
        common = dict(root=s,split=split,point=p)
        if p>M:
            yield common | dict(contrast=f+" minus 1M") | difference(r,index[f,s,split,M],fields)
        if f=="D":
            yield common | dict(contrast="D minus C") | difference(r,index["C",s,split,p],fields)


def audit(job):
    run = location(OUT,*job)
    old = location(OLD,*job)
    done = load(run/"done.json")
    start = load(old/"done.json")
    expected = dict(start["metadata"],config=dict(start["metadata"]["config"],pieces=5*M,checkpoints=POINTS))
    if (done["metadata"]!=expected or done["updates"]!=1247500 or done["start_placements"]!=M
            or done["placements"]!=5*M or done["diagnostic_batches"]!=4990
            or sorted(int(f.stem) for f in (run/"models").glob("*.pt"))!=POINTS
            or len(list((run/"recovery").glob("*.pt")))!=3):
        raise ValueError("Unexpected training or retention settings")
    state = load_recovery(run/"recovery")
    if state["updates"]!=1247500 or state["replay"]["cursor"]!=0:
        raise ValueError("Missing final state")
    data = state["replay"]["storage"].numpy()
    rewards = np.memmap(run/"rewards.bin", RECORD, "r")
    if (len(rewards)!=4*M or rewards["truncated"][:-8].any() or
            not np.array_equal(rewards["truncated"][-8:],~rewards["terminal"][-8:])):
        raise ValueError("Continuation boundary mismatch")
    np.testing.assert_array_equal(rewards["delta"][-200000:],data[:,-3])
    np.testing.assert_array_equal(rewards["total"],rewards["delta"]+int(job[0]=="D"))
    linked = sum(check_links(data,8,i) for i in range(0,len(data),4096))
    for point,src in [(M,old),(5*M,run)]:
        ref = torch.load(src/f"recovery/{point:07}.pt",map_location="cpu",weights_only=False)["online"] if point==M else state["online"]
        light = torch.load(run/f"models/{point:07}.pt",map_location="cpu",weights_only=True)
        if not all(torch.equal(v,light["online"][k]) for k,v in ref.items()):
            raise ValueError("Inconsistent lightweight weights")
    records = list(map(json.loads,(run/"training.jsonl").read_text().splitlines()))
    if [r["placements"] for r in records]!=list(range(M+1000,5*M+1,1000)) or any(
            abs(r["epsilon"]-.05)>1e-10 or r["updates"]!=r["placements"]//4-2500 for r in records):
        raise ValueError("Incorrect learning schedule")
    return records,dict(links=linked,elapsed=done["new_elapsed_s"],rate=done["pieces_per_s"])


def clip(job,point,seed,suffix,actions,event=None):
    name = f"{job[0]}-{job[1]}-{point}-{suffix}.jsonl"
    path = location(OUT,*job)/"evaluation/replays"/name
    path.parent.mkdir(parents=True,exist_ok=True)
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=seed)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w",encoding="utf-8") as stream:
        rec = Recorder(stream,env,obs,info,dict(model=point,intervention=event or {}))
        for a in actions:
            result = env.step(int(a))
            rec.step(int(a),result)
            info = result[4]
        rec.finish(info["end_reason"] or "user_quit",info["steps"])
    with temporary.open(encoding="utf-8") as stream:
        verify(stream)
    replace(temporary,path)
    step = event["step"] if event else 1
    decision = explain(path,step)
    return dict(factor=job[0],root=job[1],point=point,seed=seed,label=suffix,step=step,
                action=decision["action"],path=path.relative_to(OUT).as_posix())


def interventions(jobs, videos):
    pairs, outcomes = [], []
    for job in jobs:
        path = folder("branches",job)
        for point in (M,5*M):
            selected = load(path/f"{point}.json")
            for i, item in enumerate(selected):
                data = load(path/f"{point}-{i:03}.json")
                if any(data[k]!=v for k,v in item.items()):
                    raise ValueError("Branch roster mismatch")
                for a,b in zip(data["A"]["results"],data["B"]["results"],strict=True):
                    tags = dict(factor=job[0],root=job[1],point=point,seed=item["seed"],
                                step=item["index"]+1,sample=i,horizon=a["horizon"])
                    for label,r in (("A",a),("B",b)):
                        outcomes.append(tags | dict(branch=label) | r)
                    diff = difference(a,b,[k for k in a if k!="horizon"])
                    pairs.append(tags | diff | dict(win=int(diff["score"]>0),loss=int(diff["score"]<0),
                                                    tie=int(diff["score"]==0)))
    fields = list(pairs[0])[7:]
    def average(records,keys,metrics):
        return [dict(zip(keys,key)) | {k:mean(r[k] for r in g) for k in metrics} | dict(units=len(g))
                for key,g in groups(records,keys).items()]
    keys = ["factor","point","horizon","root","seed"]
    games = average(pairs,keys,fields)
    roots = average(games,keys[:-1],fields)
    write_csv(DEST/"branches.csv",outcomes)
    write_csv(DEST/"paired-states.csv",pairs)
    write_csv(DEST/"paired-games.csv",games)
    write_csv(DEST/"paired-roots.csv",roots)
    write_csv(DEST/"interventions.csv",grouped(roots,keys[:3],fields))
    branch_keys = ["factor","point","horizon","branch","root","seed"]
    results = list(outcomes[0])[8:]
    levels = average(average(outcomes,branch_keys,results),branch_keys[:-1],results)
    write_csv(DEST/"branch-levels.csv",levels)
    for (f,point),group in groups([r for r in pairs if r["horizon"]==100],["factor","point"]).items():
        for label,fn in [("win",lambda x:-x),("loss",lambda x:x),("close",abs)]:
            r = min(group,key=lambda v:(fn(v["score"]),v["root"],v["seed"],v["step"]))
            job = f,r["root"]
            data = load(folder("branches",job)/f"{point}-{r['sample']:03}.json")
            prior = load(folder("validation",job)/f"{point}-{r['seed']}.json")
            prefix = bytes.fromhex(prior["actions"])[:r["step"]-1]
            for branch in "AB":
                actions = prefix+bytes.fromhex(data[branch]["actions"])
                videos.append(clip(job,point,r["seed"],f"{label}-{branch}",actions,
                                   dict(step=r["step"],branch=branch,delta100=r["score"])))
    return roots,levels,len(pairs)//6


def references(fixed):
    rows = []
    for r in csv_rows(OLD/"analysis/references.csv"):
        if r["method"] in ("H-B2","H-B3","DQN-A","DQN-E","DQN-dedup","GA-A","NEAT-C") and r["role"] in (
                "baseline","million","fixed"):
            rows.append(dict(method=r["method"],budget=int(r["budget"]),split=r["split"],root=int(r["root"]),
                             **{k:float(r[k]) for k in ("score","lines","pieces","lines_per_100")}))
    for r in fixed:
        rows.append(dict(method="AS-"+r["factor"],budget=r["point"],split=r["split"],root=r["root"],
                         **{k:r[k] for k in ("score","lines","pieces","lines_per_100")}))
    write_csv(DEST/"references.csv",rows)
    write_csv(DEST/"reference-summary.csv",grouped(rows,("method","budget","split"),
                                                   ("score","lines","pieces","lines_per_100")))
    return rows


def analyze(path):
    torch.set_num_threads(1)
    jobs = [(f,s) for f in "CD" for s in load(OUT/"manifest.json")["roots"]]
    games, panels, fixed, terminal, curves, validations, training, survival_rows, videos, declines = ([] for _ in range(10))
    t = perf_counter()
    for i,job in enumerate(jobs):
        common = dict(factor=job[0],root=job[1])
        records, stats = audit(job)
        training.append(common | stats)
        keys = ("placements","elapsed_s","pieces_per_s","loss","mean_value","td_error","epsilon","updates")
        curves.extend(common | {k:r[k] for k in keys} for r in records)
        times = {r["placements"]:r["elapsed_s"] for r in records}
        times[M] = load(location(OLD,*job)/"done.json")["elapsed_s"]
        validated = load(folder("validation",job)/"done.json")
        validations.extend(common | r | dict(elapsed_s=times[r["point"]]) for r in validated["rows"])
        for kind in ("short","extended"):
            rows = [r for r in validated["rows"] if r["panel"]==kind]
            for metric in ("lines","pieces"):
                peak = max(rows,key=lambda r:r[metric])
                declines.append(common | dict(panel=kind,metric=metric,peak=peak["point"],
                                drops=sum(b[metric]<a[metric] for a,b in zip(rows,rows[1:])),
                                from_peak=rows[-1][metric]-peak[metric]))
        for point in validated["points"]:
            for split in "SL":
                tag = common | dict(point=point,split=split)
                rows,summary,km,trends = panel(job,point,split)
                games.extend(tag | r for r in rows)
                survival_rows.extend(tag | r for r in km)
                terminal.extend(tag | r for r in trends)
                roles = [role for role,chosen in validated["choices"].items() if chosen==point]
                if point in MAJOR:
                    roles.append("fixed")
                    fixed.append(tag | summary)
                panels.extend(tag | dict(role=role) | summary for role in roles)
                if split=="S" and (point in (M,3*M,5*M) or len(set(roles)-{"fixed"})):
                    _,trace = next(panel_rows(job,point,"S"))
                    videos.append(clip(job,point,20000,"growth",trace["frame"][:,0]))
        snapshot(path,(i+1)*7,5*M,rows)
        if (path/"pause.request").exists():
            return dict(paused=True,placements=i+1)
    fields = list(summary)
    deltas = list(paired(fixed,fields))
    write_csv(path/"paired.csv",deltas)
    write_csv(path/"paired-summary.csv",grouped(deltas,("contrast","split","point"),fields))
    write_csv(path/"summary.csv",grouped(fixed,("factor","split","point"),fields))
    write_csv(path/"selected-summary.csv",grouped([r for r in panels if r["role"]!="fixed"],
                                                 ("factor","split","role"),fields))
    for name,records in (("formal-episodes",games),("by-root",panels),("validation",validations),
                         ("learning",curves),("training",training),("survival",survival_rows),
                         ("declines",declines),("terminal",terminal)):
        if records:
            write_csv(path/f"{name}.csv",records)
    refs = references(fixed)
    snapshot(path,75,5*M,rows)
    branch, levels, count = interventions(jobs,videos)
    write_csv(path/"replay-index.csv",videos)
    snapshot(path,90,5*M,rows)
    from .phase57_plots import figures
    figures(path,fixed,validations,survival_rows,branch,levels,terminal,refs)
    return dict(elapsed=perf_counter()-t,verified=len(videos),interventions=count,formal=len(games),
                placements=40*M,updates=10*M,links=sum(r["links"] for r in training))
