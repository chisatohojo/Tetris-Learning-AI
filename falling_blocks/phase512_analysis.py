"""Within-root contrasts, budgets and frozen-board diagnostics."""
import json

import numpy as np
import torch

from . import phase512 as study
from .experiment import write_csv
from .phase5_analysis import grouped
from .phase5_catalog import csv_rows
from .phase5_plots import canvas, write
from .phase57_analysis import groups, difference
from .phase510_analysis import errors
from .phase510_clips import produce
from .phase510_panels import collect, KEYS
from .phase510_plots import figures,series
from .phase511_analysis import learning,paired_metrics
from .phase512 import OUT, METHODS, directory, load, save, prior
from .phase512_repr import diagnose

PAIRS = ("BA","CA","DA","DB","DC","CB")
NAMES = dict(A="MLP Raw",B="MLP Binary",C="CNN Raw",D="CNN Binary")
COLORS = dict(A="#364966",B="#CE5520",C="#007C75",D="#945596")


def compare(rows,fields):
    index = {tuple(r[k] for k in KEYS+["root"]):r for r in rows}
    for (m,role,split,p,s),r in index.items():
        meta = dict(zip(KEYS,[m,role,split,p]),root=s)
        for method,base in PAIRS:
            if method==m:
                yield meta|dict(base=base)|difference(r,index[base,role,split,p,s],fields)
        if p=="P4":
            yield meta|dict(base="P0")|difference(r,index[m,role,split,"P0",s],fields)


def effects(a,b,c,d):
    return ((c-a+d-b)/2,(b-a+d-c)/2,(d-c)-(b-a))


def factorial(path,rows):
    fields = list(rows[0])[6:]
    keys = ["role","split","policy"]
    contrasts = []
    for group,subset in groups(rows,keys+["root"]).items():
        index = {r["method"]:r for r in subset}
        if set(index)!=set(METHODS) or len(subset)!=4:
            raise ValueError("Incomplete pairing")
        values = {}
        for f in fields:
            x = [index[m][f] for m in METHODS]
            values[f] = effects(*x) if None not in x else (None,)*3
        for j,name in enumerate(("cnn","binary","interaction")):
            contrasts.append(dict(zip(keys+["root"],group),effect=name)|{k:v[j] for k,v in values.items()})
    keys.append("effect")
    write_csv(path/"effects.csv",contrasts)
    stats = list(grouped(contrasts,keys,fields))
    by = groups(contrasts,keys)
    for r in stats:
        g = by[tuple(r[k] for k in keys)]
        r["positive"] = sum(v[r["metric"]]>0 for v in g if v[r["metric"]] is not None)
    write_csv(path/"effect-summary.csv",stats)
    return contrasts


def durations(path,keys):
    rows = []
    for m,s in keys:
        src = directory("training",(m,s))
        logs = list(map(json.loads,(src/"training.jsonl").read_text().splitlines()))
        active = logs[10:]
        rows.append(dict(method=m,root=s,candidates=np.mean([r["mean_candidates"] for r in active]),
                    **{k:sum(r[k] for r in active) for k in ("acting_wall_s","update_s","generation_s")}))
    write_csv(path/"timings.csv",rows)
    write_csv(path/"timing-summary.csv",grouped(rows,["method"],list(rows[0])[2:]))


def extra_figures(path,contrasts,probes):
    fig,axes = canvas("Common validation positions   /   same first move, 500-lock horizon",rows=2)
    for ax,k in zip(axes,("q","actual","bias","censored")):
        series(ax,[r for r in probes if r["scope"]=="fixed"],"point",k,NAMES,COLORS)
        ax.set(xlabel="Training locks",ylabel=k)
    axes[0].legend(fontsize=8)
    write(path/"common.png",fig)
    fig,axes = canvas("Within-root differences   /   final P0 on L")
    selected = [r for r in contrasts if r["role"]=="million" and r["split"]=="L" and r["policy"]=="P0"]
    for ax,k in zip(axes,("pieces","score_per_100")):
        for j,name in enumerate(("cnn","binary","interaction")):
            y = [r[k] for r in selected if r["effect"]==name]
            ax.scatter([j]*len(y),y,color="#147B78")
            ax.plot(j,np.mean(y),marker="_",ms=32,mew=3,color="#B74614")
        ax.axhline(0,color="black",lw=.8)
        ax.set(xticks=range(3),xticklabels=["CNN","Binary","Interaction"],ylabel=k)
    write(path/"effects.png",fig)


def analyze(path):
    torch.set_num_threads(1)
    def progress(count):
        save(path/"progress.json",dict(count=count))
        return (path/"pause.request").exists()
    seeds = load(OUT/"manifest.json")["roots"]
    keys = [(m,s) for m in METHODS for s in seeds]
    learned = learning(path,keys,progress,study,PAIRS)
    if not learned:
        return dict(paused=True,placements=0)
    validation,td,probes = learned
    durations(path,keys)
    formal = collect(path,keys,progress,locate=directory,compare=compare)
    if not formal:
        return dict(paused=True,placements=20)
    contrasts = factorial(path,formal[0])
    result = errors(path,keys,progress,study)
    if not result:
        return dict(paused=True,placements=50)
    for name in ("episodes","roots","branch-roots"):
        def old(source):
            return [r for r in csv_rows(source/f"{name}.csv") if r["method"]=="A"]
        if old(prior.OUT/"analysis")!=old(path):
            raise ValueError("Phase 5.10 history mismatch: "+name)
    paired_metrics(path,"ranking",[r for r in result[0] if r["risk"]=="all"],
                   ["scope","horizon"],["reversal","error","q","realized_q","score","reach"],PAIRS)
    if not diagnose(path,seeds,progress):
        return dict(paused=True,placements=74)
    figures(path,validation,[dict(r,mae=r["td_mae"]) for r in td],*formal,result[0],names=NAMES,colors=COLORS)
    extra_figures(path,contrasts,probes)
    clips = produce(path,seeds,result[1],progress,study,METHODS)
    if not clips:
        return dict(paused=True,placements=80)
    return dict(models=len(keys),clips=len(clips),common_positions=sum(r["count"] for r in probes if r["scope"]=="fixed"),
                comparisons=len(result[1])//6)
