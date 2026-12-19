"""Matched root contrasts, measurement ledgers and validation diagnostics."""
from statistics import mean
import torch

from . import phase511 as study
from .phase511 import OUT, METHODS, directory, configuration, load, save, prior
from .phase511_audit import training
from .phase510_panels import collect, KEYS
from .phase510_analysis import errors
from .phase510_clips import produce
from .phase510_plots import figures, series
from .phase5_plots import canvas,write
from .phase5_analysis import grouped
from .phase5_catalog import csv_rows
from .phase54_evaluation import select
from .phase57_analysis import groups,difference
from .experiment import write_csv

PAIRS = ("FB","GB","FG","FA")
NAMES = dict(A="1-step",B="3-step",F="Exploration cut",G="Independent cut")
COLORS = dict(A="#364966",B="#CE5520",F="#007C75",G="#945596")


def compare(rows,fields):
    index = {tuple(r[k] for k in KEYS+["root"]):r for r in rows}
    for (m,role,split,p,s),r in index.items():
        meta = dict(zip(KEYS,[m,role,split,p]),root=s)
        for method,base in PAIRS:
            if method==m:
                yield meta|dict(base=base)|difference(r,index[base,role,split,p,s],fields)
        if p=="P4":
            yield meta|dict(base="P0")|difference(r,index[m,role,split,"P0",s],fields)


def paired_metrics(path,name,rows,keys,fields,pairs=PAIRS):
    result = []
    for group,subset in groups(rows,keys+["root"]).items():
        index = {r["method"]:r for r in subset}
        for method,base in pairs:
            meta = dict(zip(keys+["root"],group),method=method,base=base)
            result.append(meta|difference(index[method],index[base],fields))
    write_csv(path/f"{name}-paired.csv",result)
    write_csv(path/f"{name}-differences.csv",grouped(result,keys+["method","base"],fields))


def inspect_probes(key,reference,study=study):
    path = study.directory("probe",key)
    for point in study.configuration(key)["checkpoints"]:
        games = load(path/f"{point}.json")
        if [r["seed"] for r in games]!=list(range(10000,10100)):
            raise ValueError("Unexpected validation panel")
        for r in games:
            identity = (r["digest"],r["fixed_id"])
            if identity!=reference.setdefault(r["seed"],identity):
                raise ValueError("Not a shared public decision")
        for scope in ("common","fixed","visited"):
            cells = [r[scope] for r in games if scope in r]
            stats = {k:mean(r[k] for r in cells) for k in cells[0]}
            yield dict(method=key[0],root=key[1],point=point,scope=scope,count=len(cells),
                       agreement=mean(r["greedy_id"]==r["fixed_id"] for r in games),**stats)


def learning(path,keys,progress,study=study,pairs=PAIRS):
    runs,diagnostics,validation,probes = [],[],[],[]
    reference = {}
    for i,key in enumerate(keys):
        meta = dict(method=key[0],root=key[1])
        result,rows = training(key,study)
        runs.append(meta|result)
        diagnostics.extend(meta|r for r in rows)
        src = study.directory("validation",key)
        ranking = load(src/"done.json")
        if select(ranking["curve"])!=ranking["choices"]:
            raise ValueError("Validation selection changed")
        if [r["placements"] for r in ranking["curve"]]!=study.configuration(key)["checkpoints"]:
            raise ValueError("Missing checkpoint")
        for r in ranking["curve"]:
            games = load(src/f"{r['placements']}.json")
            if [g["short"]["seed"] for g in games]!=list(range(10000,10100)):
                raise ValueError("Invalid validation seeds")
            for metric in ("score","lines","pieces","q"):
                if abs(mean(g["short"][metric] for g in games)-r[metric])>1e-6:
                    raise ValueError("Validation summary mismatch")
            validation.append(meta|r)
        probes.extend(inspect_probes(key,reference,study))
        if progress(i+1):
            return
    # A/B have no exploration flags or collection probes. Empty fields stay missing.
    fields = list(diagnostics[-1])[3:]
    for r in diagnostics:
        for k in fields:
            r.setdefault(k,None)
    write_csv(path/"training.csv",runs)
    write_csv(path/"training-summary.csv",grouped(runs,["method"],list(runs[0])[2:]))
    write_csv(path/"diagnostics.csv",diagnostics)
    write_csv(path/"diagnostic-summary.csv",grouped(diagnostics,["method","point"],fields))
    write_csv(path/"validation.csv",validation)
    write_csv(path/"validation-summary.csv",grouped(validation,["method","placements"],["pieces","q","score","lines"]))
    write_csv(path/"probe.csv",probes)
    fields = list(probes[0])[4:]
    write_csv(path/"probe-summary.csv",grouped(probes,["method","point","scope"],fields))
    paired_metrics(path,"probe",probes,["point","scope"],fields,pairs)
    return validation,diagnostics,probes


def extra_figures(path,td,probes):
    fig,axes = canvas("Replay samples   /   end of each 1,000-lock interval",rows=2)
    for ax,k,label in zip(axes,("effective","contaminated","target_mean","age_mean"),
                          ("Effective step count","Fraction with exploratory rewards",
                           "Mean value target","Replay age in locks")):
        methods = {m:NAMES[m] for m in "FG"} if k=="contaminated" else NAMES
        series(ax,td,"point",k,methods,COLORS)
        ax.set(xlabel="Training locks",ylabel=label)
        ax.legend(fontsize=8)
    write(path/"cuts.png",fig)
    fig,axes = canvas("Fixed positions and fixed first action   /   500-lock returns",rows=2)
    for ax,k,label in zip(axes,("q","actual","bias","censored"),
                          ("Predicted Q","Discounted return","Prediction minus return","Still alive at horizon")):
        series(ax,[r for r in probes if r["scope"]=="fixed"],"point",k,NAMES,COLORS)
        ax.set(xlabel="Training locks",ylabel=label)
    axes[0].legend(fontsize=8)
    write(path/"common.png",fig)


def analyze(path):
    torch.set_num_threads(1)
    def progress(count):
        save(path/"progress.json",dict(count=count))
        return (path/"pause.request").exists()
    seeds = load(OUT/"manifest.json")["roots"]
    keys = [(m,s) for m in METHODS for s in seeds]
    learned = learning(path,keys,progress)
    if not learned:
        return dict(paused=True,placements=0)
    validation,td,probes = learned
    formal = collect(path,keys,progress,locate=directory,compare=compare)
    if not formal:
        return dict(paused=True,placements=20)
    result = errors(path,keys,progress,study)
    if not result:
        return dict(paused=True,placements=50)
    for name in ("episodes","roots","branch-roots"):
        def old(source):
            return [r for r in csv_rows(source/f"{name}.csv") if r["method"] in ("A","B")]
        if old(prior.OUT/"analysis")!=old(path):
            raise ValueError("Phase 5.10 history mismatch: "+name)
    paired_metrics(path,"ranking",[r for r in result[0] if r["risk"]=="all"],
                   ["scope","horizon"],["reversal","error","q","realized_q","score","reach"])
    figures(path,validation,[dict(r,mae=r["td_mae"]) for r in td],*formal,result[0],names=NAMES,colors=COLORS)
    extra_figures(path,td,probes)
    clips = produce(path,seeds,result[1],progress,study,METHODS)
    if not clips:
        return dict(paused=True,placements=80)
    return dict(models=len(keys),clips=len(clips),common_positions=sum(r["count"] for r in probes if r["scope"]=="fixed"),
                comparisons=len(result[1])//6)
