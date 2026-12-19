"""Prospective 100-lock outcomes and retrospective trajectories of natural top-outs."""
from collections import defaultdict
from statistics import mean
import numpy as np

from .phase59 import OLD, M, CONTROL, MATCH, STREAMS, job, directory
from .phase59_play import danger,safe
from .phase59_panels import policy,collapse,fetch,summarize
from .phase5_behavior import geometry, FEATURES
from .phase5_analysis import grouped
from .phase5_catalog import csv_rows
from .phase57_analysis import groups,avg
from .experiment import write_csv

BINS = {"height":[10,14,16,18],"center_peak":[10,14,16,18],"holes":[10,20,25,30]}
WINDOW = 100
ACTIVITY = ("hold_rate","multi","skip_rate","intervention_rate","score_per_100","lines_per_100",*FEATURES)


def states(x):
    return danger(x[:,0],x[:,6],x[:,2]),safe(x[:,0],x[:,6],x[:,2])


def outcomes(x,terminal,cap=10000):
    # Lock i (one-based) leaves a live board. The natural terminal board is never a starting point.
    n = len(x)
    if n>cap or not terminal and n!=cap:
        raise ValueError("Unknown censoring")
    live = x[:n-int(terminal)]
    risk,ok = states(live)
    starts = np.flatnonzero(risk & ~np.r_[False,risk][:-1])
    first = int(starts[0])+1 if len(starts) else 0
    eligible = bool(first and first+WINDOW<=cap)
    recovered = bool(ok[first:first+WINDOW].any()) if eligible else None
    count = min(len(live),cap-WINDOW)
    failed = (np.arange(1,count+1)+WINDOW>=n) & bool(terminal)
    hist = {}
    for key,bounds in BINS.items():
        k = np.searchsorted(bounds,live[:count,FEATURES.index(key)],side="right")
        hist[key] = np.stack([np.bincount(k,minlength=5),np.bincount(k[failed],minlength=5)])
    return dict(live=len(live),dangerous=int(risk.sum()),entries=len(starts),first=first,
                exposed=int(first>0),eligible=int(eligible),recovered=recovered),hist


def stream_data(path,m,tag,choice):
    rows = fetch(m,tag,"L",choice)
    directory_path = directory("history" if tag in CONTROL else "formal",job(m,tag))
    outcomes_by_game = []
    histogram = defaultdict(lambda:np.zeros((2,5),int))
    ends = []
    for r in rows:
        frame = np.load(directory_path/f"{r['seed']}.npy")
        if (frame[:,0].tobytes().hex()!=r["actions"] or int(frame[:,2].sum())!=r["lines"]
                or len(frame)!=r["pieces"]):
            raise ValueError("Frame ledger mismatch")
        x = geometry(frame)
        np.testing.assert_allclose(x.mean(0),[r[k] for k in FEATURES],atol=1e-8)
        event,hist = outcomes(x,r["top_out"])
        outcomes_by_game.append(dict(seed=r["seed"],**event))
        for k,h in hist.items():
            histogram[k] += h
        if r["top_out"]:
            ends.append(np.column_stack((x[-100:],frame[-100:,0]>=40,frame[-100:,2])))
    def total(k):
        return sum(r[k] for r in outcomes_by_game)
    exposed,eligible = total("exposed"),total("eligible")
    summary = dict(exposed=exposed,excluded=exposed-eligible,eligible=eligible,
                   reach=exposed/len(rows),frequency=total("dangerous")/total("live"),
                   entries_per_1000=1000*total("entries")/total("live"),
                   recovery=avg(int(r["recovered"]) for r in outcomes_by_game if r["eligible"]))
    hazards = []
    for k,bins in BINS.items():
        for j,start in enumerate([0,*bins]):
            n,failures = map(int,histogram[k][:,j])
            hazards.append(dict(feature=k,lower=start,starts=n,failures=failures,
                                risk=failures/n if n else None))
    endings = []
    for t in range(1,101):
        data = [v[-t] for v in ends if len(v)>=t]
        if data:
            endings.append(dict(offset=1-t,games=len(data),
                                **dict(zip((*FEATURES,"hold","lines"),np.mean(data,axis=0).tolist()))))
    cohorts = []
    for label,subset in (("short",[r for r in rows if r["top_out"] and r["pieces"]<500]),
                         ("long",[r for r in rows if r["pieces"]>=3000])):
        if subset:
            v = summarize(subset,10000)
            cohorts.append(dict(lifetime=label,games=len(subset),**{k:v[k] for k in ACTIVITY}))
    return outcomes_by_game,[summary],hazards,endings,cohorts


def intervention(path):
    # Reuse previously audited predecision features, including terminal alternatives.
    records = []
    for r in csv_rows(OLD/"analysis/errors.csv"):
        if r["factor"]=="D" and r["point"]==str(5*M) and r["horizon"]=="100":
            flag = danger(float(r["height"]),float(r["center_peak"]),float(r["holes"]))
            records.append(dict(danger=int(flag),root=int(r["root"]),seed=int(r["seed"]),
                                score=-float(r["score"]),survival=-float(r["survival"])))
    if len(records)!=1000:
        raise ValueError("Missing paired interventions")
    fields = ["score","survival"]
    games = collapse(records,["danger","root","seed"],fields)
    roots = collapse(games,["danger","root"],fields)
    for r in roots:
        for name,src in (("states",records),("games",games)):
            r[name] = sum(v["root"]==r["root"] and v["danger"]==r["danger"] for v in src)
    write_csv(path/"single-event.csv",roots)
    write_csv(path/"single-event-summary.csv",grouped(roots,["danger"],fields))


def analyze(path,spec,choice,progress):
    all_rows = [[],[],[],[],[]]
    for i,s in enumerate(spec["roots"]):
        m = dict(factor="D",point=5*M,root=s)
        for t in (*CONTROL,*STREAMS,*MATCH,"H4"):
            for dest,group in zip(all_rows,stream_data(path,m,t,choice),strict=True):
                dest.extend(dict(policy=policy(t),stream=t,root=s,**r) for r in group)
        if progress(40+7*(i+1)):
            return
    write_csv(path/"risk-games.csv",all_rows[0])
    output = {}
    for name,rows,extra in zip(["danger","hazards","terminal","lifetime"],all_rows[1:],
                               [[],["feature","lower"],["offset"],["lifetime"]],strict=True):
        keys = ["policy",*extra]
        fields = [k for k in rows[0] if k not in (*keys,"root","stream")]
        roots = collapse(rows,keys+["root"],fields)
        write_csv(path/f"{name}.csv",roots)
        write_csv(path/f"{name}-summary.csv",grouped(roots,keys,fields))
        output[name] = roots
    windows = []
    for (tag,root),g in groups(output["terminal"],["policy","root"]).items():
        for w in (10,30,50,100):
            sample = [r for r in g if r["offset"]>-w]
            windows.append(dict(policy=tag,root=root,window=w,
                                **{k:mean(r[k] for r in sample) for k in (*FEATURES,"hold","lines")}))
    write_csv(path/"terminal-windows.csv",windows)
    intervention(path)
    return output
