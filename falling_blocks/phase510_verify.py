"""Independent read-only checks of panels, shared actions and the published report."""
import sys
from statistics import mean, median, stdev

from . import phase510
from .phase510 import CPU, load
from .phase58_audit import close
from .phase510_report import read, check_report, DEST


def verify(study=phase510,methods="ABCDE",reader=read,check=check_report,dest=DEST):
    read = reader
    sys.path.insert(0,str(CPU))
    from .phase57_analysis import groups
    from .phase510_clips import explain
    from .phase510_branches import branch
    data = groups(read("episodes"),["method","root","point","policy","split"])
    keys = ["method","role","policy","split"]
    roots = read("roots")
    if len(roots)!=len(methods)*5*3*2*2:
        raise ValueError("Unexpected role coverage")
    for row in roots:
        m,s,p,t,split = (row[k] for k in ("method","root","point","policy","split"))
        cell = data[m,s,p,t,split]
        count,limit = (200,1000) if split=="S" else (50,10000)
        if [int(r["seed"]) for r in cell]!=list(range(20000,20000+count)):
            raise ValueError("Unexpected benchmark seeds")
        for r in cell:
            if int(r["capped"]) and (int(r["pieces"])!=limit or int(r["top_out"])):
                raise ValueError("Wrong censoring")
        for metric in ("pieces","lines","score","capped"):
            close(mean(float(r[metric]) for r in cell),row[metric],metric)
        close(mean(100*int(r["score"])/int(r["pieces"]) for r in cell),row["score_per_100"],"score rate")
    by = groups(roots,keys)
    for r in read("paired-summary"):
        if r["metric"]!="pieces":
            continue
        k = tuple(r[f] for f in keys)
        control = (*k[:2],"P0",k[3]) if r["base"]=="P0" else (r["base"],*k[1:])
        reference = {p["root"]:float(p["pieces"]) for p in by[control]}
        differences = [float(p["pieces"])-reference[p["root"]] for p in by[k]]
        close(mean(differences),r["mean"],"survival contrast")
        close(sum(d>0 for d in differences),r["improved_up"],"root count")
    for r in read("summary"):
        group = by[tuple(r[k] for k in keys)]
        values = [float(v[r["metric"]]) for v in group if v[r["metric"]]]
        if len(values)!=int(r["n"]) or len(set(v["root"] for v in group))!=5:
            raise ValueError("Unpaired summary")
        if values:
            for k,fn in (("mean",mean),("median",median),("minimum",min),("maximum",max),("sd",stdev)):
                if k!="sd" or len(values)>1:
                    close(fn(values),r[k],k)
    estimates = {}
    absent = set()
    for key,rows in groups(read("states"),["scope","method","horizon"]).items():
        if len(rows)!=1000 or any(not 10000<=int(r["seed"])<10100 for r in rows):
            raise ValueError("Unexpected validation branch roster")
        for r in rows:
            close(float(r["q"])-float(r["realized_q"]),r["error"],"gap error")
            close(int(float(r["q"])*float(r["realized_q"])<0),r["reversal"],"reversal")
        for risk in ("all","0","1"):
            subset = [r for r in rows if risk=="all" or risk==r["risk"]]
            if not subset:
                # A policy can avoid the danger region entirely. No conditional mean exists.
                absent.add((key,risk))
                continue
            clusters = [list(groups(g,["seed"]).values()) for g in groups(subset,["root"]).values()]
            for metric in ("absolute_error","reversal","q","score","realized_q","reach"):
                estimates[key,risk,metric] = mean(mean(mean(float(r[metric]) for r in game)
                                                    for game in cluster) for cluster in clusters)
    for r in read("branches"):
        k = (r["scope"],r["method"],r["horizon"]),r["risk"],r["metric"]
        if k[:2] in absent:
            raise ValueError("Estimate for unobserved risk stratum")
        if k in estimates:
            close(estimates[k],r["mean"],"clustered branch result")
    for root in load(study.OUT/"manifest.json")["roots"]:
        for i in range(200):
            a = branch(("A",root),"common",i,study)
            for m in methods[1:]:
                b = branch((m,root),"common",i,study)
                if a["digest"]!=b["digest"] or any(a[k]["actions"][:2]!=b[k]["actions"][:2] for k in "AB"):
                    raise ValueError("Different common action pair")
    clips = read("replays/index")
    for r in clips:
        f = dest/"replays"/r["file"]
        if explain(f,int(r["step"]),study)!=load(f.with_suffix(".json")):
            raise ValueError("Changed replay decision")
    return dict(panels=len(data),clips=len(clips),tables=check())


if __name__=="__main__":
    print(verify())
