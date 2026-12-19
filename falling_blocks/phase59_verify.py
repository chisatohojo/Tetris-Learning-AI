"""Read-only independent checks from episodes to roots, contrasts and stored decisions."""
from collections import defaultdict
from statistics import mean,median,stdev
import csv
import sys

from .phase59 import OLD, OUT, CPU, STREAMS, CONTROL, MATCH, COMBO, load, primary
from .phase58_audit import close

DEST = OUT/"analysis"


def rows(name):
    with (DEST/f"{name}.csv").open(encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def audit_panels(spec,choice):
    models = {(r["factor"],r["root"],r["point"]):r for r in spec["models"]}
    cells = defaultdict(list)
    for r in rows("episodes"):
        cells[r["factor"],int(r["root"]),int(r["point"]),r["stream"],r["split"]].append(r)
    values = defaultdict(list)
    for identity,m in models.items():
        streams = (*CONTROL,*STREAMS,*MATCH,"H4") if primary(m) else (*CONTROL,choice["winner"])
        for stream in streams:
            tag = "R1" if stream in STREAMS else stream
            for split,n in [("long",50),("short",100),("L",50),("S",200)]:
                group = cells.pop((*identity,stream,split))
                start = 10000 if split in ("long","short") else 20000
                if [int(r["seed"]) for r in group]!=list(range(start,start+n)):
                    raise ValueError("Incorrect seed coverage")
                cap = 10000 if split in ("long","L") else 1000
                for r in group:
                    if (int(r["top_out"])+int(r["capped"])!=1 or int(r["pieces"])>cap or
                        int(r["capped"]) and int(r["pieces"])!=cap or r["policy"]!=tag or
                        r["rng"]!=str(STREAMS.get(stream,""))):
                        raise ValueError("Incorrect episode")
                def total(k):
                    return sum(int(r[k]) for r in group)
                intervention = total("interventions")
                estimates = {k:total(k)/n for k in ("pieces","score","lines","capped")}
                estimates.update(intervention_rate=intervention/(intervention+total("skips")),
                                 score_per_100=mean(100*int(r["score"])/int(r["pieces"]) for r in group))
                for role in m["roles"]:
                    if role=="selected" and tag not in (*CONTROL,choice["winner"]):
                        continue
                    for k,val in estimates.items():
                        values[m["factor"],role,split,tag,k,m["root"]].append(val)
    if cells:
        raise ValueError("Unexpected evaluations")
    if any(len(v)!=(3 if k[3]=="R1" else 1) for k,v in values.items()):
        raise ValueError("Mismatched stream coverage")
    metrics = {k:mean(v) for k,v in values.items()}
    verified = 0
    for table in ("summary","paired-summary"):
        for r in rows(table):
            f,role,split,tag,k = (r[x] for x in ("factor","role","split","policy","metric"))
            if k not in estimates:
                continue
            x = [metrics[f,role,split,tag,k,s] for s in spec["roots"]]
            if "base" in r:
                x = [v-metrics[f,role,split,r["base"],k,s] for v,s in zip(x,spec["roots"])]
                close(sum(v>0 for v in x),r["increased"],k)
            for field,fn in [("mean",mean),("median",median),("sd",stdev),("minimum",min),("maximum",max)]:
                close(fn(x),r[field],k)
            close(len(x),r["n"],k)
            verified+=1
    return verified


def audit():
    if load(OUT/"complete.json")["stage"]!="done":
        raise ValueError("Run the full study first")
    sys.path.insert(0,str(CPU))
    from .phase59_clips import explain
    from .phase59_select import calibrate,adjust,select
    from .phase59_report import check_report
    spec = load(OUT/"manifest.json")
    main = [m for m in spec["models"] if primary(m)]
    initial = calibrate(main)
    choice = select(main,initial,adjust(main,initial))
    contrasts = audit_panels(spec,choice)
    clips = list(rows("replay-index"))
    for r in clips:
        file = DEST/"replays"/r["file"]
        result = explain(file,int(r["step"]))
        saved = load(file.with_suffix(".json"))
        result["pre_features"] = list(result["pre_features"])
        if result!=saved:
            raise ValueError("Replay reconstruction mismatch")
    return dict(stats=contrasts,clips=len(clips),tables=check_report())


if __name__=="__main__":
    print(audit())
