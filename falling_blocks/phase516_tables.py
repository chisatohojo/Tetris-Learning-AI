"""Historical measurements, prospective controls and matching. No policy rollouts."""
from collections import Counter
from statistics import mean,stdev,median

from .experiment import write_csv
from .phase57_analysis import groups
from .phase515_analysis import ratio
from .phase5_catalog import csv_rows
from .phase516 import jobs,ROOTS,directory,load,previous


def stats(values):
    xs = [x for x in values if x is not None]
    return dict(n=len(xs),missing=len(values)-len(xs),mean=mean(xs) if xs else None,
                median=median(xs) if xs else None,sd=stdev(xs) if len(xs)>1 else None,
                minimum=min(xs,default=None),maximum=max(xs,default=None))


def means(rows,keys,omit=()):
    fields = [k for k in rows[0] if k not in (*keys,*omit)]
    for key,g in groups(rows,keys).items():
        row = dict(zip(keys,key))
        for f in fields:
            vals = [r[f] for r in g if r[f] is not None]
            row[f] = sum(vals)/len(vals) if vals else None
        yield row


def balance(rows):
    result = []
    for key,g in groups(rows,("root","seed","goal","height","possible")).items():
        if len(g)!=2:
            continue
        a,b = sorted(g,key=lambda r:r["success"])
        for r in (a,b):
            result.append(r|dict(weight=min(a["n"],b["n"])))
    for key,g in groups(result,("root","seed","goal","success")).items():
        n = sum(r["weight"] for r in g)
        yield dict(zip(("root","seed","goal","success"),key))|dict(matched=n,
            **{k:sum(r[k]*r["weight"] for r in g if r[k] is not None)/den if
               (den:=sum(r["weight"] for r in g if r[k] is not None)) else None for k in
               ("holes","depth","current_L","hold_I","next_I","skip_two")})


def deep_rates(rows):
    for key,g in groups(rows,("root","seed","access")).items():
        counts = Counter()
        for r in g:
            counts.update({k:v for k,v in r.items() if k not in ("root","seed","access","column","duration_hist")})
        n = counts["n"]
        yield dict(zip(("root","seed","access"),key))|dict(n=n,success=counts["success"]/n,
            lost=counts["lost"]/n,timeout=counts["timeout"]/n,
            recovery=ratio(counts["recovered"],counts["observed"]),duration=counts["duration_sum"]/n,
            wait=ratio(counts["success_wait"],counts["success"]),
            entry_delta=(counts["holes_entry"]-counts["holes_before"])/n,
            exit_delta=(counts["holes_exit"]-counts["holes_before"])/n,
            hold=counts["hold"]/n,next_i=counts["next_i"]/n,stored=counts["stored"]/n)


def archive_tables(path):
    data = {k:[] for k in ("summary","matches","trend","deep","contexts","candidates","five")}
    durations,twos = [],[]
    for job in jobs():
        record = load(directory("history",job)/"done.json")
        key = dict(root=int(job[0][2:]),seed=job[1])
        r = record["summary"]
        twos.extend(key|dict(length=i,n=n) for i,n in enumerate(r.pop("run_lengths")) if n)
        data["summary"].append(key|r)
        for k in ("matches","trend","deep","contexts","candidates","five"):
            data[k].extend(key|v for v in record[k])
    for r in data["deep"]:
        durations.extend({k:r[k] for k in ("root","seed","column","access")}|dict(duration=i,n=n)
                         for i,n in enumerate(r.pop("duration_hist")) if n)
    data["durations"],data["two-runs"] = durations,twos
    data["balanced"] = list(balance(data["matches"]))
    data["well"] = list(deep_rates(data["deep"]))
    focus = []
    for key,g in groups(data["five"],("root","well5","chosen")).items():
        row = dict(zip(("root","well5","chosen"),key))
        for k in ("n","three","L","L_at_five","at_five"):
            row[k] = sum(r[k] for r in g)
        focus.append(row|dict(success=ratio(row["three"],row["n"]),share_L=ratio(row["L"],row["three"]),
                               well_at_hit=ratio(row["at_five"],row["three"])))
    write_csv(path/"fifth-column.csv",focus)
    for k,rows in data.items():
        write_csv(path/f"games-{k}.csv",rows)
    for k,keys in (("trend",("root","goal","lag")),("contexts",("root","group","hand")),
                   ("well",("root","access")),("balanced",("root","goal","success"))):
        data[k] = list(means(data[k],keys,("seed",)))
        write_csv(path/f"{k}.csv",data[k])
    former = previous.OUT/"analysis"
    profiles = {int(r["root"]):r for r in csv_rows(former/"models.csv")}
    prior = {int(r["root"]):r for r in csv_rows(former/"double-skip.csv")}
    models = []
    for root in ROOTS:
        game = [r for r in data["summary"] if r["root"]==root]
        def total(k):
            return sum(r[k] for r in game)
        def average(k):
            return mean(r[k] for r in game if r[k] is not None)
        prev = profiles[root]
        if (total("total")!=5000000 or total("op4")!=int(prev["opportunities4"])
                or total("two")!=int(prior[root]["opportunities"]) or
                abs(average("points100")-float(prev["points100"]))>1e-8):
            raise ValueError("Historical totals differ")
        model = dict(root=root,points100=average("points100"),holes=average("holes"),
            height=average("high"),chance1000=total("op4")/5000,deep_rate=total("deep4")/5000000,
            n4=total("four"),n3=total("three"),two=total("two"),runs=total("runs"),
            length=total("two")/total("runs"),longest=max(r["longest"] for r in game),
            same=total("continued"),renew=total("renew"),after_clear=total("after_clear"),new=total("new"),
            hold_I=average("hold_I"),before20=average("before20"),after20=average("after20"),
            skip=prior[root]["skip"],skip_n=prior[root]["pairs"],skip_delta=prior[root]["score_difference"],
            three_after_skip=average("after_skip_three"),
            **{k:float(prev[k]) for k in ("mix_L","share2","share3","share4","points4","store_rate","wait")})
        for goal in (3,4):
            trend = [r for r in data["trend"] if r["root"]==root and r["goal"]==goal]
            model[f"lead{goal}"] = max((r["lag"] for r in trend if r["auc"]>=.60),default=None)
        model["entries1000"] = sum(r["n"] for r in data["deep"] if r["root"]==root and not r["access"])/5000
        models.append(model)
    write_csv(path/"models.csv",models)
    write_csv(path/"archive-stats.csv",(dict(root=root,metric=k)|stats([r[k] for r in g])
        for (root,),g in groups(data["summary"],("root",)).items() for k in g[0] if k not in ("root","seed")))
    spin = load(directory("spin",None)/"done.json")
    write_csv(path/"spin.csv",spin["rows"])
    write_csv(path/"probe.csv",[spin["probe"]])
    return data,models
