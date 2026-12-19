"""One statistical unit per training root, including the paired contrasts."""
from .experiment import survival, write_csv
from .phase510 import ROOT, directory, load
from .phase510_audit import distribution
from .phase57_analysis import groups, avg, difference
from .phase59_panels import summarize
from .phase5_analysis import grouped
from .phase5_catalog import csv_rows

KEYS = ["method","role","split","policy"]


def contrasts(rows,fields):
    index = {tuple(r[k] for k in KEYS+["root"]):r for r in rows}
    for (m,role,split,p,s),r in index.items():
        if m!="A":
            yield dict(zip(KEYS,[m,role,split,p]),root=s,base="A")|difference(r,index["A",role,split,p,s],fields)
        if p=="P4":
            yield dict(zip(KEYS,[m,role,split,p]),root=s,base="P0")|difference(r,index[m,role,split,"P0",s],fields)


def summarize_panel(rows,limit):
    result = summarize(rows,limit)
    gaps = [g for r in rows for g in r["gaps"]]
    live = sum(r["live"] for r in rows)
    eligible = [int(r["recovered"]) for r in rows if r["eligible"]]
    result.update(entries_per_1000=1000*sum(r["entries"] for r in rows)/live,
                  danger_reach=avg(r["exposed"] for r in rows),risk_n=len(eligible),recovery=avg(eligible),
                  excluded=sum(r["exposed"]-r["eligible"] for r in rows))
    result.update({"gap_"+k:v for k,v in distribution(gaps).items()})
    return result


def collect(path,keys,progress,*,locate=directory,compare=contrasts):
    estimates,episodes,curves = [],[],[]
    for i,(m,s) in enumerate(keys):
        choice = load(locate("validation",(m,s))/"done.json")["choices"]
        for point in sorted(set(choice.values())):
            roles = [role for role,p in choice.items() if p==point]
            for tag in ("P0","P4"):
                meta = dict(method=m,root=s,point=point,policy=tag)
                src = locate("formal",(f"{m}_{point}_{tag}",s))
                panels = dict(S=[],L=[])
                for seed in range(20000,20200):
                    items = load(src/f"{seed}.json")
                    if seed<20050 and items[0]["actions"]!=items[1]["actions"][:2000]:
                        raise ValueError("Inconsistent prefix")
                    for r in items:
                        if (r["seed"]!=seed or r["pieces"]*2!=len(r["actions"]) or
                                sum(g<=20 for g in r["gaps"])*(tag=="P4")!=r["interventions"]):
                            raise ValueError("Intervention ledger mismatch")
                        panels[r["split"]].append(r)
                        episodes.append(meta|{k:v for k,v in r.items() if k not in ("actions","gaps","tail")})
                for split,rows in panels.items():
                    if [r["seed"] for r in rows]!=list(range(20000,20200 if split=="S" else 20050)):
                        raise ValueError("Unexpected formal panel")
                    stats = summarize_panel(rows,1000 if split=="S" else 10000)
                    for role in roles:
                        estimates.append(meta|dict(role=role,split=split)|stats)
                    if "million" in roles:
                        curves.extend(meta|r for r in survival([dict(condition=split,policy=tag,pieces=r["pieces"],
                                      top_out=r["top_out"]) for r in rows]))
        if progress(26+i):
            return
    fields = list(estimates[0])[6:]
    write_csv(path/"episodes.csv",episodes)
    write_csv(path/"roots.csv",estimates)
    write_csv(path/"summary.csv",grouped(estimates,KEYS,fields))
    write_csv(path/"survival.csv",curves)
    paired = list(compare(estimates,fields))
    write_csv(path/"paired.csv",paired)
    by = groups(paired,KEYS+["base"])
    stats = list(grouped(paired,KEYS+["base"],fields))
    for r in stats:
        data = by[tuple(r[k] for k in KEYS+["base"])]
        r["improved_up"] = sum(x[r["metric"]]>0 for x in data if x[r["metric"]] is not None)
    write_csv(path/"paired-summary.csv",stats)
    reference = csv_rows(ROOT/"artifacts/phase58/analysis/summary.csv")
    write_csv(path/"reference-5m.csv",(r for r in reference if r["factor"]=="D" and r["role"]=="final"
              and r["split"] in ("S","L") and r["policy"] in ("P0","P4")))
    return estimates,curves
