"""Sum underlying events before taking ratios. Keep environment-level denominators."""
from statistics import mean,median,stdev

import numpy as np

from .experiment import write_csv
from .phase57_analysis import groups
from .phase513_play import read,history
from .phase513_stats import PIECES
from .phase515 import base,FOCUS,ROOTS,jobs,OUT,directory,load,save
from .phase515_fork import HORIZONS


def ratio(a,b):
    return a/b if b else None


def column_rates(row):
    n = row["n"]
    result = dict(empty_rate=row["empty"]/n,occupancy=row["occupied"]/(20*n),
             height=row["height_sum"]/n,place=row["placements"]/n,touch=row["touched"]/n,
             vertical_rate=row["vertical"]/n,well_rate=row["well"]/n,
             formation1000=1000*row["formed"]/n,depth=ratio(row["depth_sum"],row["well"]),
             duration=ratio(row["duration_sum"],row["closed"]),
             reform=ratio(row["reformed"],row["reformable"]))
    for a in range(2):
        for b in range(2):
            k = f"exit_{a}_{b}"
            result[k+"_rate"] = ratio(row[k],row["closed"])
    return result


def model_rates(row):
    result = dict(store_rate=row["stored"]/row["current"],
                  now=row["immediate"]/row["current"],wait=ratio(row["wait_sum"],row["wait_n"]),
                  vertical_rate=row["vertical"]/row["used"],horizontal=1-row["vertical"]/row["used"],
                  inserted=row["into"]/row["used"],insert_vertical=row["into"]/row["vertical"],
                  preparation=row["prepare_sum"]/row["prepared"],skips=row["skipped_sum"]/row["prepared"],
                  next_clear=row["follow_sum"]/row["follow_n"],max_ratio=row["points100"]/1600,
                  execution=ratio(row["clear4"],row["opportunities4"]),chance=row["opportunities4"]/row["n"],
                  deep_multi=row["deep23"]/row["deep"],deep_four=row["deep4"]/row["deep"],
                  movement=row["moves"]/row["movable"],repeat=row["consecutive"]/(row["clears"]-5))
    for k in range(1,5):
        result[f"share{k}"] = row[f"clear{k}"]/row["clears"]
        result[f"points{k}"] = row[f"clear{k}"]*10*k*k*100/(row["points100"]*row["n"])
        result[f"usage{k}"] = row[f"I{k}"]/row["used"]
        result[f"fraction{k}"] = row[f"I{k}"]/row[f"clear{k}"]
    for piece in PIECES:
        result[f"mix_{piece}"] = row[f"triple_{piece}"]/row["clear3"]
    return result


def combine(rows,keys,average=(),maximum=()):
    out = []
    for values,g in groups(rows,keys).items():
        row = dict(zip(keys,values))
        for k in rows[0]:
            if k in (*keys,"seed"):
                continue
            values = [r[k] for r in g]
            row[k] = (max if k in maximum else mean if k in average else sum)(values)
        out.append(row)
    return out


def weighted(rows,keys):
    out = []
    for values,g in groups(rows,keys).items():
        row = dict(zip(keys,values))
        for k in rows[0]:
            if k in (*keys,"seed"):
                continue
            if k in ("n","later_n"):
                row[k] = sum(r[k] for r in g)
            else:
                w = "later_n" if k.startswith("later") else "n"
                row[k] = ratio(sum((r[k] or 0)*r[w] for r in g),sum(r[w] for r in g))
        out.append(row)
    return out


def ledger(path):
    raw = dict(profile=[],columns=[],contexts=[],trend=[])
    for job in jobs():
        r = load(directory("ledger",job)/"done.json")
        info = dict(root=int(job[0][2:]),seed=job[1])
        for k in raw:
            raw[k].extend(info|a for a in ([r[k]] if k=="profile" else r[k]))
    for k,v in raw.items():
        write_csv(path/f"games-{k}.csv",v)
    columns = combine(raw["columns"],["root","column"],maximum=("highest","deepest","longest"))
    models = combine(raw["profile"],["root"],average=("height","holes","points100"))
    for m in models:
        root = m["root"]
        if m["n"]!=5000000:
            raise ValueError("Missing locks")
        g = [c for c in columns if c["root"]==root]
        for c in g:
            c.update(column_rates(c))
            c.update(vertical_share=c["vertical"]/m["vertical"])
            for j in range(1,5):
                c[f"pos{j}"] = c[f"clear{j}"]/m[f"clear{j}"]
            for piece in PIECES:
                k = f"piece_{piece}"
                c[k+"_rate"] = c[k]/sum(a[k] for a in g)
        if (sum(c["placements"] for c in g)!=m["n"] or sum(c["vertical"] for c in g)!=m["vertical"]
                or sum(c["clear4"] for c in g)!=m["clear4"]):
            raise ValueError("Position accounting")
        m.update(model_rates(m))
        f = g[FOCUS[root]]
        m.update(focus=f["column"],focus_empty=f["empty_rate"],focus_well=f["well_rate"],
                 focus_four=f["pos4"],focus_duration=f["duration"],focus_reform=f["reform"],
                 left=sum(c["touch"] for c in g[:5])/sum(c["touch"] for c in g),
                 edge=mean(g[j]["well_rate"] for j in (0,9)),
                 center=mean(g[j]["well_rate"] for j in range(3,7)))
    trend = weighted(raw["trend"],["root","lag"])
    contexts = weighted(raw["contexts"],["root","kind"])
    for name,data in (("models",models),("columns",columns),("trends",trend),("contexts",contexts)):
        write_csv(path/f"{name}.csv",data)
    return models,columns,trend,contexts


def opportunity(path):
    """Decompose triple frequency into arriving at an opportunity vs taking it."""
    games = []
    for job in jobs():
        d = history(base.directory("games",job),base.source(job))
        lines = d["frame"][:,2]
        for n in range(1,5):
            hit = d["possible"]==n
            games.append(dict(root=int(job[0][2:]),seed=job[1],maximum=n,n=len(d),
                              opportunities=int(hit.sum()),taken=int((hit&(lines==n)).sum()),
                              **{f"selected{k}":int((hit&(lines==k)).sum()) for k in range(5)}))
        del d
    write_csv(path/"games-opportunity.csv",games)
    rows = combine(games,["root","maximum"])
    for r in rows:
        r.update(per1000=1000*r["opportunities"]/r["n"],execution=ratio(r["taken"],r["opportunities"]))
    write_csv(path/"opportunity.csv",rows)


def reduce_pairs(data,keys):
    rows = []
    for g,items in groups(data,keys).items():
        scores = [r["delta_score"] for r in items]
        row = dict(zip(keys,g),n=len(items),left=mean(r["original_left"] for r in items),
              score_mean=mean(scores),score_median=median(scores),sd=stdev(scores) if len(items)>1 else None,
              win=mean(v>0 for v in scores),loss=mean(v<0 for v in scores),tie=mean(v==0 for v in scores),
              q=mean(r["oriented_q"] for r in items),gap=mean(r["q_gap"] for r in items),
              actual=mean(r["discounted"]-r["alt_discounted"] for r in items),
              reversal=mean(r["discounted"]<r["alt_discounted"] for r in items),
              exits=sum(1-r["alive"]+1-r["alt_alive"] for r in items))
        row.update({k:mean(r[k] for r in items) for k in items[0] if k.startswith("delta_")})
        rows.append(row)
    return rows


def pairs(path,clips):
    data = []
    assigned = load(OUT/"assignment.json")
    seen = set()
    for job in jobs():
        for item in assigned["plans"][f"{job[0]}-{job[1]}"]:
            records = read(directory("fork",job)/f"{item['step']}.pair")["rows"]
            if (item["digest"] in seen or tuple(r["horizon"] for r in records)!=HORIZONS or
                    any(r["digest"]!=item["digest"] for r in records)):
                raise ValueError("Pair audit")
            seen.add(item["digest"])
            data.extend(records)
    if len(seen)!=sum(r["n"] for r in assigned["counts"]):
        raise ValueError("Missing intervention")
    skip = max((r for r in data if r["horizon"]==500 and r["kind"]=="B"),
               key=lambda r:r["delta_score"])
    clips["skip"] = {k:skip[k] for k in ("root","seed","step")}
    for row in data:
        if row["kind"]=="E" and row["chosen_lines"]==4:
            clips.setdefault("four",{k:row[k] for k in ("root","seed","step")})
        if row["chosen_lines"]==3 and row["root"]==ROOTS[2]:
            clips.setdefault("three-source",{k:row[k] for k in ("root","seed","step")})
    summary = reduce_pairs(data,["root","kind","horizon"])
    write_csv(path/"pairs.csv",data)
    write_csv(path/"effects.csv",summary)
    write_csv(path/"effects-environment.csv",reduce_pairs(data,["root","seed","kind","horizon"]))
    write_csv(path/"effects-all.csv",reduce_pairs(data,["kind","horizon"]))
    return summary,len(seen)


def analyze(path):
    from . import phase515_common,phase515_plots,phase515_material
    def progress(n):
        save(path/"progress.json",dict(count=n,root="集計"))
        return (path/"pause.request").exists()
    models,columns,trend,contexts = ledger(path)
    opportunity(path)
    if progress(10):
        return dict(paused=True,placements=10)
    clips = phase515_common.analyze(path)
    distinct = path/"distinct"
    distinct.mkdir(exist_ok=True)
    phase515_common.analyze(distinct,unique=True)
    if progress(50):
        return dict(paused=True,placements=50)
    effects,n = pairs(path,clips)
    if progress(65):
        return dict(paused=True,placements=65)
    index = phase515_material.render(path,clips)
    if progress(80):
        return dict(paused=True,placements=80)
    phase515_plots.figures(path,models,columns,trend,contexts,effects)
    return dict(count=100,locks=sum(m["n"] for m in models),states=10000,pairs=n,clips=len(index))
