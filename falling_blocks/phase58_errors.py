"""Finite horizon calibration on audited Phase 5.7 decisions."""
import numpy as np

from .experiment import write_csv
from .phase5_analysis import grouped
from .phase57_analysis import groups
from .phase58 import M, THRESHOLDS, directory, folder, load
from .phase58_audit import aggregate

BOUNDS = tuple(THRESHOLDS.values())
LABELS = ("0-5","5-10","10-20","20-40","40-80",">80")
BOARD = ("height","holes","bumpiness","center_peak")


def band(gap):
    if gap<0:
        raise ValueError("Greedy must maximize Q")
    return LABELS[sum(gap>bound for bound in BOUNDS)]


def samples(roots):
    for f in "CD":
        for root in roots:
            job = f,root
            for point in (M,5*M):
                for i in range(200):
                    name = f"{point}-{i:03}.json"
                    item = load(folder("branches",job)/name)
                    pre = load(directory("audit",job)/name)
                    meta = dict(factor=f,root=root,point=point,sample=i,seed=item["seed"],step=item["index"]+1,
                                terminal=f"{pre['terminal_A']}/{pre['terminal_B']}",
                                **{k:pre[k] for k in BOARD})
                    for a,b in zip(item["A"]["results"],item["B"]["results"],strict=True):
                        gap = a["q"]-b["q"]
                        realized = a["realized_q"]-b["realized_q"]
                        delta = a["score"]-b["score"]
                        yield dict(**meta,horizon=a["horizon"],band=band(gap),gap=gap,score=delta,
                                   skip_better=int(delta>0),clear_better=int(delta<0),tie=int(delta==0),
                                   survival=b["top_out"]-a["top_out"],reach=a["reach"]-b["reach"],
                                   discounted=a["discounted"]-b["discounted"],training=realized,
                                   reversal=int(gap>0 and realized<0),predicted_tie=int(gap==0),
                                   error=gap-realized,**{k:pre[k] for k in
                                   ("reward_A","reward_B","residual_A","residual_B")})


def associations(rows):
    # Each source game contributes total weight one, including within-game covariance.
    for key,group in groups(rows,("factor","point","root","horizon","terminal")).items():
        by_seed = groups(group,("seed",))
        w = np.array([1/len(by_seed[r["seed"],]) for r in group])
        def centered(field):
            x = np.array([r[field] for r in group],float)
            return x-np.average(x,weights=w)
        y = centered("error")
        for field in BOARD:
            x = centered(field)
            scale = np.sqrt((w*x*x).sum()*(w*y*y).sum())
            yield dict(zip(("factor","point","root","horizon","terminal"),key),
                       feature=field,n_games=len(by_seed),states=len(group),
                       correlation=float((w*x*y).sum()/scale) if scale else None)


def analyze_errors(path,spec):
    rows = list(samples(spec["roots"]))
    if len(rows)!=24000:
        raise ValueError("Expected six windows per validation state")
    write_csv(path/"errors.csv",rows)
    metrics = ("gap","score","skip_better","clear_better","tie","survival","reach","discounted",
               "training","reversal","predicted_tie","error",*BOARD)
    strata = ["factor","point","horizon","terminal","band"]
    games = list(aggregate(rows,[*strata,"root","seed"],metrics))
    by_root = list(aggregate(games,[*strata,"root"],metrics))
    write_csv(path/"errors-by-root.csv",by_root)
    summary = list(grouped(by_root,strata,metrics))
    counts = groups(games,strata)
    for r in summary:
        g = counts[tuple(r[k] for k in strata)]
        r.update(games=len(g),states=sum(v["units"] for v in g))
    write_csv(path/"errors-summary.csv",summary)
    correlations = list(associations(rows))
    write_csv(path/"correlations.csv",correlations)
    write_csv(path/"correlations-summary.csv",grouped(correlations,
              ("factor","point","horizon","terminal","feature"),["correlation"]))
    return summary
