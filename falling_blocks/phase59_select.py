"""Global calibration and selection use only long validation games."""
from statistics import mean
import numpy as np

from .phase59 import OUT, MATCH, COMBO, directory, job, frozen, load, primary


def validation(stage,m,t):
    if stage not in ("calibrate","validation","adjust") or not primary(m):
        raise ValueError("Only primary validation games are eligible")
    path = directory(stage,job(m,t))
    games = [load(path/f"{seed}.json")[-1] for seed in range(10000,10050)]
    if any(r["split"]!="long" or r["policy"]!=t or r["seed"]!=10000+i for i,r in enumerate(games)):
        raise ValueError("Unexpected selection panel")
    return games


def rate(main,stage,t):
    def ratio(m):
        rows = validation(stage,m,t)
        changed = sum(r["interventions"] for r in rows)
        return changed/(changed+sum(r["skips"] for r in rows))
    return mean(ratio(m) for m in main)


def quantile(arrays,target):
    """Root-weighted upper tail with a fractional mass at the cutoff."""
    if not 0<target<1 or not all(len(a) for a in arrays):
        raise ValueError("Missing calibration exposure")
    x = np.concatenate(arrays)
    w = np.concatenate([np.full(len(a),1/(len(arrays)*len(a))) for a in arrays])
    levels,index = np.unique(-x,return_inverse=True)
    mass = np.bincount(index,weights=w)
    cumulative = np.cumsum(mass)
    i = int(cumulative.searchsorted(target))
    fraction = (target-(cumulative[i-1] if i else 0))/mass[i]
    return dict(threshold=float(-levels[i]),fraction=float(np.clip(fraction,0,1)))


def fit(main,stage,tag,target):
    values = []
    for m in main:
        folder = directory(stage,job(m,"P4" if stage=="calibrate" else tag))
        values.append(np.concatenate([np.load(folder/f"{s}-eligible.npy")[:,MATCH.index(tag)]
                                      for s in range(10000,10050)]))
    return quantile(values,target)


def calibrate(main):
    if len({m["root"] for m in main})!=5:
        raise ValueError("Five primary roots required")
    target = rate(main,"calibrate","P4")
    rules = {t:fit(main,"calibrate",t,target) for t in MATCH}
    return frozen(OUT/"initial.json",dict(target=target,rules=rules))


def adjust(main,initial):
    target = initial["target"]
    rates = {t:rate(main,"validation",t) for t in MATCH}
    rules = {t:fit(main,"validation",t,target) for t in MATCH if abs(rates[t]-target)>.02}
    frozen(OUT/"adjust.json",dict(rules=rules,rates=rates,target=target))
    return list(rules)


def objectives(main,stage,t):
    data = [r for m in main for r in validation(stage,m,t)]
    return [mean(r[k] for r in data) for k in ("pieces","score","lines")]+[
            mean(100*r["score"]/r["pieces"] for r in data)]


def select(main,initial,repeat):
    target = initial["target"]
    extra = load(OUT/"adjust.json")
    sources = {t:"validation" for t in MATCH}
    rules = dict(initial["rules"])
    rates = {}
    for t in repeat:
        rates[t] = rate(main,"adjust",t)
        if abs(rates[t]-target)<abs(extra["rates"][t]-target):
            rules[t] = extra["rules"][t]
            sources[t] = "adjust"
    combo = {t:objectives(main,"validation",t) for t in COMBO}
    best = max(combo,key=combo.get)
    scores = {t:objectives(main,sources[t],t) for t in MATCH}
    scores["H4"] = combo[best]
    winner = max(scores,key=scores.get)
    return frozen(OUT/"choice.json",dict(target=target,rules=rules,sources=sources,second_rates=rates,
                  candidates=combo,combo=COMBO[best],combo_tag=best,scores=scores,winner=winner))
