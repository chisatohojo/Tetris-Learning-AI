"""The choice depends only on pre-specified validation panels and integer totals."""
from .phase58 import ALL, M, OUT, THRESHOLDS, directory, load, save


def path_for(stage,m):
    return directory(stage,(m["factor"]+str(m["point"]),m["root"]))


def panel(path,tag,split):
    formal = split in ("S","L")
    if split not in ("short","long","S","L") or path.parent.name!=("formal" if formal else "validation"):
        raise ValueError("Invalid evaluation partition")
    start = 20000 if formal else 10000
    n = {"short":100,"long":50,"S":200,"L":50}[split]
    cap = 1000 if split in ("short","S") else 10000
    if formal and tag=="P0":
        rows = [r for r in load(path/"archive.json") if r["split"]==split]
    else:
        rows = []
        for seed in range(start,start+n):
            data = load(path/f"{tag}-{seed}.json")
            if seed<start+50:
                s,l = data
                if (not l["actions"].startswith(s["actions"]) or s["pieces"]!=min(1000,l["pieces"]) or
                        l["pieces"]<=1000 and any(s[k]!=l[k] for k in ("top_out","lines","score"))):
                    raise ValueError("Shared trajectory disagreement")
            rows.extend(r for r in data if r["split"]==split)
    if [r["seed"] for r in rows]!=list(range(start,start+n)):
        raise ValueError("Panel seed mismatch")
    for r in rows:
        if (r["policy"]!=tag or r["pieces"]!=len(bytes.fromhex(r["actions"])) or
                not 0<r["pieces"]<=cap or r["capped"] and r["pieces"]!=cap or
                r["top_out"]+r["capped"]!=1 or r["interventions"]+r["skips"]>r["possible"]):
            raise ValueError("Wrong panel data")
    return rows


def select(totals,roots):
    if set(totals)!=set(THRESHOLDS) or len(set(roots))!=5:
        raise ValueError("Incomplete threshold grid")
    scores = {}
    for tag,rows in totals.items():
        if sorted(r["root"] for r in rows)!=sorted(roots) or any(
                r["factor"]!="D" or r["point"]!=5*M or r["split"]!="long" or
                r["n"]!=50 or r["policy"]!=tag for r in rows):
            raise ValueError("Invalid threshold inputs")
        scores[tag]=[sum(r[k] for r in rows) for k in ("pieces","lines","score")]
    chosen = max(scores,key=lambda p:(*scores[p],-THRESHOLDS[p]))
    return dict(policy=chosen,threshold=THRESHOLDS[chosen],totals=totals,sums=scores)


def freeze(spec):
    totals = {tag:[] for tag in THRESHOLDS}
    for m in spec["models"]:
        path = path_for("validation",m)
        if load(path/"done.json")["count"]!=len(ALL)*150:
            raise ValueError("Validation incomplete")
        if m["factor"]=="D" and m["point"]==5*M:
            for tag in THRESHOLDS:
                data = panel(path,tag,"long")
                totals[tag].append(dict(**m,policy=tag,n=len(data),split="long",
                                        **{k:sum(r[k] for r in data) for k in ("pieces","lines","score")}))
    result = select(totals,spec["roots"])
    file = OUT/"choice.json"
    if file.exists():
        if load(file)!=result:
            raise ValueError("Frozen threshold changed")
    elif (OUT/"formal").exists():
        raise ValueError("Missing pre-evaluation choice")
    else:
        save(file,result)
    return result
