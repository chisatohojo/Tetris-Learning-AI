"""Read-only integrity checks after the independent full-history replays."""
from hashlib import sha256
from statistics import mean,median,stdev
import sys

from . import phase512
from .phase513 import OUT,CPU,CAP,directory,unpack,load,roster
from .phase513_report import read,check
from .phase58_audit import close


def verify():
    sys.path.insert(0,str(CPU))
    from .phase57_analysis import groups
    from .phase513_replay import explain
    from .phase513_play import policy
    manifest = load(OUT/"manifest.json")
    if not all(b["complete"] and b["total"]==b["count"] for b in load(OUT/"complete.json")["bars"].values()):
        raise ValueError("Incomplete queue")
    for name,digest in manifest["models"].items():
        m,s = name.split("_")
        model = phase512.directory("training",(m,int(s)))/"models/1000000.pt"
        if sha256(model.read_bytes()).hexdigest()!=digest:
            raise ValueError("Reference model changed")
    keys = ["method","root","seed"]
    data = groups(read("games"),keys)
    sections = groups(read("sections"),keys)
    if len(data)!=55 or len(manifest["models"])!=10 or len(read("forks"))!=55:
        raise ValueError("Cohort size")
    totals = 0
    for job in roster():
        (m,s),seed = unpack(job)
        key = m,str(s),str(seed)
        r, = data[key]
        blocks = sections[key]
        src = directory("games",job)
        actions = (src/"actions.bin").read_bytes()
        done = load(src/"done.json")
        result = load(directory("verify",job)/"done.json")
        comp = load(directory("fork",job)/"comparison.json")
        n = len(actions)
        totals += n
        if (n!=int(r["pieces"]) or n!=result["count"] or n>CAP or
               (n<CAP and not int(r["top_out"])) or int(r["top_out"])+int(r["capped"])!=1 or
               result["prefix"]!=min(10000,n) or sha256(actions).hexdigest()!=done["digest"] or
               len(blocks)!=(n+9999)//10000):
            raise ValueError("Duration, truncation or replay failure")
        first = comp["step"]-1
        if actions[first:first+comp["horizon"]].hex()!=comp["chosen"]["actions"]:
            raise ValueError("Changed branch action list")
        for k in ("pieces","lines","score","count1","count2","count3","count4"):
            close(sum(int(b[k]) for b in blocks),r[k],k)
        for b in blocks+[r]:
            close(sum(j*int(b[f"count{j}"]) for j in range(1,5)),b["lines"],"lines")
            close(sum(10*j*j*int(b[f"count{j}"]) for j in range(1,5)),b["score"],"score")
            close(100*int(b["score"])/int(b["pieces"]),b["points100"],"efficiency")
    by = groups(read("games"),["method"])
    for row in read("summary"):
        m,k = row["method"],row["metric"]
        units = groups(by[m,],["seed" if m=="H" else "root"])
        if len(units)!=5:
            raise ValueError("Missing statistical unit")
        sample = [[float(r[k]) for r in g if r[k]] for g in units.values()]
        values = [mean(v) for v in sample if v]
        close(len(values),row["n"],k)
        if values:
            for col,f in (("mean",mean),("median",median),("sd",stdev),("minimum",min),("maximum",max)):
                if col!="sd" or len(values)>1:
                    close(f(values),row[col],k)
    for r in read("intervals"):
        m,section = r["method"],int(r["section"])
        subset = [g for g in by[m,] if int(g["pieces"])>(section-1)*10000]
        close(len(subset),r["games"],"survivors")
        close(sum(int(g["pieces"])>=section*10000 for g in subset),r["complete"],"full intervals")
    clips = read("representatives")
    cache = {}
    for r in clips:
        key = r["method"],int(r["root"])
        if key not in cache:
            cache[key] = policy(key)
        event = explain((f"{key[0]}_{key[1]}",int(r["seed"])),int(r["step"]),cache[key])
        if int(r["action"])!=event["chosen"]:
            raise ValueError("Changed representative")
    return dict(games=len(data),locks=totals,tables=check(),representatives=len(clips))


if __name__=="__main__":
    print(verify())
