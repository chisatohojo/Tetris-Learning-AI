"""Read-only independent checks on the final Phase 5.8 tables and video material."""
from collections import defaultdict
from statistics import mean
import csv
import sys

from .phase58 import ALL, CPU, M, OUT, load


def check_episodes(rows,spec,choice):
    panels = defaultdict(list)
    for r in rows:
        panels[r["factor"],int(r["root"]),int(r["point"]),r["split"],r["policy"]].append(r)
        cleared = [int(r[f"clears_{n}"]) for n in range(1,5)]
        if (sum(n*x for n,x in enumerate(cleared,1))!=int(r["lines"])
                or sum(10*n*n*x for n,x in enumerate(cleared,1))!=int(r["score"])
                or sum(cleared)+int(r["skips"])!=int(r["possible"])
                or int(r["interventions"])>sum(cleared)
                or r["policy"]=="P0" and int(r["interventions"])
                or r["policy"]=="P1" and int(r["skips"])):
            raise ValueError("Inconsistent action counts")
    expected = {}
    for m in spec["models"]:
        for split,n in (("short",100),("long",50),("S",200),("L",50)):
            formal = split in ("S","L")
            start = 20000 if formal else 10000
            cap = 1000 if split in ("short","S") else 10000
            for tag in (("P0","P1",choice["policy"]) if formal else ALL):
                group = panels.pop((m["factor"],m["root"],m["point"],split,tag))
                if [int(r["seed"]) for r in group]!=list(range(start,start+n)):
                    raise ValueError("Wrong seeds")
                if any(int(r["pieces"])>cap or int(r["capped"]) and int(r["pieces"])!=cap
                       or int(r["capped"])+int(r["top_out"])!=1 for r in group):
                    raise ValueError("Invalid censoring")
                for role in m["roles"]:
                    for metric in ("pieces","score","lines","capped","interventions"):
                        expected[m["factor"],role,m["root"],split,tag,metric] = mean(int(r[metric]) for r in group)
    if panels:
        raise ValueError("Excess panels")
    return expected


def verify():
    sys.path.insert(0,str(CPU))
    from .phase58_clips import explain
    from .phase58_audit import close
    from .phase58_selection import freeze

    dest = OUT/"analysis"
    def read(name):
        with (dest/f"{name}.csv").open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)
    if not (OUT/"choice.json").is_file() or load(OUT/"complete.json")["stage"]!="done":
        raise ValueError("Run the full study before verification")
    spec = load(OUT/"manifest.json")
    choice = freeze(spec)
    expected = check_episodes(read("episodes"),spec,choice)
    for table in ("summary","paired-summary"):
        for r in read(table):
            f,role,split,tag,k = (r[key] for key in ("factor","role","split","policy","metric"))
            if k not in ("pieces","score","lines","capped","interventions"):
                continue
            values = [expected[f,role,s,split,tag,k] for s in spec["roots"]]
            if "base" in r:
                values = [x-expected[f,role,s,split,r["base"],k] for x,s in zip(values,spec["roots"])]
                close(sum(v>0 for v in values),r["increased"],k)
            close(mean(values),r["mean"],k)
    videos = list(read("replay-index"))+list(read("primary-replay-index"))
    for r in videos:
        target = dest/r["file"]
        actual = explain(target,int(r["step"]))
        if actual!=load(target.with_suffix(".json")) or actual["action"]!=int(r["action"]):
            raise ValueError("Different candidate ranking")
    return dict(choice=choice["policy"],root_metrics=len(expected),clips=len(videos))


if __name__=="__main__":
    print(verify())
