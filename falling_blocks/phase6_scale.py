"""Compute season totals from completed production runs, counting continuation deltas."""
from collections import defaultdict
import csv

from .phase6_freeze import DATA, OUT, load
from .experiment import write_csv

RUNS = {
    "2-formal/*":6,"21/seed-*/*":24,"22/seed-*/DQN-*":10,
    "23-26/short/*/*":15,"23-26/long/*/*":10,"3/runs/*/*":30,
    "4/runs/*/*":15,"5/runs/*/*":10,"54-55/runs/*/*":40,"56/runs/*/*":20,
    "57/runs/*/*":10,"510/training/*":20,"511/training/*":10,"512/training/*":15,
    "517/training/*":10,
}


def records():
    for pattern,expected in RUNS.items():
        phase = pattern.split("/")[0]
        files = [p for p in DATA.glob("phase"+pattern+"/done.json") if "comparison" not in p.parts]
        if len(files)!=expected:
            raise ValueError(pattern)
        for p in sorted(files):
            d = load(p)
            f = p.parent
            if "specification" in d:
                seed_range = d["specification"]["protocol"]["seeds"]["train"]
                method = d["specification"]["method"].split("-")[0]
            else:
                seed_range = d["metadata"]["seed_range"]
                method = ("Afterstate" if d["metadata"]["config"].get("afterstate") else
                          "DDQN" if f.name.startswith("DDQN-") else "DQN")
            if seed_range!=[0,9999]:
                raise ValueError(p)
            ext = int(d["placements"]==5000000)
            if d.get("start_placements",ext*1000000)!=ext*1000000:
                raise ValueError(p)
            models = sorted((f/"models").glob("*.*"))
            if phase=="5":
                source = load(DATA/"phase3/runs"/f.parent.name/f.name/"done.json")
                elapsed = d["elapsed_s"]-source["elapsed_s"]
                # A repeated boundary genome is not a newly produced representative.
                models = [m for m in models if not (DATA/"phase3/runs"/f.parent.name/f.name/"models"/m.name).exists()]
            else:
                elapsed = d.get("new_elapsed_s",d["elapsed_s"])
                if ext:
                    models = [m for m in models if m.stem!="1000000"]
            updates = d["updates"]-247500*ext if "updates" in d else 0
            yield dict(phase=phase,source=f.relative_to(DATA).as_posix(),method=method,
                starts=1-ext,extensions=ext,placements=d["placements"]-ext*1000000,
                updates=updates,seconds=elapsed,models=len(models))


def prepare():
    OUT.mkdir(exist_ok=True)
    rows = list(records())
    write_csv(OUT/"training.csv",rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    summary = [dict(method=k,**{col:sum(r[col] for r in g) for col in
                  ("starts","extensions","placements","updates","seconds","models")})
               for k,g in sorted(groups.items())]
    write_csv(OUT/"training-total.csv",summary)
    print(summary)


if __name__=="__main__":
    prepare()
