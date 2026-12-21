"""Publish offline history, references, inventory and Season 1 figures."""
import json
from .phase6_freeze import load, save, DATA, OUT
from .phase6_stats import rows, write_csv
from .phase6_census import inventory
from .phase6_history import ledger,overview
from .phase6_materials import build

TESTS = {"0":21,"1":34,"2":44,"2.1":49,"2.2":53,"2.6":69,"3.0":81,"3.1":82,
         "4":97,"5.3":107,"5.5":128,"5.6":139,"5.7":148,"5.8":160,"5.9":174,
         "5.10":188,"5.11":202,"5.12":223,"5.13":230,"5.14":235,"5.15":248,"5.16":260,"5.17":276}


def elapsed():
    yield "1",load(DATA/"phase1-formal/manifest.json")["total_wall_s"]
    yield "2-eval",load(DATA/"phase2-formal/comparison/done.json")["elapsed_s"]
    for p in ("21","22"):
        yield p,sum(load(DATA/f"phase{p}/runtime.json").values())
    yield "23-26",sum(load(f)["wall_s"] for f in (DATA/"phase23-26").glob("scheduler-*.json"))
    end = 0
    for p in ("3","4","5","54-55","56","57","58","59","510","511","512","513","514","515","516","517","6"):
        f = DATA/f"phase{p}"
        d = load(f/("complete.json" if (f/"complete.json").exists() else "status.json"))
        if d["started"]<end:
            raise ValueError("Overlapping supervisory intervals")
        end = d.get("ended",d["started"])
        if end>d["started"]:
            yield p,end-d["started"]


def amount(path):
    from .evolution_monitor import directory_bytes
    before = load(OUT/"prior.json")["counts"]
    training = list(rows(OUT/"training-total.csv"))
    evaluation = list(rows(path/"evaluation-total.csv"))
    archive = load(OUT/"archive-replays.json")
    archive["phase6"] = inventory(OUT/"analysis")
    result = {k:sum(int(r[k]) for r in training) for k in ("starts","extensions","placements","updates","models")}
    result["run_hours"] = sum(float(r["seconds"]) for r in training)/3600
    result["extra_evolution_locks"] = sum(int(r["extra_compute"]) for r in rows(DATA/"phase5/analysis/budget.csv"))
    for k in ("paths","locks"):
        result[k] = sum(int(r[k]) for r in evaluation)
    result["replay_files"] = sum(x["files"] for x in archive.values())
    result["replay_tapes"] = len({tuple(x) for v in archive.values() for x in v["keys"]})
    times = [dict(phase=k,seconds=v) for k,v in elapsed()]
    write_csv(path/"elapsed.csv",times)
    result["hours"] = sum(r["seconds"] for r in times)/3600
    result["phase6_GiB"] = directory_bytes(OUT)/2**30
    result["storage_GiB"] = sum(v["bytes"] for v in before.values())/2**30+result["phase6_GiB"]
    write_csv(path/"scale.csv",[result])
    return result


def assemble(path):
    def progress(n):
        save(path/"progress.json",dict(count=n))
        return (path/"pause.request").exists()
    write_csv(path/"timeline.csv",[dict(phase=p,tests=v) for p,v in TESTS.items()])
    write_csv(path/"evaluation-total.csv",ledger())
    methods = list(overview())
    write_csv(path/"methods.csv",methods)
    if progress(25):
        return dict(paused=True,placements=25)
    count = build(path)
    if progress(55):
        return dict(paused=True,placements=55)
    from .phase6_plots import figures
    figures(path,methods)
    if progress(90):
        return dict(paused=True,placements=90)
    amount(path)
    return dict(count=100,materials=count,methods=len(methods))
