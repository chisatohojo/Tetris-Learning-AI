"""Generate the Phase 5.10 tables and presentation material under the new output only."""
from statistics import mean
from . import phase510
from .phase510 import OUT, load, save
from .phase510_branches import branch, contrasts
from .phase510_audit import collect as training
from .phase510_panels import collect as panels
from .phase5_analysis import grouped
from .phase57_analysis import groups, difference
from .experiment import write_csv


def reduce_rows(rows,keys,fields):
    for group,subset in groups(rows,keys).items():
        yield dict(zip(keys,group),units=len(subset))|{k:mean(r[k] for r in subset) for k in fields}


def errors(path,keys,progress,study=phase510):
    identifiers = ["scope","method","risk","horizon"]
    details,roots = [],[]
    for i,key in enumerate(keys):
        method,root = key
        selection = load(study.directory("branches",key)/"samples.json")
        for scope,items in selection.items():
            rows = []
            for index,item in enumerate(items):
                row = branch(key,scope,index,study)
                if any(row[k]!=item[k] for k in ("seed","digest","index")) or not 10000<=row["seed"]<10100:
                    raise ValueError("Wrong branch cohort")
                meta = dict(scope=scope,method=method,root=root,sample=index,seed=row["seed"],
                            step=row["index"]+1,risk=int(row["risk"]),terminal_a=row["terminal_a"],
                            terminal_b=row["terminal_b"])
                for d in contrasts(row):
                    rows.append(meta|d)
            if not rows:
                raise ValueError("No sampled skips")
            details.extend(rows)
            fields = list(d)[1:]
            for subset in (rows,[dict(r,risk="all") for r in rows]):
                games = list(reduce_rows(subset,identifiers+["root","seed"],fields))
                roots.extend(reduce_rows(games,identifiers+["root"],fields))
        if progress(51+i):
            return
    write_csv(path/"states.csv",details)
    write_csv(path/"branch-roots.csv",roots)
    write_csv(path/"branches.csv",grouped(roots,identifiers,fields))
    ref = {(r["scope"],r["risk"],r["horizon"],r["root"]):r for r in roots if r["method"]=="A"}
    paired = []
    for r in roots:
        base = ref.get((r["scope"],r["risk"],r["horizon"],r["root"]))
        if base and r["method"]!="A":
            paired.append({k:r[k] for k in identifiers+["root"]}|difference(r,base,fields))
    write_csv(path/"branch-paired.csv",paired)
    write_csv(path/"branch-differences.csv",grouped(paired,identifiers,fields))
    return roots,details


def analyze(path):
    def progress(count):
        save(path/"progress.json",dict(count=count))
        return (path/"pause.request").exists()
    seeds = load(OUT/"manifest.json")["roots"]
    keys = [(m,s) for m in "ABCDE" for s in seeds]
    learning = training(path,keys,progress)
    if not learning:
        return dict(paused=True,placements=0)
    formal = panels(path,keys,progress)
    if not formal:
        return dict(paused=True,placements=25)
    result = errors(path,keys,progress)
    if not result:
        return dict(paused=True,placements=50)
    from .phase510_plots import figures
    figures(path,*learning,*formal,result[0])
    from .phase510_clips import produce
    clips = produce(path,seeds,result[1],progress)
    if not clips:
        return dict(paused=True,placements=80)
    return dict(models=len(keys),clips=len(clips),comparisons=len(result[1])//6)
