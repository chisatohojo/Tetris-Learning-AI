"""Phase 5.8. Supervise CPU-only work, without importing torch in the parent."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from .phase57 import ROOT, OUT as PRIOR, CPU, M, Status, folder, load, save
from .q_memory import GIB, Headroom, run_lock
from .q_study_scheduler import paths, run_queue

OUT = ROOT/"artifacts/phase58"
MODULE = "falling_blocks.phase58"
THRESHOLDS = {"P2":5, "P3":10, "P4":20, "P5":40, "P6":80}
ALL = ("P0", "P1", *THRESHOLDS)
WIDTHS = (1, 4, 8, 12)
NAMES = dict(pilot="CPU計測", audit="反実仮想監査", validation="短期・長期検証",
             formal="正式S・L", analysis="統計・再生照合")
STAGES = tuple(NAMES)


def manifest():
    models = []
    roots = load(PRIOR/"manifest.json")["roots"]
    if len(set(roots)) != 5 or load(PRIOR/"complete.json")["stage"] != "done":
        raise ValueError("Incomplete Phase 5.7")
    for f in "CD":
        for s in roots:
            choices = load(folder("validation",(f,s))/"done.json")["choices"]
            if choices["clearance"] != choices["survival"]:
                raise ValueError("Ambiguous short choice")
            selected = choices["clearance"]
            for p in sorted({5*M,selected},reverse=True):
                roles = [r for r,v in [("final",5*M),("selected",selected)] if p==v]
                models.append(dict(factor=f,root=s,point=p,roles=roles))
    return dict(base="b25e029ec3e2bfd72045cbe14225d8bd1d8df06d",roots=roots,models=models,
                thresholds=THRESHOLDS,pilot=list(WIDTHS),validation=[10000,10099],formal=[20000,20199])


def directory(stage, job):
    if stage=="analysis":
        return OUT/stage
    return OUT/stage/f"{job[0]}-{job[1]}"


def worker(stage, job):
    sys.path.insert(0,str(CPU))
    path = directory(stage,job)
    with run_lock(path):
        if stage.startswith("pilot"):
            from .phase58_play import benchmark
            result = benchmark(path,int(stage[5:]),job[1])
        elif stage=="audit":
            from .phase58_audit import replay
            result = replay(path,job)
        elif stage=="analysis":
            from .phase58_analysis import analyze
            result = analyze(path)
        else:
            from .phase58_play import evaluate
            result = evaluate(path,stage,job)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def stage_run(name,jobs,width,status,*,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,widths=WIDTHS,reserve=None,decorate=None):
    pilot = name.startswith("pilot")
    stage = "pilot" if pilot else name
    bar = status["bars"][stage]
    cfg = dict(parallel=width, startup_seconds=1.8, poll_seconds=1 if pilot else 2,
               max_failures=3,idle_timeout_seconds=86400)
    peak = Headroom(450*2**20,650*2**20,0) if stage!="analysis" else Headroom(2*GIB,3*GIB,0)

    def locate(job):
        return locate_job(name,job)

    def done(job):
        return (locate(job)/"done.json").exists()

    offset = widths.index(width) if pilot else 0
    prior = sum(load(output/f"scheduler-pilot{k}.json")["wall_s"] for k in widths[:offset])
    def update(state,telemetry,pending):
        current = []
        count = 0
        for j in jobs:
            path = locate(j)/"progress.json"
            if done(j):
                count += bar["total"]//len(jobs)
            elif path.exists():
                try:
                    info = load(path)
                except (FileNotFoundError, PermissionError):
                    # A Windows worker may be publishing the next progress snapshot.
                    # This file is advisory. Keep monitoring memory and live children.
                    continue
                if "count" not in info:
                    info = dict(count=info["placements"],point=info["placements"])
                count += info["count"]
                if f"{j[0]}-{j[1]}" in state["active"]:
                    current.append(dict(factor=j[0][0],seed=j[1],**info))
        if pilot:
            count = offset
        bar.update(count=count,elapsed=prior+state["wall_s"])
        status.update(stage=stage,label=labels[stage]+(f" ×{width}" if pilot else ""),
                      active=current[:4],waiting={},telemetry=telemetry)
        if pending and not state["active"]:
            key,reserve = next(iter(pending.items()))
            Status.waiting(status["waiting"],telemetry,key,reserve)
        if decorate:
            decorate(status,stage,jobs,current)
        save(output/"status.json",status)

    if not all(map(done,jobs)):
        _,failed = run_queue(output,{"settings":{"scheduler":cfg}},name,jobs,locate,done,module=module,
                             initial_peak=reserve or peak,protect_single=True,on_update=update)
        if failed:
            raise RuntimeError(f"{name} failed: {failed}")
    elapsed = prior+load(output/f"scheduler-{name}.json")["wall_s"]
    complete = not pilot or width==widths[-1]
    bar.update(count=offset+1 if pilot else bar["total"],elapsed=elapsed,complete=complete)
    if complete:
        bar["weight"] = elapsed
    save(output/"status.json",status)


def pilot(status):
    file = OUT/"pilot.json"
    if file.exists():
        return load(file)
    runs = []
    for width in WIDTHS:
        name = f"pilot{width}"
        jobs = [("bench",i) for i in range(width)]
        stage_run(name,jobs,width,status)
        results = [load(directory(name,j)/"done.json") for j in jobs]
        start,end = max(r["start"] for r in results),min(r["end"] for r in results)
        speed = sum(r["locks"]/(r["end"]-r["start"]) for r in results)
        runs.append(dict(width=width,pps=speed,overlap=end-start,peak=load(OUT/f"scheduler-{name}.json")["peak_delta"]))
    choice = max((r for r in runs if r["overlap"]>5),key=lambda r:r["pps"])
    plan = dict(parallel=choice["width"],pps=choice["pps"],runs=runs)
    save(file,plan)
    return plan


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if not CPU.exists() or shutil.disk_usage(OUT).free<10*GIB:
            raise OSError("CPU runtime or free disk space missing")
        spec = manifest()
        frozen = OUT/"manifest.json"
        if frozen.exists() and load(frozen)!=spec:
            raise ValueError("Phase 5.8 inputs changed")
        save(frozen,spec)
        marker = OUT/"status.json"
        jobs = [(m["factor"]+str(m["point"]),m["root"]) for m in spec["models"]]
        audits = [(f,s) for f in "CD" for s in spec["roots"]]
        status = load(marker) if marker.exists() else dict(started=time(),bars={})
        bars = status["bars"]
        for key,n,seconds in zip(STAGES,[4,4000,len(jobs)*1050,len(jobs)*750,100],[115,220,3200,2000,150]):
            bars.setdefault(key,dict(count=0,total=n,elapsed=0,weight=seconds))
        status.update(error=None,waiting={})
        save(marker,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            plan = pilot(status)
            width = plan["parallel"]
            for name,locks in [("validation",len(jobs)*7*150000),("formal",len(jobs)*2*250000)]:
                if not bars[name].get("complete"):
                    bars[name]["weight"] = locks/plan["pps"]
            stage_run("audit",audits,width,status)
            from .phase58_audit import verify_tables
            verify_tables(spec)
            stage_run("validation",jobs,width,status)
            from .phase58_selection import freeze
            freeze(spec)
            if not bars["formal"].get("complete"):
                stats = [load(directory("validation",job)/"done.json") for job in jobs]
                cost = sum(r["projected"] for r in stats)
                bars["formal"]["weight"] = bars["validation"]["elapsed"]*cost/sum(r["locks"] for r in stats)
            stage_run("formal",jobs,width,status)
            stage_run("analysis",jobs[:1],1,status)
            status.update(stage="done",label="完了",ended=time(),active=[],waiting={})
            save(marker,status)
            save(OUT/"complete.json",status)
        except Exception as e:
            status.update(error=str(e))
            save(marker,status)
            raise


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command",nargs="?",default="all",choices=["all","monitor","worker"])
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--job")
    parser.add_argument("--factor")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.output.resolve()!=OUT:
        parser.error("Invalid output path")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,STAGES,NAMES,"5.8","単位　CPU計測は構成数、監査は状態数、評価は短期・長期の件数、集計は%")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
