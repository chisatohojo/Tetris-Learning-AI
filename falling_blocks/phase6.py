"""Final independent CPU evaluation, no optimizer or model selection."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from .phase512 import CPU, GIB, Headroom, frozen, stage_run, paths, run_lock
from .phase6_freeze import OUT, ROOT, PLAN, load, save, manifest
from .phase6_play import jobs, batch, preflight

MODULE = "falling_blocks.phase6"
WIDTHS = (1,4,8)
NAMES = dict(pilot="検証seed・CPU照合",long="独立L・S共通区間",short="独立S残り",
             verify="全履歴再生",analysis="統計・代表例",season="第一期総括・素材照合")


def directory(stage,job):
    if stage in ("analysis","season"):
        return OUT/stage
    return OUT/stage/f"{job[0]}-{job[1]}"


def worker(stage,job):
    sys.path.insert(0,str(CPU))
    path = directory(stage,job)
    with run_lock(path):
        if stage.startswith("pilot"):
            from .phase515_sample import pilot
            result = pilot(path,int(stage[5:]),job[1])
        elif stage=="analysis":
            from .phase6_stats import analyze
            result = analyze(path)
        elif stage=="season":
            from .phase6_season import assemble
            result = assemble(path)
        else:
            if load(OUT/"manifest.json")!=load(PLAN):
                raise ValueError("Manifest drift")
            result = batch(path,stage,job)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def stage(status,name,group,width):
    reserve = Headroom(GIB,2*GIB,0) if name in ("analysis","season") else None
    stage_run(name,group,width,status,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,widths=WIDTHS,reserve=reserve)


def pilot_plan(status):
    file = OUT/"pilot.json"
    if file.exists():
        return load(file)
    baseline = preflight()
    trials = []
    for width in WIDTHS:
        name = f"pilot{width}"
        group = [("test",i) for i in range(width)]
        stage(status,name,group,width)
        rows = [load(directory(name,j)/"done.json") for j in group]
        trials.append(dict(width=width,overlap=min(r["end"] for r in rows)-max(r["start"] for r in rows),
            rate=sum(r["count"]/(r["end"]-r["start"]) for r in rows),
            checks=sum(r["checks"] for r in rows),fast=sum(r["fast"] for r in rows),
            ref=sum(r["ref"] for r in rows)))
    best = max((r for r in trials if r["overlap"]>6),key=lambda r:r["rate"])
    return frozen(file,dict(trials=trials,width=best["width"],rate=best["rate"],baseline=baseline,
                   fast=sum(r["fast"] for r in trials)<sum(r["ref"] for r in trials)))


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if shutil.disk_usage(OUT).free<4*GIB or load(OUT/"prior.json")["hits"]:
            raise ValueError("Storage or seed audit")
        if load(PLAN)!=manifest():
            raise ValueError("Study changed")
        frozen(OUT/"manifest.json",manifest())
        file = OUT/"status.json"
        status = load(file) if file.exists() else dict(started=time(),bars={})
        for k,n,w in zip(NAMES,(3,400,1200,1600,100,100),(85,3200,1000,350,150,150)):
            status["bars"].setdefault(k,dict(count=0,total=n,weight=w,elapsed=0))
        status.update(error=None,waiting={})
        save(file,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            trial = pilot_plan(status)
            status["estimate"] = trial
            for name,n in (("long",4000000),("short",1200000)):
                if not status["bars"][name].get("complete"):
                    status["bars"][name]["weight"] = 1.15*n/trial["rate"]+90
            for name in ("long","short","verify"):
                stage(status,name,list(jobs(name)),trial["width"])
            for name in ("analysis","season"):
                stage(status,name,[("report",0)],1)
            status.update(stage="done",label="完了",ended=time(),active=[],waiting={})
            save(file,status)
            save(OUT/"complete.json",status)
        except Exception as e:
            status["error"] = str(e)
            save(file,status)
            raise


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command",nargs="?",default="all",choices=("all","monitor","worker"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--job")
    parser.add_argument("--factor")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.output.resolve()!=OUT:
        parser.error("Wrong output")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,tuple(NAMES),NAMES,"6","単位　パイロットは構成、評価・照合は経路、集計と総括は%")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
