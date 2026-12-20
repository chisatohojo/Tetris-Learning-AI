"""CPU-only inference and offline measurements on the frozen D cohort."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from . import phase515 as previous
from .phase515 import (ROOT,CPU,GIB,Headroom,stage_run,paths,run_lock,frozen,load,save,
                       jobs,ROOTS,WIDTHS,base)

OUT = ROOT/"artifacts/phase516"
MODULE = "falling_blocks.phase516"
NAMES = dict(pilot="推論照合",sample="初期局面抽出",relay="全組交代",swap="一時交代",
             history="準備・深井戸",spin="T地形・回転検査",analysis="統計・比較素材")
PAIRS = ((2,3),(2,1),(2,4),(3,0))
LENGTHS = (1,3,5,10,20)
TIMES = (5,10,20,50,100,500)
LAGS = (1,2,3,5,10,15,20,30)


def guests(root):
    return [ROOTS[b] for p in PAIRS for a,b in (p,p[::-1]) if ROOTS[a]==root]


def directory(stage,job):
    return OUT/stage if stage in ("analysis","spin") else OUT/stage/f"{job[0]}-{job[1]}"


def check():
    if load(previous.OUT/"complete.json")["stage"]!="done" or not (previous.OUT/"manifest.json").exists():
        raise ValueError("Missing original experiment")
    previous.check()
    data = load(previous.OUT/"manifest.json")
    frozen(OUT/"manifest.json",dict(data,base="1827aac8f4f6603d605474a4ba435fde9c8526be",
          pairs=[list(p) for p in PAIRS],lengths=list(LENGTHS),times=list(TIMES)))


def worker(stage,job):
    sys.path.insert(0,str(CPU))
    path = directory(stage,job)
    with run_lock(path):
        if stage.startswith("pilot"):
            from .phase515_sample import pilot
            result = pilot(path,int(stage[5:]),job[1])
        elif job not in jobs():
            raise ValueError(job)
        elif stage in ("sample","relay","swap"):
            from .phase516_play import run
            result = run(path,job,stage)
        elif stage=="history":
            from .phase516_history import inspect
            result = inspect(path,job)
        elif stage=="spin":
            from .phase516_spin import probe
            result = probe(path)
        elif stage=="analysis":
            from .phase516_analysis import analyze
            result = analyze(path)
        else:
            raise ValueError(stage)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def stage(status,name,group,width):
    peak = Headroom(1500*2**20,2*GIB,0) if name=="history" else None
    stage_run(name,group,width,status,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,widths=WIDTHS,reserve=peak)


def plan(status):
    file = OUT/"pilot.json"
    if file.exists():
        return load(file)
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
    best = max((r for r in trials if r["overlap"]>5),key=lambda r:r["rate"])
    return frozen(file,dict(trials=trials,width=best["width"],rate=best["rate"],
                   fast=sum(r["fast"] for r in trials)<sum(r["ref"] for r in trials)))


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if shutil.disk_usage(OUT).free<4*GIB:
            raise OSError("Insufficient workspace")
        check()
        file = OUT/"status.json"
        status = load(file) if file.exists() else dict(started=time(),bars={})
        for name,n,w in zip(NAMES,(3,2500,2500,2500,2500,100,100),(90,110,3200,1300,400,90,200)):
            status["bars"].setdefault(name,dict(count=0,total=n,weight=w,elapsed=0))
        status.update(error=None,waiting={},estimate={})
        save(file,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            trial = plan(status)
            status["estimate"] = trial
            for phase,count in (("relay",5000000),("swap",1950000)):
                if not status["bars"][phase].get("complete"):
                    status["bars"][phase]["weight"] = count/trial["rate"]+150
            for name in list(NAMES)[1:]:
                width = trial["width"]
                if name in ("sample","history"):
                    width = min(width,2 if name=="history" else 4)
                single = name in ("analysis","spin")
                stage(status,name,jobs()[:1] if single else jobs(),1 if single else width)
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
        parser.error("Wrong destination")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,tuple(NAMES),NAMES,"5.16","パイロットは構成数、各工程はゲームごとの処理率合計。交代・一時交代は最大各2500。")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
