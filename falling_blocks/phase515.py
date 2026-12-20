"""CPU-only inference and offline measurements on the frozen D cohort."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from . import phase514 as base
from .phase514 import ROOT,CPU,GIB,Headroom,stage_run,paths,run_lock,frozen,load,save

OUT = ROOT/"artifacts/phase515"
MODULE = "falling_blocks.phase515"
ROOTS = (726215,170902193,454643389,981238613,1742201237)
FOCUS = dict(zip(ROOTS,(0,2,4,7,3)))
WIDTHS = (1,4,8)
NAMES = dict(pilot="CPUと順位照合",ledger="井戸・消去履歴",common="共通盤面",
             pool="介入抽出",fork="分岐追跡",analysis="集計・図版")


def jobs():
    return [(f"D_{r}",s) for s in range(20000,20005) for r in ROOTS]


def directory(stage,job):
    return OUT/stage if stage=="analysis" else OUT/stage/f"{job[0]}-{job[1]}"


def check():
    prior = load(base.OUT/"manifest.json")
    if load(base.OUT/"complete.json")["stage"]!="done":
        raise ValueError("Incomplete original panel")
    panel = {}
    for job in jobs():
        key,seed = base.unpack(job)
        f = base.old.phase512.directory("training",key)/"models/1000000.pt"
        game = load(base.directory("games",job)/"done.json")
        audit = load(base.directory("verify",job)/"done.json")
        if (sha256(f.read_bytes()).hexdigest()!=prior["models"][job[0]] or
            game["end"]!="cap" or game["count"]!=1000000 or audit["digest"]!=game["digest"]
            or game["seed"]!=seed or game["root"]!=key[1]):
            raise ValueError("Cohort mismatch")
        panel[f"{job[0]}-{seed}"] = game["digest"]
    frozen(OUT/"manifest.json",dict(panel=panel,base="2259f15c6f2b2062298a5db8417a9cb5f350df0d",
           models={f"D_{r}":prior["models"][f"D_{r}"] for r in ROOTS},policy="P0"))


def worker(stage,job):
    sys.path.insert(0,str(CPU))
    path = directory(stage,job)
    with run_lock(path):
        if stage.startswith("pilot"):
            from .phase515_sample import pilot
            result = pilot(path,int(stage[5:]),job[1])
        elif job not in jobs():
            raise ValueError(job)
        elif stage=="ledger":
            from .phase515_ledger import inspect
            result = inspect(path,job)
        elif stage=="common":
            from .phase515_sample import common
            result = common(path,job)
        elif stage in ("pool","fork"):
            from .phase515_fork import pool,run
            result = (pool if stage=="pool" else run)(path,job)
        elif stage=="analysis":
            from .phase515_analysis import analyze
            result = analyze(path)
        else:
            raise ValueError(stage)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def stage(status,name,group,width):
    peak = Headroom(1500*2**20,2*GIB,0) if name=="ledger" else None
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
        for name,n,w in zip(NAMES,(3,2500,10000,2500,2500,100),(90,240,120,300,950,150)):
            status["bars"].setdefault(name,dict(count=0,total=n,weight=w,elapsed=0))
        status.update(error=None,waiting={},estimate={})
        save(file,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            trial = plan(status)
            status["estimate"] = trial
            if not status["bars"]["fork"].get("complete"):
                status["bars"]["fork"]["weight"] = 1.25*1250000/trial["rate"]+260
            for name in ("ledger","common","pool","fork","analysis"):
                if name=="fork":
                    from .phase515_design import assign
                    assign()
                width = trial["width"]
                if name in ("pool","ledger"):
                    width = min(width,3 if name=="ledger" else 5)
                stage(status,name,jobs() if name!="analysis" else jobs()[:1],width if name!="analysis" else 1)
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
        main(OUT,tuple(NAMES),NAMES,"5.15","パイロットは構成数、共通盤面は状態数、他は処理率の合計。")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
