"""One-million-lock follow-up. No optimizer or training workers."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from . import phase513 as old
from .phase513 import ROOT,CPU,GIB,Headroom,stage_run,paths,run_lock,frozen,roster,unpack,load,save

OUT = ROOT/"artifacts/phase514"
MODULE = "falling_blocks.phase514"
CAP = 1_000_000
BASE = old.CAP
NAMES = dict(games="延長",verify="全手再生",strategy="区間・戦略",cases="危険・分岐",analysis="集計・素材")


def directory(stage,job):
    return OUT/stage if stage=="analysis" else OUT/stage/f"{job[0]}-{job[1]}"


def source(job):
    return old.directory("games",job)


def manifest():
    from .phase514_replay import check_base
    jobs = roster()
    previous = load(old.OUT/"manifest.json")
    if (load(old.OUT/"complete.json")["stage"]!="done" or previous["games"]!=list(map(list,jobs))
            or not load(old.OUT/"path.json")["fast"] or previous["cap"]!=BASE):
        raise ValueError("Wrong source cohort")
    for code,digest in previous["models"].items():
        method,root = code.split("_")
        f = old.phase512.directory("training",(method,int(root)))/"models/1000000.pt"
        if sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError("Model changed")
    data = [check_base(job) for job in jobs]
    live = [j for j,r in zip(jobs,data) if r["end"]=="cap"]
    if [sum(j[0][0]==m for j in live) for m in "BDH"]!=[19,25,5]:
        raise ValueError("Expected exactly 49 survivors")
    frozen(OUT/"manifest.json",dict(base="e18fea317ec192bf5cddb270b0bbcae44de00b5a",
           cap=CAP,initial=data,models=previous["models"],additional=len(live)*(CAP-BASE)))
    for j in jobs:
        if j not in live:
            path = directory("games",j)
            path.mkdir(exist_ok=True,parents=True)
            frozen(path/"done.json",dict(load(source(j)/"done.json"),inherited=True))
    return jobs,live


def worker(stage,job):
    sys.path.insert(0,str(CPU))
    path = directory(stage,job)
    with run_lock(path):
        if stage=="games":
            from .phase513_play import policy,play
            from .phase514_replay import check_base
            key,seed = unpack(job)
            if check_base(job)["end"]!="cap":
                raise ValueError("Refusing to extend a natural exit")
            result = play(path,key,seed,policy(key),True,CAP,source(job))
        elif stage=="verify":
            from .phase514_replay import verify_game
            result = verify_game(path,job)
        elif stage=="strategy":
            from .phase514_strategy import inspect
            result = inspect(path,job)
        elif stage=="cases":
            from .phase514_cases import inspect
            result = inspect(path,job)
        elif stage=="analysis":
            from .phase514_analysis import analyze
            result = analyze(path)
        else:
            raise ValueError(stage)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def progress(status,stage,jobs,current):
    if stage=="analysis":
        status["active"] = []
        return
    active,done,actual = [],0,0
    offset = BASE if stage=="games" else 0
    if stage=="games":
        status.update(finished=dict(B=6,D=0,H=0),natural=6)
    for job in jobs:
        folder = directory(stage,job)
        if (folder/"done.json").exists():
            done += 1
            if stage=="games":
                data = load(folder/"done.json")
                status["finished"][job[0][0]] += 1
                status["natural"] += int(data["end"]=="top_out")
            actual += load(directory("games",job)/"done.json")["count"]-offset
        elif (folder/"progress.json").exists():
            try:
                r = load(folder/"progress.json")
            except (PermissionError,FileNotFoundError):
                continue
            actual += max(0,r["point"]-offset)
            m,s = job[0].split("_")
            active.append(dict(factor=m,root=s,seed=job[1],**r))
    status["active"] = active[:5]
    bar = status["bars"][stage]
    if stage in ("games","verify"):
        bar["actual"] = actual
        bar["count"] = done*(CAP-offset)+sum(max(0,r["point"]-offset) for r in active)
    else:
        bar["count"] = done


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if shutil.disk_usage(OUT).free<6*GIB:
            raise OSError("Insufficient working space")
        jobs,live = manifest()
        previous = load(old.OUT/"complete.json")["bars"]
        plan = dict(games=previous["games"]["elapsed"]*9,verify=previous["verify"]["elapsed"]*10,
                    strategy=700,cases=500,analysis=150)
        file = OUT/"status.json"
        status = load(file) if file.exists() else dict(started=time(),bars={},finished=dict(B=6,D=0,H=0),natural=6)
        for name,n in zip(NAMES,[len(live)*(CAP-BASE),len(jobs)*CAP,55,55,100]):
            status["bars"].setdefault(name,dict(count=0,total=n,weight=plan[name],elapsed=0))
        status.update(waiting={},error=None,estimate=dict(seconds=sum(plan.values()),storage=3))
        save(file,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for stage,width in zip(NAMES,(8,8,3,6,1)):
                group = live if stage=="games" else jobs[:1] if stage=="analysis" else jobs
                reserve = Headroom(GIB,2*GIB,0) if stage in ("strategy","cases") else None
                stage_run(stage,group,width,status,output=OUT,module=MODULE,locate_job=directory,
                          labels=NAMES,reserve=reserve,decorate=progress)
                progress(status,stage,group,[])
                save(file,status)
            status.update(stage="done",label="完了",ended=time(),active=[],waiting={})
            save(file,status)
            save(OUT/"complete.json",status)
        except Exception as e:
            status.update(error=str(e))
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
        main(OUT,tuple(NAMES),NAMES,"5.14","延長と再生は固定数、戦略・分岐はゲーム数、集計は％。自然終了は完了扱い。")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
