"""Phase 5.13: supervised evaluation only. Run again to resume the same roster."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from . import phase512
from .phase512 import ROOT,M,CPU,load,save,GIB,Headroom,stage_run,paths,run_lock,frozen

OUT = ROOT/"artifacts/phase513"
MODULE = "falling_blocks.phase513"
CAP = 100000
WIDTHS = (1,4,8,12)
NAMES = dict(reference="CPU・候補照合",cuda="GPU・結合照合",pilot="並列計測",
             games="耐久試験",verify="全手再生",fork="危険局面・分岐",analysis="統計・素材")


def roster():
    roots = load(phase512.OUT/"manifest.json")["roots"]
    if len(set(roots))!=5 or load(phase512.OUT/"complete.json")["stage"]!="done":
        raise ValueError("Missing reference cohort")
    return [(f"{m}_{s}",seed) for m in "DBH" for seed in range(20000,20005)
            for s in (roots if m!="H" else [0])]


def unpack(job):
    code,seed = job
    m,s = code.split("_")
    if job not in roster():
        raise ValueError("Not an endurance job")
    return (m,int(s)),seed


def directory(stage,job):
    return OUT/stage/f"{job[0]}-{job[1]}" if stage!="analysis" else OUT/stage


def worker(stage,job):
    if stage!="cuda":
        sys.path.insert(0,str(CPU))
    path = directory(stage,job)
    with run_lock(path):
        if stage in ("reference","cuda"):
            from .phase513_pilot import check
            result = check(path,stage=="cuda")
        elif stage.startswith("pilot"):
            from .phase513_pilot import benchmark
            result = benchmark(path,int(stage[5:]),job[1])
        elif stage=="games":
            from .phase513_play import play,policy
            key,seed = unpack(job)
            result = play(path,key,seed,policy(key),load(OUT/"path.json")["fast"])
        elif stage=="verify":
            from .phase513_play import audit
            result = audit(path,job)
        elif stage=="fork":
            from .phase513_fork import investigate
            result = investigate(path,job)
        elif stage=="analysis":
            from .phase513_analysis import analyze
            result = analyze(path)
        else:
            raise ValueError(stage)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def decorate(status,stage,jobs,current):
    if stage not in ("games","verify","fork"):
        return
    complete = []
    running = []
    for j in jobs:
        done = directory(stage,j)/"done.json"
        if done.exists():
            complete.append(load(done))
            continue
        p = directory(stage,j)/"progress.json"
        if p.exists():
            try:
                r = load(p)
            except (PermissionError,FileNotFoundError):
                continue
            running.append(dict(r,factor=j[0].split("_")[0],root=j[0].split("_")[1],seed=j[1]))
    status["active"] = running[:4]
    if stage=="games":
        status.update(games=len(complete),longest=max([0]+[r["count"] for r in complete+running]),
                      high=max([0]+[r["score"] for r in complete+running]))
    if stage!="fork":
        bar = status["bars"][stage]
        bar["actual"] = sum(r["count"] for r in complete+running)


def run(status,stage,jobs,width):
    reserve = Headroom(2*GIB,4*GIB,2*GIB) if stage=="cuda" else None
    stage_run(stage,jobs,width,status,output=OUT,module=MODULE,locate_job=directory,labels=NAMES,
              widths=WIDTHS,reserve=reserve,decorate=decorate)


def plan(status):
    file = OUT/"estimate.json"
    if file.exists():
        return load(file)
    key = ("test",0)
    for stage in ("reference","cuda"):
        run(status,stage,[key],1)
    checks = [r for st in ("reference","cuda") for r in load(directory(st,key)/"done.json")["results"]]
    ref = [r for r in checks if r["device"]=="reference"]
    frozen(OUT/"path.json",dict(fast=sum(r["fast"] for r in ref)<sum(r["slow"] for r in ref),checks=checks))
    trials = []
    for width in WIDTHS:
        name = f"pilot{width}"
        jobs = [("pilot",i) for i in range(width)]
        run(status,name,jobs,width)
        rows = [load(directory(name,j)/"done.json") for j in jobs]
        trials.append(dict(width=width,overlap=min(r["end"] for r in rows)-max(r["start"] for r in rows),
                       rate=sum(r["count"]/(r["end"]-r["start"]) for r in rows),
                       replay=sum(r["replay"] for r in rows),size=max(r["size"]/r["count"] for r in rows)))
    choice = max((r for r in trials if r["overlap"]>6),key=lambda r:r["rate"])
    # All 5.5M locks costed as CNN, reserve for worker startup and partial last waves.
    weights = dict(games=1.3*55*CAP/choice["rate"]+180,verify=1.3*55*CAP/choice["replay"]+180,
                   fork=180+55*1000/choice["rate"],analysis=240)
    return frozen(file,dict(trials=trials,width=choice["width"],weights=weights,seconds=sum(weights.values()),
            estimated_GiB=1+55*CAP*(choice["size"]+80)/GIB,free_GiB=shutil.disk_usage(OUT).free/GIB))


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        jobs = roster()
        hashes = {}
        for job in jobs:
            key,_ = unpack(job)
            if key[0]!="H" and job[0] not in hashes:
                f = phase512.directory("training",key)/"models/1000000.pt"
                hashes[job[0]] = sha256(f.read_bytes()).hexdigest()
        frozen(OUT/"manifest.json",dict(base="417f4b8319bba7ec6179e66ca6517edffb36210e",cap=CAP,
               games=[list(j) for j in jobs],models=hashes,policy="P0",baseline="H-B3"))
        file = OUT/"status.json"
        status = load(file) if file.exists() else dict(started=time(),bars={})
        bars = status["bars"]
        for stage,n,w in zip(NAMES,[1,1,4,55*CAP,55*CAP,55,100],[12,10,130,3800,600,200,240]):
            bars.setdefault(stage,dict(count=0,total=n,elapsed=0,weight=w))
        status.update(error=None,waiting={})
        save(file,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            estimate = plan(status)
            if shutil.disk_usage(OUT).free<estimate["estimated_GiB"]*GIB:
                raise OSError("Insufficient free space")
            status["estimate"] = dict(seconds=estimate["seconds"],storage=estimate["estimated_GiB"])
            for k,v in estimate["weights"].items():
                if not bars[k].get("complete"):
                    bars[k]["weight"] = v
            for stage in ("games","verify","fork"):
                run(status,stage,jobs,estimate["width"])
                if stage in ("games","verify"):
                    decorate(status,stage,jobs,[])
            run(status,"analysis",jobs[:1],1)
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
        main(OUT,tuple(NAMES),NAMES,"5.13","固定数進捗は自然終了を完了扱い。速度は実処理固定/秒。")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
