"""Run the frozen Phase 5.10 protocol with isolated workers and resumable queues."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from .phase57 import OLD, location
from .phase58 import CPU, GIB, M, ROOT, Headroom, load, save, stage_run, paths, run_lock
from .phase59 import frozen

OUT = ROOT/"artifacts/phase510"
MODULE = "falling_blocks.phase510"
PILOTS = {1:("cpu",True),2:("cuda",False),3:("cuda",True),4:("cuda",True)}
NAMES = dict(pilot="低探索・保存計測",training="学習",validation="検証・選択",
             formal="正式 S・L",branches="見送り分岐",analysis="集計・再生照合")


def directory(stage,key):
    if stage=="analysis":
        return OUT/stage
    if stage=="training" and key[0]=="A":
        return location(OLD,"D",key[1])
    return OUT/stage/f"{key[0]}-{key[1]}"


def configuration(key):
    method,seed = key
    row = load(directory("training",("A",seed))/"done.json")
    config = row["metadata"]["config"]
    if (config["seed"]!=seed or config["afterstate"]!="D" or row["updates"]!=247500
            or row["placements"]!=M or row["metadata"]["workers"]!=8):
        raise ValueError("Incomplete AS-D reference")
    if method=="A":
        return config
    if method not in ("B","C","D","E"):
        raise ValueError(method)
    return dict(config,after_td=method,td_lanes=8)


def training(stage,key,path):
    from .q_variant_training import train
    config = configuration(key)
    if stage=="training":
        device,parallel = PILOTS[load(OUT/"estimate.json")["profile"]]
    else:
        device,parallel = PILOTS[int(stage[5:])]
        config.update(pieces=14000,checkpoints=[0,10000,14000],epsilon_decay=10000)
    return train(config,path,8,device,[0,9999],device_name=device,
                 collector_processes=parallel,retain_full_milestones=False)


def worker(stage,key):
    path = directory(stage,key)
    if stage.startswith("pilot") or stage=="training":
        if key[0] not in ("B","C","D","E"):
            raise ValueError("Refuse to train reference")
        result = training(stage,key,path)
    else:
        sys.path.insert(0,str(CPU))
        with run_lock(path):
            if stage=="analysis":
                from .phase510_analysis import analyze
                result = analyze(path)
            elif stage=="branches":
                from .phase510_branches import intervene
                result = intervene(path,key)
            else:
                from .phase510_play import evaluate
                result = evaluate(path,stage,key)
            if not result.get("paused"):
                save(path/"done.json",result)
    save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def run(status,name,jobs,width):
    train = name.startswith("pilot") or name=="training"
    reserve = Headroom(2*GIB,5*GIB,GIB) if train else None
    stage_run(name,jobs,width,status,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,widths=tuple(PILOTS),reserve=reserve)


def pilot(status,seed):
    file = OUT/"estimate.json"
    if file.exists():
        return load(file)
    trials = []
    for number,(device,parallel) in PILOTS.items():
        stage = f"pilot{number}"
        key = ("E" if number==4 else "D",seed)
        run(status,stage,[key],number)
        path = directory(stage,key)
        row = load(path/"done.json")
        warm = next(d for d in map(json.loads,(path/"training.jsonl").read_text().splitlines())
                    if d["placements"]==10000)
        if row["updates"]!=1000 or abs(warm["epsilon"]-.05)>1e-6:
            raise ValueError("Incorrect pilot load")
        trials.append(dict(profile=number,method=key[0],device=device,parallel=parallel,
                           rate=4000/(row["elapsed_s"]-warm["elapsed_s"]),vram=row["peak_torch_vram_bytes"]))
    choice = max(trials[:3],key=lambda r:r["rate"])
    pps = load(ROOT/"artifacts/phase58/pilot.json")["pps"]*.85
    weights = dict(training=15*M/choice["rate"]+5*M/trials[3]["rate"],
                   validation=10*M/pps,formal=22*M/pps,branches=9*M/pps,analysis=360)
    return frozen(file,dict(profile=choice["profile"],trials=trials,weights=weights,
                            seconds=sum(weights.values()),estimated_GiB=22,
                            free_GiB=shutil.disk_usage(OUT).free/GIB))


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if not CPU.exists() or (not (OUT/"estimate.json").exists() and shutil.disk_usage(OUT).free<25*GIB):
            raise OSError("Missing CPU environment or insufficient disk")
        roots = load(OLD/"manifest.json")["roots"]
        keys = [(m,s) for m in "ABCDE" for s in roots]
        if len(set(roots))!=5:
            raise ValueError("Expected five training roots")
        frozen(OUT/"manifest.json",dict(base="ce759e3d8de5a1991b335ba410cd8e8a841c9e97",
               roots=roots,configurations=[configuration(k) for k in keys]))
        marker = OUT/"status.json"
        status = load(marker) if marker.exists() else dict(started=time(),bars={})
        bars = status["bars"]
        for stage,n,w in zip(NAMES,[4,20*M,40000,25000,10000,100],[160,15000,1800,3600,1600,360]):
            bars.setdefault(stage,dict(count=0,total=n,elapsed=0,weight=w))
        status.update(error=None,waiting={})
        save(marker,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            plan = pilot(status,roots[0])
            for k,v in plan["weights"].items():
                if not bars[k].get("complete"):
                    bars[k]["weight"]=v
            run(status,"training",keys[5:],1)
            for k in keys:
                row = load(directory("training",k)/"done.json")
                if (row["placements"]!=M or row["updates"]!=247500 or row["buffer_count"]!=200000
                        or row["metadata"]["config"]!=configuration(k)):
                    raise ValueError(f"Budget or config mismatch: {k}")
            run(status,"validation",keys,8)
            formal = [(f"{m}_{point}_{tag}",s) for m,s in keys
                      for point in sorted(set(load(directory("validation",(m,s))/"done.json")["choices"].values()))
                      for tag in ("P0","P4")]
            bars["formal"]["total"] = len(formal)*250
            run(status,"formal",formal,8)
            run(status,"branches",keys,8)
            run(status,"analysis",keys[:1],1)
            status.update(stage="done",label="完了",active=[],waiting={},ended=time())
            save(marker,status)
            save(OUT/"complete.json",status)
        except Exception as e:
            status.update(error=str(e))
            save(marker,status)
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
        parser.error("Use the dedicated Phase 5.10 output")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,tuple(NAMES),NAMES,"5.10","単位　計測構成・固定・ゲーム・分岐状態・集計%")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
