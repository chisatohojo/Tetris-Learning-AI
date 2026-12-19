"""Supervise the spatial Afterstate study. Only admitted workers load torch."""
import argparse
from pathlib import Path
import json
import shutil
import subprocess
import sys
from time import time

from . import phase510 as prior
from .phase510 import CPU, GIB, M, ROOT, Headroom, frozen, load, save, stage_run, paths, run_lock

OUT = ROOT/"artifacts/phase512"
MODULE = "falling_blocks.phase512"
# method, device, parallel collectors, target rows per call, channels-last, graph
PILOTS = {1:("C","cpu",True,128,True,False),
          2:("C","cuda",False,128,True,True),
          3:("C","cuda",True,128,True,True),
          4:("C","cuda",True,128,False,True),
          5:("C","cuda",True,32,True,True),
          6:("C","cuda",True,128,True,False),
          7:("B","cuda",True,128,False,True)}
NAMES = dict(pilot="低探索・保存計測",training="学習",validation="検証・選択",formal="正式 S・L",
             branches="見送り分岐",probe="共通盤面・割引実績",analysis="集計・照合")
METHODS = "ABCD"


def directory(stage,key):
    if stage=="analysis":
        return OUT/stage
    if stage in ("training","validation","formal","branches") and key[0][0]=="A":
        return prior.directory(stage,key)
    if stage=="probe" and key[0]=="A":
        from . import phase511
        return phase511.directory(stage,key)
    return OUT/stage/f"{key[0]}-{key[1]}"


def configuration(key,profile=None):
    m,s = key
    base = prior.configuration(("A",s))
    if m=="A":
        return base
    if m not in "BCD":
        raise ValueError("Unknown model")
    if profile is None:
        profile = 7 if m=="B" else load(OUT/"estimate.json")["profile"]
    _,_,_,chunk,layout,graph = PILOTS[profile]
    return dict(base,model=dict(architecture="mlp" if m=="B" else "cnn",
                board="raw" if m=="C" else "binary",channels_last=layout),
                target_chunk=chunk,cuda_graph=graph)


def training(stage,key,path):
    from .q_variant_training import train
    profile = int(stage[5:]) if stage.startswith("pilot") else (
        7 if key[0]=="B" else load(OUT/"estimate.json")["profile"])
    _,device,parallel,*_ = PILOTS[profile]
    c = configuration(key,profile)
    if stage!="training":
        end = 11000 if device=="cpu" else 14000
        c.update(pieces=end,checkpoints=[0,10000,end],epsilon_decay=10000)
    return train(c,path,8,device,[0,9999],device_name=device,collector_processes=parallel,
                 retain_full_milestones=False)


def worker(stage,key):
    path = directory(stage,key)
    if OUT not in path.resolve().parents:
        raise ValueError("Reference data are read-only")
    if stage.startswith("pilot") or stage=="training":
        result = training(stage,key,path)
    else:
        sys.path.insert(0,str(CPU))
        from . import phase512
        with run_lock(path):
            if stage=="analysis":
                from .phase512_analysis import analyze
                result = analyze(path)
            elif stage=="probe":
                from .phase511_probe import probe
                result = probe(path,key,study=phase512)
            elif stage=="branches":
                from .phase510_branches import intervene
                result = intervene(path,key,study=phase512)
            else:
                from .phase510_play import evaluate
                result = evaluate(path,stage,key,study=phase512)
            if not result.get("paused"):
                save(path/"done.json",result)
    save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def run(status,name,jobs,width):
    measured = name.startswith("pilot") or name=="training"
    reserve = Headroom(2*GIB,5*GIB,2*GIB) if measured else None
    stage_run(name,jobs,width,status,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,widths=tuple(PILOTS),reserve=reserve)


def pilot(status,seed):
    file = OUT/"estimate.json"
    if file.exists():
        return load(file)
    trials = []
    for number,(method,device,parallel,chunk,layout,graph) in PILOTS.items():
        stage = f"pilot{number}"
        key = (method,seed)
        run(status,stage,[key],number)
        path = directory(stage,key)
        row = load(path/"done.json")
        logs = list(map(json.loads,(path/"training.jsonl").read_text().splitlines()))
        warm,low = logs[9],logs[10:]
        n = len(low)*1000
        if row["updates"]!=n//4 or not n or abs(warm["epsilon"]-.05)>1e-6:
            raise ValueError("Incorrect pilot load")
        trials.append(dict(profile=number,method=method,device=device,parallel=parallel,
                           chunk=chunk,layout=layout,graph=graph,
                           rate=n/(row["elapsed_s"]-warm["elapsed_s"]),
                           peak=load(OUT/f"scheduler-{stage}.json")["peak_delta"],
                           vram=row["peak_torch_vram_bytes"],
                           candidates=sum(r["mean_candidates"] for r in low)/len(low),
                           **{k:sum(r[k] for r in low)/n for k in ("update_s","acting_wall_s")}))
    choice = max(trials[:-1],key=lambda r:r["rate"])
    old = load(ROOT/"artifacts/phase511/complete.json")["bars"]
    # First allowance for longer lives and CPU convolution, replaced by measured rates in GUI.
    weights = {k:old[k]["elapsed"]*4 for k in ("validation","formal","branches","probe")}
    weights.update(training=10*M/choice["rate"]+5*M/trials[-1]["rate"],analysis=600)
    return frozen(file,dict(profile=choice["profile"],trials=trials,weights=weights,
                            seconds=sum(weights.values()),estimated_GiB=22,
                            ram_GiB=max(t["peak"]["ram"] for t in trials)/GIB+.5,
                            vram_GiB=max(t["peak"]["vram"] for t in trials)/GIB+.5,
                            free_GiB=shutil.disk_usage(OUT).free/GIB))


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if not CPU.exists() or (not (OUT/"estimate.json").exists() and shutil.disk_usage(OUT).free<25*GIB):
            raise OSError("Missing CPU environment or insufficient disk")
        roots = load(prior.OUT/"manifest.json")["roots"]
        keys = [(m,s) for m in METHODS for s in roots]
        fresh = keys[5:]
        if len(set(roots))!=5 or load(prior.OUT/"complete.json")["stage"]!="done":
            raise ValueError("Expected completed reference study")
        marker = OUT/"status.json"
        status = load(marker) if marker.exists() else dict(started=time(),bars={})
        bars = status["bars"]
        for stage,n,w in zip(NAMES,[len(PILOTS),15*M,24000,15000,6000,24000,100],[120,6700,400,600,300,1500,210]):
            bars.setdefault(stage,dict(count=0,total=n,elapsed=0,weight=w))
        status.update(error=None,waiting={})
        save(marker,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            plan = pilot(status,roots[0])
            frozen(OUT/"manifest.json",dict(base="63d90c486f34c91c0a709e0d1ab106e9017dc711",
                   roots=roots,configurations=[configuration(k) for k in keys]))
            status["estimate"] = {k:v for k,v in plan.items() if k.endswith("GiB") or k=="seconds"}
            for k,v in plan["weights"].items():
                if not bars[k].get("complete"):
                    bars[k]["weight"]=v
            run(status,"training",fresh,1)
            for k in keys:
                row = load(directory("training",k)/"done.json")
                if (row["placements"]!=M or row["updates"]!=247500 or row["buffer_count"]!=200000
                        or row["metadata"]["config"]!=configuration(k)):
                    raise ValueError(f"Budget or config mismatch: {k}")
            run(status,"validation",fresh,8)
            formal = [(f"{m}_{point}_{tag}",s) for m,s in fresh
                      for point in sorted(set(load(directory("validation",(m,s))/"done.json")["choices"].values()))
                      for tag in ("P0","P4")]
            bars["formal"]["total"] = len(formal)*250
            run(status,"formal",formal,8)
            run(status,"branches",fresh,8)
            run(status,"probe",fresh,8)
            run(status,"analysis",fresh[:1],1)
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
        parser.error("Use the dedicated Phase 5.12 output")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,tuple(NAMES),NAMES,"5.12","単位　計測構成・固定・ゲーム・分岐状態・検証盤面・集計%")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
