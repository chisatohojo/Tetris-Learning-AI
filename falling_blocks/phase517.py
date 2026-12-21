"""Final training experiment. One GPU job, bounded queues for independent CPU panels."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from . import phase512 as prior
from .phase512 import CPU, GIB, M, ROOT, Headroom, frozen, load, save, stage_run, paths, run_lock
from .q_rewards import LINE_TOTALS

OUT = ROOT/"artifacts/phase517"
MODULE = "falling_blocks.phase517"
ROOTS = (726215,170902193,454643389,981238613,1742201237)
KEYS = [(m,s) for m in "ABC" for s in ROOTS]
NAMES = dict(training="学習",validation="検証・選択",long="正式L・補助L",short="正式S・補助S",
             strategy="配置戦略",analysis="統計・図表",verify="記録・再生照合")


def directory(stage,key):
    if stage in ("analysis","verify"):
        return OUT/stage
    if stage=="training" and key[0]=="A":
        return prior.directory(stage,("D",key[1]))
    return OUT/stage/f"{key[0]}-{key[1]}"


def configuration(key):
    m,s = key
    if key not in KEYS:
        raise ValueError(key)
    ref = prior.configuration(("D",s),4)
    return ref if m=="A" else dict(ref,line_rewards=list(LINE_TOTALS[m]))


def check(key):
    folder = directory("training",key)
    row = load(folder/"done.json")
    config = configuration(key)
    if (row["placements"]!=M or row["updates"]!=247500 or row["buffer_count"]!=200000
        or row["metadata"]["config"]!=config or row["metadata"]["workers"]!=8
        or row["metadata"]["device"]!="cuda" or not config["cuda_graph"]
        or row["start_placements"] or len(config["checkpoints"])!=16
        or any(not (folder/f"models/{p:07}.pt").exists() for p in config["checkpoints"])):
        raise ValueError(f"Unexpected model or budget {key}")
    return row["elapsed_s"]


def choose(curve):
    eligible = [r for r in curve if r["pieces"]>=990 and r["reach"]>=.95]
    if eligible:
        best = max(eligible,key=lambda r:(r["points100"],r["pieces"],r["score"],-r["point"]))
    else:
        best = max(curve,key=lambda r:(r["pieces"],r["reach"],r["points100"],-r["point"]))
    return dict(point=best["point"],eligible=bool(eligible))


def panel(selection):
    for m,s in KEYS:
        points = set([M,selection[f"{m}-{s}"]["point"]])
        for p in sorted(points):
            yield (f"{m}_{p}_{m}",s)
        if m!="A":
            yield (f"{m}_{M}_A",s)


def worker(stage,key):
    path = directory(stage,key)
    if OUT not in path.resolve().parents:
        raise ValueError("Read-only archive")
    if stage=="training":
        from .q_variant_training import train
        result = train(configuration(key),path,8,"cuda",[0,9999],device_name="cuda",
                       collector_processes=True,retain_full_milestones=False)
    else:
        sys.path.insert(0,str(CPU))
        with run_lock(path):
            if stage=="analysis":
                from .phase517_analysis import analyze
                result = analyze(path)
            elif stage=="verify":
                from .phase517_verify import verify
                result = verify(path)
            else:
                from .phase517_play import evaluate
                result = evaluate(path,stage,key)
            if not result.get("paused"):
                save(path/"done.json",result)
    save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def estimate():
    seconds = 0
    for key in KEYS[:5]:
        seconds += 2*check(key)
    return dict(seconds=seconds+22500,estimated_GiB=12,ram_GiB=3,vram_GiB=2,train=seconds)


def run(status,stage,tasks,workers=8):
    peak = Headroom(2*GIB,5*GIB,2*GIB) if stage=="training" else None
    if stage=="analysis":
        # Only CSV summaries and figures. Full per-lock traces stay on disk.
        peak = Headroom(GIB,3*GIB,0)
    def rate(state,name,group,active):
        # Use observed post-warmup throughput (including saves) for future locks.
        if name=="training":
            best = []
            for k in group:
                log = directory(name,k)/"training.jsonl"
                if not log.exists():
                    continue
                try:
                    lines = log.read_text().splitlines()
                    if len(lines)>=600:
                        a,b = json.loads(lines[499]),json.loads(lines[-1])
                        best.append((b["elapsed_s"]-a["elapsed_s"])/(b["placements"]-500000))
                except (OSError,ValueError):
                    continue
            if best:
                bar = state["bars"][name]
                bar["eta_rate"]=len(best)/sum(best)
                bar["actual"]=bar["elapsed"]*bar["eta_rate"]
    stage_run(stage,tasks,workers,status,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,reserve=peak,decorate=rate)


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if not CPU.exists() or (not (OUT/"manifest.json").exists() and shutil.disk_usage(OUT).free<16*GIB):
            raise OSError("Missing CPU environment or insufficient disk")
        plan = estimate()
        frozen(OUT/"manifest.json",dict(base="dfba1de983d21b7a80a42a8624e09caa341d8bdf",
                roots=list(ROOTS),configs=[configuration(k) for k in KEYS],estimate=plan))
        marker = OUT/"status.json"
        status = load(marker) if marker.exists() else dict(started=time(),bars={})
        bars = status["bars"]
        for stage,n,w in zip(NAMES,[10*M,24000,2000,8000,40,100,100],
                             [plan["train"],6000,12000,3600,300,200,400]):
            bars.setdefault(stage,dict(count=0,total=n,elapsed=0,weight=w))
        status.update(error=None,waiting={},estimate=plan)
        save(marker,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            run(status,"training",KEYS[5:],1)
            for k in KEYS:
                check(k)
            run(status,"validation",KEYS)
            selection = frozen(OUT/"selection.json",{f"{m}-{s}":choose(load(
                directory("validation",(m,s))/"done.json")["curve"]) for m,s in KEYS})
            tasks = list(panel(selection))
            for stage,n in (("long",50),("short",200),("strategy",1)):
                bars[stage]["total"] = n*len(tasks)
                run(status,stage,tasks)
            for stage in ("analysis","verify"):
                run(status,stage,KEYS[:1],1)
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
        parser.error("Use the dedicated Phase 5.17 output")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,tuple(NAMES),NAMES,"5.17","単位　固定・検証ゲーム・Lゲーム・Sゲーム・パネル・集計%・照合%")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
