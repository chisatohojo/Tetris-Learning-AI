"""Phase 5.9 supervisor. Only inference workers load the CPU torch runtime."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from .phase58 import CPU, GIB, M, ROOT, OUT as OLD, load, save, stage_run, paths, run_lock

OUT = ROOT/"artifacts/phase59"
MODULE = "falling_blocks.phase59"
WIDTHS = (4,8,12)
NAMES = dict(pilot="CPU計測",calibrate="介入率校正",validation="検証",adjust="再校正",
             transfer="再現性検証",formal="正式S・L",history="旧L履歴復元",analysis="集計・照合")
CONTROL = ("P0","P1","P4")
STREAMS = {"R1a":59001,"R1b":59002,"R1c":59003}
MATCH = ("R2","H1","H2","H3")
COMBO = {"H4a":5,"H4b":10,"H4c":20}
PRIMARY = (*STREAMS,*MATCH,*COMBO)


def primary(m):
    return m["factor"]=="D" and m["point"]==5*M


def analysis_roles(m,tag,winner):
    # One final D checkpoint is also a short-selected checkpoint. Only shared
    # comparisons can contribute to that second cohort.
    return [role for role in m["roles"] if role=="final" or tag in (*CONTROL,winner)]


def job(m,tag):
    return f"{m['factor']}{m['point']}_{tag}",m["root"]


def directory(stage,key):
    if stage=="analysis":
        return OUT/stage
    return OUT/stage/f"{key[0]}-{key[1]}"


def frozen(file,data):
    if file.exists():
        if load(file)!=data:
            raise ValueError(f"Frozen data changed at {file.name}")
    else:
        save(file,data)
    return data


def worker(stage,key):
    sys.path.insert(0,str(CPU))
    path = directory(stage,key)
    with run_lock(path):
        if stage.startswith("pilot"):
            from .phase58_play import benchmark
            result = benchmark(path,int(stage[5:]),key[1])
        elif stage=="analysis":
            from .phase59_analysis import analyze
            result = analyze(path)
        else:
            from .phase59_play import evaluate
            result = evaluate(path,stage,key)
        if not result.get("paused"):
            save(path/"done.json",result)
        save(paths(path,stage)[0],result if result.get("paused") else {"complete":True})


def run(status,name,jobs,width):
    stage_run(name,jobs,width,status,output=OUT,module=MODULE,locate_job=directory,
              labels=NAMES,widths=WIDTHS)


def pilot(status):
    file = OUT/"pilot.json"
    if file.exists():
        return load(file)
    runs = []
    for width in WIDTHS:
        name = f"pilot{width}"
        jobs = [("bench",i) for i in range(width)]
        run(status,name,jobs,width)
        rows = [load(directory(name,j)/"done.json") for j in jobs]
        overlap = min(r["end"] for r in rows)-max(r["start"] for r in rows)
        pps = sum(r["locks"]/(r["end"]-r["start"]) for r in rows)
        runs.append(dict(width=width,pps=pps,overlap=overlap))
    best = max((r for r in runs if r["overlap"]>5),key=lambda r:r["pps"])
    # Allow for cold starts, tail workers and shared CPU load as observed in Phase 5.8.
    prior = load(OLD/"complete.json")["bars"]
    speed = min(best["pps"],(24403523+10538658)/(prior["validation"]["elapsed"]+prior["formal"]["elapsed"]))
    return frozen(file,dict(runs=runs,width=best["width"],pps=speed))


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        if not CPU.exists() or shutil.disk_usage(OUT).free<8*GIB:
            raise OSError("Missing CPU environment or insufficient disk")
        src = load(OLD/"manifest.json")
        if (load(OLD/"complete.json")["stage"]!="done" or load(OLD/"choice.json")["threshold"]!=20
                or len(src["models"])!=19 or len(set(src["roots"]))!=5):
            raise ValueError("Expected Phase 5.8 inputs")
        spec = frozen(OUT/"manifest.json",dict(base="cd1331e5b06c15317a7578af0fbed31bcd59036b",
                      models=src["models"],roots=src["roots"],streams=STREAMS,combo=COMBO))
        main = [m for m in spec["models"] if primary(m)]
        other = [m for m in spec["models"] if not primary(m)]
        marker = OUT/"status.json"
        status = load(marker) if marker.exists() else dict(started=time(),bars={})
        bars = status["bars"]
        sizes = [3,250,7500,3000,2100,13500,750,100]
        for stage,n in zip(NAMES,sizes):
            bars.setdefault(stage,dict(count=0,total=n,elapsed=0,weight=100))
        status.update(error=None,waiting={})
        save(marker,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            plan = pilot(status)
            width = plan["width"]
            if not (OUT/"estimate.json").exists():
                # Half a repeat round, 200k validation and 280k formal locks per model-policy.
                costs = dict(calibrate=755490,validation=10000000,adjust=2000000,
                             transfer=2800000,formal=15120000,history=950000,analysis=plan["pps"]*300)
                weights = {k:v/plan["pps"] for k,v in costs.items()}
                save(OUT/"estimate.json",dict(weights=weights,seconds=sum(weights.values())+bars["pilot"]["elapsed"]))
            for k,v in load(OUT/"estimate.json")["weights"].items():
                if not bars[k].get("complete"):
                    bars[k]["weight"]=v
            from .phase59_select import calibrate,adjust,select
            run(status,"calibrate",[job(m,"P4") for m in main],width)
            initial = calibrate(main)
            validation = [job(m,t) for t in PRIMARY for m in main]
            run(status,"validation",validation,width)
            locks = sum(load(directory("validation",j)/"done.json")["locks"] for j in validation)
            seconds = bars["validation"]["elapsed"]/len(validation)
            for k,n in (("transfer",14),("formal",54*1.4)):
                if not bars[k].get("complete"):
                    bars[k]["weight"]=seconds*n
            repeat = adjust(main,initial)
            jobs = [job(m,t) for t in repeat for m in main]
            if jobs:
                bars["adjust"]["total"]=len(jobs)*150
                bars["adjust"]["weight"]=seconds*len(jobs)
                run(status,"adjust",jobs,width)
            else:
                bars["adjust"].update(count=1,total=1,elapsed=0,weight=0,complete=True)
            choice = select(main,initial,repeat)
            transfer = [job(m,choice["winner"]) for m in other]
            run(status,"transfer",transfer,width)
            formal = [job(m,t) for t in (*STREAMS,*MATCH,"H4") for m in main]+transfer
            run(status,"formal",formal,width)
            run(status,"history",[job(m,t) for t in CONTROL for m in main],width)
            run(status,"analysis",formal[:1],1)
            status.update(stage="done",label="完了",active=[],waiting={},ended=time(),validation_locks=locks)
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
        parser.error("Use the dedicated Phase 5.9 output")
    if args.command=="monitor":
        from .phase57_monitor import main
        main(OUT,tuple(NAMES),NAMES,"5.9","単位　CPU計測は構成、評価は短期・長期の件数、集計は%")
    elif args.command=="worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
