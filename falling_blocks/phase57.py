"""Supervised, resumable continuation of the ten Phase 5.6 public-piece runs."""

import argparse
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import time, perf_counter

from .phase4 import ROOT, location, tail, load, save, Status
from .phase56 import OUTPUT as OLD, specification as previous
from .q_memory import GIB, Headroom, run_lock
from .q_study_scheduler import paths, run_queue

OUT = ROOT / "artifacts/phase57"
MODULE = "falling_blocks.phase57"
CPU = ROOT / "artifacts/phase4/runtime/torch-cpu"
M = 1_000_000
POINTS = list(range(M, 5*M+1, M//4))
MAJOR = POINTS[::4]
STAGES = ("training", "validation", "S", "L", "branches", "analysis")
PILOTS = ("pilot", "reference", "lite")
NAMES = dict(zip((*PILOTS, *STAGES), ("継続パイロット", "評価パイロット", "CPU版照合",
             "継続学習", "検証・選択", "正式S", "正式L", "分岐実験", "集計・照合")))


def specification():
    old = load(OLD / "manifest.json")
    if old != previous() or load(OLD / "pilot/selection.json")["profile"] != "eight":
        raise ValueError("Expected the original eight-lane study")
    for f in "CD":
        for s in old["roots"]:
            folder = location(OLD, f, s)
            run = load(folder / "done.json")
            meta = run["metadata"]
            if (run["placements"] != M or run["updates"] != 247500 or meta["workers"] != 8
                    or meta["config"]["afterstate"] != f or meta["config"]["seed"] != s
                    or meta["seed_range"] != [0,9999] or not (folder/"recovery/1000000.pt").is_file()):
                raise ValueError("Missing source checkpoint")
    return dict(base="fa83beeb80a70891a566cc66da8a21ba9e1acd38", roots=old["roots"],
                protocol=old["protocol"], points=POINTS, long_points=MAJOR,
                settings=dict(scheduler=dict(old["settings"]["scheduler"], idle_timeout_seconds=86400),
                              sampling=5703, limit=200, horizons=[5,10,20,50,100,500],
                              primary=["score_100", "reach_100"], reserved=[30000,30199]))


def folder(stage, job):
    if stage in PILOTS:
        return OUT / "pilot" / stage
    if stage == "analysis":
        return OUT / "analysis"
    parent = location(OUT, *job)
    return parent if stage == "training" else parent / stage


def training(path, job, pilot):
    from .q_variant_training import train
    old = location(OLD, *job)
    source = old / "recovery/1000000.pt"
    if not source.exists():
        raise FileNotFoundError(source)
    points = [M, M+12000] if pilot else POINTS
    config = dict(load(old/"done.json")["metadata"]["config"], pieces=points[-1], checkpoints=points)
    return train(config, path, 8, "cuda", [0,9999], source=source, device_name="cuda",
                 retain_full_milestones=False, collector_processes=True)


def benchmark(path, job):
    import numpy as np
    import torch
    from .phase56_evaluation import Policy
    from .env import FallingBlocks, Settings
    from .afterstate import options, best
    from .phase56_audit import check_links
    from .q_variant_training import extend_replay
    from .replay import Recorder, verify
    from io import StringIO
    torch.set_num_threads(1)
    if path.name == "reference":
        for f in "CD":
            for s in load(OUT / "manifest.json")["roots"]:
                src = location(OLD, f, s)
                state = torch.load(src/"recovery/1000000.pt", map_location="cpu", weights_only=False)
                meta = state["metadata"]
                if meta != load(src/"done.json")["metadata"]:
                    raise ValueError("Source metadata mismatch")
                extend_replay(state, meta, dict(meta, config=dict(meta["config"], pieces=5*M, checkpoints=POINTS)))
                check_links(state["replay"]["storage"].numpy(), 8, 0)
                del state
    policy = Policy(location(OLD, *job)/"models/1000000.pt")
    actions = []
    t = perf_counter()
    for seed in range(10000, 10005):
        env = FallingBlocks(Settings("B"))
        obs, info = env.reset(seed=seed)
        stream = StringIO()
        recorder = Recorder(stream, env, obs, info, {})
        for _ in range(1000):
            c = options(obs, info["action_mask"])
            q = policy.score(c)[-1]
            action = best(c.actions, q)
            actions.append(action)
            result = env.step(action)
            recorder.step(action, result)
            obs, _, term, _, info = result
            if term:
                break
        recorder.finish(info["end_reason"] or "user_quit", info["steps"])
    play_s = perf_counter()-t
    t = perf_counter()
    stream.seek(0)
    verify(stream)
    replay_s = perf_counter()-t
    return dict(actions=actions, rate=len(actions)/play_s, replay_rate=info["steps"]/replay_s,
                torch=str(torch.__version__))


def worker(stage, job):
    path = folder(stage, job)
    if stage == "lite" or stage not in (*PILOTS, "training") and load(OUT/"estimate.json")["lite"]:
        sys.path.insert(0, str(CPU))
    if stage in ("pilot", "training"):
        result = training(path, job, stage=="pilot")
    else:
        with run_lock(path):
            if stage in ("reference","lite"):
                result = benchmark(path, job)
            elif stage == "analysis":
                from .phase57_analysis import analyze
                result = analyze(path)
            elif stage == "branches":
                from .phase57_branches import intervene
                result = intervene(path, job)
            else:
                from .phase57_evaluation import evaluate
                result = evaluate(path, job, stage)
            if not result.get("paused"):
                save(path/"done.json", result)
    save(paths(path, stage)[0], result if result.get("paused") else {"complete": True})


def estimate(jobs):
    out = OUT/"estimate.json"
    if out.exists():
        return load(out)
    ref = load(folder("reference", jobs[0])/"done.json")
    lite = load(folder("lite", jobs[0])/"done.json")
    match = lite["actions"] == ref["actions"] and "+cpu" in lite["torch"]
    pilot = load(folder("pilot", jobs[0])/"done.json")
    old = [load(location(OLD,*j)/"done.json")["pieces_per_s"] for j in jobs]
    train_rate = min(pilot["pieces_per_s"], len(old)/sum(1/x for x in old))
    speed = (lite if match else ref)["rate"]
    parallel = 3 if match else 1
    # Short games at the cap, long games provisionally 3,000 placements.
    # 5 fixed points plus one extra validation choice on average.
    validation = (16000*1000 + 2500*2000)/speed/parallel
    short = 50*200*1000/speed/parallel
    long = 50*50*2000/speed/parallel
    branches = 4000*1000/speed/parallel
    replay = 100*1000/ref["replay_rate"]
    estimates = [40*M/train_rate, validation, short, long, branches, 180+replay]
    value = dict(lite=match, pilot_rate=pilot["pieces_per_s"], prior_rate=len(old)/sum(1/x for x in old),
                 validation_rate=speed, parallel=parallel, replay_s=replay,
                 weights=dict(zip(STAGES, estimates)), bytes=12*GIB, measured_steps=len(ref["actions"]))
    save(out, value)
    return value


def current(path, stage):
    if stage in ("training","pilot"):
        rows = tail(path/"training.jsonl", 4)
        if not rows:
            return {}
        games = tail(path/"episodes.jsonl", 100)
        return dict(count=rows[-1]["placements"]-M, point=rows[-1]["placements"],
                    mean_lines=sum(r["lines"] for r in games)/max(1,len(games)),
                    mean_pieces=sum(r["pieces"] for r in games)/max(1,len(games)),
                    best_lines=max((r["lines"] for r in games), default=0),
                    best_pieces=max((r["pieces"] for r in games), default=0))
    file = path/"progress.json"
    return load(file) if file.exists() else {}


def run_stage(stage, jobs, spec, status, plan=None):
    training_job = stage in ("training","pilot")
    small = stage=="lite" or plan and plan["lite"] and not training_job
    peak = (Headroom(int(1.6*GIB), int(2.85*GIB), 600*2**20) if training_job else
            Headroom(650*2**20, 700*2**20, 0) if small and stage!="analysis" else
            Headroom(GIB, int(1.8*GIB), 0))
    if stage=="training":
        measured = load(OUT/"scheduler-pilot.json")["peak_delta"]
        peak = peak.maximum(Headroom(**measured))

    def done(j):
        return (folder(stage,j)/"done.json").is_file()

    def update(state, telemetry, pending):
        records = [(j,current(folder(stage,j),stage)) for j in jobs if f"{j[0]}-{j[1]}" in state["active"]]
        completed = sum(map(done,jobs))
        status.update(stage=stage, label=NAMES[stage], jobs=completed, job_count=len(jobs),
                      active=[dict(factor=f,seed=s,**r) for (f,s),r in records], waiting={})
        if pending and not records:
            k, reserve = next(iter(pending.items()))
            Status.waiting(status["waiting"], telemetry, k, reserve)
        if plan:
            bar = status["bars"][stage]
            count = 0
            for j in jobs:
                path = folder(stage,j)
                if done(j):
                    if stage in ("S","L"):
                        count += len(load(folder("validation",j)/"done.json")["points"])*(200 if stage=="S" else 50)
                    else:
                        count += bar["total"]//len(jobs)
                else:
                    count += current(path, stage).get("count",0)
            elapsed = state["wall_s"]
            bar.update(count=count, elapsed=elapsed)
        save(OUT/"status.json", status)

    if not all(map(done,jobs)):
        elapsed, failed = run_queue(OUT, spec, stage, jobs, lambda j:folder(stage,j), done,
                                    module=MODULE, initial_peak=peak, protect_single=True, on_update=update)
        if failed:
            raise RuntimeError(f"{stage}: {failed}")
        save(OUT/f"{stage}.json", dict(seconds=elapsed))
    if plan:
        bar = status["bars"][stage]
        bar.update(count=bar["total"],elapsed=load(OUT/f"scheduler-{stage}.json")["wall_s"], complete=True)
        save(OUT/"status.json", status)


def supervise():
    with run_lock(OUT):
        if (OUT/"complete.json").exists():
            return
        spec = specification()
        frozen = OUT/"manifest.json"
        if frozen.exists() and load(frozen) != spec:
            raise ValueError("Phase 5.7 protocol mismatch")
        save(frozen,spec)
        marker = OUT/"status.json"
        status = load(marker) if marker.exists() else dict(started=time(),bars={})
        status.update(error=None, waiting={})
        save(marker,status)
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")), "-m", "falling_blocks.phase57_monitor"],
                         cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
        jobs = [(f,s) for f in "CD" for s in spec["roots"]]
        try:
            for stage in PILOTS:
                run_stage(stage, jobs[:1], spec, status)
            plan = estimate(jobs)
            if shutil.disk_usage(OUT).free < plan["bytes"]+5*GIB:
                raise OSError("Insufficient disk space")
            for key, total in zip(STAGES,[40*M,19500,10000,2500,20,100]):
                status["bars"].setdefault(key,dict(count=0,total=total,elapsed=0,weight=plan["weights"][key]))
            for stage in STAGES:
                if stage in ("S","L"):
                    total = sum(len(load(folder("validation",j)/"done.json")["points"]) for j in jobs)
                    status["bars"][stage]["total"] = total*(200 if stage=="S" else 50)
                run_stage(stage, jobs[:1] if stage=="analysis" else jobs, spec, status, plan)
            status.update(stage="done", label="完了", active=[], ended=time(), waiting={})
            save(marker,status)
            save(OUT/"complete.json",status)
        except Exception as error:
            status.update(error=str(error))
            save(marker,status)
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs="?", default="all", choices=["all","worker"])
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--job", choices=PILOTS+STAGES)
    p.add_argument("--factor", choices=["C","D"])
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.output.resolve() != OUT:
        p.error("Use the dedicated Phase 5.7 directory")
    if args.command == "worker":
        worker(args.job,(args.factor,args.seed))
    else:
        supervise()
