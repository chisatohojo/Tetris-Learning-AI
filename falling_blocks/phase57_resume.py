"""Verify live Windows paging and Phase 5.7 state before launching the supervisor."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import time

from .phase57 import OUT, ROOT, M, folder, load, save, specification
from .q_memory import GIB, windows_commit, run_lock

BACKUP = OUT / "pagefile"
SAVED = BACKUP / "before-reboot.json"


def inspect_runs():
    import torch
    import numpy as np
    from .q_rewards import RECORD
    from .q_variant_training import load_recovery, restore, training_metadata
    from .after_learning import ValueLearner
    from .q_training import seeds_for
    from .q_collection import encode
    from .afterstate import options

    spec = specification()
    if load(OUT/"manifest.json") != spec:
        raise ValueError("Experiment definitions differ")
    progress = {}
    for f in "CD":
        for s in spec["roots"]:
            path = folder("training",(f,s))
            marker = path/"progress.json"
            if not marker.exists():
                if (path/"done.json").exists():
                    raise ValueError("Missing progress marker")
                continue
            current = load(marker)
            checkpoint = path/current["checkpoint"]
            point = current["placements"]
            complete = (path/"done.json").exists()
            state = load_recovery(path/"recovery")
            counters = state["counters"]
            cfg = state["metadata"]["config"]
            if (point!=counters["placements"] or state["updates"]!=point//4-2500
                    or state["replay"]["count"]!=200000 or state["replay"]["cursor"]!=point%200000
                    or cfg["seed"]!=s or cfg["afterstate"]!=f or cfg["pieces"]!=5*M
                    or cfg["checkpoints"]!=spec["points"] or len(state["lanes"])!=8
                    or (complete and (point!=5*M or load(path/"done.json")["updates"]!=1247500))
                    or (path/"rewards.bin").stat().st_size < (point-M)*RECORD.itemsize
                    or (path/"diagnostics.bin").stat().st_size < (counters["diagnostic_batches"]-
                        counters["diagnostic_start"])*3*128*4):
                raise ValueError(f"Invalid recovery for {f}-{s}")
            if not complete:
                device = torch.device("cuda")
                metadata = training_metadata(cfg,8,"cuda",[0,9999],device)
                learner = ValueLearner(cfg,"DQN",.995,device,"cuda",seeds_for(cfg,"DQN-C",8)[:3])
                lanes,_ = restore(state,learner,metadata)
                if learner.updates!=state["updates"] or abs(learner.epsilon(point)-.05)>1e-9:
                    raise ValueError("Restore mismatch")
                for lane in lanes:
                    obs = lane.env.engine._get_obs()
                    np.testing.assert_array_equal(encode(obs),lane.observation)
                    candidates = options(obs,lane.env._info(0)["action_mask"])
                    np.testing.assert_array_equal(lane.packed,candidates.pack(encode(obs)))
                    np.testing.assert_array_equal(np.flatnonzero(lane.mask),candidates.actions)
                del learner,lanes
            with checkpoint.open("rb") as stream:
                sha = hashlib.sha256()
                for block in iter(lambda:stream.read(2**20),b""):
                    sha.update(block)
            progress[f"{f}-{s}"] = dict(point=point,complete=complete,updates=state["updates"],
                                      sha256=sha.hexdigest(),checkpoint=current["checkpoint"])
            print(f"AS-{f} {s}   {point:,}   {state['updates']:,} updates   OK",flush=True)
            del state
    total = sum(r["point"]-M for r in progress.values())
    print(f"Restorable additional placements: {total:,} / 40,000,000")
    if SAVED.exists():
        for name,old in load(SAVED)["runs"].items():
            now = progress[name]
            if (now["point"]<old["point"] or old["complete"] and not now["complete"]
                    or now["point"]==old["point"] and now["sha256"]!=old["sha256"]):
                raise ValueError(f"Unexpected change to {name}")
    elif "--snapshot" in sys.argv:
        if total != load(OUT/"status.json")["bars"]["training"]["count"]:
            raise ValueError("Supervisor total does not match recovered progress")
        save(SAVED,dict(runs=progress,total=total,time=time()))


def check_pagefiles():
    script = ("Get-CimInstance Win32_PageFileUsage | Select-Object Name,AllocatedBaseSize,"
              "CurrentUsage,PeakUsage | ConvertTo-Json -Compress")
    raw = subprocess.check_output(["powershell.exe","-NoProfile","-NonInteractive","-Command",script],
                                  creationflags=subprocess.CREATE_NO_WINDOW,timeout=45)
    usage = json.loads(raw)
    if isinstance(usage,dict):
        usage = [usage]
    used,limit = windows_commit()
    baseline = json.loads((BACKUP/"before.json").read_text(encoding="utf-8-sig"))["memory"]["CommitLimit"]
    print(f"Windows commit limit {baseline/GIB:.2f} -> {limit/GIB:.2f} GiB, free {(limit-used)/GIB:.2f} GiB")
    for r in usage:
        print(r["Name"],r["AllocatedBaseSize"],"MB allocated")
    sizes = {r["Name"].lower():r["AllocatedBaseSize"] for r in usage}
    ok = sizes.get("c:\\pagefile.sys",0)>0 and sizes.get("d:\\pagefile.sys",0)>=16384 and limit>baseline
    save(BACKUP/f"runtime-{time():.0f}.json",dict(usage=usage,commit_limit=limit,committed=used,ready=ok))
    if not ok:
        raise RuntimeError("Pagefile or Windows commit limit increase not yet active")


def launch():
    try:
        with run_lock(OUT):
            pass
    except PermissionError:
        print("Supervisor already running. Opening monitor only.")
        subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m","falling_blocks.phase57_monitor"],
                         cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        return
    if not SAVED.is_file():
        raise FileNotFoundError("Missing pre-reboot snapshot")
    check_pagefiles()
    subprocess.run([sys.executable,"-m","falling_blocks.phase57_resume","--verify"],check=True,cwd=ROOT)
    with (OUT/"supervisor.log").open("ab") as log,(OUT/"error.log").open("ab") as err:
        proc = subprocess.Popen([sys.executable,"-u","-m","falling_blocks.phase57"],cwd=ROOT,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=err,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        print("Phase 5.7 supervisor started, PID",proc.pid,". Dashboard opens automatically.")


if __name__=="__main__":
    if sys.argv[1:] in (["--snapshot"],["--verify"]):
        inspect_runs()
    else:
        launch()
