"""Run Phase 8.5 from a frozen archive. Windows, one bounded worker."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from time import time,sleep

import numpy as np
from .endurance_source import (OUT, DEFAULT, THEMES, FPS, audit, digest, ledger, read,
                               replace, store, validate)
from .endurance_draw import Screen
from .endurance_encode import encode, pilot, OPTIONS
from .film_draw import JP, NUM
from .q_memory import run_lock, measure, Headroom, GIB, allocation_failure
from .q_study_scheduler import MINIMUM, CRITICAL


def names(c):
    return {slug:" VS ".join(THEMES[r][0] for r in roots) for slug,roots in c["films"].items()}


class Progress:
    def __init__(self,folder,c,show):
        self.folder = folder
        self.labels = names(c)
        total = (c["end"]-c["start"]+1)*(FPS//c["locks_per_second"])
        self.state = dict(started=time(),bars={slug:dict(weight=total/470,count=0,total=total,
            elapsed=0) for slug in self.labels})
        self.last = self.sent = 0
        self.save()
        if show:
            subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",
                "falling_blocks.phase85","--monitor","--folder",folder.name],
                creationflags=subprocess.CREATE_NO_WINDOW)

    def save(self):
        self.sent = time()
        store(self.folder/"status.json",self.state)

    def check(self,start=False):
        if not start and time()-self.last<4:
            return
        while True:
            free,_ = measure()
            if free.allows(MINIMUM if start else CRITICAL,Headroom(0,GIB//2 if start else 0,0)):
                if self.state.pop("waiting",None):
                    self.save()
                self.last = time()
                return
            self.state["waiting"] = dict(waiting_reason="完了区間を保存済み・メモリ待機",
                resume_condition="RAM 2.5 GiB / VRAM 1900 MiB / コミット 2.5 GiB",
                commit_required_bytes=MINIMUM.commit+GIB//2)
            self.save()
            sleep(8)
            start = True

    def tick(self,slug,n):
        bar = self.state["bars"][slug]
        elapsed = time()-self.started
        actual = n-self.reused
        bar.update(count=n,actual=actual,elapsed=elapsed,complete=n==bar["total"])
        if actual:
            bar["eta_rate"] = actual/max(.001,elapsed)
        self.state["label"] = self.labels[slug]
        if time()-self.sent>1 or bar["complete"]:
            self.save()
        self.check()


def signature(c,ids,folder,codec):
    data = [c["start"],c["end"],c["locks_per_second"],ids,codec,OPTIONS[codec],
            *[digest(f) for f in (Path(__file__).with_name("endurance_draw.py"),
              Path(__file__).with_name("film_draw.py"),JP,NUM)],
            *[digest(ledger(folder,r)) for r in ids]]
    return sha256(json.dumps(data).encode()).hexdigest()


def segments(folder,c,slug,ids,progress,codec,low_memory=False):
    tracks = [np.load(ledger(folder,r),mmap_mode="r") for r in ids]
    key = signature(c,ids,folder,codec)
    step = FPS//c["locks_per_second"]
    files = []
    progress.started = time()
    progress.reused = 0
    progress.tick(slug,0)
    for a in range(c["start"],c["end"]+1,c["segment_locks"]):
        b = min(a+c["segment_locks"]-1,c["end"])
        path = folder/"cache"/f"{key[:16]}-{a}-{b}.mp4"
        meta = path.with_suffix(".json")
        at = (a-c["start"])*step
        n = (b-a+1)*step
        record = read(meta) if path.exists() and meta.exists() else {}
        if record.get("key")==key and record["sha256"]==digest(path):
            progress.reused += n
        else:
            tmp = path.with_suffix(".part")
            source = Screen(c,ids).frames(tracks,a,b)
            record = encode(tmp,codec,source,n,lambda f:progress.tick(slug,at+f),
                            low_memory=low_memory)
            if low_memory:
                record["low_memory"] = True
            record.update(key=key,filename=path.name,first=a,last=b,codec=codec)
            replace(tmp,path)
            store(meta,record)
        files.append(record)
        progress.tick(slug,at+n)
    # Each segment has its own atomic sidecar. Write the full list only once.
    store(folder/(slug+"-segments.json"),files)
    return files


def render(folder,c,progress):
    progress.state.update(label="保存履歴照合")
    progress.check(True)
    for root in dict.fromkeys(r for ids in c["films"].values() for r in ids):
        audit(folder,c,root,lambda n:progress.check())
    if not (folder/"pilot.json").exists():
        pilot(folder,c)
    trials = read(folder/"pilot.json")["trials"]
    codec = max((k for k in trials if trials[k]["psnr_y"]>=50),key=lambda k:trials[k]["fps"])
    for slug,ids in c["films"].items():
        for attempt in range(2):
            try:
                segments(folder,c,slug,ids,progress,codec,low_memory=bool(attempt))
                break
            except Exception as e:
                if attempt or not (isinstance(e,MemoryError) or allocation_failure(str(e))):
                    raise
            # Leave the exception scope to release the encoder before retrying.
            import gc
            gc.collect()
            progress.check(True)
    progress.state.update(ended=time(),label="プレイ映像の描画完了")
    progress.save()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config",type=Path,default=DEFAULT)
    cli.add_argument("--folder",default=OUT.name)
    cli.add_argument("--monitor",action="store_true")
    cli.add_argument("--no-gui",action="store_true")
    cli.add_argument("--stage",choices=("render","finish","all"),default="all")
    args = cli.parse_args()
    if not args.folder.startswith("phase85") or not args.folder.isidentifier():
        cli.error("Use a new phase85_* directory")
    folder = OUT.with_name(args.folder)
    edit = folder/"edits.json"
    if args.monitor:
        from .phase57_monitor import main as dashboard
        labels = names(read(edit))
        dashboard(folder,tuple(labels),labels,"8.5","プレイ映像の描画とエンコード　件/秒は実測 fps")
        return
    c = validate(read(args.config))
    with run_lock(folder):
        if edit.exists() and read(edit)!=c:
            cli.error("Different settings. Specify a fresh --folder phase85_name")
        store(edit,c)
        if args.stage!="finish":
            progress = Progress(folder,c,not args.no_gui)
            try:
                render(folder,c,progress)
            except Exception as e:
                progress.state["error"] = type(e).__name__
                progress.save()
                raise
        if args.stage!="render":
            from .endurance_finish import finish
            finish(folder,c)


if __name__=="__main__":
    main()
