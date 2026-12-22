"""Edit and render deterministic season replays. All writes stay under artifacts/phase7."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import time
import numpy as np
from PIL import Image

from .atomic import replace
from .film_draw import Scene, FPS, VIDEO_SIZE, JP, NUM, USED
from .film_run import Monitor, read, store, run_lock
from .film_source import OUT, INDEX, DATA, SIX, digest, catalog, load, stream

DEFAULT = DATA.parent/"configs/phase7-preview.json"
for folder in ("tools","runtime"):
    sys.path.insert(0,str(OUT/folder))


def ffmpeg():
    from imageio_ffmpeg import get_ffmpeg_exe
    return [get_ffmpeg_exe(),"-nostdin","-hide_banner","-loglevel","error","-y"]


def plan(timeline):
    if timeline["fps"]!=FPS or not timeline["scenes"]:
        raise ValueError("Use 60 fps")
    pos = 0
    for s in timeline["scenes"]:
        if not isinstance(s["frames"],int) or s["frames"]<=0:
            raise ValueError("Positive integer frame counts required")
        prev = -1
        for cap in s.get("captions",[]):
            if not prev<cap["at"]<cap.get("end",s["frames"])<=s["frames"]:
                raise ValueError("Caption timeline")
            prev = cap["at"]
        yield pos,dict(s,language=s.get("language",timeline.get("language","ja")))
        pos += s["frames"]


def clip(key,a,b,seconds,rate):
    r = catalog()[key]
    start = a or int(r["step"])
    end = b or int(r["step"])+int(r["length"])-1
    rec = [None] if r["kind"]!="relay" else [x["receiver"] for x in load(DATA/r["file"])["branches"]]
    if key=="R-A" and (a is not None or b is not None):
        with stream(DATA/r["file"]) as f:
            locks = [v["info"]["steps"] for v in map(json.loads,f)
                     if v["kind"]=="transition" and v["info"]["placed_delta"]]
        lo,hi = a or 1,b or len(locks)
        if not 1<=lo<=hi<=len(locks):
            raise ValueError("Direct lock interval")
        start = locks[lo-2]+1 if lo>1 else 1
        end = locks[hi-1]
    if rate<=0:
        raise ValueError("Positive rate required")
    return dict(fps=FPS,scenes=[dict(chapter="01",title=key,frames=round(FPS*(seconds or (end-start+1)/rate)),
            fade=0 if end==start else 10,
            tracks=[dict(id=key,start=start,end=end,receiver=k) for k in rec])])


def signature(s):
    files = [Path(__file__),Path(__file__).with_name("film_draw.py"),Path(__file__).with_name("film_source.py"),
             JP,NUM,INDEX,SIX/"analysis/summary.csv",DATA/"phase517/analysis/validation.csv"]
    return sha256((json.dumps(s,sort_keys=True)+"".join(map(digest,files))).encode()).hexdigest()[:24]


def thumb(image):
    return np.asarray(image.resize((96,54),Image.Resampling.BOX).convert("L"))


def check_glyphs():
    from fontTools.ttLib import TTFont
    for num,path in enumerate([JP,NUM]):
        with TTFont(path) as f:
            cmap = f.getBestCmap()
            missing = {c for c,digits in USED if digits==num and ord(c) not in cmap}
            if missing:
                raise ValueError(f"Missing glyphs {missing}")


def encode(scene,path,tick):
    tmp = path.with_suffix(".part.mp4")
    args = ffmpeg()+["-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-framerate","60","-i","pipe:0",
        "-vf","scale=out_color_matrix=bt709:out_range=tv,format=yuv420p","-c:v","libx264","-preset","veryfast",
        "-threads","6","-crf","15","-bf","0","-g","60","-video_track_timescale","60000",
        "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-an",str(tmp)]
    samples = []
    with subprocess.Popen(args,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            for i in range(scene.length):
                if i%30==0:
                    tick(i)
                image = scene.frame(i)
                samples.append(thumb(image))
                proc.stdin.write(image.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")
    check_glyphs()
    np.savez_compressed(path.with_suffix(".npz"),samples=np.stack(samples))
    replace(tmp,path)


def render(job,timeline,monitor,force=()):
    cache = OUT/"cache"
    cache.mkdir(exist_ok=True)
    ledger = []
    for j,(pos,s) in enumerate(plan(timeline)):
        monitor.update("render",pos)
        f = cache/(signature(s)+".mp4")
        scene = Scene(s)
        record = f.with_suffix(".json")
        if (j+1 in force or not (f.exists() and f.with_suffix(".npz").exists() and record.exists())
                or read(record)["sha256"]!=digest(f)):
            start = time()
            encode(scene,f,lambda i:monitor.update("render",pos+i))
            store(record,dict(sha256=digest(f),frames=s["frames"],seconds=time()-start,glyphs_checked=True))
        ledger.append(dict(file=f.name,start=pos,frames=s["frames"],title=s["title"],
                           events=scene.sounds,decisions=scene.ledger))
        monitor.update("render",pos+s["frames"])
        store(job/"edits.json",ledger)
    return ledger


def production(job,timeline,args):
    monitor = Monitor(sum(s["frames"] for s in timeline["scenes"]),not args.no_gui)
    try:
        monitor.assets()
        ledger = render(job,timeline,monitor,args.redo)
        if args.render_only:
            return
        from .film_post import finish
        finish(job,timeline,ledger,monitor)
        monitor.state.update(label="完了",ended=time())
        monitor.publish()
    except Exception as exc:
        monitor.state["error"] = str(exc)
        monitor.publish()
        raise


def main():
    parser = argparse.ArgumentParser()
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--timeline",type=Path)
    sources.add_argument("--id")
    parser.add_argument("--start",type=int)
    parser.add_argument("--end",type=int)
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--rate",type=float,default=3)
    parser.add_argument("--name")
    parser.add_argument("--redo",nargs="*",type=int,default=[])
    parser.add_argument("--no-gui",action="store_true")
    parser.add_argument("--render-only",action="store_true")
    args = parser.parse_args()
    timeline = clip(args.id,args.start,args.end,args.seconds,args.rate) if args.id else read(args.timeline or DEFAULT)
    list(plan(timeline))
    job = OUT
    if args.name or args.id or args.timeline:
        name = args.name or args.id or "custom"
        if not name.replace("-","").replace("_","").isalnum():
            parser.error("Invalid project name")
        job = OUT/"edits"/name
    with run_lock(OUT):
        store(job/"preview-timeline.json",timeline)
        production(job,timeline,args)


if __name__=="__main__":
    main()
