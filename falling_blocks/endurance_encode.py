"""Segmented H.264, no B-frames. Probe both encoders on the same source frames."""
from time import perf_counter
import math
import numpy as np

from .phase7 import ffmpeg  # also locates the isolated Phase 7 video runtime
from .endurance_draw import Screen
from .endurance_source import FPS, store, digest, ledger

OPTIONS = {
    "libx264": {"preset":"veryfast","crf":"15","tune":"zerolatency","threads":"6"},
    "h264_nvenc": {"preset":"p3","rc":"constqp","qp":"15"}
}


def encode(path,codec,source,count,tick,*,low_memory=False):
    import av
    start = perf_counter()
    with av.open(str(path),"w",format="mp4") as movie:
        settings = OPTIONS[codec].copy()
        if low_memory:
            settings.update({"threads":"1"} if codec=="libx264" else {"delay":"0"})
        video = movie.add_stream(codec,rate=FPS,options=settings)
        video.width,video.height,video.pix_fmt = 1920,1080,"yuv420p"
        ctx = video.codec_context
        ctx.gop_size = 120
        ctx.max_b_frames = 0
        ctx.colorspace = ctx.color_trc = ctx.color_primaries = 1
        n = 0
        for raw in source:
            f = av.VideoFrame.from_numpy_buffer(raw.reshape(1620,1920).copy(),"yuv420p")
            f.pts = n
            movie.mux(video.encode(f))
            n += 1
            if n%120==0:
                tick(n)
        movie.mux(video.encode(None))
        if n!=count:
            raise ValueError("Segment length")
    seconds = perf_counter()-start
    return dict(seconds=seconds,frames=n,fps=n/seconds,bytes=path.stat().st_size,sha256=digest(path))


def pilot(folder,c):
    import av
    ids = max(c["films"].values(),key=len)
    tracks = [np.load(ledger(folder,r),mmap_mode="r") for r in ids]
    a = 1260 if c["start"]<=1260 and c["end"]>=1299 else c["start"]
    b = min(a+39,c["end"])
    frames = (b-a+1)*(FPS//c["locks_per_second"])
    results = dict(start=a,end=b,options=OPTIONS,conditions="1920x1080/60 709 yuv420p; i9-12900K / RTX 4060; includes drawing and MP4 close",trials={})
    for codec in OPTIONS:
        path = folder/"cache"/(codec+".mp4")
        canvas = Screen(c,ids)
        source = canvas.frames(tracks,a,b)
        trial = encode(path,codec,source,frames,lambda n:None)
        total = 0
        with av.open(str(path)) as movie:
            for original,f in zip(Screen(c,ids).frames(tracks,a,b),movie.decode(video=0),strict=True):
                y = np.frombuffer(f.planes[0],np.uint8).reshape(-1,f.planes[0].line_size)[:1080,:1920]
                diff = y.astype("float32")-original[:1920*1080].reshape(1080,1920)
                total += float(np.mean(diff*diff))
        trial["psnr_y"] = 10*math.log10(255**2*frames/total)
        results["trials"][codec] = trial
        print(codec,trial,flush=True)
    store(folder/"pilot.json",results)
