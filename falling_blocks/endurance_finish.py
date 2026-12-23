"""Assemble complete reels, never reencode gameplay. Check every media time."""
from fractions import Fraction
from itertools import repeat
from pathlib import Path
from time import perf_counter
import subprocess
import math

import numpy as np
from PIL import Image
from .endurance_audio import blocks, RATE, SAMPLES
from .endurance_cards import opening, closing
from .endurance_draw import Screen, planar, sweep, label, timecode
from .endurance_encode import encode, ffmpeg
from .endurance_source import FPS, THEMES, digest, ledger, store, read, replace


def duration(c):
    return ((c["end"]-c["start"]+1)*(FPS//c["locks_per_second"])
            +FPS*(c["intro_seconds"]+c["outro_seconds"]))


def assemble(folder,c,slug,ids,tracks,segments,tick):
    cache = folder/"cache"
    codec = segments[0]["codec"]
    files = [s["filename"] for s in segments]
    for title,draw in (("intro",opening),("outro",closing)):
        filename = f"{slug}-{title}.mp4"
        n = c[title+"_seconds"]*FPS
        frame = planar(draw(c,ids,tracks))
        encode(cache/filename,codec,repeat(frame,n),n,lambda _:tick())
        files.insert(0 if title=="intro" else len(files),filename)
    listing = cache/(slug+".txt")
    listing.write_text("".join(f"file '{f}'\n" for f in files),encoding="ascii")
    tmp = cache/(slug+".part.mp4")
    command = ffmpeg()+["-f","concat","-safe","1","-i",str(listing),
        "-f","f32le","-ar",str(RATE),"-ac","2","-i","pipe:0",
        "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","192k",
        "-video_track_timescale","60000","-movflags","+faststart",str(tmp)]
    samples = 0
    energy = 0.
    with subprocess.Popen(command,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            for i,pcm in enumerate(blocks(c,tracks)):
                proc.stdin.write(pcm.tobytes())
                samples += len(pcm)
                energy += float(np.sum(pcm*pcm))
                if i%32==0:
                    tick()
        finally:
            proc.stdin.close()
        if proc.wait()!=0 or samples!=duration(c)*SAMPLES:
            raise ValueError("Mux failed or short PCM")
    path = folder/(slug+".mp4")
    replace(tmp,path)
    return dict(samples=samples,rms_dbfs=10*math.log10(max(1e-16,energy/(2*samples))))


def check_audio(path,c,tracks,tick):
    import av
    samples = duration(c)*SAMPLES
    expected = iter(blocks(c,tracks))
    cursor = packets = checks = 0
    worst = 1.
    peak = 0.
    end = None
    with av.open(str(path)) as reader:
        stream = reader.streams.audio[0]
        if (stream.start_time or stream.rate!=RATE or stream.channels!=2 or
                abs(stream.duration*stream.time_base*RATE-samples)>1):
            raise ValueError("Audio metadata")
        for pkt in reader.demux(stream):
            if pkt.size:
                if pkt.pts!=pkt.dts or (end is not None and end!=pkt.pts):
                    raise ValueError("Audio packet PTS/DTS")
                end = pkt.pts+pkt.duration
                packets += 1
            for frame in pkt.decode():
                if frame.pts*frame.time_base*RATE!=cursor or frame.is_corrupt:
                    raise ValueError(f"Audio clock at {cursor}")
                pcm = frame.to_ndarray().T
                peak = max(peak,float(np.abs(pcm).max()))
                if cursor==0 or cursor>=until:
                    ref = next(expected)
                    # Three seconds is not an integer number of AAC frames.
                    base = 0 if not cursor else until
                    until = base+len(ref)
                    checks += 1
                    if checks%32==0:
                        tick()
                if cursor<base+4096 and cursor+len(pcm)<=until:
                    src = ref[cursor-base:cursor-base+len(pcm)]
                    power = float(np.sum(src*src))
                    if power>.015:
                        corr = np.sum(src*pcm)/np.sqrt(power*np.sum(pcm*pcm))
                        if not np.isfinite(corr) or corr<.90:
                            raise ValueError(f"Audio sync {cursor} {corr}")
                        worst = min(worst,float(corr))
                cursor += frame.samples
    if not 0<=cursor-samples<1024 or peak>=1:
        raise ValueError("Audio length or overload")
    return dict(decoded=cursor,padding=cursor-samples,peak=peak,packets=packets,
                continuous_pts_dts=True,reference_blocks=checks,min_correlation=worst)


def selections(c,tracks):
    span = FPS//c["locks_per_second"]
    intro = c["intro_seconds"]*FPS
    a,b = c["start"],c["end"]
    frames = {intro//2,intro,duration(c)-1,duration(c)-c["outro_seconds"]*FPS-1}
    for k in range(1,6):
        frames.add(intro+(b-a)*k//6*span+span//2)
    for track in tracks:
        rows = track[a:b+1]
        for field in ("peak","clear"):
            frames.add(intro+int(rows[field].argmax())*span+span//2)
    return sorted(frames)


def contact(folder,slug,shots):
    sheet = Image.new("RGB",(3*544,340*((len(shots)+2)//3)),"#09172B")
    for i,(frame,im) in enumerate(shots):
        x,y = (i%3)*544,(i//3)*340
        sheet.paste(im,(x+8,y+8))
        label(sheet,x+12,y+322,f"{timecode(frame//60)}   /   F {frame:,}",18)
    sheet.save(folder/(slug+"-contact.png"))


def inspect_video(path,c,ids,tracks,segments,tick):
    import av
    total = duration(c)
    intro = c["intro_seconds"]*FPS
    boundary = total-c["outro_seconds"]*FPS
    span = FPS//c["locks_per_second"]
    requested = set(selections(c,tracks))
    shots = []
    n = packets = checked = drift = 0
    mae = cell_error = 0.
    screen = Screen(c,ids)
    x,y,w = screen.rail
    source = screen.frames(tracks,c["start"],c["end"])
    with path.open("rb") as f:
        head = f.read(256)
        if b"moov" not in head or b"mdat" in head:
            raise ValueError("Not faststart")
    with av.open(str(path)) as reader:
        v = reader.streams.video[0]
        v.thread_count = 5
        v.thread_type = "AUTO"
        if ((v.width,v.height,v.average_rate,v.frames)!=(1920,1080,FPS,total)
                or v.codec_context.name!="h264" or v.format.name!="yuv420p"
                or v.duration*v.time_base!=Fraction(total,FPS) or v.codec_context.colorspace!=1):
            raise ValueError("Video format")
        units = 1/(v.time_base*FPS)
        if units.denominator!=1:
            raise ValueError("Nonintegral frame clock")
        units = int(units)
        for packet in reader.demux(v):
            if packet.size:
                if packet.pts!=packets*units or packet.dts!=packet.pts or packet.duration!=units:
                    raise ValueError(f"Video packet discontinuity {packets}")
                packets += 1
            for frame in packet.decode():
                if frame.pts!=n*units or frame.is_corrupt:
                    raise ValueError(f"Decode discontinuity {n}")
                if n%1200==0:
                    tick()
                if n in requested:
                    rgb = frame.reformat(format="rgb24",src_colorspace="ITU709").to_image()
                    shots.append((n,rgb.resize((528,297),Image.Resampling.LANCZOS)))
                if intro<=n<boundary:
                    offset = n-intro
                    p = frame.planes[0]
                    luma = np.frombuffer(p,np.uint8).reshape(-1,p.line_size)[:1080,:1920]
                    raw = next(source)[:1920*1080].reshape(1080,1920)
                    # Check the entire HUD, both fields and every cell against a fresh replay.
                    error = np.abs(luma[7::16,7::16].astype(np.int16)-raw[7::16,7::16]).mean()
                    mae = max(mae,float(error))
                    marker = np.flatnonzero(luma[y+3,x:x+w]>135)
                    if len(marker)!=12 or int(marker[-1])-int(marker[0])!=11:
                        raise ValueError(f"Lost timing sweep at {n}")
                    drift = max(drift,abs(int(marker[0])-sweep(offset,w)))
                    for bx,by,k,*_ in screen.positions:
                        region = np.s_[by+k//2:by+20*k:k,bx+k//2:bx+10*k:k]
                        err = np.abs(luma[region].astype(np.int16)-raw[region])
                        cell_error = max(cell_error,float(err.max()))
                    if drift or mae>3 or cell_error>24:
                        raise ValueError(f"Image mismatch {n}, {drift}, {mae}, {cell_error}")
                    checked += int(offset%span==span-1)
                n += 1
    if n!=total or packets!=total or checked!=c["end"]-c["start"]+1:
        raise ValueError("Incomplete timeline")
    contact(path.parent,path.stem,shots)
    return dict(frames=n,packets=packets,continuous_pts_dts=True,faststart=True,
                duration=n/FPS,format="H.264 1920x1080p60 yuv420p BT.709",
                checked_locks_per_track=checked,simultaneous_tracks=len(ids),
                timing_error_px=drift,max_luma_mae=mae,max_cell_center_error=cell_error,
                sampled_frames=sorted(requested),segments=len(segments))


def complete(folder,c,slug,ids,tick):
    from .phase85 import signature
    start = perf_counter()
    path = folder/(slug+".mp4")
    info = folder/(slug+"-quality.json")
    tracks = [np.load(ledger(folder,r),mmap_mode="r") for r in ids]
    evidence = [read(ledger(folder,r).with_suffix(".json")) for r in ids]
    for root,record in zip(ids,evidence):
        if (record["ledger_sha256"]!=digest(ledger(folder,root)) or record["seed"]!=c["seed"]
                or record["root"]!=root):
            raise ValueError("Wrong replay cache")
    segments = read(folder/(slug+"-segments.json"))
    key = signature(c,ids,folder,segments[0]["codec"])
    pos = c["start"]
    for r in segments:
        if (r["key"]!=key or r["first"]!=pos or r["sha256"]!=digest(folder/"cache"/r["filename"])
                or r["frames"]!=(r["last"]-pos+1)*(FPS//c["locks_per_second"])):
            raise ValueError("Stale or incomplete segment")
        pos = r["last"]+1
    if pos!=c["end"]+1:
        raise ValueError("Incomplete reel")
    code = [digest(Path(__file__).with_name("endurance_"+name+".py"))
            for name in ("audio","cards","finish")]
    identity = [digest(folder/(slug+"-segments.json")),digest(folder/"edits.json"),*code]
    state = read(info) if info.exists() else {}
    if not (state.get("inputs")==identity and path.exists() and state["sha256"]==digest(path)):
        print("Mux",slug,flush=True)
        opening(c,ids,tracks,True).save(folder/(slug+"-thumbnail.png"))
        audio = assemble(folder,c,slug,ids,tracks,segments,tick)
        state = dict(inputs=identity,sha256=digest(path),bytes=path.stat().st_size,
            sources=evidence,render_seconds=sum(s["seconds"] for s in segments),
            audio=audio,mux_seconds=perf_counter()-start)
        store(info,state)
    start = perf_counter()
    if "video" not in state:
        print("Decode",slug,flush=True)
        state["video"] = inspect_video(path,c,ids,tracks,segments,tick)
        state["decode_seconds"] = perf_counter()-start
        store(info,state)
    if "decoded" not in state["audio"]:
        print("Audio",slug,flush=True)
        start = perf_counter()
        state["audio"].update(check_audio(path,c,tracks,tick))
        state["audio_check_seconds"] = perf_counter()-start
        store(info,state)
    return state


def finish(folder,c):
    from .endurance_page import publish
    from .phase85 import Progress
    guard = Progress.__new__(Progress)
    guard.folder,guard.last,guard.state = folder,0,read(folder/"status.json")
    guard.check(True)
    results = {}
    for slug,ids in c["films"].items():
        results[slug] = complete(folder,c,slug,ids,guard.check)
    publish(folder,c,results)
