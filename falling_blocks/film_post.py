"""Finish chapters without generation loss. Audit media packets and decoded imagery."""
from fractions import Fraction
from html import escape
from pathlib import Path
import subprocess
from time import time
import numpy as np
from PIL import Image, ImageDraw

from .film_audio import soundtrack, SAMPLES
from .film_draw import FPS, VIDEO_SIZE, font, Scene
from .film_source import OUT, INDEX, catalog, digest
from .film_run import store, replace, read


def timestamp(frame):
    s,ms = divmod(round(frame*1000/FPS),1000)
    m,s = divmod(s,60)
    return f"{m//60:02}:{m%60:02}:{s:02}.{ms:03}"


def subtitles(job,timeline,ledger):
    for lang in ("ja","en"):
        cues = ["WEBVTT\n"]
        for s,cut in zip(timeline["scenes"],ledger,strict=True):
            items = s.get("captions",[])
            for j,c in enumerate(items):
                end = c.get("end",items[j+1]["at"] if j+1<len(items) else s["frames"])
                if lang in c:
                    origin = cut["start"]
                    cues.append(f"{timestamp(origin+c['at'])} --> {timestamp(origin+end)} line:13%\n{c[lang]}\n")
        (job/f"{lang}.vtt").write_text("\n".join(cues),encoding="utf8")


def mux(job,timeline,ledger):
    from .phase7 import ffmpeg
    manifest = job/"segments.txt"
    manifest.write_text("".join(f"file '{(OUT/'cache'/r['file']).as_posix()}'\n" for r in ledger),encoding="utf8")
    args = ffmpeg()+["-f","concat","-safe","0","-i",str(manifest)]
    audio = soundtrack(job/"mix.wav",timeline,ledger,ffmpeg())
    if audio:
        args += ["-i",str(job/"mix.wav"),"-c:a","aac","-b:a","192k"]
    part = job/"preview.part.mp4"
    subprocess.run(args+["-c:v","copy","-video_track_timescale","60000","-movflags","+faststart",
                         str(part)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    replace(part,job/"preview.mp4")
    return audio


def audio_check(path,record):
    import av
    with av.open(str(path)) as reader:
        if not record:
            if len(reader.streams.audio):
                raise ValueError("Unexpected audio")
            return None
        a = reader.streams.audio[0]
        cursor = 0
        peak = 0
        for fr in reader.decode(audio=0):
            if fr.pts*fr.time_base*record["rate"]!=cursor:
                raise ValueError("Discontinuous audio")
            cursor += fr.samples
            peak = max(peak,float(np.max(np.abs(fr.to_ndarray()))))
        if not 0<=cursor-record["samples"]<1024 or peak>=1 or abs(a.duration*a.time_base-record["samples"]/48000)>1/FPS:
            raise ValueError("Audio length or clipping")
    return dict(**record,decoded_peak=peak,encoder_padding=cursor-record["samples"],start_pts=0)


def longest_hold(images):
    # Exclude progress ruler and captions. Inspect the main picture separately.
    body = images[:,:46]
    changes = np.where(np.any(body[1:]!=body[:-1],axis=(1,2)))[0]+1
    return int(np.diff(np.r_[0,changes,len(body)]).max())


def inspect(job,ledger,audio,tick):
    import av
    path = job/"preview.mp4"
    with path.open("rb") as f:
        prefix = f.read(1024*1024)
    if b"moov" not in prefix or 0<=prefix.find(b"mdat")<prefix.index(b"moov"):
        raise ValueError("moov must precede mdat")
    shots = job/"screenshots"
    shots.mkdir(exist_ok=True)
    total = sum(r["frames"] for r in ledger)
    b = 0
    run = longest = n = 0
    previous = None
    sampled = []
    holds = []
    specs = read(job/"preview-timeline.json")["scenes"]
    drift = 0
    worst = 0
    with av.open(str(path)) as reader:
        v = reader.streams.video[0]
        v.thread_type = "AUTO"
        v.thread_count = 4
        if ((v.width,v.height)!=VIDEO_SIZE or v.average_rate!=FPS or v.frames!=total or
                v.codec_context.name!="h264" or v.format.name!="yuv420p" or v.duration*v.time_base!=Fraction(total,FPS)):
            raise ValueError("Format mismatch")
        packets = 0
        for packet in reader.demux(v):
            if packet.size:
                if (packet.pts!=packet.dts or packet.pts*v.time_base*FPS!=packets or
                        packet.duration*v.time_base*FPS!=1):
                    raise ValueError(f"Packet {packets} discontinuity")
                packets += 1
            for fr in packet.decode():
                if fr.pts*fr.time_base*FPS!=n or fr.is_corrupt:
                    raise ValueError(f"PTS mismatch or corrupt frame {n}")
                if n==ledger[b]["start"]+ledger[b]["frames"]:
                    b += 1
                cut = ledger[b]
                i = n-cut["start"]
                if i==0:
                    with np.load((OUT/"cache"/cut["file"]).with_suffix(".npz")) as data:
                        ref = data["samples"]
                    held = longest_hold(ref)
                    spec = specs[b]
                    explanation = bool(spec.get("still") or spec.get("style") in ("credits","chart","split"))
                    if not explanation and held>=120 and held>max(119,spec.get("tail",0)+FPS):
                        if spec.get("style") and not spec.get("slow"):
                            raise ValueError(f"Unexpected hold: {b+1}")
                    holds.append(dict(scene=b+1,frames=held,explanation=explanation))
                if n%120==0:
                    tick(n)
                thumb = fr.to_ndarray(format="gray",width=96,height=54,interpolation="AREA")
                error = np.abs(thumb.astype(np.int16)-ref[i]).mean()
                worst = max(worst,float(error))
                if error>6:
                    raise ValueError(f"Image mismatch at {n}: {error}")
                # The bright ruler endpoint moves at least one pixel/frame in the preview.
                plane = fr.planes[0]
                y = np.frombuffer(plane,dtype=np.uint8).reshape(-1,plane.line_size)[:1080,:1920]
                signature = y[924:934].tobytes()
                if min(i,cut["frames"]-1-i)>=spec.get("fade",12):
                    # Check the rendered time against the moving white endpoint.
                    bright = np.where(y[928,60:1865]>211)[0]
                    if not len(bright):
                        raise ValueError(f"Missing frame marker {n}")
                    expected = 74+round(1780*(i+1)/cut["frames"])
                    drift = max(drift,abs(int(bright[-1])+60-expected))
                run = run+1 if signature==previous else 1
                longest = max(run,longest)
                previous = signature
                if i in {int(cut["frames"]*p) for p in (.35,.79,.94)}:
                    name = f"{b+1:02d}-{n:05d}.png"
                    fr.to_image().save(shots/name,compress_level=2)
                    sampled.append(dict(frame=n,file=name,title=cut["title"]))
                n += 1
    if n!=total or packets!=total or drift>2 or longest>=FPS*2:
        raise ValueError(f"Length or frozen timeline {n}/{total}, {longest}")
    tick(n)
    return dict(frames=n,packets=packets,width=1920,height=1080,fps=FPS,format="h264 / yuv420p",
                duration=n/FPS,first_pts=0,last_pts_seconds=(n-1)/FPS,faststart=True,
                continuous_pts_dts=True,max_thumbnail_mae=worst,max_identical_ruler_frames=longest,
                max_ruler_error_px=drift,longest_body_holds=holds,
                audio=audio_check(path,audio),sha256=digest(path),bytes=path.stat().st_size,shots=sampled)


def contact(job,shots):
    sheet = Image.new("RGB",(3*544,324*((len(shots)+2)//3)),"#071223")
    draw = ImageDraw.Draw(sheet)
    for j,s in enumerate(shots):
        with Image.open(job/"screenshots"/s["file"]) as im:
            x,y = 544*(j%3),324*(j//3)
            sheet.paste(im.resize((530,298),Image.Resampling.LANCZOS),(x+7,y+4))
            draw.text((x+9,y+302),timestamp(s["frame"])+"     "+s["title"],font=font(14,False),fill="#8AE8E2")
    sheet.save(job/"preview-contact-sheet.png")


def page(job,report,ledger):
    nav = "".join(f'<button data-t="{s["start"]/FPS}"><b>{timestamp(s["start"])[3:8]}</b> {escape(s["title"])}</button>'
                  for s in ledger)
    refs = " · ".join(escape(k) for k in report["sources"])
    template = Path(__file__).with_name("film.html").read_text(encoding="utf8")
    (job/"index.html").write_text(template.replace("@nav@",nav).replace("@refs@",refs)
        .replace("@poster@",report["shots"][0]["file"])
        .replace("@count@",f'{report["frames"]:,}').replace("@time@",timestamp(report["frames"])[3:8])
        .replace("@mb@",f'{report["bytes"]/1e6:.1f}'),encoding="utf8")


def verify_cut(timeline,ledger):
    """Reconcile each edit with the immutable archive, including multi-panel lock sync."""
    count = 0
    for scene,cut in zip(timeline["scenes"],ledger,strict=True):
        view = Scene(scene)
        if view.ledger!=cut["decisions"]:
            raise ValueError("Edit changed")
        if scene.get("sync"):
            for k in range(min(len(g) for _,g in view.data)):
                boundaries = {entry[1] for entry in view.ledger if entry[3]==view.data[0][1][k].info["placed"]}
                if len(boundaries)!=1:
                    raise ValueError("Unsynchronized placements")
        count += len(view.ledger)
    return count


def finish(job,timeline,ledger,monitor):
    monitor.update("mux",0)
    n = verify_cut(timeline,ledger)
    subtitles(job,timeline,ledger)
    audio = mux(job,timeline,ledger)
    monitor.update("mux",1)
    report = inspect(job,ledger,audio,lambda n:monitor.update("decode",n))
    monitor.update("publish",0)
    assets = catalog()
    report.update(sources={s["id"]:assets[s["id"]]["sha256"] for cut in timeline["scenes"] for s in cut["tracks"]},
                  archive_checked=len(read(OUT/"materials-audit.json")["assets"]),editorial_events=n,
                  render_seconds=sum(read((OUT/"cache"/s["file"]).with_suffix(".json"))["seconds"] for s in ledger),
                  timeline_sha256=digest(job/"preview-timeline.json"),synchronized=True,
                  holds=[c["title"] for c in timeline["scenes"] if c.get("still") or
                         c.get("style") in ("chart","split","credits") or c.get("tail")])
    contact(job,report["shots"])
    page(job,report,ledger)
    report.update(finish_run_s=time()-monitor.state["started"])
    store(job/"quality-report.json",report)
    monitor.update("publish",1)
