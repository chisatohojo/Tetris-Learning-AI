"""Original synthetic score and cue sounds. One frame is exactly 800 samples."""
from pathlib import Path
import subprocess
import wave
import numpy as np

from .film_source import OUT

RATE = 48000
SAMPLES = RATE//60


def note(mix,at,length,key,level,pan=0,attack=.01,decay=4,bright=.15):
    a = int(round(at*RATE))
    b = min(len(mix),a+round(length*RATE))
    if b<=a:
        return
    t = np.arange(b-a)/RATE
    angle = 2*np.pi*440*2**((key-69)/12)*t
    env = np.minimum(t/attack,1)*np.exp(-t*decay)*np.clip((length-t)*9,0,1)
    sound = level*env*(np.sin(angle)+bright*np.sin(angle*2.003)+.06*np.sin(angle*3.005))
    mix[a:b,0] += sound*(1-pan)
    mix[a:b,1] += sound*(1+pan)


def compose(mix,volume):
    # 96 BPM. The same four harmonies return with different voicings.
    sequence = [(38,57,61,64,66),(35,54,57,61,62),(31,55,59,62,69),(33,52,57,59,64)]
    for bar in range(int(len(mix)/RATE/2.5)+1):
        at = bar*2.5
        notes = sequence[bar%4 if at<105 else 0]
        size = .6 if 60<=at<80 else 1
        level = volume*size
        note(mix,at,3.1,notes[0],.11*level,attack=.06,decay=1.1)
        for j,p in enumerate(notes[1:]):
            note(mix,at+.026*j,3.35,p,.033*level,pan=(j-1.5)*.34,attack=.38,decay=.66)
        if 10<=at<60 or 80<=at<100:
            for j in (0,2):
                note(mix,at+j*.625,.33,33,.074*level,attack=.008,decay=16,bright=.35)
        pattern = ((1,3,4,2),(4,2,1,3),(2,4,3,2),(3,2,1,4))[bar%4]
        for j,idx in enumerate(pattern):
            if (j==1 and bar%2) or (size<1 and j%2) or at>=107:
                continue
            note(mix,at+.625*j+.3125*(j==3),1.26,notes[idx]+12,.052*level,
                 pan=(-1)**j*.3,attack=.018,decay=3.2,bright=.21)


def soundtrack(path,timeline,ledger,ffmpeg):
    config = timeline.get("audio",{})
    clips = config.get("clips",[])
    if not (clips or config.get("original")):
        return None
    total = sum(s["frames"] for s in ledger)
    mix = np.zeros((total*SAMPLES,2),dtype=np.float32)
    if config.get("original"):
        compose(mix,config["music"])
        for s in ledger:
            for f,n,lane in s["events"]:
                at = (s["start"]+f)/60
                gain = config["effects"]
                note(mix,at,.102,50+lane*2,.056*gain,attack=.002,decay=32,bright=.6)
                if n:
                    for j,k in enumerate([74,78,81,85][:n]):
                        note(mix,at+.052*j,.59,k,.083*gain,.14*(-1)**j,attack=.006,decay=6)
    for clip in clips:
        root = (OUT/"audio").resolve()
        file = (root/clip["file"]).resolve()
        at = clip["at"]*SAMPLES
        if not file.is_relative_to(root) or not 0<=at<len(mix):
            raise ValueError("Invalid audio location")
        raw = subprocess.check_output(ffmpeg+["-i",str(file),"-vn","-ar",str(RATE),"-ac","2","-f","f32le","pipe:1"])
        a = np.frombuffer(raw,"<f4").reshape(-1,2)
        if at+len(a)>len(mix):
            raise ValueError("Audio outside timeline")
        mix[at:at+len(a)] += config[clip["bus"]]*clip.get("gain",1)*a
    m = min(RATE,len(mix)//3)
    mix[:m] *= np.linspace(0,1,m)[:,None]
    mix[-m:] *= np.linspace(1,0,m)[:,None]
    pcm = (np.tanh(mix*1.7)*28700).astype("<i2")
    with wave.open(str(path),"wb") as f:
        f.setparams((2,2,RATE,len(mix),"NONE",""))
        f.writeframes(pcm.tobytes())
    return dict(samples=len(mix),peak=float(np.abs(pcm).max()/32768),rate=RATE)
