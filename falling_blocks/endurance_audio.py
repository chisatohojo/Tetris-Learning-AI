"""Original stereo score in D major. Local synthesis, no samples or global RNG."""
from functools import lru_cache
import numpy as np

from .film_audio import RATE, SAMPLES
from .endurance_source import FPS

# 80 BPM, two-bar phrases over a changing eight-bar progression.
BAR = 3*RATE
CHORDS = {
    "D": (38,54,57,61,64), "A": (33,52,57,59,61), "G": (31,50,54,57,59),
    "B": (35,50,54,57,61), "E": (40,55,59,62,66), "F": (42,54,57,61,64),
}
VERSE = ("DBGGDEAA","GBFBEGAD","BDAGBEGA","EGDDBAGG","DGFAEBGD")
PATTERN = ((0,3,2,1),(2,0,1,3),(3,1,2,0),(1,2,3,1),(0,2,0,1))


@lru_cache(112)
def tone(key,length,attack,decay,bright,wide=False):
    t = np.arange(length,dtype="float32")/RATE
    angle = t*(2*np.pi*440*2**((key-69)/12))
    env = np.minimum(1,t/attack)*np.exp(-t*decay)
    env *= np.minimum(1,(length/RATE-t)/min(length/RATE*.35,.7))
    wave = np.sin(angle)+bright*np.sin(angle*2.002)+bright*.2*np.sin(angle*3)
    if wide:
        wave = .6*wave+.4*np.sin(.997*angle)
    return wave*env


def instrument(mix,at,key,duration,gain,pan,attack,decay,bright,wide=False):
    sound = tone(key,round(RATE*duration),attack,decay,bright,wide)
    a,b = max(0,at),min(len(mix),at+len(sound))
    if b>a:
        v = sound[a-at:b-at]
        mix[a:b,0] += v*(gain*(1-pan))
        mix[a:b,1] += v*(gain*(1+pan))


def music(mix,bar,offset,volume):
    section = bar//8
    cycle = (0,1,0,2,3,1,4,2,0,4,3,2,1)
    chord = CHORDS[VERSE[cycle[section%len(cycle)]][bar%8]]
    density = (2,3,4,2,1,3,4,1,2,4,2)[section%11]
    level = volume*(.92+.08*np.sin(bar*.37))
    instrument(mix,offset,chord[0],3.6,.099*level,0,.08,.65,.23)
    for j,key in enumerate(chord[1:]):
        instrument(mix,offset+1200*j,key,5.4,.038*level,(j-1.5)*.35,.54,.38,.16,True)
    if density>=3:
        instrument(mix,offset+BAR//2,chord[0]+12,1.1,.043*level,-.12,.014,2.9,.4)
        for k in range(2):
            instrument(mix,offset+k*BAR//2,36,.25,.046*level,0,.006,18,.33)
    pattern = PATTERN[(section*3+bar//2)%len(PATTERN)]
    for j,index in enumerate(pattern):
        if j>=density or (bar%4==3 and j>0):
            continue
        pos = offset+j*BAR//4+(BAR//8 if j==2 and bar%3 else 0)
        key = chord[index+1]+(12 if j!=1 or section%3 else 0)
        pan = (-1)**(j+section)*.27
        for delay,gain in ((0,1),(27000,.23),(54000,.09)):
            instrument(mix,pos+delay,key,1.9,.048*gain*level,pan if not delay else -pan,
                       .019,2.6,.24,True)


def effect(mix,at,span,swap,n,lane,players,volume):
    # HOLD at preview, impact at the first filled frame. Envelopes end inside the slot.
    pan = 0 if players==1 else .56*(2*lane/(players-1)-1)
    gain = volume/players**.65
    t = span//3*SAMPLES
    if swap:
        instrument(mix,at,69,min(.048,t/RATE),.034*gain,pan,.003,38,.38)
    onset = at+t
    room = (span*SAMPLES-t)/RATE
    instrument(mix,onset,45+5*(lane%2),min(room,.082),.068*gain,pan,.002,35,.65)
    pitches = ((),(62,),(62,69),(66,69,74),(62,69,74,81))[n]
    for j,key in enumerate(pitches):
        delay = room*.52*j/len(pitches)
        instrument(mix,onset+round(delay*RATE),key,room-delay,.057*gain,
                   pan,.003,14,.26)
    if n>=3:
        instrument(mix,onset,78 if n==3 else 86,room,.035*gain,-pan,.012,12,.21,True)


def blocks(c,tracks):
    intro = c["intro_seconds"]*RATE
    span = FPS//c["locks_per_second"]
    step = span*SAMPLES
    count = c["end"]-c["start"]+1
    total = intro+count*step+c["outro_seconds"]*RATE
    for begin in range(0,total,BAR):
        size = min(BAR,total-begin)
        mix = np.zeros((size,2),dtype="float32")
        if c["music"]:
            for bar in range(max(0,begin//BAR-1),begin//BAR+1):
                music(mix,bar,bar*BAR-begin,c["music"])
        if c["effects"]:
            for j in range(max(0,(begin-intro)//step),min(count,(begin+size-intro+step-1)//step)):
                for k,t in enumerate(tracks):
                    r = t[j+c["start"]]
                    effect(mix,intro+j*step-begin,span,r["action"]>=40,
                           int(r["clear"]),k,len(tracks),c["effects"])
        if begin<2*RATE or total-begin<7*RATE:
            clock = np.arange(begin,begin+size)
            mix *= np.minimum(1,np.minimum(clock/(RATE*1.5),(total-clock)/(4*RATE)))[:,None]
        yield np.tanh(mix*1.6)
