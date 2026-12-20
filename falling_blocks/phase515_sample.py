"""Read selected decisions, never infer all 25 million original moves."""
from bisect import bisect_right
from hashlib import sha256
from time import perf_counter,time,sleep
import pickle
import zlib

import numpy as np

from .afterstate import options
from .phase513_play import (initial,advance,policy,chunks,read,publish,replay_steps)
from .phase515 import base,OUT,ROOTS,save,load


def pilot(path,width,slot):
    key,seed = ("D",ROOTS[slot%5]),10000+slot
    net = policy(key)
    state = initial(key,seed)
    times = [0.,0.]
    for i in range(160):
        obs,mask = state[1],state[2]["action_mask"]
        order = None
        for fast in (bool(i%2),not i%2):
            t = perf_counter()
            c = options(obs,mask,vectorized=fast)
            times[fast] += perf_counter()-t
            q = net.score(c)[-1]
            current = (c.actions[np.argsort(-q,kind="stable")].tobytes(),q.tobytes())
            if order and current!=order:
                raise ValueError("Candidate order changed")
            order = current
        state,_ = advance(state,net,True)
    (path/"ready").touch()
    deadline = time()+50
    while len(list(path.parent.glob("*/ready")))<width and time()<deadline:
        sleep(.25)
    start = time()
    count = 0
    while time()-start<12:
        if state[2]["end_reason"]:
            state = initial(key,seed)
        state,_ = advance(state,net,times[1]<times[0])
        count += 1
        if count%100==0 and (path/"pause.request").exists():
            return dict(paused=True,placements=count)
    return dict(start=start,end=time(),count=count,checks=160,ref=times[0],fast=times[1])


def write_part(file,value):
    publish(file,zlib.compress(pickle.dumps(value,protocol=5),1))


class Archive:
    def __init__(self,job):
        self.key,self.seed = base.unpack(job)
        self.files = chunks(base.directory("games",job),base.source(job))
        self.ends = [int(f.stem) for f in self.files]
        self.fast = load(OUT/"pilot.json")["fast"]

    def get(self,i):
        """i is the number of locks BEFORE this decision."""
        if not 0<=i<self.ends[-1]:
            raise IndexError(i)
        k = bisect_right(self.ends,i)
        state = read(self.files[k-1])[1] if k else initial(self.key,self.seed)
        d,_ = read(self.files[k])
        n = i-state[2]["placed"]
        if n<0 or n>=len(d):
            raise ValueError("Archive gap")
        return replay_steps(state,d[:n]),d[n]


def identity(obs,mask):
    data = b"".join(np.asarray(obs[k]).tobytes() for k in sorted(obs))
    return sha256(data+mask.tobytes()).hexdigest()


def equivalent(c,i):
    return (bool(c.actions[i]>=40),int(c.score[i]),c.boards[i].tobytes())


def mapping(c,full):
    # Evaluate the original representative batch only, then distribute those exact Qs to aliases.
    lookup = {equivalent(c,i):i for i in range(len(c.actions))}
    result = np.full(80,-1,np.int16)
    result[full.actions] = [lookup[equivalent(full,i)] for i in range(len(full.actions))]
    if len(lookup)!=len(c.actions) or not np.array_equal(result[c.actions],np.arange(len(c.actions))):
        raise ValueError("Incorrect representative mapping")
    return result


def heights(boards):
    filled = boards!=0
    h = np.where(filled.any(axis=-2),20-filled.argmax(axis=-2),0).astype(np.int16)
    return h,h.sum(-1)-filled.sum((-2,-1)).astype(int)


def depth(h):
    wall = np.full(h.shape[:-1]+(1,),20,dtype=np.int16)
    h = np.concatenate((wall,h,wall),axis=-1)
    return np.maximum(0,np.minimum(h[...,:-2],h[...,2:])-h[...,1:-1])


def touch(c):
    return ((c.cells%10)[:,:,None]==np.arange(10)).any(1)


def evaluate(archive,i,nets):
    (_,obs,info,_),r = archive.get(i)
    mask = info["action_mask"]
    c = options(obs,mask,vectorized=archive.fast)
    full = options(obs,mask,deduplicate=False,vectorized=archive.fast)
    q = np.stack([net.score(c)[-1] for net in nets])
    j = ROOTS.index(archive.key[1])
    if c.actions[q[j].argmax()]!=r["frame"][0] or q[j].max()!=r["value"]:
        raise ValueError("Stored P0 mismatch")
    h,holes = heights(obs["board"])
    post,after = heights(c.boards)
    return dict(source=archive.key[1],seed=archive.seed,step=int(i+1),obs=obs,mask=mask,
                digest=identity(obs,mask),alias=mapping(c,full),actions=c.actions,lines=c.lines,
                piece=c.pieces,q=q,h=h,holes=int(holes),post=post,after=after,touch=touch(c))


def indices(root,seed):
    rng = np.random.default_rng([515,root,seed])
    for part in range(10):
        blocks = np.sort(rng.choice(100,40,replace=False))
        yield part*100000+blocks*1000+rng.integers(50,size=40)


def common(path,job):
    archive = Archive(job)
    nets = [policy(("D",root)) for root in ROOTS]
    for part,steps in enumerate(indices(archive.key[1],job[1])):
        file = path/f"{part}.sample"
        if file.exists():
            continue
        items = []
        for step in steps:
            if (path/"pause.request").exists():
                return dict(paused=True,placements=40*part)
            items.append(evaluate(archive,int(step),nets))
        write_part(file,items)
        save(path/"progress.json",dict(root=archive.key[1],count=40*(part+1)))
    return dict(count=400)
