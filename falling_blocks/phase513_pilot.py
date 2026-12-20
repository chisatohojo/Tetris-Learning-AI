"""Validation-only performance and exact ordering checks."""
from time import perf_counter,time,sleep
import numpy as np
import torch

from .afterstate import options
from .phase513 import OUT, directory, load
from .phase513_play import initial,policy,advance,record,pack,TRACE,identity,replay_steps


def check(path,cuda):
    results = []
    for method in "BD":
        key = method,726215
        net = policy(key)
        if cuda:
            net.net.to("cuda")
            with np.load(directory("reference",("test",0))/(method+".npz")) as a:
                samples = {k:a[k] for k in a.files}
        else:
            states = [initial(key,10000+i) for i in range(4)]
            groups = []
            single,fast,slow,writing = 0.,0.,0.,0.
            trace = np.empty((4,160),TRACE)
            for t in range(160):
                for i,state in enumerate(states):
                    obs,info = state[1:3]
                    start = perf_counter()
                    c = options(obs,info["action_mask"])
                    slow += perf_counter()-start
                    start = perf_counter()
                    d = options(obs,info["action_mask"],vectorized=True)
                    fast += perf_counter()-start
                    for name in vars(c):
                        if not np.array_equal(getattr(c,name),getattr(d,name)):
                            raise ValueError("Fast candidate generation mismatch")
                    start = perf_counter()
                    q = net.score(c)[-1]
                    single += perf_counter()-start
                    groups.append((c.inputs(True),c.score,c.terminal,q))
                    states[i],detail = advance(state,net,True)
                    if not np.array_equal(np.argsort(-detail[2],kind="stable"),np.argsort(-q,kind="stable")):
                        raise ValueError("Fast ordering mismatch")
                    start = perf_counter()
                    record(trace[i,t],states[i],detail)
                    writing += perf_counter()-start
            for i,state in enumerate(states):
                original = initial(key,10000+i)
                for r in trace[i]:
                    original,detail = advance(original,net)
                    if detail[0].actions[detail[1]]!=r["frame"][0] or not np.array_equal(
                            np.packbits(original[1]["board"]!=0),r["frame"][3:]):
                        raise ValueError("Reference trajectory changed")
                if identity(*original[1:3])!=identity(*state[1:3]):
                    raise ValueError("Reference score or lines mismatch")
            samples = dict(size=[len(g[0]) for g in groups])
            samples.update({k:np.concatenate(a) for k,a in zip(("x","r","end","q"),zip(*groups))})
            np.savez_compressed(path/(method+".npz"),**samples)
            results.append(dict(method=method,device="reference",single=single,fast=fast,slow=slow,
                                logging=writing,locks=640))
        sizes = np.r_[0,np.cumsum(samples["size"])]
        x = torch.from_numpy(samples["x"])
        for width in ((1,4) if cuda else (4,)):
            with torch.inference_mode():
                device = "cuda" if cuda else "cpu"
                net.net(x[:32].to(device)).cpu()
                start = perf_counter()
                values = np.concatenate([net.net(x[sizes[i]:sizes[i+width]].to(device)).cpu().numpy()
                                         for i in range(0,len(sizes)-1,width)])
                elapsed = perf_counter()-start
            q = samples["r"].astype(np.float32)+1+.995*np.where(samples["end"],0.,values)
            diffs = ranks = 0
            for i,j in zip(sizes,sizes[1:]):
                a,b = samples["q"][i:j],q[i:j]
                diffs += int(a.argmax()!=b.argmax())
                ranks += int(not np.array_equal(np.argsort(-a,kind="stable"),np.argsort(-b,kind="stable")))
            results.append(dict(method=method,device=device,width=width,seconds=elapsed,
                                actions=diffs,ranks=ranks,max_error=float(np.abs(q-samples["q"]).max())))
    return dict(results=results)


def benchmark(path,width,slot):
    key,seed = ("D",726215),10000+slot
    net = policy(key)
    use = load(OUT/"path.json")["fast"]
    state = initial(key,seed)
    for _ in range(20):
        state,_ = advance(state,net,use)
    (path/"ready").touch()
    deadline = time()+50
    while len(list(path.parent.glob("*/ready")))<width and time()<deadline:
        sleep(.25)
    start = time()
    count = size = 0
    while time()-start<12:
        state = initial(key,seed)
        data = np.empty(500,TRACE)
        for i,r in enumerate(data):
            state,d = advance(state,net,use)
            record(r,state,d)
            if r["end"]:
                break
        count += i+1
        size += len(pack(data[:i+1],state))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=count)
    end = time()
    begin = perf_counter()
    replay_steps(initial(key,seed),data[:i+1])
    verify = (i+1)/(perf_counter()-begin)
    return dict(start=start,end=end,count=count,size=size,replay=verify)
