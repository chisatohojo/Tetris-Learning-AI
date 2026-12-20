"""Supplementary failure diagnostics on saved trajectories only."""
import sys
from copy import deepcopy
import numpy as np
from .phase513 import CPU,unpack,directory,save


def collect():
    sys.path.insert(0,str(CPU))
    from .phase513_report import read,DEST
    from .phase513_plots import failures
    from .phase513_play import history,policy,seek,select
    from .phase513_stats import PIECES
    from .phase513_fork import severity,rollout
    from .phase513_replay import frames
    from .phase59_risk import states
    from .phase5_behavior import geometry
    from .experiment import write_csv
    deaths,peaks,alternatives = [],[],[]
    for row in read("games"):
        if not int(row["entries"]):
            continue
        job = f'{row["method"]}_{row["root"]}',int(row["seed"])
        key,seed = unpack(job)
        src = directory("games",job)
        trace = history(src)
        meta = dict(method=key[0],root=key[1],seed=seed)
        x = geometry(trace["frame"])
        live = x[:len(x)-int(row["top_out"])]
        risk,safe = states(live)
        levels = severity(live)
        for i in np.flatnonzero(risk):
            recovery = np.flatnonzero(safe[i+1:i+101])
            if len(recovery):
                peaks.append(meta|dict(step=int(i)+1,level=float(levels[i]),delay=int(recovery[0])+1))
        if not int(row["top_out"]):
            continue
        start = max(0,len(trace)-500)
        env,obs,info,rng = seek(src,key,seed,start)
        net = policy(key)
        values = np.full((len(trace)-start,80),np.nan)
        terminal = np.zeros_like(values,dtype=bool)
        safe_count = []
        for i in range(start,len(trace)):
            c,j,q,lines,_ = select(net,obs,info["action_mask"],rng)
            values[i-start,c.actions] = q
            terminal[i-start,c.actions] = c.terminal
            safe_count.append(int((~c.terminal).sum()))
            if trace[i]["value"]!=q[j] or trace["frame"][i,0]!=c.actions[j]:
                raise ValueError("Tail policy differs")
            if i==len(trace)-1:
                for idx,a in enumerate(c.actions):
                    actual = deepcopy(env).step(int(a))[2]
                    if actual!=c.terminal[idx]:
                        raise ValueError("Spawn collision mismatch")
                    if actual:
                        continue
                    alt = rollout(deepcopy(env),None,net,int(a),500)
                    save(DEST/f"escape-{job[0]}-{seed}-{a}.json",alt)
                    alternatives.append(meta|dict(chosen=int(c.actions[j]),alternative=int(a),hold=int(a>=40),
                        q=float(q[j]),alt_q=float(q[idx]),steps=alt["steps"],score=alt["score"],
                        realized=alt["discounted"],end=int(alt["end"])))
            obs,_,end,_,info = env.step(int(c.actions[j]))
            if end!=(i==len(trace)-1):
                raise ValueError("Terminal mismatch")
        np.savez_compressed(DEST/f"tail-{job[0]}-{seed}.npz",q=values,terminal=terminal)
        last = trace[-1]
        deaths.append(meta|dict(pieces=len(trace),piece=PIECES[int(last["piece"])-2],
              hold=int(last["frame"][0]>=40),legal=int(last["count"]),nonterminal=safe_count[-1],
              hold_nonterminal=int(((c.actions>=40)&~c.terminal).sum()),
              holes=int(x[-1,2]),center=int(x[-1,6]),spike=int(np.diff(x[-501:,2]).max()),
              blocked=int(np.cumprod(x[::-1,6]>=16).sum()),first=int(row["first_risk"])))
    if deaths:
        write_csv(DEST/"terminal.csv",deaths)
        failures(DEST,read("last500"),read("games"))
    if alternatives:
        write_csv(DEST/"escapes.csv",alternatives)
    if peaks:
        peak = min(peaks,key=lambda r:(-r["level"],r["root"],r["seed"],r["step"]))
        write_csv(DEST/"peak-recovery.csv",[peak])
        job = (f'{peak["method"]}_{peak["root"]}',peak["seed"])
        sequence = list(frames(job,peak["step"],peak["delay"]+1))
        boards = np.zeros((len(sequence),28),np.uint8)
        boards[:,3:] = np.packbits(np.array([v["after"] for v in sequence])!=0,axis=None).reshape(-1,25)
        x = geometry(boards)
        if severity(x)[0]!=peak["level"] or not states(x)[1][-1]:
            raise ValueError("Peak recovery playback mismatch")
    print(dict(terminal=len(deaths),peak=peak if peaks else None))


if __name__=="__main__":
    collect()
