"""Use the existing 100k prefix without copying its checkpoints."""
import argparse
from hashlib import sha256
import json
import sys
import numpy as np

from .phase514 import BASE,CAP,CPU,source,directory,unpack,load,save
from .phase513_play import (chunks,read,seek,identity,replay_steps,initial,snapshot,
                            policy,select)


def check_base(job):
    key,seed = unpack(job)
    folder = source(job)
    record = load(folder/"done.json")
    files = chunks(folder)
    actions = (folder/"actions.bin").read_bytes()
    _,state = read(files[-1])
    env,obs,info,rng = state
    if (record["seed"]!=seed or (record["method"],record["root"])!=key
          or len(actions)!=record["count"] or sha256(actions).hexdigest()!=record["digest"]
          or info["placed"]!=len(actions) or int(files[-1].stem)!=len(actions)
          or info["score"]!=record["score"] or info["lines"]!=record["lines"]
          or record["end"]!=(info["end_reason"] or "cap")
          or (not info["end_reason"] and (len(actions)!=BASE or env._finished))
          or (rng is None)!=(key[0]!="H")):
        raise ValueError(f"Invalid source {job}")
    return record


def compare(state,saved):
    left,right = state[0].engine,saved[0].engine
    if (identity(*state[1:3])!=identity(*saved[1:3]) or state[0]._finished!=saved[0]._finished
          or left.randomizer.rng.bit_generator.state!=right.randomizer.rng.bit_generator.state
          or left.randomizer.index!=right.randomizer.index or left.queue.queue!=right.queue.queue
          or not np.array_equal(left.randomizer.bag,right.randomizer.bag)
          or (state[3] is not None and state[3].bit_generator.state!=saved[3].bit_generator.state)):
        raise ValueError("Restored game or random stream diverged")


def tape(job):
    folder = directory("games",job)
    done = load(folder/"done.json")
    actions = ((source(job) if done.get("inherited") else folder)/"actions.bin").read_bytes()
    if (len(actions)!=done["count"] or sha256(actions).hexdigest()!=done["digest"]
            or not actions.startswith((source(job)/"actions.bin").read_bytes())):
        raise ValueError("Action ledger mismatch")
    return actions


def restore(job,n):
    key,seed = unpack(job)
    if not 0<=n<=load(directory("games",job)/"done.json")["count"]:
        raise ValueError("Out of range")
    return seek(directory("games",job),key,seed,n,source(job))


def verify_game(path,job):
    key,seed = unpack(job)
    game = directory("games",job)
    done = load(game/"done.json")
    base = check_base(job)
    actions = tape(job)
    files = chunks(game,source(job))
    resume = path/"progress.json"
    last = load(resume)["point"] if resume.exists() else 0
    state = restore(job,last) if last else initial(key,seed)
    for f in files:
        n = int(f.stem)
        if n<=last:
            continue
        data,stored = read(f)
        if (n-last!=len(data) or data["frame"][:,0].tobytes()!=actions[last:n]
                or n!=stored[2]["placed"] or (n<len(actions) and data["end"].any())):
            raise ValueError("Non-contiguous lock history")
        state = replay_steps(state,data)
        compare(state,stored)
        last = n
        if n%10000==0 or (path/"pause.request").exists():
            snapshot(path,state)
        if (path/"pause.request").exists():
            return dict(paused=True,placements=n)
    if (last!=len(actions) or last>CAP or (not state[2]["end_reason"] and last!=CAP)
            or (state[2]["end_reason"] or "cap")!=done["end"]
            or any(state[2][k]!=done[k] for k in ("lines","score"))):
        raise ValueError("Final accounting mismatch")
    return dict(count=last,prefix=base["count"],checked=len(files),digest=done["digest"])


def frames(job,step,length,*,alternative=False):
    actions = tape(job)
    if length<1 or not 1<=step<=len(actions):
        raise ValueError("Outside replay")
    if alternative:
        branch = load(directory("cases",job)/"comparison.json")
        if step!=branch["step"]:
            raise ValueError("Start the comparison at the saved intervention step")
        actions = actions[:step-1]+bytes.fromhex(branch["alternative"]["actions"])
    env,obs,info,_ = restore(job,step-1)
    for i,a in enumerate(actions[step-1:step-1+length],step):
        before = {k:np.asarray(v).tolist() for k,v in obs.items()}
        obs,_,end,_,info = env.step(a)
        yield dict(step=i,action=a,before=before,after=obs["board"].tolist(),
                   score=info["score"],lines=info["lines"],top_out=bool(end))


def explain(job,step):
    from .afterstate import options
    key,_ = unpack(job)
    _,obs,info,rng = restore(job,step-1)
    net = policy(key)
    c,j,q,lines,_ = select(net,obs,info["action_mask"],rng,True)
    if tape(job)[step-1]!=c.actions[j]:
        raise ValueError("Policy mismatch")
    opts = c if net else options(obs,info["action_mask"],deduplicate=False)
    return dict(step=step,chosen=int(c.actions[j]),before={k:np.asarray(v).tolist() for k,v in obs.items()},
                candidates=[dict(action=int(c.actions[i]),value=float(q[i]),lines=int(lines[i]),
                terminal=bool(opts.terminal[i]),board=opts.boards[i].tolist()) for i in np.argsort(-q,kind="stable")])


if __name__=="__main__":
    sys.path.insert(0,str(CPU))
    cli = argparse.ArgumentParser()
    cli.add_argument("method",choices=("B","D","H"))
    cli.add_argument("root",type=int)
    cli.add_argument("seed",type=int)
    cli.add_argument("step",type=int)
    cli.add_argument("--length",type=int)
    cli.add_argument("--alternative",action="store_true")
    args = cli.parse_args()
    job = f"{args.method}_{args.root}",args.seed
    if args.length is None and not args.alternative:
        print(json.dumps(explain(job,args.step)))
    else:
        for r in frames(job,args.step,500 if args.length is None else args.length,alternative=args.alternative):
            print(json.dumps(r))
