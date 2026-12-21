"""Independent inference with one saved trajectory per (file, environment)."""
import json
import numpy as np

from .phase6_freeze import OUT, DATA, PLAN, ROOT, digest, load, save
from .phase513_play import (advance, chunks, identity, initial, play, read, replay_steps)
from .evaluation import jobs_for
from .baselines import choose_action

H = "H-B3"


def policy_seed(seed):
    return int(np.random.SeedSequence([143739,4,seed]).generate_state(1,dtype=np.uint64)[0])


def start(key,seed):
    env,obs,info,_ = initial(("D",0),seed)
    rng = np.random.default_rng(policy_seed(seed)) if key[0]=="H" else None
    return env,obs,info,rng


def preflight():
    old = load(DATA/"phase1-formal/protocol.json")
    for split in ("S","L"):
        if any(j.policy_seed!=policy_seed(j.seed) for j in jobs_for(old,split,H)):
            raise ValueError("Old H-B3 derivation mismatch")
    count = 0
    for job in list(jobs_for(old,"pilot",H))[:3]:
        state = start(("H",0),job.seed)
        env,obs,info,rng = initial(("H",0),job.seed)
        for _ in range(job.piece_limit):
            a = choose_action(H,obs,info["action_mask"],rng)
            obs,_,end,_,info = env.step(a)
            state,(c,j,*_) = advance(state,None)
            if (a!=c.actions[j] or identity(obs,info)!=identity(*state[1:3])
                or rng.bit_generator.state!=state[3].bit_generator.state):
                raise ValueError("Baseline action changed")
            count += 1
            if end:
                break
    return dict(locks=count)


def folder(name,seed):
    return OUT/"history"/name/str(seed)


def roster():
    return [*load(PLAN)["models"],H]


def jobs(stage):
    lo,hi,stride = {"long":(30000,30050,10),"short":(30050,30200,50),
                    "verify":(30000,30200,100)}[stage]
    return {(name,i):range(i,i+stride) for i in range(lo,hi,stride) for name in roster()}


def audit(name,seed):
    path = folder(name,seed)
    done = load(path/"done.json")
    key = ("H",0) if name==H else ("D",load(PLAN)["models"][name]["root"])
    state = start(key,seed)
    actions = path/"actions.bin"
    if digest(actions)!=done["digest"]:
        raise ValueError("Changed action bytes")
    tape = actions.read_bytes()
    for f in chunks(path):
        rows,saved = read(f)
        k = state[2]["placed"]
        if rows["frame"][:,0].tobytes()!=tape[k:int(f.stem)] or rows["end"][:-1].any():
            raise ValueError("Gap in trajectory")
        state = replay_steps(state,rows)
        a,b = state[0].engine,saved[0].engine
        if (identity(*state[1:3])!=identity(*saved[1:3]) or state[2]["placed"]!=int(f.stem)
            or a.randomizer.rng.bit_generator.state!=b.randomizer.rng.bit_generator.state
            or a.randomizer.index!=b.randomizer.index or a.queue.queue!=b.queue.queue
            or not np.array_equal(a.randomizer.bag,b.randomizer.bag)
            or (state[3] and state[3].bit_generator.state!=saved[3].bit_generator.state)):
            raise ValueError("Resume mismatch")
    info = state[2]
    cap = 10000 if seed<30050 else 1000
    if (len(tape)!=info["placed"] or len(tape)>cap or (not info["end_reason"] and len(tape)!=cap)
        or any(info[k]!=done[k] for k in ("score","lines")) or done["count"]!=len(tape)
        or done["seed"]!=seed or (info["end_reason"] or "cap")!=done["end"]):
        raise ValueError("Game totals")
    return done


def batch(path,stage,job):
    seeds = jobs(stage)[job]
    name = job[0]
    net,key = None,("H",0)
    if name!=H:
        model = load(PLAN)["models"][name]
        key = ("D",model["root"])
        if stage!="verify":
            import torch
            from .phase56_evaluation import Policy
            torch.set_num_threads(1)
            f = ROOT/model["file"]
            if digest(f)!=model["sha256"]:
                raise ValueError("Network hash mismatch")
            net = Policy(f)
    seen = path/"verified.json"
    checked = load(seen) if seen.exists() else {}
    pause = path/"pause.request"
    for i,seed in enumerate(seeds):
        d = folder(name,seed)
        if stage=="verify":
            if str(seed) not in checked:
                checked[str(seed)] = audit(name,seed)["digest"]
                save(seen,checked)
        elif not (d/"done.json").exists():
            d.mkdir(parents=True,exist_ok=True)
            files = chunks(d)
            with (path/"attempts.jsonl").open("a") as log:
                print(json.dumps(dict(seed=seed,from_lock=int(files[-1].stem) if files else 0)),file=log)
            result = play(d,key,seed,net,load(OUT/"pilot.json")["fast"],
                          cap=10000 if stage=="long" else 1000,initialize=start,pause_file=pause)
            if result.get("paused"):
                return dict(paused=True,placements=i)
            save(d/"done.json",result)
        save(path/"progress.json",dict(count=i+1,point=seed))
        if pause.exists():
            return dict(paused=True,placements=i+1)
    return dict(count=len(seeds))
