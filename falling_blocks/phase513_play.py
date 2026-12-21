"""Compact lock records and restartable Type B games. Never pass engine state to inference."""
import csv
from hashlib import sha256
import pickle
import zlib

import numpy as np

from . import phase512
from .afterstate import options
from .atomic import replace
from .baselines import simulate, candidate_values
from .env import FallingBlocks, Settings
from .evaluation import jobs_for
from .phase513 import ROOT, CAP, M, directory, load, save, unpack

BLOCK = 1000
TRACE = np.dtype([("frame","u1",28),("current","u1"),("piece","u1"),("count","u1"),
                  ("possible","u1"),("value","f8"),("gap","f8"),("alt","i2"),
                  ("ties","u1"),("end","?")])


def policy(key):
    if key[0]=="H":
        return None
    from .phase510_play import model
    return model(key,M,phase512)


def initial(key,seed):
    env = FallingBlocks(Settings("B"))
    obs,info = env.reset(seed=seed)
    rng = None
    if key[0]=="H":
        old = load(ROOT/"artifacts/phase1-formal/protocol.json")
        if seed>=20000:
            r = next(j.policy_seed for j in jobs_for(old,"L","H-B3") if j.seed==seed)
        else:
            r = int(np.random.SeedSequence([old["policy_seed_root"],4,seed]).generate_state(1,dtype=np.uint64)[0])
        rng = np.random.default_rng(r)
    return env,obs,info,rng


def select(net,obs,mask,rng,fast=False):
    if net is not None:
        c = options(obs,mask,vectorized=fast)
        q = net.score(c)[-1]
        j = int(q.argmax())
        lines = c.lines
        ties = 0
    else:
        c = simulate(obs,np.flatnonzero(mask))
        values = candidate_values("H-B3",c)
        tied = np.flatnonzero(values==values.max())
        j = int(rng.choice(tied))
        ties = len(tied)
        q,lines = values/1e6,c.lines
    return c,j,q,lines,ties


def alternative(c,j,q,lines):
    if not lines[j] and lines.max():
        pool = np.flatnonzero(lines==lines.max())
    else:
        pool = np.flatnonzero(np.arange(len(q))!=j)
        if not hasattr(c,"boards"):
            # H-B3 includes symmetric IDs. Exclude the same post-clear result.
            def identity(i):
                return (c.actions[i]>=40,int(lines[i]),c.occupied[i,~c.full[i]].tobytes())
            same = identity(j)
            pool = np.asarray([i for i in pool if identity(i)!=same],int)
    return int(pool[q[pool].argmax()]) if len(pool) else None


def advance(state,net,fast=False):
    env,obs,info,rng = state
    c,j,q,lines,ties = select(net,obs,info["action_mask"],rng,fast)
    action = int(c.actions[j])
    nxt,reward,end,cut,info = env.step(action)
    if cut or info["placed_delta"]!=1 or info["lines_cleared"]!=lines[j] or reward!=10*lines[j]**2:
        raise ValueError("Inconsistent lock")
    return (env,nxt,info,rng),(c,j,q,lines,ties,int(obs["current"]))


def record(r,state,detail):
    env,nxt,info,_ = state
    c,j,q,lines,ties,current = detail
    r["frame"][:3] = c.actions[j],env.engine.last_lock_column,lines[j]
    r["frame"][3:] = np.packbits(nxt["board"]!=0)
    r["piece"],r["current"],r["count"],r["ties"] = c.pieces[j],current,len(q),ties
    r["possible"],r["value"],r["end"] = lines.max(),q[j],bool(info["end_reason"])
    runner = np.argsort(-q,kind="stable")
    runner = runner[runner!=j]
    r["alt"] = c.actions[runner[0]] if len(runner) else -1
    r["gap"] = q[j]-q[runner[0]] if len(runner) else 0.


def publish(file,data):
    temp = file.with_suffix(".tmp")
    temp.write_bytes(data)
    replace(temp,file)


def pack(rows,state):
    return zlib.compress(pickle.dumps((rows,state),protocol=5),1)


def chunks(path,source=None):
    """Sort by cumulative lock count, including the first seven-digit checkpoint."""
    files = sorted(path.glob("*.block"),key=lambda f:int(f.stem))
    if source is not None:
        base = chunks(source)
        if not base or (files and int(files[0].stem)<=int(base[-1].stem)):
            raise ValueError("Missing or overlapping prefix")
        files = base+files
    return files


def read(file):
    # Internal trusted checkpoints only, never downloaded models.
    return pickle.loads(zlib.decompress(file.read_bytes()))


def history(path,source=None):
    return np.concatenate([read(f)[0] for f in chunks(path,source)])


def identity(obs,info):
    return tuple(np.asarray(obs[k]).tobytes() for k in sorted(obs)) + (
        info["action_mask"].tobytes(),info["placed"],info["score"],info["lines"],info["end_reason"])


def snapshot(path,state):
    info = state[2]
    save(path/"progress.json",dict(count=info["placed"],point=info["placed"],
          score=info["score"],lines=info["lines"]))


def play(path,key,seed,net,fast,cap=CAP,source=None,*,initialize=initial,pause_file=None):
    files = chunks(path,source)
    state = read(files[-1])[1] if files else initialize(key,seed)
    if files and state[2]["placed"]!=int(files[-1].stem):
        raise ValueError("Checkpoint offset mismatch")
    while state[2]["placed"]<cap and not state[2]["end_reason"]:
        start = state[2]["placed"]
        data = np.empty(min(BLOCK-start%BLOCK,cap-start),TRACE)
        pause = False
        for i,r in enumerate(data):
            state,detail = advance(state,net,fast)
            record(r,state,detail)
            if state[2]["end_reason"]:
                break
            if i%128==0 and (pause_file or path/"pause.request").exists():
                pause = True
                break
        n = state[2]["placed"]
        publish(path/f"{n:06}.block",pack(data[:i+1].copy(),state))
        snapshot(path,state)
        if pause and n<cap:
            return dict(paused=True,placements=n)
    info = state[2]
    actions = b"".join(read(f)[0]["frame"][:,0].tobytes() for f in chunks(path,source))
    if len(actions)!=info["placed"] or not (len(actions)==cap or info["end_reason"]=="top_out"):
        raise ValueError("Incomplete game")
    if source is not None and not actions.startswith((source/"actions.bin").read_bytes()):
        raise ValueError("Action prefix changed")
    publish(path/"actions.bin",actions)
    return dict(count=len(actions),score=info["score"],lines=info["lines"],end=info["end_reason"] or "cap",
                digest=sha256(actions).hexdigest(),seed=seed,method=key[0],root=key[1])


def prefix(key,seed,trace):
    data = trace[:10000]
    if key[0]=="H":
        with (ROOT/"artifacts/phase1-formal/episodes.csv").open(encoding="utf8") as f:
            row = next(r for r in csv.DictReader(f) if r["condition"]=="L" and
                       r["policy"]=="H-B3" and int(r["seed"])==seed)
        folder = ROOT/"artifacts/phase5/panels/H-B3-0-0"
        rows = load(folder/"L.json")["rows"]
        i = seed-20000
        start = sum(r["pieces"] for r in rows[:i])
        if rows[i]["seed"]!=seed:
            raise ValueError("Reference H-B3 seed")
        with np.load(folder/"L.npz") as archive:
            sl = slice(start,start+len(data))
            np.testing.assert_array_equal(archive["boards"][sl],data["frame"])
            actions = archive["actions"][sl].tobytes()
    else:
        path = phase512.directory("formal",(key[0]+"_1000000_P0",key[1]))
        row = load(path/f"{seed}.json")[-1]
        if row["split"]!="L" or row["seed"]!=seed:
            raise ValueError("Wrong L panel")
        actions = bytes.fromhex(row["actions"])
    lines = data["frame"][:,2].astype(int)
    expected = [int(row[k]) for k in ("pieces","score","lines","top_out")]
    if (actions!=data["frame"][:,0].tobytes() or
            expected!=[len(data),10*(lines**2).sum(),lines.sum(),int(data[-1]["end"])]):
        raise ValueError(f"Historical prefix mismatch {key} {seed}")
    return len(data)


def replay_steps(state,rows):
    env,obs,info,rng = state
    for r in rows:
        action,column,lines = r["frame"][:3]
        if rng is not None:
            rng.choice(int(r["ties"]))
        obs,reward,end,cut,info = env.step(int(action))
        if (cut or end!=r["end"] or info["lines_cleared"]!=lines or reward!=10*int(lines)**2
                or column!=env.engine.last_lock_column or np.packbits(obs["board"]!=0).tobytes()!=r["frame"][3:].tobytes()):
            raise ValueError(f"Replay divergence {info['placed']}")
    return env,obs,info,rng


def seek(path,key,seed,n,source=None):
    files = chunks(path,source)
    prior = [f for f in files if int(f.stem)<=n]
    state = read(prior[-1])[1] if prior else initial(key,seed)
    delta = n-state[2]["placed"]
    if delta:
        data,_ = read(files[len(prior)])
        state = replay_steps(state,data[:delta])
    if state[2]["placed"]!=n:
        raise ValueError("Seek outside recording")
    return state


def audit(path,job):
    key,seed = unpack(job)
    src = directory("games",job)
    done = load(src/"done.json")
    actions = (src/"actions.bin").read_bytes()
    if sha256(actions).hexdigest()!=done["digest"]:
        raise ValueError("Changed action file")
    state = initial(key,seed)
    files = chunks(src)
    checked = 0
    for f in files:
        data,stored = read(f)
        n = int(f.stem)
        if n<=state[2]["placed"] or data["frame"][:,0].tobytes()!=actions[state[2]["placed"]:n]:
            raise ValueError("Replay gap")
        state = replay_steps(state,data)
        if (identity(*state[1:3])!=identity(*stored[1:3]) or
                (state[3] and state[3].bit_generator.state!=stored[3].bit_generator.state)):
            raise ValueError("Recovery mismatch")
        a,b = state[0].engine,stored[0].engine
        if (a.randomizer.rng.bit_generator.state!=b.randomizer.rng.bit_generator.state
                or a.randomizer.index!=b.randomizer.index or a.queue.queue!=b.queue.queue
                or not np.array_equal(a.randomizer.bag,b.randomizer.bag)):
            raise ValueError("Future stream diverged")
        checked += 1
        if n%5000==0:
            snapshot(path,state)
        if (path/"pause.request").exists():
            return dict(paused=True,placements=n)
    if (len(actions)!=done["count"] or n!=len(actions) or state[2]["score"]!=done["score"]
            or state[2]["lines"]!=done["lines"] or (state[2]["end_reason"] or "cap")!=done["end"]):
        raise ValueError("Game totals")
    return dict(count=n,checked=checked,prefix=prefix(key,seed,history(src)))
