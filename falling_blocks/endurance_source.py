"""Read-only Phase 5.14 replay. No model imports for prediction or policy calls."""
from hashlib import sha256
from time import perf_counter
import re

import numpy as np

from .atomic import replace
from .baselines import simulate
from .film_run import read, store
from .film_source import MODELS, DATA
from .phase513_play import chunks, read as checkpoint, prefix
from .phase514 import source, directory, OUT as ARCHIVE
from .phase514_replay import check_base, restore, tape, compare
from .phase6_materials import model

OUT = DATA/"phase85"
DEFAULT = DATA.parent/"configs/phase85.json"
FPS = 60
THEMES = {**MODELS, 454643389: ("トリプルちゃん", "#C399FF"),
          981238613: ("テトラちゃん", "#61DDFB")}
ROW = np.dtype([("board","u1",(20,10)), ("queue","u1",6), ("action","u1"),
                ("cells","u1",(4,2)), ("piece","u1"), ("clear","u1"),
                ("score","i4"), ("lines","i4"), ("counts","i4",4), ("peak","u1")])


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def validate(c):
    if (any(type(c[k]) is not int or c[k]<1 for k in (
            "start","end","locks_per_second","segment_locks","intro_seconds","outro_seconds"))
            or not c["start"]<=c["end"]<=1_000_000
            or FPS%c["locks_per_second"] or FPS//c["locks_per_second"]<6
            or c["seed"] not in range(20000,20005) or not c["films"]
            or not all(0<=c[k]<=1 for k in ("music","effects"))):
        raise ValueError("Invalid range, speed, seed or mix")
    for slug, ids in c["films"].items():
        if (not re.fullmatch("[a-z0-9-]+",slug) or len(ids) not in (1,2,5)
                or len(set(ids))!=len(ids) or set(ids)-THEMES.keys()):
            raise ValueError("Use one, two or five distinct archived CNN-Binary roots")
    return c


def visible(obs):
    return [int(obs["hold"].max()),int(obs["current"]),*map(int,obs["next"])]


def check_queue(old, new, swap, piece):
    held, current, *upcoming = old
    expected = (held or upcoming[0]) if swap else current
    remaining = upcoming[int(swap and not held):]
    if (piece!=expected or new[0]!=(current if swap else held)
            or new[1:1+len(remaining)]!=remaining):
        raise ValueError("HOLD/NEXT mismatch")


def ledger(folder,root):
    return folder/"cache"/f"{root}.npy"


def audit(folder,c,root,tick=lambda n:None):
    started = perf_counter()
    seed = c["seed"]
    job = f"D_{root}",seed
    base = check_base(job)
    manifest = read(ARCHIVE/"manifest.json")
    weights = digest(model(root))
    actions = tape(job)
    done = read(directory("games",job)/"done.json")
    verified = read(directory("verify",job)/"done.json")
    if (base not in manifest["initial"] or manifest["models"][job[0]]!=weights
            or done["digest"]!=verified["digest"] or len(actions)!=1_000_000
            or (done["method"],done["root"],done["seed"])!=("D",root,seed)):
        raise ValueError("Archive identity")
    path = ledger(folder,root)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".part")
    end = c["end"]
    output = np.lib.format.open_memmap(temp,mode="w+",dtype=ROW,shape=(end+1,))
    env,obs,info,rng = restore(job,0)
    output[0]["queue"] = visible(obs)
    counts = np.zeros(4,dtype=int)
    peak = score = lines = i = checked = 0
    first = []
    for file in chunks(directory("games",job),source(job)):
        rows,saved = checkpoint(file)
        if i+len(rows)!=int(file.stem) or rows["frame"][:,0].tobytes()!=actions[i:i+len(rows)]:
            raise ValueError("Action ledger mismatch")
        if i<10000:
            first.append(rows[:10000-i])
        for r in rows:
            i += 1
            a = actions[i-1]
            if not info["action_mask"][a] or int(obs["current"])!=r["current"]:
                raise ValueError(f"Illegal or wrong current at {i}")
            before = visible(obs)
            drop = simulate(obs,np.array([a]))
            y,x = drop.rows[0],drop.columns[0]
            piece = int(drop.pieces[0])
            board = obs["board"].copy()
            board[y,x] = piece
            board = board[~drop.full[0]]
            n = 20-len(board)
            if n:
                counts[n-1] += 1
            lines += n
            score += 10*n*n
            obs,reward,over,cut,info = env.step(a)
            check_queue(before,visible(obs),a>=40,piece)
            if (over or cut or r["end"] or info["placed"]!=i or reward!=10*n*n
                    or score!=info["score"] or lines!=info["lines"] or n!=info["lines_cleared"]
                    or piece!=r["piece"] or n!=r["frame"][2] or x.min()!=r["frame"][1]
                    or not np.array_equal(obs["board"][n:],board) or obs["board"][:n].any()
                    or np.packbits(obs["board"]!=0).tobytes()!=r["frame"][3:].tobytes()):
                raise ValueError(f"Replay mismatch {i}")
            peak = max(peak,20-int(np.argmax(obs["board"].any(axis=1))) if obs["board"].any() else 0)
            if i<=end:
                output[i] = (obs["board"],visible(obs),a,np.column_stack((y,x)),piece,
                             n,score,lines,counts,peak)
            if i%250==0:
                tick(min(i,end))
        compare((env,obs,info,rng),saved)
        checked += 1
        if i>=end:
            break
    if i<end:
        raise ValueError("Incomplete history")
    if i>=10000:
        prefix(("D",root),seed,np.concatenate(first))
    last = output[end]
    result = dict(root=root,seed=seed,model_sha256=weights,actions_sha256=done["digest"],
                  checked_locks=i,checkpoints=checked,p0_prefix=i>=10000,
                  hold_and_next=i,swaps=int(np.count_nonzero(output["action"]>=40)),
                  score=int(last["score"]),lines=int(last["lines"]),counts=last["counts"].tolist(),
                  peak=int(last["peak"]),efficiency=100*int(last["score"])/end)
    del last,output
    replace(temp,path)
    result.update(ledger_sha256=digest(path),seconds=perf_counter()-started)
    store(path.with_suffix(".json"),result)
    return result
