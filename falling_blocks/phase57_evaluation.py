"""Single-game CPU inference, validation-only choice and shared S/L prefixes."""

from .phase57 import M, MAJOR, POINTS, OUT, OLD, folder, location, load, save

import numpy as np
import torch

from .afterstate import options
from .atomic import replace
from .env import FallingBlocks, Settings
from .phase56_evaluation import Policy
from .phase5_behavior import geometry, FEATURES, events

# One row per lock, never the full candidate set.
LOCK = np.dtype([("frame","u1",28), ("possible","?"), ("q","<f4"), ("v","<f4")])


def model(job, point):
    torch.set_num_threads(1)
    return Policy(location(OUT,*job)/f"models/{point:07}.pt")


def decision(policy, obs, mask):
    moves = options(obs, mask)
    r, value, future, q = policy.score(moves)
    # options returns strictly ascending representative IDs.
    return moves, int(q.argmax()), q, value, future


def episode(policy, seed, cap, prefix=None):
    if not 10000 <= seed <= 10099 and not 20000 <= seed <= 20199:
        raise ValueError("Not a benchmark or validation seed")
    env = FallingBlocks(Settings("B"))
    obs, info = env.reset(seed=seed)
    result = np.empty(cap, dtype=LOCK)
    for i in range(cap):
        if prefix is not None and i < len(prefix):
            result[i] = prefix[i]
            action = int(result["frame"][i,0])
        else:
            c, idx, q, value, _ = decision(policy, obs, info["action_mask"])
            action = int(c.actions[idx])
            result["q"][i] = q[idx]
            result["v"][i] = value[idx]
            result["possible"][i] = c.codes.any()
        obs, _, term, _, info = env.step(action)
        row = result["frame"][i]
        row[:3] = action, env.engine.last_lock_column, info["lines_cleared"]
        row[3:] = np.packbits(obs["board"] != 0)
        if term:
            break
    if prefix is not None:
        np.testing.assert_array_equal(result[:len(prefix)], prefix)
    return result[:i+1], term


def basics(data, terminal, seed):
    clears = data["frame"][:,2].astype(int)
    return dict(seed=seed, score=int(10*clears.dot(clears)), lines=int(clears.sum()),
                pieces=len(data), top_out=int(terminal), capped=int(not terminal),
                q=float(data["q"].mean()), v=float(data["v"].mean()))


def summarize(records):
    return {key:float(np.mean([r[key] for r in records])) for key in
            ("score","lines","pieces","top_out","capped","q","v")}


def rank(rows, long=False):
    expected = MAJOR if long else POINTS
    if sorted(r["point"] for r in rows) != expected or any(
            r["panel"] != ("extended" if long else "short") for r in rows):
        raise ValueError("Incomplete or wrong validation set")
    def top(x,y):
        return max(rows,key=lambda r:(r[x],r[y],r["score"],-r["point"]))["point"]
    if long:
        return {"long":top("pieces","lines")}
    return {"clearance":top("lines","pieces"), "survival":top("pieces","lines")}


def summarize_game(data, terminal, seed):
    frame = data["frame"]
    row = basics(data,terminal,seed)
    mask = data["possible"]
    clears = frame[:,2]
    index = np.flatnonzero(mask & (clears == 0))
    cumulative = clears.cumsum()
    later = cumulative[np.minimum(index+5,len(data)-1)]-cumulative[index]
    features = geometry(frame)
    hold = frame[:,0] >= 40
    row.update(events(frame), holds=int(hold.sum()), hold_rate=float(hold.mean()),
               possible=int(mask.sum()), skips=len(index), next5=int(later.sum()),
               next5_any=int((later>0).sum()), **dict(zip(FEATURES,features.mean(0).tolist())),
               **{f"clears_{n}":int((clears==n).sum()) for n in range(1,5)})
    return row


def snapshot(path, count, point, rows):
    save(path/"progress.json", dict(count=count,point=point,
         mean_lines=float(np.mean([r["lines"] for r in rows])),
         mean_pieces=float(np.mean([r["pieces"] for r in rows])),
         best_lines=max(r["lines"] for r in rows), best_pieces=max(r["pieces"] for r in rows)))


def check_old(row, expected):
    if any(row[k] != expected[k] for k in ("score","lines","pieces","seed")) or (
            row["top_out"] != (expected["end_reason"]=="top_out")):
        raise ValueError("Original panel mismatch")


def validation(path, job):
    summary = []
    count = 0
    original = load(location(OLD,*job)/"evaluation/validation-1000000.json")
    for point in POINTS:
        policy = model(job,point)
        games, extended, traces = [], [], []
        for i in range(100):
            seed = 10000+i
            long = point in MAJOR and i<50
            file = path/f"{point}-{seed}.json"
            if file.exists():
                item = load(file)
            else:
                data, terminal = episode(policy, seed, 10000 if long else 1000)
                short = data[:1000]
                row = basics(short, terminal and len(data)<=1000,seed)
                if point == M:
                    # Restore the missing actions needed for the paired intervention.
                    check_old(row,original[i])
                item = dict(short=row)
                if long:
                    item["extended"] = basics(data,terminal,seed)
                if point in (M,5*M):
                    item["actions"] = short["frame"][:,0].tobytes().hex()
                    item["passes"] = np.flatnonzero(short["possible"] & (short["frame"][:,2]==0)).tolist()
                    item["follow"] = data["frame"][1000:1500,0].tobytes().hex()
                save(file,item)
            if item["short"]["seed"] != seed or long and item["extended"]["seed"] != seed:
                raise ValueError("Invalid validation seed")
            games.append(item["short"])
            if long:
                extended.append(item["extended"])
            count += 1+int(long)
            if i%5==0 or i==99:
                snapshot(path,count,point,games)
            if (path/"pause.request").exists():
                return dict(paused=True,placements=count)
        summary.append(dict(panel="short",point=point,**summarize(games)))
        if extended:
            summary.append(dict(panel="extended",point=point,**summarize(extended)))
    choices = rank([r for r in summary if r["panel"]=="short"])
    choices.update(rank([r for r in summary if r["panel"]=="extended"],True))
    return dict(rows=summary,choices=choices,points=sorted(set(MAJOR)|set(choices.values())))


def batches(path, point):
    for file in sorted(path.glob(f"{point}-*.npz")):
        with np.load(file) as data:
            for k in data.files:
                yield int(k), data[k]


def legacy(job, split):
    base = OLD/"panels"/f"{job[0]}-{job[1]}-{M}"
    rows = load(base/f"{split}.json")["rows"]
    with np.load(base/f"{split}.npz") as src:
        boards, decisions = src["boards"],src["decisions"]
    data = np.empty(len(boards),LOCK)
    data["frame"] = boards
    data["possible"] = decisions["max_score"]>0
    data["q"] = decisions["reward"]+decisions["future"]
    # Phase 5.6 stored discounted continuation (terminal contribution zero).
    data["v"] = decisions["future"]/.995
    start = 0
    for row in rows:
        end = start+row["pieces"]
        yield row, data[start:end]
        start = end


def evaluate(path,job,stage):
    if stage=="validation":
        return validation(path,job)
    points = load(folder("validation",job)/"done.json")["points"]
    n,cap = (200,1000) if stage=="S" else (50,10000)
    count = 0
    for point in points:
        if point==M:
            # Formal panel remains read-only in the Phase 5.6 archive.
            count += n
            continue
        policy = model(job,point)
        rows = []
        if stage=="L":
            short = folder("S",job)
            prior = load(short/f"{point}.json")[:50]
            prefixes = dict((s,d) for s,d in batches(short,point) if s<20050)
        for begin in range(0,n,5):
            base = path/f"{point}-{begin:03}"
            file = base.with_suffix(".json")
            if not file.exists():
                chunk, traces = [], {}
                for idx in range(begin,begin+5):
                    seed = 20000+idx
                    if stage=="L" and prior[idx]["top_out"]:
                        data, terminal = prefixes[seed], True
                    else:
                        data, terminal = episode(policy,seed,cap,prefixes[seed] if stage=="L" else None)
                    row = summarize_game(data,terminal,seed)
                    if row["capped"] and row["pieces"]!=cap:
                        raise ValueError("Truncated before panel limit")
                    chunk.append(row)
                    traces[str(seed)] = data
                temp = file.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream,**traces)
                replace(temp, file.with_suffix(".npz"))
                save(file,chunk)
            rows.extend(load(file))
            count += 5
            snapshot(path,count,point,rows)
            if (path/"pause.request").exists():
                return dict(paused=True,placements=count)
        if [r["seed"] for r in rows]!=list(range(20000,20000+n)):
            raise ValueError("Wrong panel")
        save(path/f"{point}.json",rows)
    return dict(points=points,count=count)
