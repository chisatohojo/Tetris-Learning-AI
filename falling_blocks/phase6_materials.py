"""Reconstruct and verify curated examples from trusted local archives. No inference."""
import argparse
import gzip
import json
import numpy as np
from .experiment import write_csv
from .replay import verify
from .phase6_freeze import OUT, DATA, PLAN, load, digest, rows
from .phase514_replay import restore, frames, tape
from .phase513_play import chunks, read


def relative(f):
    return f.relative_to(DATA).as_posix()


def model(root,method="D",point=1000000):
    return DATA/f"phase512/training/{method}-{root}/models/{point:07}.pt"


def stream(f):
    return (gzip.open if f.suffix==".gz" else open)(f,"rt",encoding="utf8")


def entry(label,file,models=(),seed=None,step=1,kind="log",length=1):
    if kind=="log":
        with stream(file) as fp:
            seed = json.loads(fp.readline())["seed"]
    return dict(id=label,kind=kind,file=relative(file),sha256=digest(file),
                models=";".join(map(relative,models)),hashes=";".join(map(digest,models)),
                seed=seed,step=step,length=length,command=f"python -m falling_blocks.phase6_materials {label}")


def catalog(independent=True):
    for r in rows(DATA/"phase5/analysis/replays.csv"):
        if r["method"] in ("R-A","R-B","H-B2","H-B3") or (r["method"] in
            ("DQN","DQN-dedup","GA-A","NEAT-C") and r["root"]=="726215" and
            r["role"]=="fixed" and r["budget"]=="1000000"):
            yield entry(r["method"],DATA/"phase5"/r["replay"],[DATA/r["model"]] if r["model"] else [])
    dqn = DATA/"phase2-formal/DQN-C"
    for point in (0,100000,700000):
        file = next((dqn/f"validation20/{point:07}").glob("median*.jsonl"))
        yield entry(f"DQN-{point}",file,[dqn/f"models/{point:07}.pt"])
    yield entry("first",DATA/"phase23-26/short/B/seed-726215/events/first_clear.jsonl",
                [DATA/"phase23-26/short/B/seed-726215/models/0000000.pt"])
    for p in (0,500000,1000000):
        f = DATA/"phase56/runs/D/seed-726215"
        yield entry(f"AS-{p}",f/f"evaluation/replays/D-726215-{p}-growth.jsonl",
                    [f/f"models/{p:07}.pt"])
        yield entry(f"CNN-{p}",DATA/f"phase512/analysis/replays/D-726215-{p}-growth.jsonl",[model(726215,point=p)])
    for label in ("split","prepared-triple","improved"):
        file = DATA/f"phase516/analysis/examples/{label}.json"
        data = load(file)
        roots = sorted({data["source"],*(b["receiver"] for b in data["branches"])})
        yield entry(label,file,[model(s) for s in roots],data["seed"],data["step"],"relay",data["horizon"])
    folder = DATA/"phase513/games/D_981238613-20000"
    n = 0
    for f in chunks(folder):
        trace,_ = read(f)
        hit = np.flatnonzero(trace["frame"][:,2]==4)
        if len(hit):
            n += int(hit[0])+1
            break
        n += len(trace)
    else:
        raise ValueError("Missing four-line example")
    for label,m,s,seed,i,k in (("tetra","D",981238613,20000,n-10,11),
                              ("million","D",454643389,20000,999981,20),
                              ("failure","B",726215,20000,30939,20),
                              ("recovery","B",454643389,20003,41405,67)):
        job = f"{m}_{s}",seed
        file = DATA/f"phase514/games/{job[0]}-{seed}/actions.bin"
        if not file.exists():
            file = DATA/f"phase513/games/{job[0]}-{seed}/actions.bin"
        yield entry(label,file,[model(s,m)],seed,i,"history",k)
    if independent:
        for r in rows(OUT/"analysis/examples.csv"):
            if r["file"]:
                x = load(PLAN)["models"].get(r["model"])
                yield entry(r["model"]+"-"+r["case"],OUT/"analysis"/r["file"],[DATA.parent/x["file"]] if x else [])


def replay(r):
    f = DATA/r["file"]
    if digest(f)!=r["sha256"] or (r["models"] and
            ";".join(digest(DATA/x) for x in r["models"].split(";"))!=r["hashes"]):
        raise ValueError("Archive changed")
    step,n,seed = map(int,(r["step"],r["length"],r["seed"]))
    if r["kind"]=="log":
        with stream(f) as fp:
            verify(fp)
        with stream(f) as fp:
            for event in map(json.loads,fp):
                if event["kind"]=="transition":
                    yield event
    elif r["kind"]=="history":
        job = f.parent.name.split("-")[0],seed
        if f.read_bytes()!=tape(job):
            raise ValueError("Wrong action file")
        events = list(frames(job,step,n))
        if len(events)!=n or (r["id"]=="failure" and not events[-1]["top_out"]):
            raise ValueError("Wrong window")
        if r["id"]=="tetra" and events[-1]["lines"]-events[-2]["lines"]!=4:
            raise ValueError("Not a four-line event")
        yield from events
    else:
        data = load(f)
        if r["id"]=="split" and len({b["actions"][0] for b in data["branches"]})!=5:
            raise ValueError("Not five distinct decisions")
        for b in data["branches"]:
            env,obs,info,_ = restore((f'D_{data["source"]}',seed),step-1)
            if any(not np.array_equal(obs[k],v) for k,v in data["state"].items()):
                raise ValueError("Different handover board")
            total = 0
            for i,act in enumerate(b["actions"][:n]):
                obs,score,_,_,info = env.step(int(act))
                total += score
                if info["lines_cleared"]!=b["lines"][i]:
                    raise ValueError("Different clear")
                yield dict(receiver=b["receiver"],step=step+i,action=act,board=obs["board"].tolist(),score=total)
            if total!=b["points"] or not np.array_equal(obs["board"],b["board"]):
                raise ValueError("Different branch")


def build(path,independent=True):
    records = list(catalog(independent))
    if len({r["id"] for r in records})!=len(records):
        raise ValueError("Duplicate label")
    for r in records:
        r["frames"] = sum(1 for _ in replay(r))
        if r["kind"]=="log":
            r["length"] = r["frames"]
    write_csv(path/"materials.csv",records)
    return len(records)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    args = parser.parse_args()
    record = next(r for r in rows(OUT/"season/materials.csv") if r["id"]==args.label)
    for frame in replay(record):
        print(json.dumps(frame,ensure_ascii=False))
