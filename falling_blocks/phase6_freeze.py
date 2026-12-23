"""Inventory recorded seed fields without loading histories or starting a game."""
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from .phase517 import ROOT, ROOTS, load, OUT as OLD, save
from .phase512 import directory
from .env import ENV_VERSION, UPSTREAM_VERSION

DATA = ROOT/"artifacts"
OUT = DATA/"phase6"
PLAN = ROOT/"docs/phase6-manifest.json"
BASE = "c0efea5dc4b590e44087e2e054e0637c1131858c"
POINTS = (900000,1000000,1000000,1000000,900000)


def rows(path):
    """Read the material index without importing statistics or training modules."""
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def manifest():
    choices = load(OLD/"selection.json")
    saved = load(DATA/"phase513/manifest.json")["models"]
    models = {}
    for s,point in zip(ROOTS,POINTS,strict=True):
        if choices[f"A-{s}"]!=dict(point=point,eligible=True):
            raise ValueError("Selection changed")
        for p in sorted({point,1000000}):
            f = directory("training",("D",s)) / f"models/{p:07}.pt"
            h = digest(f)
            if p==1000000 and h!=saved[f"D_{s}"]:
                raise ValueError("Final weights changed")
            models[f"D{s}_{p}"] = dict(root=s,point=p,file=f.relative_to(ROOT).as_posix(),
                sha256=h,roles=[r for r,k in (("final",1000000),("selected",point)) if k==p])
    return dict(base=BASE,environment=ENV_VERSION,upstream=UPSTREAM_VERSION,mode="B",
        models=models,selection_sha256=digest(OLD/"selection.json"),
        nn=dict(source="512-D / 517-A",architecture="CNN-Binary",policy="P0",gamma=.995,
                reward=[1,11,41,91,161],tie="min representative id",td_steps=1),
        h_b3=dict(source="phase1-formal",coefficients=[-.510066,.760666,-.35663,-.184483],
                  policy_rng="default_rng(SeedSequence([143739,4,seed]).generate_state(1,uint64)[0])"),
        splits=dict(S=[30000,30199,1000],L=[30000,30049,10000]),score=[0,10,40,90,160],
        primary="final L mean game points100, environment then root",
        bootstrap=dict(seed=601,repeats=10000,level=.95,paired_axes=["environment","root"]),
        representatives=["median points100 per model L","max score L","first natural end per model L"],
        secondary=["pieces","reach1000","reach10000","top_out","score","lines","lines100",
                   "shares","contributions","height","center","holes","danger","hold","skip"],
        protocol_sha256=sha256((ROOT/"docs/phase6-protocol.md").read_text(encoding="utf8").encode()).hexdigest())


def scan():
    if (OUT/"prior.json").exists():
        raise FileExistsError("Keep the original pre-evaluation audit")
    fields = {"seed","env_seed","environment_seed","episode_seed","game_seed","env","environment"}
    pattern = re.compile(rb'"(?:'+b"|".join(x.encode() for x in sorted(fields))+rb')"\s*:\s*"?30[01]\d\d\b')
    value = re.compile(rb'\b30[01]\d\d\b')
    hits,counts = [],{}
    for base,_,files in os.walk(DATA):
        folder = Path(base)
        if OUT==folder or OUT in folder.parents:
            continue
        name = folder.relative_to(DATA).parts
        stat = counts.setdefault(name[0] if name else "root",dict(files=0,bytes=0,text=0,csv=0,headers=0))
        for file in files:
            f = folder/file
            stat["files"]+=1
            stat["bytes"]+=f.stat().st_size
            if re.fullmatch(r"30[01]\d\d\.(trace|json)",file):
                hits.append(str(f.relative_to(DATA)))
            if f.suffix in (".json",".jsonl") or file.endswith(".jsonl.gz"):
                with (gzip.open if file.endswith(".gz") else open)(f,"rb") as stream:
                    if file.endswith(".gz"):
                        stat["headers"]+=1
                        match = pattern.search(stream.readline())
                    else:
                        stat["text"]+=1
                        prev = b""
                        while True:
                            b = stream.read(2**20)
                            match = pattern.search(prev+b)
                            if not b or match:
                                break
                            prev = b[-128:]
                    if match:
                        hits.append([f.relative_to(DATA).as_posix(),match.group().decode()])
            elif f.suffix==".csv":
                with f.open("rb") as stream:
                    head = stream.readline().decode("utf-8-sig").strip().split(",")
                    idx = [j for j,x in enumerate(head) if x in fields]
                    if idx:
                        stat["csv"]+=1
                        for line in stream:
                            if not value.search(line):
                                continue
                            row = next(csv.reader([line.decode()]))
                            if any(i<len(row) and value.fullmatch(row[i].encode()) for i in idx):
                                hits.append(f.relative_to(DATA).as_posix())
                                break
    save(OUT/"prior.json",dict(counts=counts,hits=hits))
    print(len(counts),sum(s["bytes"] for s in counts.values()),len(hits),hits[:5])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    scan()
