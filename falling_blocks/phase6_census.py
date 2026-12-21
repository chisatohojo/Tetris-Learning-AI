"""Count saved game replays once per mode, environment seed and complete action tape."""
from hashlib import sha256
import gzip
import json
import os
import re
from .phase6_freeze import DATA, OUT, save, load


def inventory(base):
    seen = set()
    count = 0
    for name,_,files in os.walk(base):
        for file in files:
            if not file.endswith((".jsonl",".jsonl.gz")):
                continue
            path = os.path.join(name,file)
            with (gzip.open if file.endswith(".gz") else open)(path,"rb") as fp:
                first = fp.readline()
                if not first.startswith(b'{"kind":"episode"'):
                    continue
                header = json.loads(first)
                h = sha256()
                line = b""
                for line in fp:
                    if line.startswith(b'{"kind":"transition"'):
                        h.update(bytes([int(re.search(rb'"action":(\d+)',line)[1])]))
                if not line.startswith(b'{"kind":"end"'):
                    raise ValueError(file)
                seen.add((header["settings"]["mode"],header["seed"],h.hexdigest()))
                count+=1
    return dict(files=count,unique=len(seen),keys=sorted(seen))


if __name__=="__main__":
    out = OUT/"archive-replays.json"
    data = load(out) if out.exists() else {}
    for folder in sorted(DATA.glob("phase*")):
        if folder==OUT or "pilot" in folder.name or folder.name in data:
            continue
        data[folder.name] = inventory(folder)
        save(out,data)
    print(sum(r["files"] for r in data.values()),len({tuple(k) for r in data.values() for k in r["keys"]}))
