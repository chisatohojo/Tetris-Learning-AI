"""Read-only cross-check of completed Phase 5.7 panels and presentation pairs."""
from collections import defaultdict
import json

from .phase57 import OUT, M, POINTS, MAJOR, load, folder
from .phase5_catalog import csv_rows
from .replay import verify


def check_trace(sample, actions):
    i = sample["index"]
    actual = bytes.fromhex(sample["A"]["actions"])
    prefix = actions[i:i+500]
    if not actual.startswith(prefix) or actual[0] == bytes.fromhex(sample["B"]["actions"])[0]:
        raise ValueError("Invalid intervention pair")
    for label in "AB":
        data = sample[label]
        length = len(bytes.fromhex(data["actions"]))
        if [r["horizon"] for r in data["results"]] != [5,10,20,50,100,500]:
            raise ValueError("Wrong intervention horizons")
        for row in data["results"]:
            if row["pieces"] != min(length,row["horizon"]) or row["reach"] != (length >= row["horizon"]):
                raise ValueError("Incorrect follow-up")


def check_panel(rows, start, count, limit):
    if [r["seed"] for r in rows] != list(range(start,start+count)):
        raise ValueError("Incorrect assessment panel")
    for r in rows:
        if (not 0 < r["pieces"] <= limit or r["capped"]+r["top_out"] != 1
                or r["capped"] and r["pieces"] != limit):
            raise ValueError("Budget censoring mismatch")


def same_prefix(short, long):
    for s,l in zip(short[:50],long,strict=True):
        if s["seed"] != l["seed"] or s["pieces"] != min(l["pieces"],1000):
            raise ValueError("Different prefix")
        if l["pieces"] <= 1000 and any(s[k]!=l[k] for k in ("top_out","score","lines")):
            raise ValueError("Short and long episode disagree")


def validate(job):
    base = folder("validation",job)
    selection = load(base/"done.json")
    tables = defaultdict(dict)
    for point in POINTS:
        records = [load(base/f"{point}-{seed}.json") for seed in range(10000,10100)]
        short = [r["short"] for r in records]
        check_panel(short,10000,100,1000)
        tables["short"][point] = short
        if point in MAJOR:
            long = [r["extended"] for r in records[:50]]
            check_panel(long,10000,50,10000)
            same_prefix(short,long)
            tables["extended"][point] = long
        if point in (M,5*M):
            path = folder("branches",job)
            chosen = load(path/f"{point}.json")
            if len(chosen)>200 or len({r["digest"] for r in chosen})!=len(chosen):
                raise ValueError("Duplicate or excessive sample")
            for i,s in enumerate(chosen):
                game = records[s["seed"]-10000]
                sample = load(path/f"{point}-{i:03}.json")
                if s["index"] not in game["passes"] or sample["digest"] != s["digest"]:
                    raise ValueError("Sampling frame mismatch")
                check_trace(sample,bytes.fromhex(game["actions"]+game["follow"]))
    # Re-rank by integer totals on the complete equal-sized validation panels.
    for role in ("clearance","survival","long"):
        table = tables["extended" if role=="long" else "short"]
        first = ["lines","pieces"] if role=="clearance" else ["pieces","lines"]
        def key(p):
            return [sum(r[k] for r in table[p]) for k in [*first,"score"]] + [-p]
        if max(table,key=key)!=selection["choices"][role]:
            raise ValueError("Selection was not reproduced")
    if set(selection["points"]) != set(MAJOR)|set(selection["choices"].values()):
        raise ValueError("Unexpected formal models")
    return selection["points"]


def audit():
    from .phase57_analysis import panel_rows
    panels = 0
    for factor in "CD":
        for root in load(OUT/"manifest.json")["roots"]:
            job = (factor,root)
            for point in validate(job):
                short = list(panel_rows(job,point,"S"))
                long = list(panel_rows(job,point,"L"))
                check_panel([r for r,d in short],20000,200,1000)
                check_panel([r for r,d in long],20000,50,10000)
                same_prefix([r for r,d in short],[r for r,d in long])
                for (_,s),(_,l) in zip(short[:50],long,strict=True):
                    if s["frame"].tobytes()!=l["frame"][:1000].tobytes():
                        raise ValueError("Formal prefix board or action mismatch")
                panels += 1
    clips = csv_rows(OUT/"analysis/replay-index.csv")
    comparisons = defaultdict(dict)
    for clip in clips:
        with (OUT/clip["path"]).open(encoding="utf-8") as stream:
            verify(stream)
            if clip["label"]=="growth":
                continue
            stream.seek(0)
            rows = list(map(json.loads,stream))
        label,branch = clip["label"].split("-")
        i = int(clip["step"])
        comparisons[clip["factor"],clip["point"],label][branch] = (
            rows[i-1]["observation"],rows[i]["action"],sum(r.get("reward",0) for r in rows[i:i+100]))
    for (_,_,label),pair in comparisons.items():
        a,b = pair["A"],pair["B"]
        if a[0]!=b[0] or a[1]==b[1] or label!={1:"win",0:"close",-1:"loss"}[(a[2]>b[2])-(a[2]<b[2])]:
            raise ValueError("Representative pair mismatch")
    return dict(panels=panels,clips=len(clips),paired_clips=len(comparisons))


if __name__=="__main__":
    print(audit())
