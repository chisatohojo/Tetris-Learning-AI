"""Freeze the distinct intervention states before any follow-up."""
from itertools import zip_longest

from .phase515 import ROOTS,OUT,jobs,directory,load,frozen


def assign():
    seen = set()
    plans = {f"{job[0]}-{job[1]}":[] for job in jobs()}
    counts = []
    for kind in "EDABC":
        for root in ROOTS:
            group = [j for j in jobs() if j[0]==f"D_{root}"]
            pools = [load(directory("pool",job)/"done.json")[kind] for job in group]
            n = 0
            for rows in zip_longest(*pools):
                for job,item in zip(group,rows):
                    if n<100 and item and item["digest"] not in seen:
                        plans[f"{job[0]}-{job[1]}"].append(item)
                        seen.add(item["digest"])
                        n += 1
            counts.append(dict(root=root,kind=kind,n=n))
    return frozen(OUT/"assignment.json",dict(plans=plans,counts=counts))
