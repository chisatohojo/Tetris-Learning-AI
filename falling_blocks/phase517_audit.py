"""Post-hoc identity audit. Examine stored values only, no optimization or new rollouts."""
import json
import sys

import numpy as np

from .phase517 import CPU,ROOTS,M,OUT,directory,configuration,load,run_lock
from .q_rewards import RECORD
from .experiment import write_csv
from .phase513_play import read


def compare_errors(reference,changed):
    # Stored errors are target minus prediction. For Smooth L1 (beta=1),
    # d loss / d prediction before mean reduction is minus this clipped value.
    diff = changed!=reference
    a,b = reference[diff],changed[diff]
    return dict(samples=reference.size,changed=int(diff.sum()),
                min_original=float(a.min()) if len(a) else None,
                min_increase=float((b-a).min()) if len(a) else None,
                max_increase=float((b-a).max()) if len(a) else None,
                saturated=int(((a>=1)&(b>=1)).sum()),
                derivative_changes=int((np.clip(a,-1,1)!=np.clip(b,-1,1)).sum()))


def audit(m,s):
    import torch
    def model_file(k,p):
        f = directory("training",k)/f"models/{p:07}.pt"
        data = torch.load(f,map_location="cpu",weights_only=True)
        if data["placements"]!=p or data["metadata"]["config"]!=configuration(k):
            raise ValueError("Different model metadata")
        return data["online"]
    ref,test = ("A",s),(m,s)
    paths = [directory("training",k) for k in (ref,test)]
    weights = []
    validation = 0
    from .phase517_play import validation_file,trace_path
    for p in configuration(ref)["checkpoints"]:
        a,b = [model_file(k,p) for k in (ref,test)]
        weights.append(dict(method=m,root=s,point=p,exact=int(all(torch.equal(w,b[k]) for k,w in a.items())),
                       max_abs=max(float((w-b[k]).abs().max()) for k,w in a.items())))
        x,y = [load(validation_file(k,p)) for k in (ref,test)]
        validation += sum(r["actions"]==v["actions"] for r,v in zip(x,y,strict=True))
    a,b = [np.fromfile(f/"diagnostics.bin","<f4").reshape(990,3,128) for f in paths]
    stats = compare_errors(a[:,1],b[:,1])
    x,y = [np.fromfile(f/"rewards.bin",RECORD) for f in paths]
    logs = [list(map(json.loads,(f/"training.jsonl").read_text().splitlines())) for f in paths]
    differences = {k:sum(u[k]!=v[k] for u,v in zip(*logs,strict=True)) for k in
                   ("loss","td_error","gradient_norm","mean_value","clears","columns","hold_rate")}
    identical = {}
    for name,reward in (("formal",m),("common","A")):
        count = 0
        for seed in range(20000,20200):
            a1,b1 = [read(trace_path((f"{k}_{M}_{r}",s),seed)) for k,r in (("A","A"),(m,reward))]
            count += int(a1[1]==b1[1] and np.array_equal(a1[0],b1[0]))
        identical[name] = count
    return weights,dict(method=m,root=s,weights=sum(r["exact"] for r in weights),
        validation=validation,score_changes=int((x["score"]!=y["score"]).sum()),
        reward_changes=int((x["total"]!=y["total"]).sum()),value_changes=int((a[:,0]!=b[:,0]).sum()),
        **identical,**stats,**differences)


def main():
    if load(OUT/"complete.json")["stage"]!="done":
        raise ValueError("Incomplete study")
    sys.path.insert(0,str(CPU))
    import torch
    torch.set_num_threads(1)
    with run_lock(OUT):
        snapshots,checks = [],[]
        for s in ROOTS:
            for m in "BC":
                rows,result = audit(m,s)
                snapshots.extend(rows)
                checks.append(result)
        write_csv(OUT/"verify/weights.csv",snapshots)
        write_csv(OUT/"verify/saturation.csv",checks)


if __name__=="__main__":
    main()
