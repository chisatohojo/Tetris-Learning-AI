"""Create and inspect same-prefix validation clips of repeated interventions."""
import json
from pathlib import Path
from copy import deepcopy
import numpy as np

from .env import FallingBlocks, Settings
from .phase57_evaluation import model, decision
from .phase58 import THRESHOLDS, load, save
from .phase58_play import alternative, choose
from .phase58_selection import path_for
from .replay import Recorder, verify


def inspect(policy,key,obs,mask):
    c,g,q,v,future = decision(policy,obs,mask)
    j = choose(key,c,g,q,future)
    b = alternative(c.score,future) if not c.codes[g] and c.codes.any() else None
    gap = float(q[g])-float(q[b]) if b is not None else None
    reason = ("already clearing" if c.codes[g] else "no clear" if b is None else
              "greedy" if key=="P0" else "always clear" if key=="P1" else
              "within threshold" if g!=j else "gap above threshold")
    rows = [dict(rank=rank,action=int(c.actions[k]),board=c.boards[k].tolist(),lines=int(c.lines[k]),
                 terminal=bool(c.terminal[k]),reward=float(c.score[k]+policy.alpha),v=float(v[k]),
                 future=float(future[k]),q=float(q[k])) for rank,k in enumerate(np.lexsort((c.actions,-q)),1)]
    return dict(policy=key,action=int(c.actions[j]),greedy=int(c.actions[g]),reason=reason,
                threshold=THRESHOLDS.get(key),gap=gap,alternative=int(c.actions[b]) if b is not None else None,
                board=obs["board"].tolist(),ranking=rows)


def explain(path,step):
    with path.open(encoding="utf8") as stream:
        verify(stream)
        stream.seek(0)
        rows = list(map(json.loads,stream))
    if not 1<=step<len(rows)-1:
        raise IndexError(step)
    meta = rows[0]["experiment"]
    policy = model((meta["factor"],meta["root"]),meta["point"])
    state = rows[step-1]
    result = inspect(policy,meta["policy"],
                     {k:np.asarray(v,np.uint8) for k,v in state["observation"].items()},
                     np.asarray(state["info"]["action_mask"]))
    if result["action"]!=rows[step]["action"]:
        raise ValueError("Policy diverged at clip decision")
    return result


def paired(seed,original,changed):
    i = next((k for k,(a,b) in enumerate(zip(original,changed)) if a!=b),None)
    if i is None or i>900:
        return
    env = FallingBlocks(Settings("B"))
    env.reset(seed=seed)
    for a in original[:i]:
        env.step(a)
    scores = []
    for actions in (original,changed):
        branch = deepcopy(env)
        lines = [branch.step(a)[4]["lines_cleared"] for a in actions[i:i+100]]
        scores.append((sum(10*l*l for l in lines),sum(l>=2 for l in lines),lines[0]))
    (s,m,a),(t,n,b) = scores
    if a or not b:
        raise ValueError("Different action outside a skip")
    return dict(step=i+1,delta_score=t-s,multi_lost=m-n,greedy_multi=m,treated_multi=n)


def choose_examples(spec,key):
    candidates = []
    for m in spec["models"]:
        base = path_for("validation",m)
        for seed in range(10000,10100):
            a,b = [bytes.fromhex(load(base/f"{p}-{seed}.json")[0]["actions"]) for p in ("P0",key)]
            pair = paired(seed,a,b)
            if pair:
                candidates.append(dict(**m,seed=seed,**pair))
    for label,field,sign in [("gain","delta_score",1),("loss","delta_score",-1),("multi","multi_lost",1)]:
        r = max(candidates,key=lambda x:sign*x[field])
        if r[field]*sign>0:
            yield label,r


def generate(path,spec,chosen,*,primary=False):
    if primary:
        spec = dict(models=[m for m in spec["models"] if m["factor"]=="D" and "final" in m["roles"]])
    home = path/"replays"
    home.mkdir(exist_ok=True)
    index = []
    for key in ((chosen,) if primary else ("P1",chosen)):
        for label,r in choose_examples(spec,key):
            pair = []
            for tag in ("P0",key):
                source = load(path_for("validation",r)/f"{tag}-{r['seed']}.json")[0]
                actions = bytes.fromhex(source["actions"])[:r["step"]+99]
                prefix = "D-final-" if primary else ""
                target = home/f"{prefix}{key}-{label}-{tag}.jsonl"
                env = FallingBlocks(Settings("B"))
                obs,info = env.reset(seed=r["seed"])
                with target.open("w",encoding="utf8") as stream:
                    rec = Recorder(stream,env,obs,info,dict(**r,policy=tag))
                    scores = []
                    for a in actions:
                        result = env.step(a)
                        rec.step(a,result)
                        info = result[-1]
                        scores.append(result[1])
                    rec.finish(info["end_reason"] or "user_quit",info["steps"])
                event = explain(target,r["step"])
                save(target.with_suffix(".json"),event)
                pair.append((event,sum(scores[r["step"]-1:])))
                index.append(dict(r,roles="+".join(r["roles"]),label=label,comparison=key,policy=tag,
                                  action=event["action"],gap=event["gap"],file="replays/"+target.name))
            (a,s),(b,t) = pair
            if (a["board"]!=b["board"] or a["ranking"]!=b["ranking"] or a["action"]==b["action"]
                    or t-s!=r["delta_score"]):
                raise ValueError("Clip outcome mismatch")
    return index


def primary_clips(path,spec,chosen):
    """Supplement the overall extremes with examples from the predeclared primary cohort."""
    from .experiment import write_csv
    index = generate(path,spec,chosen,primary=True)
    write_csv(path/"primary-replay-index.csv",index)
    return len(index)


if __name__=="__main__":
    import sys
    print(json.dumps(explain(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False))
