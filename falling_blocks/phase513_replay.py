"""Seek to a recorded decision and reconstruct all public candidate boards and values."""
import argparse
import json
import sys

from .phase513 import CPU,unpack,directory


def explain(job,step,net=None):
    import numpy as np
    from .phase513_play import policy,select,seek
    from .afterstate import options
    key,seed = unpack(job)
    src = directory("games",job)
    actions = (src/"actions.bin").read_bytes()
    if not 1<=step<=len(actions):
        raise ValueError("Decision outside recorded game")
    _,obs,info,rng = seek(src,key,seed,step-1)
    if net is None:
        net = policy(key)
    c,j,q,lines,_ = select(net,obs,info["action_mask"],rng)
    if int(c.actions[j])!=actions[step-1]:
        raise ValueError("Restored action mismatch")
    candidates = c if net else options(obs,info["action_mask"],deduplicate=False)
    return dict(method=key[0],root=key[1],seed=seed,step=step,chosen=int(c.actions[j]),
        public={k:np.asarray(v).tolist() for k,v in obs.items()},
        metric="Q" if net else "H-B3",
        candidates=[dict(action=int(c.actions[i]),value=float(q[i]),lines=int(lines[i]),
                    terminal=bool(candidates.terminal[i]),board=candidates.boards[i].tolist())
                    for i in np.argsort(-q,kind="stable")])


if __name__=="__main__":
    sys.path.insert(0,str(CPU))
    parser = argparse.ArgumentParser()
    parser.add_argument("method",choices=("B","D","H"))
    parser.add_argument("root",type=int)
    parser.add_argument("seed",type=int)
    parser.add_argument("step",type=int)
    args = parser.parse_args()
    print(json.dumps(explain((f"{args.method}_{args.root}",args.seed),args.step)))
