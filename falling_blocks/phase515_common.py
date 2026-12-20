"""Paired comparisons. A common observation is evaluated on identical representatives."""
import numpy as np

from .experiment import write_csv
from .phase513_play import read,policy
from .phase515 import FOCUS,ROOTS,directory,jobs
from .phase515_sample import depth,Archive,evaluate,write_part

PAIR = ("id","equivalent","rho","top3","hold","uses_I","clear","same_lines","well_set",
        "height_difference","holes_difference")
INDIVIDUAL = ("height_change","max_change","holes_change","hold","uses_I","clear","skip",
              "well_keep","well_fill","well_new","lines","margin","q")


def matrix(sample):
    q = sample["q"]
    ranks = np.argsort(-q,axis=1,kind="stable")
    j = ranks[:,0]
    order = np.argsort(ranks,axis=1)
    # Pearson correlation of the within-model ranks, with the original ID tie break.
    rho = np.corrcoef(order)
    overlap = (ranks[:,None,:3,None]==ranks[None,:,None,:3]).sum((2,3))/3
    action = sample["actions"][j]
    lines = sample["lines"][j]
    uses = sample["piece"][j]==2
    hold = action>=40
    h = sample["post"][j]
    before = sample["h"]
    holes = sample["after"][j]
    w0 = depth(before)>=2
    w = depth(h)>=2
    active = sample["touch"][j]
    same = lambda a:a[:,None]==a[None,:]
    dist = lambda a:np.abs(a[:,None]-a[None,:])
    # Representative IDs are unique by (HOLD branch, clear count, coloured board).
    # Look up the exact outcome equivalence class of each selected ID.
    equivalence = sample["alias"][action]
    pair = np.stack((same(action),same(equivalence),rho,overlap,same(hold),same(uses),
                    same(lines>0),same(lines),(w[:,None,:]==w[None,:,:]).all(2),
                    dist(h).mean(-1),dist(holes)),axis=-1)
    score = q.max(1)
    gap = (score-np.take_along_axis(q,ranks[:,1:2],1).ravel())/np.maximum(1e-12,np.ptp(q,axis=1))
    individual = np.column_stack(((h-before).mean(1),h.max(1)-before.max(),holes-sample["holes"],
                 hold,uses,lines>0,(lines==0)&bool(sample["lines"].max()),(w&w0).any(1),
                 (~w&w0&active).any(1),(w&~w0).any(1),lines,gap,score))
    return j,pair,individual


def choice(sample,j,empty):
    """Column sets from public post-clear heights. Neutral removals are neither choice."""
    q = sample["q"]
    if empty:
        start = sample["h"]==0
        keep = sample["post"]==0
        fill = ~keep
    else:
        start = depth(sample["h"])>=2
        keep = depth(sample["post"])>=2
        fill = ~keep & sample["touch"]
    eligible = start & keep.any(0) & fill.any(0)
    gaps = np.zeros((len(q),len(start)))
    scale = np.maximum(1e-12,np.ptp(q,axis=1))
    for col in np.flatnonzero(eligible):
        gaps[:,col] = (q[:,keep[:,col]].max(1)-q[:,fill[:,col]].max(1))/scale
    return eligible,np.stack([keep[j],fill[j],gaps],axis=-1)


def summaries(source,category,pairs,individual,opportunity,have_well):
    matrix_rows,model_rows = [],[]
    masks = {"all":np.ones(len(source),bool)}
    masks.update({f"from_{r}":source==r for r in ROOTS})
    masks.update({f"stratum_{i}":category==i for i in range(6)})
    for label,mask in masks.items():
        n = int(mask.sum())
        if not n:
            continue
        p = pairs[mask].mean(0)
        for i,root in enumerate(ROOTS):
            for k,other in enumerate(ROOTS):
                matrix_rows.append(dict(group=label,n=n,root=root,other=other,
                                        **dict(zip(PAIR,p[i,k].tolist()))))
    for i,root in enumerate(ROOTS):
        for label,mask in dict(masks,foreign=source!=root).items():
            n = int(mask.sum())
            if not n:
                continue
            metrics = dict(zip(INDIVIDUAL,individual[mask,i].mean(0).tolist()))
            for field,ok in (("skip",opportunity),("well_keep",have_well),("well_fill",have_well)):
                cond = mask&ok
                metrics[field] = float(individual[cond,i,INDIVIDUAL.index(field)].mean()) if cond.any() else None
            model_rows.append(dict(group=label,root=root,n=n,opportunities=int((mask&opportunity).sum()),
                                   wells=int((mask&have_well).sum()),**metrics))
    return matrix_rows,model_rows


def preferences(source,category,elig,outcomes):
    rows,contrasts = [],[]
    for j in range(10):
        group = {"all":np.ones(len(source),bool)}
        group.update({f"from_{r}":source==r for r in ROOTS})
        group.update({f"stratum_{t}":category==t for t in range(6)})
        owner = next((k for k,v in FOCUS.items() if v==j),None)
        if owner:
            group["foreign"] = source!=owner
        for label,mask in group.items():
            for t,name in enumerate(("well","empty")):
                ok = mask & elig[:,t,j]
                if not ok.any():
                    continue
                data = outcomes[ok,t,:,j].mean(0)
                base = dict(group=label,kind=name,column=j+1,n=int(ok.sum()))
                for root,(keep,fill,gap) in zip(ROOTS,data):
                    rows.append(base|dict(root=root,keep=float(keep),fill=float(fill),
                                          neutral=float(1-keep-fill),relative_q=float(gap)))
                if owner:
                    i = ROOTS.index(owner)
                    keep = data[i,0]
                    other = np.delete(data[:,0],i).mean()
                    contrasts.append(base|dict(root=owner,keep=keep,others=other,diff=keep-other,
                                               relative_q=data[i,2]))
    return rows,contrasts


def analyze(path,*,unique=False):
    pairs,individual,source,category,choices,elig = [],[],[],[],[],[]
    clips,observed = {},set()
    most = 0
    digests = set()
    index = []
    changes = []
    for job in jobs():
        for part in range(10):
            samples = read(directory("common",job)/f"{part}.sample")
            if len(samples)!=40:
                raise ValueError("Unbalanced common board count")
            for r in samples:
                idx,p,v = matrix(r)
                step = r["step"]
                if (step-1)//100000!=part or (job,step) in observed:
                    raise ValueError("Wrong sample position")
                if unique and r["digest"] in digests:
                    arc = Archive(job)
                    nets = [policy(("D",root)) for root in ROOTS]
                    for offset in range(1,50):
                        pos = (step-1)//1000*1000+(step-1+offset)%50
                        other = evaluate(arc,pos,nets)
                        if other["digest"] not in digests:
                            break
                    else:
                        raise ValueError("No distinct observation in block")
                    r = other
                    step = r["step"]
                    idx,p,v = matrix(r)
                    write_part(path/f"{job[0]}-{job[1]}-{step}.sample",r)
                observed.add((job,step))
                digests.add(r["digest"])
                where = dict(root=r["source"],seed=r["seed"],step=step)
                before = depth(r["h"])>=2
                category.append(int(before.any())*3+min(2,int(r["lines"].max())))
                source.append(r["source"])
                if not unique:
                    for model,k in zip(ROOTS,idx):
                        delta = r["post"][k]-r["h"]
                        changes.append(dict(source=r["source"],seed=r["seed"],step=step,
                            root=model,action=int(r["actions"][k]),lines=int(r["lines"][k]),
                            holes=int(r["after"][k])-r["holes"],
                            **{f"height_change_{i}":int(value) for i,value in enumerate(delta,1)}))
                pairs.append(p)
                individual.append(v)
                a,b = zip(*(choice(r,idx,e) for e in (False,True)))
                elig.append(a)
                choices.append(b)
                count = len(set(idx))
                if count==1:
                    clips.setdefault("unanimous",where)
                if count>most:
                    clips["split"] = where
                    most = count
                triple = r["lines"][idx]==3
                index.append(where|dict(digest=r["digest"],stratum=category[-1],
                       distinct=count,focus_triple=int(triple[2]),triples=int(triple.sum()),
                       **{f"action_{root}":int(r["actions"][idx[i]]) for i,root in enumerate(ROOTS)}))
                if triple[2] and triple.sum()==1:
                    clips.setdefault("triple",where)
                if (r["lines"][idx]==4).any():
                    clips.setdefault("four",where)
                for i,root in enumerate(ROOTS):
                    col = FOCUS[root]
                    if a[0][col] and b[0][i,col,0]:
                        clips.setdefault(f"keep-{root}",where)
                    if a[0][col] and b[0][:,col,0].any() and b[0][:,col,1].any():
                        clips.setdefault("well-split",where)
    source,category = np.array(source),np.array(category)
    if len(source)!=10000 or (unique and len(digests)!=10000):
        raise ValueError("Incomplete common set")
    write_csv(path/"panel.csv",index)
    if changes:
        write_csv(path/"height-changes.csv",changes)
    matrices,models = summaries(source,category,np.array(pairs),np.array(individual),
                               category%3!=0,category>=3)
    rows,deltas = preferences(source,category,np.array(elig),np.array(choices))
    for name,data in (("matrices",matrices),("common",models),("preferences",rows),("hypotheses",deltas)):
        write_csv(path/f"{name}.csv",data)
    return clips
