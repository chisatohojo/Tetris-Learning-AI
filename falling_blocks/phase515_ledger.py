"""Full historical counts. No model calls, including for NEXT reconstruction."""
import numpy as np

from .baselines import SPAWN_CELLS
from .phase513_play import history
from .phase513_stats import PIECES
from .phase514_replay import tape
from .phase514_strategy import context
from .phase515 import FOCUS,base,save
from .phase515_sample import heights,depth


def avg(x):
    return float(np.mean(x)) if len(x) else None


def next_ids(d):
    """Reconstruct the four visible IDs, excluding the unobserved suffix."""
    first = np.flatnonzero(d["frame"][:,0]>=40)
    c = d["current"]
    pos = np.arange(len(c))
    if len(first):
        k = first[0]
        c = np.insert(c,k+1,d["piece"][k])
        pos[k+1:] += 1
    return np.r_[c,np.zeros(4,np.uint8)][pos[:,None]+np.arange(1,5)]


def runs(w):
    changes = np.diff(np.r_[0,w,0].astype(np.int8))
    return np.flatnonzero(changes==1),np.flatnonzero(changes==-1)


def board_series(d):
    h = np.empty((len(d),10),np.int16)
    holes = np.empty(len(d),np.int16)
    for i in range(0,len(d),20000):
        s = slice(i,i+20000)
        b = np.unpackbits(d["frame"][s,3:],axis=1).reshape(-1,20,10)
        h[s],holes[s] = heights(b)
    return h,holes,depth(h)


def changes(w):
    main = w.argmax(1)
    valid = w.max(1)>=2
    pair = valid[1:] & valid[:-1]
    return dict(movable=int(pair.sum()),moves=int((pair & (main[1:]!=main[:-1])).sum()))


def columns(d,h,w,width,vertical):
    _,left,lines = d["frame"][:,:3].T
    occupied = np.zeros(10,int)
    for i in range(0,len(d),20000):
        occupied += np.unpackbits(d["frame"][i:i+20000,3:],axis=1).reshape(-1,20,10).sum((0,1)).astype(int)
    for j in range(10):
        hit = (left<=j)&(left+width>j)
        well = w[:,j]>=2
        start,end = runs(well)
        closed = end<len(w)
        exits = end[closed]
        duration = exits-start[closed]
        tracked = exits[exits+10<len(w)]
        reform = start.searchsorted(tracked+11)-start.searchsorted(tracked+1)
        hist = np.bincount(np.minimum(duration,51),minlength=52)
        yield dict(column=j+1,n=len(d),empty=int((h[:,j]==0).sum()),occupied=int(occupied[j]),
             height_sum=int(h[:,j].sum()),highest=int(h[:,j].max()),placements=int((left==j).sum()),
             touched=int(hit.sum()),vertical=int((vertical&hit).sum()),
             **{f"clear{k}":int(((lines==k)&(left==j)).sum()) for k in range(1,5)},
             **{f"piece_{p}":int(((d["piece"]==k)&(left==j)).sum()) for k,p in enumerate(PIECES,2)},
             well=int(well.sum()),depth_sum=int(w[well,j].sum()),deepest=int(w[:,j].max()),
             formed=len(start),closed=len(exits),duration_sum=int(duration.sum()),
             longest=int(duration.max(initial=0)),reformable=len(tracked),reformed=int((reform>0).sum()),
             **{f"exit_{a}_{b}":int(((hit[exits]==a)&((lines[exits]>0)==b)).sum())
                for a in (0,1) for b in (0,1)},
             **{f"duration{k}":int(hist[k]) for k in range(1,52)})


def profile(d,h,holes,w,vertical,target):
    held,before,gaps = context(d)
    a,left,lines = d["frame"][:,:3].T
    swap = a>=40
    idx = np.arange(len(d))
    used = d["piece"]==2
    current = d["current"]==2
    swaps = np.flatnonzero(swap)
    waits = np.diff(swaps)[current[swaps[:-1]]]
    visible = next_ids(d)
    known = visible[:,-1]>0
    preview = (visible==2).any(1)
    last = np.maximum.accumulate(np.where(current,idx,-1))
    drought = (idx>=10)&(idx-np.r_[-1,last[:-1]]>10)
    before_well = np.r_[False,w[idx[:-1],left[1:]]>=2]
    opportunity = d["possible"]==4
    deep = np.r_[False,w[:-1].max(1)>=4]
    clear_ids = np.flatnonzero(lines)
    consecutive = (gaps==1)
    data = dict(n=len(d),lines=int(lines.sum()),points100=1000*float((lines.astype(int)**2).mean()),
             holes=avg(holes),height=avg(h.max(1)),current=int(current.sum()),stored=int((current&swap).sum()),
             immediate=int((current&~swap).sum()),wait_n=len(waits),wait_sum=int(waits.sum()),
             held=int((held==2).sum()),used=int(used.sum()),vertical=int(vertical.sum()),
             retrieved=int((used&swap&(before==2)).sum()),into=int((vertical&before_well).sum()),
             opportunities4=int(opportunity.sum()),skipped4=int((opportunity&(lines!=4)).sum()),
             deep=int(deep.sum()),deep23=int((deep&np.isin(lines,[2,3])).sum()),
             deep4=int((deep&(lines==4)).sum()),consecutive=int(consecutive.sum()),
             clears=len(clear_ids),**changes(w))
    for n in range(1,5):
        data[f"clear{n}"] = int((lines==n).sum())
        data[f"I{n}"] = int(((lines==n)&used).sum())
    if data["clear4"]+data["skipped4"]!=data["opportunities4"]:
        raise ValueError("Incorrect maximum clear")
    situations = []
    for label,mask in (("nextI",known&preview),("noI",known&~preview),
                       ("absent10",drought),("recent",(idx>=10)&~drought),
                       ("four_taken",lines==4),("four_skipped",opportunity&(lines!=4))):
        ids = np.flatnonzero(mask)
        later = ids[ids+10<len(d)]+10
        situations.append(dict(kind=label,n=len(ids),height=avg(h[ids].max(1)),holes=avg(holes[ids]),
            depth=avg(w[ids].max(1)),well=avg(w[ids].max(1)>=2),focus=avg(w[ids,target]>=2),
            store=avg(swap[ids]),clear=avg(lines[ids]),multi=avg(lines[ids]>=2),
            later_n=len(later),later_holes=avg(holes[later]),later_height=avg(h[later].max(1))))
    three = np.flatnonzero(lines==3)
    at = clear_ids.searchsorted(three)
    valid = three[at>0]
    later = at[at+1<len(clear_ids)]
    skip = np.cumsum((d["possible"]>0)&(lines==0))
    data.update(prepared=len(valid),prepare_sum=int(gaps[valid].sum()),
                skipped_sum=int((skip[valid]-skip[valid-gaps[valid]]).sum()),
                follow_n=len(later),follow_sum=int((clear_ids[later+1]-clear_ids[later]).sum()),
                **{f"triple_{p}":int((d["piece"][three]==k).sum()) for k,p in enumerate(PIECES,2)})
    trend = []
    for lag in (20,10,5,3,1,0):
        ids = three[three>=lag]-lag
        trend.append(dict(lag=lag,n=len(ids),height=avg(h[ids].max(1)),holes=avg(holes[ids]),
            depth=avg(w[ids].max(1)),focus_depth=avg(w[ids,target]),
            **{f"well{j+1}":avg(w[ids,j]>=2) for j in range(10)}))
    return data,situations,trend


def inspect(path,job):
    key,_ = base.unpack(job)
    d = history(base.directory("games",job),base.source(job))
    if d["frame"][:,0].tobytes()!=tape(job) or d["end"].any():
        raise ValueError("Wrong history")
    h,holes,w = board_series(d)
    save(path/"progress.json",dict(root=key[1],count=30))
    if (path/"pause.request").exists():
        return dict(paused=True,placements=30)
    widths = np.array([p[:,1].max(1)+1 for p in SPAWN_CELLS])
    width = widths[d["piece"]-2,d["frame"][:,0]//10%4]
    vertical = (d["piece"]==2)&(width==1)
    cols = list(columns(d,h,w,width,vertical))
    save(path/"progress.json",dict(root=key[1],count=70))
    profile_data,contexts,trend = profile(d,h,holes,w,vertical,FOCUS[key[1]])
    reference = base.load(base.directory("strategy",job)/"done.json")["game"]
    if (not np.isclose(profile_data["points100"],reference["points100"]) or
            any(c["empty"]/len(d)!=reference[f"empty{i}"] for i,c in enumerate(cols))):
        raise ValueError("Phase 5.14 aggregates differ")
    return dict(count=100,columns=cols,profile=profile_data,contexts=contexts,trend=trend)
