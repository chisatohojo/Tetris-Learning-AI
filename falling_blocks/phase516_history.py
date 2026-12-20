"""Event-aligned and prospective views. Input index i always precedes lock i+1."""
import numpy as np

from .baselines import SPAWN_CELLS,simulate
from .phase513_play import history,policy,select,read
from .phase513_stats import PIECES
from .phase514_strategy import context
from .phase515_ledger import avg,runs,board_series,next_ids
from .phase516 import base,LAGS,save
from .phase516_play import Archive,strata


def auc(score,positive):
    """Exact concordance including half credit for ties."""
    if not positive.any() or positive.all():
        return None
    n = int(score.max())+1
    pos = np.bincount(score[positive],minlength=n).astype(float)
    neg = np.bincount(score[~positive],minlength=n)
    return float(pos@(neg.cumsum()-neg*.5)/(neg.sum()*pos.sum()))


def pairs(board,h,pieces):
    """Bit per pair of rows within one tetromino's vertical span. Top four rows empty."""
    if h.max(initial=0)>16:
        raise ValueError("Use full legality checks near spawn")
    totals = board.sum(2).astype(np.int16)
    bits = np.zeros(len(h),np.uint64)
    for p,rotations in enumerate(SPAWN_CELLS,2):
        ids = np.flatnonzero((pieces==p).any(1))
        if not len(ids):
            continue
        seen = set()
        for rows,cols in rotations:
            pattern = tuple(zip(rows-rows.min(),cols))
            if np.ptp(rows)==0 or pattern in seen:
                continue
            seen.add(pattern)
            x = np.arange(10-cols.max())[:,None]+cols
            y = (19-h[ids][:,x]-rows).min(2)
            low,high = np.full_like(y,20),np.full_like(y,-1)
            for r in np.unique(rows):
                z = y+r
                ok = totals[ids[:,None],z]+(rows==r).sum()==10
                low = np.where(ok,np.minimum(low,z),low)
                high = np.where(ok,np.maximum(high,z),high)
            # Called only on decisions with maximum exactly two.
            k = np.maximum(0,low*3+high-low-1).astype(np.uint64)
            bits[ids] |= np.bitwise_or.reduce(np.where(high>low,np.uint64(1)<<k,np.uint64(0)),axis=1)
    return bits


def opportunity(d,h,before,visible,arc):
    possible = d["possible"]==2
    cleared = d["frame"][:,2]>0
    start,end = runs(possible)
    adjacent = np.flatnonzero(possible[1:]&possible[:-1]&~cleared[:-1])+1
    idx = np.union1d(adjacent,adjacent-1)
    mask = np.zeros(len(d),np.uint64)
    for block in range(0,len(idx),20000):
        ids = idx[block:block+20000]
        safe = h[ids].max(1)<=16
        for i in ids[~safe]:
            (_,obs,info,_),_ = arc.get(int(i))
            c = simulate(obs,np.flatnonzero(info["action_mask"]))
            for full in c.full[c.lines==2]:
                a,b = np.flatnonzero(full)
                mask[i] |= np.uint64(1<<int(3*a+b-a-1))
        ids = ids[safe]
        board = np.unpackbits(d["frame"][ids-1,3:],axis=1).reshape(-1,20,10)
        available = np.column_stack([d["current"][ids],np.where(before[ids],before[ids],visible[ids,0])])
        mask[ids] = pairs(board,h[ids],available)
    if np.any(mask[idx]==0):
        raise ValueError("Missing row pair")
    persist = np.zeros(len(d),bool)
    persist[adjacent] = (mask[adjacent]&mask[adjacent-1])!=0
    return dict(two=int(possible.sum()),runs=len(start),mean_run=avg(end-start),
                longest=int((end-start).max(initial=0)),continued=int(persist.sum()),
                renew=len(adjacent)-int(persist.sum()),after_clear=int(possible.sum()-len(start)-len(adjacent)),
                new=int((possible&~persist).sum()),run_lengths=np.bincount(end-start).tolist())


def prior(x):
    return np.concatenate((np.zeros_like(x[:1]),x[:-1]))


def well_age(w):
    age = np.zeros(len(w),int)
    main = w.argmax(1)
    i = np.arange(len(w))
    for j in range(10):
        ids = main==j
        age[ids] = (i-np.maximum.accumulate(np.where(w[:,j]<2,i,-1)))[ids]
    return age


def match(deep,possible,lines,goal,high,holes,pieces,held,visible):
    label = "D" if goal==3 else "E"
    eligible = np.flatnonzero(strata(deep,possible)[label][:-9])
    hit = np.diff(np.r_[0,(lines==goal).cumsum()][np.stack((eligible,eligible+10))],axis=0)[0]>0
    strata_id = high[eligible]*5+possible[eligible]
    rows = []
    for s in np.unique(strata_id):
        for flag in (0,1):
            ids = eligible[(strata_id==s)&(hit==flag)]
            if not len(ids):
                continue
            rows.append(dict(goal=goal,height=int(s//5),possible=int(s%5),success=flag,n=len(ids),
             depth=avg(deep[ids]),holes=avg(holes[ids]),current_L=avg(pieces[ids]==8),
             hold_I=avg(held[ids]==2),next_I=avg((visible[ids]==2).any(1)),
             skip_two=avg(lines[ids]==0) if s%5==2 else None))
    return rows


def column_five(w,possible,lines,pieces,left):
    """Double chances followed by triples in the next nine decisions, by actual choice."""
    candidates = np.flatnonzero((possible[:-9]==2))
    triples = np.flatnonzero(lines==3)
    next_index = triples.searchsorted(candidates+1)
    event = np.r_[triples,len(lines)][next_index]
    for well in (0,1):
        for action in (0,1,2):
            group = ((w[candidates,4]>=2)==well)&(lines[candidates]==action)
            ids = candidates[group]
            future = event[group]
            successful = future[future<=ids+9]
            yield dict(well5=well,chosen=action,n=len(ids),three=len(successful),
                L=int((pieces[successful]==8).sum()),
                L_at_five=int(((pieces[successful]==8)&(left[successful]==4)).sum()),
                at_five=int((w[successful,4]>=2).sum()))


def deep_wells(w,holes,lines,d,before,visible):
    events = []
    for j in range(10):
        # w and holes are POST lock. end is first index below threshold.
        s,e = runs(w[:,j]>=4)
        keep = s+20<len(w)
        s,e = s[keep],e[keep]
        if not len(s):
            continue
        exit_id = np.minimum(e,s+20)
        targets = np.flatnonzero((lines==4)&(d["frame"][:,1]==j))
        first = np.r_[targets,len(w)][targets.searchsorted(s+1)]
        success = first<=exit_id
        exit_id = np.minimum(first,exit_id)
        minus = np.where(s==0,0,holes[s-1])
        recovery = np.zeros(len(s),bool)
        known = exit_id+10<len(w)
        for k in range(1,11):
            recovery[known] |= holes[exit_id[known]+k]<=minus[known]
        seen = (visible[s+1]==2).any(1)
        hold = before[s+1]==2
        current = d["current"][s+1]==2
        tag = np.where(current,1,np.where(hold,2,np.where(seen,3,4)))
        for cat in range(5):
            ok = tag==cat if cat else np.ones(len(s),bool)
            if not ok.any():
                continue
            fail = ok&~success&known
            won = ok&success
            events.append(dict(column=j+1,access=cat,n=int(ok.sum()),success=int(won.sum()),
                 lost=int((ok&~success&(e<=s+20)).sum()),timeout=int((ok&~success&(e>s+20)).sum()),
                 recovered=int((fail&recovery).sum()),observed=int(fail.sum()),
                 duration_sum=int((exit_id-s)[ok].sum()),success_wait=int((first-s)[won].sum()),
                 holes_before=int(minus[ok].sum()),holes_entry=int(holes[s[ok]].sum()),
                 holes_exit=int(holes[exit_id[ok]].sum()),hold=int(hold[ok].sum()),
                 next_i=int(seen[ok].sum()),stored=int(((d["frame"][s[ok],0]>=40)&(d["current"][s[ok]]==2)).sum()),
                 duration_hist=np.bincount((exit_id-s)[ok],minlength=21).tolist()))
    return events


def inspect(path,job):
    arc = Archive(job)
    root = arc.key[1]
    d = history(base.directory("games",job),base.source(job))
    if len(d)!=1000000 or d["end"].any():
        raise ValueError("Incomplete history")
    post,after,wells = board_series(d)
    h,holes,w = prior(post),prior(after),prior(wells)
    high,deep = h.max(1),w.max(1)
    main = np.where(deep>=2,w.argmax(1)+1,0)
    center = h[:,3:7].max(1)
    age = well_age(w)
    actions,left,lines = d["frame"][:,:3].T
    possible = d["possible"]
    held,before,_ = context(d)
    visible = next_ids(d)
    # Complete the four trailing previews from the corresponding public observations.
    for i in range(len(d)-4,len(d)):
        visible[i] = arc.get(i)[0][1]["next"]
    skip = np.r_[0,((possible>0)&(lines==0)).cumsum()]
    two = np.r_[0,((possible==2)&(lines==0)).cumsum()]
    skip23 = np.flatnonzero((possible[:-9]==2)&(lines[:-9]==0))
    three = np.r_[0,(lines==3).cumsum()]
    score = np.r_[0,(10*lines.astype(np.int64)**2).cumsum()]
    four = np.flatnonzero(lines==4)
    valid = four[(four>=20)&(four+20<len(d))]
    summary = dict(total=len(d),holes=avg(holes),high=avg(high),deep4=int((deep>=4).sum()),
        four=len(four),op4=int((possible==4).sum()),three=int(three[-1]),
        hold_I=avg(before==2),after_skip_n=len(skip23),after_skip_three=avg(three[skip23+10]>three[skip23+1]),
        points100=100*float(score[-1])/len(d),valid=len(valid),
        before20=avg(score[valid]-score[valid-20]),after20=avg(score[valid+21]-score[valid+1]),
        **opportunity(d,h,before,visible,arc))
    save(path/"progress.json",dict(count=40,root=root))
    if (path/"pause.request").exists():
        return dict(paused=True,placements=40)
    deep_events = deep_wells(wells,after,lines,d,before,visible)
    situations = []
    for label,filter_ in (("all",deep>=0),("deep",deep>=4)):
        for hand,v in (("next",(visible==2).any(1)),("held",before==2),("current",d["current"]==2),
                      ("missing",~(visible==2).any(1)&(before!=2)&(d["current"]!=2)),
                      ("no_next",~(visible==2).any(1))):
            ids = np.flatnonzero(filter_&v)
            situations.append(dict(group=label,hand=hand,n=len(ids),op4=avg(possible[ids]==4),
              entry=avg(((wells[ids]>=4)&(w[ids]<4)).any(1)),keep=avg(wells[ids].max(1)>=4),
              same=avg(wells[ids,w[ids].argmax(1)]>=4),holes_delta=avg(after[ids]-holes[ids]),
              used=avg(d["piece"][ids]==2),store=avg(actions[ids]>=40)))
    net = policy(arc.key)
    matched,trend,ranks = [],[],[]
    for goal in (3,4):
        matched.extend(match(deep,possible,lines,goal,high,holes,d["current"],before,visible))
        for lag in LAGS:
            mask = lines[lag-1:]==goal
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            i = int(ids[0])
            (_,obs,info,_),_ = arc.get(i)
            c,j,q,_,_ = select(net,obs,info["action_mask"],None,arc.fast)
            if (q[j]!=d["value"][i] or c.actions[j]!=actions[i] or
                not np.array_equal(obs["next"],visible[i]) or obs["hold"].max()!=before[i]):
                raise ValueError("Different hand or decision")
            for rank,k in enumerate(np.argsort(-q,kind="stable"),1):
                ranks.append(dict(goal=goal,lag=lag,step=i+1,rank=rank,action=int(c.actions[k]),
                                  q=float(q[k]),lines=int(c.lines[k]),piece=int(c.pieces[k])))
            row = dict(goal=goal,lag=lag,n=len(ids),eligible=len(mask),auc=auc(deep[:len(mask)],mask),
                high=avg(high[ids]),center=avg(center[ids]),holes=avg(holes[ids]),
                rough=avg(abs(np.diff(h[ids],axis=1)).sum(1)),depth=avg(deep[ids]),age=avg(age[ids]),
                filled=avg((h[ids].sum(1)-holes[ids])/200),legal=avg(d["count"][ids]),
                possible=avg(possible[ids]),skips=avg(skip[ids+lag-1]-skip[ids]),
                skipped2=avg(two[ids+lag-1]-two[ids]),skip2=avg((possible[ids]==2)&(lines[ids]==0)),
                hold=avg(actions[ids]>=40),q=avg(d["value"][ids]),gap=avg(d["gap"][ids]),rank=1,
                no_well=avg(main[ids]==0),next_I=avg((visible[ids]==2).any(1)),empty_hold=avg(before[ids]==0))
            for col in range(10):
                row[f"well{col+1}"]=avg(w[ids,col]>=2)
                row[f"main{col+1}"]=avg(main[ids]==col+1)
                row[f"empty{col+1}"]=avg(h[ids,col]==0)
            for p,name in enumerate(PIECES,2):
                selected = ids[d["piece"][ids]==p]
                row.update({f"used_{name}":len(selected)/len(ids),f"x_{name}":avg(left[selected]+1),
                    f"hold_{name}":avg(before[ids]==p),f"current_{name}":avg(d["current"][ids]==p),
                    **{f"next{k+1}_{name}":avg(visible[ids,k]==p) for k in range(4)}})
            trend.append(row)
        save(path/"progress.json",dict(count=65 if goal==3 else 95,root=root))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=goal)
    return dict(count=100,summary=summary,deep=deep_events,contexts=situations,
                five=list(column_five(w,possible,lines,d["piece"],left)),
                matches=matched,trend=trend,candidates=ranks)
