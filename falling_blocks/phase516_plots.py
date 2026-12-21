"""Static, seed-labelled figures. Re-run both sides of each selected example."""
import numpy as np
from matplotlib.colors import ListedColormap

from .evolution_plots import plt,write
from .phase5_plots import canvas
from .phase515_plots import heat,by_model,COLORS
from .phase513_play import read,select,policy
from .phase515_sample import identity,Archive
from .phase516 import directory,ROOTS,TIMES,LENGTHS,save
from .phase516_play import clone,heights
from .experiment import write_csv


def figures(path,history,models,matrix,cells,temporary):
    for t in (20,500):
        fig,axes = canvas(f"Controller transfer at {t} locks   /   source rows, recipient columns",rows=2)
        rows = {(r["source"],r["receiver"]):r for r in matrix if r["horizon"]==t}
        for ax,k,title in zip(axes,("score","diff_score","n3","n4"),
                               ("Game score","Gain over self","Triple count","Four-line count")):
            heat(ax,[[rows[s,m][k] for m in ROOTS] for s in ROOTS],ROOTS,title,False)
        write(path/f"transfer-{t}.png",fig)
    fig,axes = canvas("After the switch   /   mean over four other sources",rows=2)
    g = [r for r in matrix if r["source"]!=r["receiver"]]
    for ax,k,title in zip(axes,("diff_score","block100","block3_100","kept"),
            ("Score gain vs self","Interval score / 100","Interval triples / 100","Original well still present")):
        for m,color in zip(ROOTS,COLORS):
            y = [np.mean([r[k] for r in g if r["horizon"]==t and r["receiver"]==m]) for t in TIMES]
            ax.plot(TIMES,y,"o-",color=color,label=str(m))
        ax.set(xscale="log",xlabel="Locks",ylabel=title)
        ax.set_xticks(TIMES,labels=TIMES)
    axes[0].legend(fontsize=8)
    write(path/"trajectory.png",fig)
    for goal in (3,4):
        fig,axes = canvas(f"Before a {goal}-line clear   /   retrospective except AUC",rows=2)
        trend = [r|dict(time=-r["lag"]) for r in history["trend"] if r["goal"]==goal]
        for ax,k,label in zip(axes,("depth","holes","skip2","auc"),
                 ("Maximum well depth","Holes","Skip with two available","Depth AUC, all positions")):
            by_model(ax,trend,"time",k,label)
            ax.set_xlabel("Decisions relative to clear")
        axes[0].legend(fontsize=8)
        write(path/f"before-{goal}.png",fig)
    fig,axes = canvas("Deep wells   /   duration and scoring stability")
    for r,color in zip(models,COLORS):
        d = [v for v in history["durations"] if v["root"]==r["root"] and not v["access"]]
        p = np.bincount([v["duration"] for v in d],weights=[v["n"] for v in d],minlength=21)
        axes[0].plot(range(1,21),p[1:]/p.sum(),color=color,label=str(r["root"]))
        axes[1].scatter(r["holes"],r["points100"],color=color,s=60,label=str(r["root"]))
    axes[0].set(xlabel="Locks (20 includes censoring)",ylabel="Frequency")
    axes[1].set(xlabel="Mean holes",ylabel="Points / 100")
    axes[1].legend(fontsize=8)
    write(path/"wells.png",fig)
    fig,axes = canvas("One temporary switch   /   score relative to staying")
    for ax,t in zip(axes,(20,500)):
        for i,(m,s) in enumerate((m,s) for s in ROOTS for m in ROOTS if
                  any(v["receiver"]==m and v["source"]==s for v in temporary)):
            vals = [r for r in temporary if r["source"]==s and r["receiver"]==m and r["horizon"]==t]
            vals.sort(key=lambda r:r["duration"])
            ax.plot(LENGTHS,[r["diff_score"] for r in vals],marker=".",color=COLORS[ROOTS.index(m)],
                    ls=("-","--",":","-.")[ROOTS.index(s)%4],label=f"{s} → {m}")
        ax.axhline(0,color="#243745",lw=.8)
        ax.set(xlabel="Guest locks",ylabel=f"Score difference at {t} locks")
        ax.set_xticks(LENGTHS)
    axes[1].legend(fontsize=8,bbox_to_anchor=(1,1))
    write(path/"swaps.png",fig)
    fig,axes = canvas("Four-line opportunity and I availability   /   conditional frequencies")
    for ax,group in zip(axes,("all","deep")):
        for i,(k,label) in enumerate((("held","I held"),("next","I in preview"),("missing","No visible I"))):
            vals = [next(r["op4"] for r in history["contexts"] if r["root"]==s and r["group"]==group
                         and r["hand"]==k) for s in ROOTS]
            ax.barh(np.arange(5)+.23*(i-1),vals,height=.22,color=COLORS[i],label=label)
        ax.set_yticks(range(5),labels=ROOTS)
        ax.set_xlabel("All decisions" if group=="all" else "Well depth ≥ 4")
        ax.legend(fontsize=8)
    write(path/"availability.png",fig)
    fig,axes = canvas("Preparatory states   /   source to recipient")
    for ax,label,s,k in zip(axes,"DE",ROOTS[2:4],("hit3","hit4")):
        for m,color in zip(ROOTS,COLORS):
            d = sorted((r for r in cells if r["kind"]==label and r["source"]==s and r["receiver"]==m),
                       key=lambda r:r["horizon"])
            ax.plot(TIMES,[r[k] for r in d],"o-",color=color,label=str(m))
        ax.set(xscale="log",xlabel="Locks",ylabel=f"{label} from {s}   /   {k}")
        ax.set_xticks(TIMES,labels=TIMES)
        ax.legend(fontsize=8)
    write(path/"specialists.png",fig)


def nominate(samples,relay,swaps):
    triple,four = ROOTS[2:4]
    best = {}
    def offer(name,v,key,who):
        if name not in best or key>best[name][0]:
            best[name] = key,v,who
    for r in relay:
        if r["horizon"]!=20:
            continue
        s,m = r["source"],r["receiver"]
        if s==triple and m!=s and r["hit3"] and r["kind"]=="D":
            offer("prepared-triple",r,r["n3"],[s,m])
        if s!=triple and m==triple and r["diff_score"]>0:
            offer("improved",r,r["diff_score"],[s,m])
        if m==four and r["hit4"]:
            offer("four",r,(r["kind"]=="E",r["n4"],r["score"]),[s if s!=four else triple,m])
        if ((r["kind"]=="D" and r["diff_hit3"]<0) or (r["kind"]=="E" and r["diff_hit4"]<0)):
            offer("interrupted",r,-r["diff_score"],[s,m])
    for r in swaps:
        if r["duration"]>1 and r["horizon"]==500 and abs(r["diff_score"])>abs(r["diff_score"]-r["vs1_score"]):
            expansion = abs(r["diff_score"])-abs(r["diff_score"]-r["vs1_score"])
            offer("sequence",r,expansion,[1,r["duration"]])
    for r in samples:
        job = (f"D_{r['source']}",r["seed"])
        runs = read(directory("relay",job)/f"{r['step']}.bin")
        count = len({int(v["action"][0]) for v in runs.values()})
        if count>1:
            offer("split",r,count,ROOTS)
        if count==5:
            break
    return best


def replay(state,trace,models,source,receiver,duration,fast,horizon):
    # Verify the entire action history and the relevant initial Q ranking.
    env,obs,info,_ = clone(state)
    seq = []
    for i,r in enumerate(trace):
        root = receiver if duration==0 or i<duration else source
        c,j,q,_,_ = select(models[root],obs,info["action_mask"],None,fast)
        if i==0:
            options = [dict(action=int(c.actions[k]),q=float(q[k]),lines=int(c.lines[k]),
                        board=c.boards[k].tolist()) for k in np.argsort(-q,kind="stable")]
        if c.actions[j]!=r["action"]:
            raise ValueError("P0 replay diverged")
        obs,_,end,cut,info = env.step(int(c.actions[j]))
        h,holes = heights(obs["board"])
        if (not np.array_equal(r["h"],h) or r["holes"]!=holes or info["lines_cleared"]!=r["lines"]
                or end!=r["end"] or cut or r["piece"]!=c.pieces[j] or r["col"]!=env.engine.last_lock_column):
            raise ValueError("Lock replay diverged")
        seq.append(int(r["action"]))
        if i+1==min(len(trace),horizon):
            board = obs["board"].tolist()
    return dict(receiver=receiver,duration=duration,ranking=options,actions=seq,board=board,
                lines=trace["lines"].tolist(),points=int((10*trace["lines"][:horizon].astype(int)**2).sum()))


def examples(path,samples,relay,swaps,only=None):
    dest = path/"examples"
    dest.mkdir(exist_ok=True)
    result = []
    best = nominate(samples,relay,swaps)
    models = {r:policy(("D",r)) for r in ROOTS}
    for label in ("prepared-triple","improved","four","interrupted","split","sequence"):
        if only and label!=only:
            continue
        if label not in best:
            result.append(dict(label=label,source=None,seed=None,step=None,kind=None,horizon=None,paths=0))
            continue
        _,r,who = best[label]
        if len(who)!=len(set(who)):
            raise ValueError("Duplicate comparison controller")
        s,i = r["source"],r["step"]
        job = (f"D_{s}",r["seed"])
        arc = Archive(job)
        state,_ = arc.get(i-1)
        obs,info = state[1:3]
        runs = read(directory("relay",job)/f"{i}.bin")
        horizon = r.get("horizon",1)
        views = []
        if label=="sequence":
            m = r["receiver"]
            swaps_at = read(directory("swap",job)/f"{i}-{m}.bin")
            runs = {0:runs[s]}|swaps_at["extra"]
        for guest in who:
            if label=="sequence":
                trace = runs[swaps_at["routes"][guest]]
                duration = guest
            else:
                trace,m,duration = runs[guest],guest,0
            views.append(replay(state,trace,models,s,m,duration,arc.fast,horizon))
        row = dict(label=label,source=s,seed=r["seed"],step=i,kind=r["kind"],horizon=horizon,paths=len(views))
        save(dest/f"{label}.json",row|dict(state={k:v.tolist() for k,v in obs.items()},
            mask=info["action_mask"].tolist(),digest=identity(obs,info["action_mask"]),branches=views))
        result.append(row)
        fig,axes = plt.subplots(1,len(views)+1,figsize=(3*(len(views)+1),6),layout="constrained")
        fig.suptitle(f"{label}    /    source {s}    /    environment {r['seed']}    /    lock {i:,}")
        for ax,v in zip(axes,[None]+views):
            a = np.asarray(v["board"] if v else obs["board"])
            ax.imshow(a!=0,vmin=0,vmax=1,cmap=ListedColormap(["#f2f6fa","#206286"]),interpolation="nearest")
            ax.set_xticks(np.arange(10),labels=np.arange(1,11))
            ax.set_yticks([])
            ax.set_xticks(np.arange(11)-.5,minor=True)
            ax.set_yticks(np.arange(21)-.5,minor=True)
            ax.grid(which="minor",color="white",lw=.8)
            ax.tick_params(which="minor",length=0)
            if v:
                tag = f" for {v['duration']}" if v["duration"] else ""
                ax.set_title(f"{v['receiver']}{tag}\n+{horizon} locks   {v['points']} pts",fontsize=10)
            else:
                ax.set_title(f"Start\n{info['score']:,} pts",fontsize=10)
        write(dest/f"{label}.png",fig)
        if not only:
            save(path/"progress.json",dict(count=80+len(result)*3,root=s))
    if not only:
        write_csv(path/"examples.csv",result)
    return sum(r["paths"] for r in result)
