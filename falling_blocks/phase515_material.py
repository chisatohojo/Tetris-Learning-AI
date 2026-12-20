"""Static research panels and reproducible public decision records."""
import argparse
from copy import deepcopy
import json
import sys

import numpy as np

from .afterstate import options
from .phase513_play import policy, read, select
from .phase514_cases import window
from .phase57_branches import forks
from .phase513_stats import PIECES
from .phase515 import CPU,ROOTS,FOCUS,directory,OUT,save
from .phase515_sample import Archive,evaluate,depth


def reconstruct(job,step,nets):
    arc = Archive(job)
    r = evaluate(arc,step-1,nets)
    (env,obs,info,_),saved = arc.get(step-1)
    c = options(obs,info["action_mask"],vectorized=arc.fast)
    rows = []
    for i,root in enumerate(ROOTS):
        q = r["q"][i]
        j = int(q.argmax())
        action = int(c.actions[j])
        after,reward,end,cut,details = deepcopy(env).step(action)
        if (not np.array_equal(after["board"],c.boards[j]) or reward!=c.score[j]
                or end!=c.terminal[j] or cut or details["placed_delta"]!=1):
            raise ValueError("Selected placement failed replay")
        if root==r["source"] and action!=saved["frame"][0]:
            raise ValueError("Source playback")
        chosen = dict(root=root,action=action,hold=action>=40,piece=PIECES[int(c.pieces[j])-2],
                      lines=int(c.lines[j]),value=float(q[j]),focus=FOCUS[root]+1,
                      depth=int(depth(r["post"][j])[FOCUS[root]]),board=c.boards[j].tolist())
        rows.append(chosen|dict(ranking=c.actions[np.argsort(-q,kind="stable")].tolist(),
                  q={int(a):float(q[r["alias"][a]]) for a in np.flatnonzero(r["mask"])}))
    return dict(source=r["source"],seed=job[1],step=step,digest=r["digest"],
                obs={k:np.asarray(v).tolist() for k,v in obs.items()},mask=r["mask"].tolist(),choices=rows)


def panel(file,doc,label):
    from .evolution_plots import plt,write
    from matplotlib.colors import ListedColormap
    obs = doc["obs"]
    titles = dict(split="Different placements",unanimous="Shared decision",triple="A distinct triple",
         four="Four lines",skip="Deferring a clear",**{"well-split":"Keep or close the well",
         "three-source":"Three lines"})
    name = titles.get(label,"Holding a well open")
    if label=="triple-path":
        name = "One triple in the next five moves"
    fig,axs = plt.subplots(1,6,figsize=(16,7.9))
    fig.subplots_adjust(left=.04,right=.98,top=.78,bottom=.18,wspace=.16)
    colors = ["#205a81","#008477","#ac5314","#84479c","#95465a"]
    fig.patch.set_facecolor("#f5f7fa")
    fig.text(.04,.93,name,fontsize=23,weight="bold",color="#102f47")
    fig.text(.96,.937,f"PHASE 5.15    /    {doc['source']}    /    {doc['seed']}    /    LOCK {doc['step']:,}",
             ha="right",color="#435b73",fontsize=11)
    held = int(np.max(obs["hold"]))
    preview = "   ".join(PIECES[p-2] for p in obs["next"])
    fig.text(.04,.875,f"Current   {PIECES[obs['current']-2]}        Hold   {PIECES[held-2] if held else '-'}"
             f"        Next   {preview}",color="#314964",fontsize=13)
    for i,ax in enumerate(axs):
        d = doc["choices"][i-1] if i else obs
        board = np.asarray(d["board"])
        color = colors[i-1] if i else "#3c5066"
        ax.imshow(board>0,vmin=0,vmax=1,cmap=ListedColormap(["#e3e9ef",color]),interpolation="nearest")
        ax.set_xticks(range(10),labels=range(1,11),fontsize=8)
        ax.set_yticks([])
        ax.set_xticks(np.arange(11)-.5,minor=True)
        ax.set_yticks(np.arange(21)-.5,minor=True)
        ax.grid(which="minor",color="white",linewidth=.7)
        ax.tick_params(which="both",length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(str(d["root"]) if i else "Before",fontsize=13,color=color,weight="bold",pad=10)
        caption = (f"{d['piece']}   /   ID {d['action']}   /   {d['lines']} lines\n"
                   f"{'Hold' if d['hold'] else 'Direct'}   /   Q {d['value']:.2f}\n"
                   f"Col {d['focus']}   depth {d['depth']}") if i else "Shared state\nP0  /  greedy"
        if i and label=="triple-path":
            caption += "\nClears   " + "  ".join(map(str,doc["follow"][i-1]["lines"]))
        ax.text(.5,-.09,caption,transform=ax.transAxes,ha="center",va="top",fontsize=10,color=color,linespacing=1.5)
    fig.text(.04,.035,"After clear   /   Q values are model-specific. Column markers refer to the prior hypotheses.",
             fontsize=10,color="#435b73")
    write(file,fig)


def triple_path(nets):
    """Illustration only. Compare preparation when all models take available triples."""
    root = ROOTS[2]
    for seed in range(20000,20005):
        job = f"D_{root}",seed
        arc = Archive(job)
        samples = read(directory("common",job)/"0.sample")
        for sample in samples:
            i = sample["step"]-1
            d = window(job,i,i+5)
            if 3 not in d["frame"][1:,2] or d["frame"][0,2]==3:
                continue
            (env,obs,info,_),_ = arc.get(i)
            paths = []
            for net in nets:
                e,_ = forks(env)
                ob,meta = obs,info
                trace = dict(actions=[],lines=[],boards=[])
                for _ in range(5):
                    c,j,*_ = select(net,ob,meta["action_mask"],None,arc.fast)
                    action = int(c.actions[j])
                    ob,_,end,_,meta = e.step(action)
                    trace["actions"].append(action)
                    trace["lines"].append(int(meta["lines_cleared"]))
                    trace["boards"].append(ob["board"].tolist())
                    if end:
                        break
                paths.append(trace)
            if paths[2]["actions"]!=d["frame"][:,0].tolist():
                raise ValueError("Triple example diverged")
            if sum(3 in p["lines"] for p in paths)==1:
                return dict(root=root,seed=seed,step=i+1),paths
    return None,None


def render(path,clips):
    from .experiment import write_csv
    target = path/"examples"
    target.mkdir(exist_ok=True)
    nets = [policy(("D",root)) for root in ROOTS]
    example,follow = triple_path(nets)
    if example:
        clips["triple-path"] = example
    index = []
    for label,location in clips.items():
        job = f"D_{location['root']}",location["seed"]
        doc = reconstruct(job,location["step"],nets)
        if label=="triple-path":
            doc.update(follow=follow)
        if label=="skip":
            file = directory("fork",job)/f"{location['step']}.pair"
            pair = read(file)
            row = pair["rows"][-1]
            doc["branch"] = row
            doc["alternative_actions"] = pair["alternative"].hex()
            arc = Archive(job)
            (env,_,info,_),_ = arc.get(location["step"]-1)
            for action in pair["alternative"]:
                _,_,end,_,last = env.step(action)
            if last["score"]-info["score"]!=row["alt_score"] or end==row["alt_alive"]:
                raise ValueError("Alternative playback failed")
        save(target/f"{label}.json",doc)
        panel(target/f"{label}.png",doc,label)
        index.append(dict(label=label,**location,digest=doc["digest"],
            **{f"action_{r['root']}":r["action"] for r in doc["choices"]}))
    write_csv(path/"examples.csv",index)
    return index


if __name__=="__main__":
    sys.path.insert(0,str(CPU))
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=int,choices=ROOTS)
    parser.add_argument("seed",type=int,choices=range(20000,20005))
    parser.add_argument("step",type=int)
    args = parser.parse_args()
    print(json.dumps(reconstruct((f"D_{args.root}",args.seed),args.step,
                                 [policy(("D",r)) for r in ROOTS])))
