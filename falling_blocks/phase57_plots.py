"""Matched roots, uncensored denominators and descriptive intervention effects."""
from statistics import mean

import numpy as np

from .evolution_plots import write
from .phase5_plots import canvas
from .phase57 import M, MAJOR
from .phase57_analysis import groups

COLORS = {"C":"#2264a5","D":"#dc631e"}


def trend(ax,rows,x,y,scale=1):
    for f,color in COLORS.items():
        group = [r for r in rows if r["factor"]==f and r[y] is not None]
        for root, subset in groups(group,["root"]).items():
            subset.sort(key=lambda r:r[x])
            ax.plot([r[x]/scale for r in subset],[r[y] for r in subset],color=color,alpha=.27,lw=1)
        points = sorted((i/scale,mean(r[y] for r in g)) for (i,),g in groups(group,[x]).items())
        if points:
            ax.plot(*zip(*points),color=color,marker=".",lw=2.5,label="AS-"+f)
    ax.set_ylabel(y.replace("_"," "))
    ax.legend(frameon=False)


def figures(path,fixed,validation,km,branch,levels,terminal,refs):
    short = [r for r in validation if r["panel"]=="short"]
    for name,metrics in (("validation",("lines","pieces")),("prediction",("q","v"))):
        fig,axes = canvas("Short validation   /   thin lines show individual learning roots")
        for ax,y in zip(axes,metrics):
            trend(ax,short,"point",y,M)
            ax.set_xlabel("Training placements (millions)")
        write(path/f"{name}.png",fig)
    fig,axes = canvas("Validation by cumulative training time   /   one line per root")
    for ax,panel in zip(axes,("short","extended")):
        for (f,s),g in groups([r for r in validation if r["panel"]==panel],["factor","root"]).items():
            ax.plot([r["elapsed_s"]/60 for r in g],[r["pieces"] for r in g],color=COLORS[f],alpha=.65)
        for f,c in COLORS.items():
            ax.plot([],[],color=c,label="AS-"+f)
        ax.legend(frameon=False)
        ax.set(title=panel,xlabel="Cumulative training minutes",ylabel="Placements per game")
    write(path/"time.png",fig)
    for split in "SL":
        rows = [r for r in fixed if r["split"]==split]
        for name,metrics in (("growth",("lines","pieces","score","lines_per_100")),
                             ("board",("height","holes","bumpiness","well","center_peak","occupancy")),
                             ("policy",("skip_rate","skip_lines5","hold_rate","opportunity")),
                             ("clears",("share_1","share_2","share_3","share_4"))):
            fig,axes = canvas(f"{split}   /   {name}   /   five matched roots",len(metrics)//2,2)
            for ax,y in zip(axes,metrics):
                trend(ax,rows,"point",y,M)
                ax.set_xlabel("Training placements (millions)")
            write(path/f"{name}-{split}.png",fig)
        fig,axes = canvas(f"{split}   /   probability of surviving beyond each placement")
        for ax,f in zip(axes,"CD"):
            for point in MAJOR:
                paths = []
                for root,g in groups([r for r in km if r["factor"]==f and r["split"]==split and
                                      r["point"]==point],["root"]).items():
                    line = np.full(1001 if split=="S" else 10001,1.)
                    for r in g:
                        line[r["pieces"]:] = r["survival"]
                    paths.append(line)
                ax.step(np.arange(len(line)),np.mean(paths,axis=0),where="post",label=f"{point//M}M")
            ax.set(xlabel="Placements",ylabel="Survival",title="AS-"+f,ylim=(-.02,1.02))
            ax.legend(frameon=False,ncol=3)
        write(path/f"survival-{split}.png",fig)
        fig,axes = canvas(f"{split}   /   gap to H-B3   /   positive means below reference")
        for ax,y in zip(axes,("lines","pieces")):
            base = next(r[y] for r in refs if r["method"]=="H-B3" and r["split"]==split)
            trend(ax,[r|{y:base-r[y]} for r in rows],"point",y,M)
            ax.set_xlabel("Training placements (millions)")
        write(path/f"gap-{split}.png",fig)
    if terminal:
        fig,axes = canvas("Natural top-outs only   /   5M, long panel",3,2)
        ends = [r for r in terminal if r["split"]=="L" and r["point"]==5*M]
        for ax,y in zip(axes,("height","holes","bumpiness","center_peak","hold","column")):
            trend(ax,ends,"offset",y)
            ax.set_xlabel("Lock relative to top-out")
        write(path/"terminal.png",fig)
    fig,axes = canvas("Skip minus forced clear   /   equal game and learning-root weights",3,2)
    for ax,y in zip(axes,("score","reach","top_out","holes","height","discounted")):
        ax.axhline(0,lw=1,color="#777777")
        for (f,p),g in groups(branch,["factor","point"]).items():
            points = sorted((i,mean(r[y] for r in row)) for (i,),row in groups(g,["horizon"]).items())
            ax.plot(*zip(*points),color=COLORS[f],ls="-" if p==5*M else "--",marker=".",
                    label=f"{f} {p//M}M")
        ax.set(xlabel="Horizon (placements)",ylabel=y,xscale="log")
        ax.legend(frameon=False,ncol=2)
    write(path/"interventions.png",fig)
    fig,axes = canvas("Predicted V and realized discounted training return after the first lock   /   500 horizon")
    for ax,f in zip(axes,"CD"):
        data = [r for r in levels if r["horizon"]==500 and r["factor"]==f]
        for (p,b),g in groups(data,["point","branch"]).items():
            ax.scatter([r["v"] for r in g],[r["realized_v"] for r in g],marker="o" if b=="A" else "^",
                       label=f"{p//M}M  {b}")
        lim = max(max(r["v"],r["realized_v"]) for r in data)*1.05
        ax.plot([0,lim],[0,lim],lw=1,color="#555555",ls="--")
        ax.set(xlabel="Predicted V",ylabel="Observed return through lock 500",title="AS-"+f)
        ax.legend(frameon=False)
    write(path/"calibration.png",fig)
