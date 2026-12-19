"""Five-root figures. Survival is right-censored at the panel cap."""
from statistics import mean
import numpy as np

from .phase5_plots import canvas, write
from .phase57_analysis import groups

NAMES = dict(zip("ABCDE",("1-step","3-step","5-step","10-step","Double")))
COLORS = dict(zip(NAMES,("#394454","#068673","#3A6DBD","#C76927","#9A4386")))


def series(ax,rows,x,y,names=NAMES,colors=COLORS):
    for m,label in names.items():
        points = groups([r for r in rows if r["method"]==m],[x])
        xs = sorted(p[0] for p in points)
        vals = np.array([[r[y] for r in points[t,]] for t in xs])
        ax.plot(xs,vals,color=colors[m],alpha=.10)
        ax.plot(xs,vals.mean(1),label=label,color=colors[m],lw=2.3,marker=".")


def figures(path,validation,td,estimates,curves,branches,*,names=NAMES,colors=COLORS):
    fig,axes = canvas("P0 validation   /   100 environments per root",rows=2)
    for ax,key,title in zip(axes,("pieces","lines","q","v"),
                             ("Survival (cap 1,000)","Lines","Chosen Q","Predicted V")):
        series(ax,validation,"placements",key,names,colors)
        ax.set(xlabel="Training locks",ylabel=title)
    axes[0].legend(fontsize=8)
    write(path/"learning.png",fig)
    fig,axes = canvas("Sampled TD residuals and intervention exposure")
    series(axes[0],td,"point","mae",names,colors)
    axes[0].set(xlabel="Training locks",ylabel="Mean absolute TD error")
    axes[0].legend(fontsize=8)
    fixed = [r for r in estimates if r["role"]=="million" and r["split"]=="L"]
    for i,m in enumerate(names):
        rows = [r for r in fixed if r["method"]==m and r["policy"]=="P4"]
        for r in rows:
            axes[1].plot([i]*3,[r["gap_p10"],r["gap_p50"],r["gap_p90"]],".-",alpha=.65,color=colors[m])
    axes[1].axhline(20,ls="--",color="black",lw=1)
    axes[1].set(xticks=range(len(names)),xticklabels=names.values(),ylabel="P4 eligible Q gaps (p10, p50, p90)")
    write(path/"diagnostics.png",fig)
    fig,axes = canvas("At one million locks   /   L benchmark",rows=2)
    for ax,k in zip(axes,("pieces","score_per_100","lines","multi")):
        for j,tag in enumerate(("P0","P4")):
            vals = [[r[k] for r in fixed if r["method"]==m and r["policy"]==tag] for m in names]
            x = np.arange(len(names))+.38*(j-.5)
            ax.bar(x,list(map(mean,vals)),.36,color=("#28688D","#ECAB58")[j],label=tag)
            for u,v in zip(x,vals):
                ax.scatter([u]*len(v),v,s=13,color="#182C40",alpha=.6)
        ax.set(xticks=range(len(names)),xticklabels=names.values(),ylabel=k.replace("_"," "))
    axes[0].legend()
    write(path/"comparison.png",fig)
    fig,axes = canvas("Survival after each placement   /   final P0 and P4",rows=2)
    for ax,(split,tag) in zip(axes,[("S","P0"),("S","P4"),("L","P0"),("L","P4")]):
        for m,label in names.items():
            g = groups([r for r in curves if r["method"]==m and r["condition"]==split
                        and r["policy"]==tag],["root"])
            cap = 1000 if split=="S" else 10000
            grid = np.arange(cap+1)
            ys = []
            for values in g.values():
                pos = np.searchsorted([r["pieces"] for r in values],grid,side="right")
                ys.append(np.array([1.,*[r["survival"] for r in values]])[pos])
            ax.step(grid,np.mean(ys,axis=0),where="post",label=label,color=colors[m])
        ax.set(xlabel=f"{split}   /   {tag}   locks",ylabel="Survival probability",ylim=(0,1.02))
    axes[0].legend(fontsize=8)
    write(path/"survival.png",fig)
    fig,axes = canvas("Skip minus immediate clear   /   finite paired rollouts",rows=2)
    for i,scope in enumerate(("own","common")):
        subset = [r for r in branches if r["risk"]=="all" and r["scope"]==scope]
        for j,k in enumerate(("error","reversal")):
            ax = axes[2*i+j]
            series(ax,subset,"horizon",k,names,colors)
            ax.set(xscale="log",xlabel=f"{scope} positions   /   locks",
                   ylabel=("Predicted gap minus realized gap","Rank reversal fraction")[j])
            ax.axhline(0,color="#394454",lw=.7)
    axes[0].legend(fontsize=8)
    write(path/"errors.png",fig)
