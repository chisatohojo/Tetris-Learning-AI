"""Plots use capped lifetimes, stopped scores, and observed risk sets."""
import numpy as np
from matplotlib.ticker import StrMethodFormatter

from .phase5_plots import canvas,write
from .phase57_analysis import groups
from .phase513_stats import METHODS,avg

LABEL = dict(B="MLP Binary",D="CNN Binary",H="H-B3")
COLOR = dict(B="#265b9d",D="#008575",H="#cc562c")


def chart(ax,rows,k,label,interval_k=10):
    for m in METHODS:
        g = [r for r in rows if r["method"]==m]
        ax.plot([r["section"]*interval_k for r in g],[r[k] for r in g],"o-",ms=4,label=LABEL[m],color=COLOR[m])
    ax.set(ylabel=label,xlabel="Interval end (thousand locks)")


def figures(path,games,roots,curves,intervals,km,index,interval_k=10):
    fig,axes = canvas("Endurance   /   natural exits and stopped scores")
    for m in METHODS:
        s = [r for r in km if r["policy"]==m]
        axes[0].step([0]+[r["pieces"] for r in s],[1]+[r["survival"] for r in s],
                     where="post",lw=2,ls="--" if m=="H" else "-",label=LABEL[m],color=COLOR[m])
        history = groups([r for r in curves if r["method"]==m],["root","seed"])
        grid = np.arange(10*interval_k+1)*1000
        scores = [np.interp(grid,[0]+[r["step"] for r in g],[0]+[r["score"] for r in g]) for g in history.values()]
        axes[1].plot(grid,np.mean(scores,0),label=LABEL[m],lw=2,color=COLOR[m])
    axes[0].set(ylabel="Survival probability",ylim=(-.02,1.04))
    axes[1].set(ylabel="Mean cumulative score (flat after death)")
    for ax in axes:
        ax.set_xlabel("Locks")
        ax.legend()
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    write(path/"survival-score.png",fig)
    fig,axes = canvas("Observed intervals   /   partial intervals included",rows=2)
    for ax,k,label in zip(axes,("points100","lines100","skip","hold"),
                          ("Points per 100","Lines per 100","Skip rate","HOLD rate")):
        chart(ax,intervals,k,label,interval_k)
    axes[0].legend()
    write(path/"efficiency.png",fig)
    fig,axes = canvas("Board maintenance   /   means among observed games",rows=2)
    for ax,k,label in zip(axes,("height","holes","center_peak","asymmetry"),
                          ("Maximum height","Holes","Central four maximum","Occupancy: left minus right")):
        chart(ax,intervals,k,label,interval_k)
    axes[0].legend()
    write(path/"geometry.png",fig)
    fig,axes = canvas(f"Clear mix by {interval_k}k interval   /   1 to 4 lines",n=3,rows=2)
    for i,m in enumerate(METHODS):
        g = [r for r in intervals if r["method"]==m]
        for j,field in enumerate(("share","contribution")):
            ax = axes[3*j+i]
            bottom = np.zeros(len(g))
            for n,color in enumerate(("#466691","#128071","#eda747","#923e76"),1):
                y = np.array([r[field+str(n)] or 0 for r in g])
                ax.bar(np.arange(len(y))+1,y,bottom=bottom,color=color,label=str(n))
                bottom += y
            ax.set(title=LABEL[m],xlabel="Interval",ylabel=("Event share","Share of lines")[j],ylim=(0,1))
            if i==2:
                ax.legend(loc="upper right",ncol=4)
    write(path/"clears.png",fig)
    fig,axes = canvas("Training roots for B and D   /   environment seeds for H-B3",rows=2)
    for ax,k,label in zip(axes,("pieces","points100","per_1000","recovery"),
                           ("Capped lifetime","Points per 100","Danger entries per 1k","Recovery when observed")):
        for i,m in enumerate(METHODS):
            y = [r[k] for r in roots if r["method"]==m and r[k] is not None]
            if y:
                ax.scatter(i+np.linspace(-.13,.13,len(y)),y,c=COLOR[m],s=40)
                ax.plot(i,avg(y),"_",color="#202935",ms=30,mew=2)
            else:
                ax.text(i,.5,"No events",ha="center")
        ax.set(ylabel=label,xticks=range(3),xticklabels=list(LABEL.values()),xlim=(-.5,2.5))
    write(path/"roots-risk.png",fig)
    fig,axes = canvas("Lifetime and efficiency   /   each dot is one game")
    for m in METHODS:
        g = [r for r in games if r["method"]==m]
        for ax,k,label in zip(axes,("pieces","holes"),("Observed locks","Mean holes")):
            ax.scatter([r[k] for r in g],[r["points100"] for r in g],s=30,color=COLOR[m],alpha=.65,label=LABEL[m])
            ax.set(xlabel=label,ylabel="Points per 100 locks")
    axes[0].legend()
    write(path/"tradeoff.png",fig)
    fig,axes = canvas("Matched environment 20000   /   every 1,000 locks",rows=2)
    for row in index:
        if row["label"]!="paired":
            continue
        g = [r for r in curves if all(r[k]==row[k] for k in ("method","root","seed"))]
        m = row["method"]
        for ax,k in zip(axes,("score","height","holes","occupancy")):
            ax.plot([r["step"]/1000 for r in g],[r[k] for r in g],color=COLOR[m],label=LABEL[m])
            ax.set(xlabel="Thousand locks",ylabel=k)
    axes[0].legend()
    write(path/"representatives.png",fig)


def failures(path,rows,games):
    """Backward alignment. Keep every natural ending identifiable."""
    fig,axes = canvas("Six natural exits   /   MLP Binary, last 500 locks",rows=2)
    ended = {(r["method"],r["root"],r["seed"]) for r in games if int(r["top_out"])}
    for key,g in groups(rows,["method","root","seed"]).items():
        if key not in ended:
            continue
        for ax,k in zip(axes,("holes","center_peak","candidates","value")):
            y = np.array([float(r[k]) for r in g])
            # Ten-lock block means in chronological order; death belongs to the last block.
            ax.plot(np.arange(1-len(y)//10,1)*10,y.reshape(-1,10).mean(1),
                    lw=1.4,label="/".join(map(str,key)))
            ax.set(xlabel="Locks relative to exit",ylabel=k)
    axes[0].legend(fontsize=7,ncol=2)
    axes[1].axhline(16,ls="--",color="black",lw=.9)
    write(path/"failure-windows.png",fig)
