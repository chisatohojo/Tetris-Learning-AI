"""Policy outcomes and conditional risk on the common L benchmark."""
from statistics import mean
import numpy as np

from .phase5_plots import canvas
from .evolution_plots import write
from .phase59_panels import TAGS
from .phase57_analysis import groups

COLORS = dict(zip(TAGS,("#6c7380","#228351","#1462a6","#aa5533","#aa3388",
                       "#86723a","#57909c","#774bb0","#e0850d")))


def figures(path,roots,survival,risk,winner):
    data = [r for r in roots if r["factor"]=="D" and r["role"]=="final" and r["split"]=="L"]
    def col(t,k):
        return [r[k] for r in data if r["policy"]==t]
    fig,axs = canvas("AS-D 5M    /    Formal L, five training roots",2,2)
    for ax,k in zip(axs,("pieces","score","intervention_rate","score_per_100")):
        for t in TAGS:
            y = col(t,k)
            ax.bar(t,mean(y),color=COLORS[t])
            ax.scatter([t]*5,y,s=10,color="#192a42",zorder=3)
        ax.set_ylabel(k.replace("_"," "))
    write(path/"policies.png",fig)
    fig,axs = canvas("AS-D 5M    /    Mean episode efficiency and survival")
    for ax,k in zip(axs,("score_per_100","intervention_rate")):
        for t in TAGS:
            ax.scatter(mean(col(t,k)),mean(col(t,"pieces")),color=COLORS[t],s=65,label=t)
        ax.set(xlabel=k.replace("_"," "),ylabel="Placements per game")
        ax.legend(ncol=3,fontsize=8,frameon=False)
    write(path/"pareto.png",fig)
    fig,axs = canvas("AS-D 5M    /    Alive after lock")
    for ax,split in zip(axs,("S","L")):
        panel = [r for r in survival if r["factor"]=="D" and r["role"]=="final" and r["split"]==split]
        for (tag,),g in groups(panel,["policy"]).items():
            points = sorted((x,mean(r["survival"] for r in rs)) for (x,),rs in groups(g,["lock"]).items())
            ax.plot(*zip(*points),color=COLORS[tag],label=tag,lw=2 if tag in ("P4",winner) else 1.15)
        ax.set(xlabel=f"Placements ({split})",ylabel="Survival",ylim=(0,1.02))
        ax.legend(ncol=3,fontsize=8,frameon=False)
    write(path/"survival.png",fig)
    for category,fields,xlabel in (("hazards",("height","center_peak","holes"),"Bin lower bound"),
                                    ("terminal",("height","center_peak","holes"),"Offset from top-out")):
        fig,axs = canvas("100-lock top-out risk" if category=="hazards" else "Natural top-outs only",3)
        for ax,field in zip(axs,fields):
            series = risk[category]
            index,y = "offset",field
            if category=="hazards":
                series = [r for r in series if r["feature"]==field]
                index,y = "lower","risk"
            for (tag,),g in groups(series,["policy"]).items():
                pts = sorted((x,mean(r[y] for r in subset)) for (x,),subset in
                             groups([r for r in g if r[y] is not None],[index]).items())
                if pts:
                    ax.plot(*zip(*pts),color=COLORS[tag],label=tag,marker="o" if index=="lower" else None)
            ax.set(xlabel=xlabel,title=field.replace("_"," "))
        axs[0].legend(ncol=3,frameon=False,fontsize=8)
        write(path/f"{category}.png",fig)
    fig,axs = canvas("AS-D 5M    /    Danger exposure and first recovery")
    for ax,k in zip(axs,("frequency","recovery")):
        for tag in TAGS:
            rates = [r[k] for r in risk["danger"] if r["policy"]==tag and r[k] is not None]
            ax.bar(tag,mean(rates),color=COLORS[tag])
        ax.set(ylabel=k,ylim=(0,1))
    write(path/"recovery.png",fig)
    fig,axs = canvas(f"Transfer of {winner}    /    L, matched differences from P4")
    for ax,k in zip(axs,("pieces","score_per_100")):
        for i,(f,role) in enumerate([("C","final"),("C","selected"),("D","final"),("D","selected")]):
            g = [r for r in roots if (r["factor"],r["role"],r["split"])==(f,role,"L")]
            series = {(r["root"],r["policy"]):r[k] for r in g}
            diff = [r[k]-series[r["root"],"P4"] for r in g if r["policy"]==winner]
            ax.scatter(np.full(len(diff),i),diff,color=COLORS[winner])
            ax.plot([i-.24,i+.24],[mean(diff)]*2,color="#152641",lw=2)
        ax.set_xticks(range(4),["C 5M","C selected","D 5M","D selected"])
        ax.axhline(0,color="#888888",ls="--",lw=1)
        ax.set_ylabel(k.replace("_"," "))
    write(path/"transfer.png",fig)
