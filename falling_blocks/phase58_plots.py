"""Root-matched validation, benchmark and finite-window diagnostics."""
from statistics import mean

from .phase5_plots import canvas
from .evolution_plots import write
from .phase58 import ALL, M, THRESHOLDS
from .phase58_errors import LABELS

COLORS = ["#46658b","#df753a","#007f72"]
COHORTS = [("C","final"),("D","final"),("C","selected"),("D","selected")]


def figures(path,rows,errors,ends,chosen):
    tags = ["P0","P1",chosen]
    fig,axes = canvas("AS-D at 5M    /    long validation only")
    for ax,metric in zip(axes,("pieces","lines")):
        data = [r for r in rows if r["factor"]=="D" and r["role"]=="final" and r["split"]=="long"]
        groups = [[r[metric] for r in data if r["policy"]==tag] for tag in ALL]
        ax.bar(ALL,list(map(mean,groups)),color=[COLORS[2] if t==chosen else COLORS[0] for t in ALL])
        for values in zip(*groups,strict=True):
            ax.plot(ALL,values,"o",ms=4,color="#182d43",alpha=.52)
        ax.set(ylabel=metric,xlabel=f"Selected {chosen}   /   gap ≤ {THRESHOLDS[chosen]}")
    write(path/"validation.png",fig)
    for split in ("S","L"):
        for name,fields in [("comparison",("pieces","lines","score","capped")),
                            ("behavior",("skip_rate","intervention_rate","holes","center_peak"))]:
            fig,axes = canvas(f"Formal {split}   /   dots show training roots",2,2)
            for ax,k in zip(axes,fields):
                for j,tag in enumerate(tags):
                    for i,(f,role) in enumerate(COHORTS):
                        values = [r[k] for r in rows if (r["factor"],r["role"],r["split"],r["policy"])
                                  ==(f,role,split,tag)]
                        x = i+(j-1)*.25
                        ax.bar(x,mean(values),width=.235,color=COLORS[j],label=tag if not i else None)
                        ax.scatter([x]*len(values),values,color="#182d43",s=9,alpha=.6,zorder=3)
                ax.set_xticks(range(4),["C 5M","D 5M","C selected","D selected"])
                ax.set_ylabel(k.replace("_"," "))
                ax.legend(frameon=False,ncol=3,fontsize=8)
            write(path/f"{name}-{split}.png",fig)
    fig,axes = canvas("Natural top-outs   /   final 30 placements in L",2,2)
    for ax,metric in zip(axes,("holes","center_peak","height","bumpiness")):
        for f,style in (("C","--"),("D","-")):
            for tag,col in zip(tags,COLORS):
                data = [r for r in ends if r["factor"]==f and r["role"]=="final"
                        and r["split"]=="L" and r["policy"]==tag]
                offsets = sorted(set(r["offset"] for r in data))
                ax.plot(offsets,[mean(r[metric] for r in data if r["offset"]==k) for k in offsets],
                        style,label=f"{f} 5M {tag}",color=col,lw=2)
        ax.set(xlabel="Placements relative to terminal lock",ylabel=metric.replace("_"," "))
        ax.legend(frameon=False,ncol=2,fontsize=8)
    write(path/"terminal.png",fig)
    for horizon in (100,500):
        fig,axes = canvas(f"Skip minus clear   /   both actions nonterminal, {horizon} placements",2,2)
        for ax,k in zip(axes,("score","survival","skip_better","reversal")):
            for f,p,color,style in (("C",M,COLORS[0],"--"),("C",5*M,COLORS[0],"-"),
                                     ("D",M,COLORS[1],"--"),("D",5*M,COLORS[1],"-")):
                data = {r["band"]:r["mean"] for r in errors if r["factor"]==f and r["point"]==p
                        and r["horizon"]==horizon and r["metric"]==k and r["terminal"]=="0/0"}
                ax.plot(LABELS,[data.get(x) for x in LABELS],style,marker="o",
                        label=f"{f} {p//M}M",color=color,lw=2)
            ax.axhline(.5 if k in ("skip_better","reversal") else 0,color="#373f50",lw=.7)
            ax.set(xlabel="Predicted Q gap",ylabel=k.replace("_"," "))
            ax.legend(frameon=False,ncol=2,fontsize=8)
        write(path/f"errors-{horizon}.png",fig)
