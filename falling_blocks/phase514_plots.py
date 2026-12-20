"""Extra strategy panels for the 1M follow-up."""
import numpy as np

from .phase5_plots import canvas,write
from .phase57_analysis import groups
from .phase513_plots import LABEL,COLOR,METHODS
from .phase513_stats import aggregate


def strategy(path,roots,results,intervals):
    nn = sorted((r for r in roots if r["kind"]=="training"),key=lambda r:(r["method"],r["unit"]))
    h = aggregate([r for r in roots if r["method"]=="H"],["method"],list(roots[0])[3:])[0]
    rows = nn+[h]
    names = [f'{r["method"]}  {r["unit"]}' for r in nn]+["H-B3"]
    fig,axes = canvas("Spatial tendencies   /   columns 1 to 10 from left",n=3)
    for ax,k,title in zip(axes,("left_edge","empty","column"),("Landing left edge","Entire column empty","Occupancy")):
        z = np.array([[r[f"{k}{i}"] for i in range(10)] for r in rows])
        ax.grid(False)
        im = ax.imshow(z,cmap="viridis",aspect="auto",vmin=0)
        ax.set(xticks=range(10),xticklabels=range(1,11),yticks=range(len(rows)),yticklabels=names,title=title)
        fig.colorbar(im,ax=ax,format="{x:.1%}")
    write(path/"columns.png",fig)
    fig,axes = canvas("Individual policies   /   H-B3 averaged over environments",rows=2)
    for ax,k,title in zip(axes,("points100","pieces","i_held","i_retrieved"),
                         ("Score per 100","Observed lifetime","I held after lock","I placements from HOLD")):
        ax.barh(names,[r[k] for r in rows],color=[COLOR[r["method"]] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel(title)
    write(path/"seed-comparison.png",fig)
    fig,axes = canvas("Where points come from   /   clear size by 100k interval",n=3)
    for m,ax in zip(METHODS,axes):
        g = [r for r in intervals if r["method"]==m]
        bottom = np.zeros(len(g))
        for n,color in enumerate(("#466691","#128071","#eda747","#923e76"),1):
            y = np.array([r[f"points_share{n}"] or 0 for r in g])
            ax.bar([r["section"] for r in g],y,bottom=bottom,color=color,label=str(n))
            bottom += y
        ax.set(title=LABEL[m],ylabel="Score contribution",xlabel="Interval",ylim=(0,1.1))
        ax.legend(ncol=4,loc="upper center")
    write(path/"score-mix.png",fig)
    fig,axes = canvas("CNN Binary   /   surviving games within each training root",rows=2)
    seeds = aggregate([r for r in results["sections"] if r["method"]=="D"],["root","section"],
                      ["points100","holes","share2","share3"])
    for (root,),g in groups(seeds,["root"]).items():
        for ax,k in zip(axes,("points100","holes","share2","share3")):
            ax.plot([r["section"] for r in g],[r[k] for r in g],"o-",ms=3,label=str(root))
            ax.set(xlabel="Interval (100k locks)",ylabel=k)
    axes[0].legend(ncol=2,fontsize=8)
    write(path/"cnn-strategies.png",fig)
    fig,axes = canvas("Highest live risk by method   /   30 locks before to 100 after",rows=2)
    for m in METHODS:
        peak = min((r for r in results["peaks"] if r["method"]==m),
                   key=lambda r:(-r["risk"],r["root"],r["seed"]))
        g = [r for r in results["peak-traces"] if all(r[k]==peak[k] for k in ("method","root","seed"))]
        for ax,k in zip(axes,("height","center_peak","holes","candidates")):
            ax.plot([r["relative"] for r in g],[r[k] for r in g],color=COLOR[m],label=LABEL[m])
            ax.set(xlabel="Relative lock",ylabel=k)
    axes[0].legend()
    write(path/"peak-recovery.png",fig)


def endings(path,deaths):
    from .phase5_catalog import csv_rows
    fig,axes = canvas("New natural exits   /   10-lock means before top-out",rows=2)
    for row in deaths:
        if not int(row["new"]):
            continue
        name = f'{row["method"]}_{row["root"]}-{row["seed"]}'
        records = csv_rows(path.parent/"cases"/name/"tail.csv")
        for ax,k in zip(axes,("holes","center_peak","candidates","value")):
            y = np.array([float(r[k]) for r in records]).reshape(-1,10).mean(1)
            ax.plot(np.arange(1-len(y),1)*10,y,label=name)
            ax.set(xlabel="Locks relative to exit",ylabel=k)
    axes[0].legend(fontsize=8)
    axes[1].axhline(16,color="black",ls="--",lw=1)
    write(path/"new-exits.png",fig)
