"""Static diagnostics, scaled only where labelled."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .evolution_plots import plt,write
from .phase5_catalog import csv_rows
from .phase5_plots import canvas
from .phase515 import ROOTS
from .phase515_fork import HORIZONS

COLORS = ("#205a81","#008477","#c66118","#84479c","#a03d58")
TITLES = ("A   Keep vs fill","B   Skip vs clear","C   I now vs hold",
          "D   3+ vs double","E   Four vs other")


def heat(ax,x,labels,title,percent=True):
    a = np.asarray(x,float)
    cmap = LinearSegmentedColormap.from_list("well",["#edf6fa","#6cc5bc","#124663"])
    im = ax.imshow(a,cmap=cmap,aspect="auto",vmin=min(0,float(a.min())),vmax=float(a.max()))
    ax.grid(False)
    ax.set_xticks(range(len(labels)),labels=labels,rotation=20 if len(labels)==5 else 0)
    ax.set_yticks(range(5),labels=ROOTS)
    ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=12)
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,f"{v:.1%}" if percent else f"{v:.2f}",ha="center",va="center",fontsize=9,
                color="white" if im.norm(v)>.71 else "#163149")


def by_model(ax,data,key,value,label):
    for root,color in zip(ROOTS,COLORS):
        g = sorted((r for r in data if r["root"]==root),key=lambda r:r[key])
        ax.plot([r[key] for r in g],[r[value] for r in g],"o-",label=str(root),color=color,ms=4,lw=2)
    ax.set_ylabel(label)


def figures(path,models,columns,trend,contexts,effects):
    fig,axes = canvas("Column profiles   /   observed post-clear boards",n=1,rows=3)
    for ax,k,title in zip(axes,("empty_rate","well_rate","place"),
                          ("Empty column","Well depth ≥ 2","Landing left edge")):
        heat(ax,[[c[k] for c in columns if c["root"]==r] for r in ROOTS],range(1,11),title)
    write(path/"columns.png",fig)
    fig,axes = canvas("Column profiles   /   I pieces and recurrence",n=1,rows=3)
    for ax,k,title in zip(axes,("vertical_share","pos4","reform"),
                          ("Share of vertical I placements","Share of four-line clears","Well returns within 10 locks")):
        heat(ax,[[c[k] for c in columns if c["root"]==r] for r in ROOTS],range(1,11),title)
    write(path/"well-return.png",fig)
    all_pairs = [r for r in csv_rows(path/"matrices.csv") if r["group"]=="all"]
    fig,axes = canvas("Identical states   /   10,000 decisions per policy",rows=2)
    for ax,k,title in zip(axes,("id","rho","top3","hold"),
                          ("Action agreement","Rank correlation","Top-three overlap","HOLD agreement")):
        heat(ax,np.array([float(r[k]) for r in all_pairs]).reshape(5,5),ROOTS,title,k!="rho")
    write(path/"agreement.png",fig)
    fig,axes = canvas("When both choices exist   /   conditional preservation",n=1,rows=2)
    for ax,kind in zip(axes,("well","empty")):
        rows = [r for r in csv_rows(path/"preferences.csv") if r["group"]=="all" and r["kind"]==kind]
        heat(ax,[[float(r["keep"]) for r in rows if int(r["root"])==root] for root in ROOTS],
             range(1,11),kind.title()+" retained")
    write(path/"preferences.png",fig)
    fig,axes = canvas("I piece management   /   conditional rates",rows=2)
    for ax,k,label in zip(axes,("now","wait","vertical_rate","inserted"),
                          ("Use when current","Mean locks held","Vertical share","Into prior well / all I")):
        ax.barh(list(map(str,ROOTS)),[r[k] for r in models],color=COLORS)
        ax.invert_yaxis()
        ax.set_xlabel(label)
    write(path/"I-management.png",fig)
    fig,axes = canvas("Clear structure   /   number of lines per event")
    for ax,k,title in zip(axes,("share","points"),("Event share","Game score contribution")):
        left = np.zeros(5)
        for i,color in enumerate(COLORS[:4],1):
            v = np.array([r[k+str(i)] for r in models])
            ax.barh(list(map(str,ROOTS)),v,left=left,label=str(i),color=color)
            left += v
        ax.invert_yaxis()
        ax.set(xlabel=title,xlim=(0,1))
        ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1.00))
    write(path/"clear-mix.png",fig)
    fig,axes = canvas("Triple clears   /   board after each indicated lock",rows=2)
    before = [r|dict(time=-r["lag"]) for r in trend]
    for ax,k,label in zip(axes,("height","holes","depth","focus_depth"),
                      ("Maximum height","Holes","Deepest well","Prior column depth")):
        by_model(ax,before,"time",k,label)
        ax.set_xlabel("Locks relative to triple")
    axes[0].legend(ncol=2,fontsize=8)
    write(path/"triples.png",fig)
    fig,axes = canvas("Closed wells and scoring stability")
    for m,color in zip(models,COLORS):
        g = [c for c in columns if c["root"]==m["root"]]
        counts = np.array([sum(c[f"duration{i}"] for c in g) for i in range(1,52)])
        axes[0].plot(np.arange(1,52),counts/counts.sum(),color=color,label=str(m["root"]),lw=2)
        axes[1].scatter(m["holes"],m["points100"],color=color,s=65,label=str(m["root"]))
    axes[0].set(yscale="log",xlabel="Duration in locks (51 = 51 or more)",ylabel="Frequency")
    axes[1].set(xlabel="Mean holes",ylabel="Score per 100 locks")
    axes[1].legend(fontsize=9)
    write(path/"duration-stability.png",fig)
    fig,axes = canvas("One changed placement   /   first group minus second",n=3,rows=2)
    for kind,ax,title in zip("ABCDE",axes,TITLES):
        by_model(ax,[r for r in effects if r["kind"]==kind],"horizon","delta_score","Mean score difference")
        ax.axhline(0,color="#243745",ls="--",lw=.8)
        ax.set(xlim=(4,600),xscale="log",title=title,xlabel="Locks including intervention")
        ax.set_xticks(HORIZONS,labels=HORIZONS)
    axes[-1].axis("off")
    axes[-1].legend(*axes[0].get_legend_handles_labels(),loc="center",title="Training seed")
    write(path/"interventions.png",fig)
    radar(path,models)


def radar(path,models):
    keys = ("points100","share3","focus_well","vertical_rate","repeat","holes")
    values = np.array([[m[k] for k in keys] for m in models])
    data = (values-values.min(0))/np.maximum(np.ptp(values,axis=0),1e-10)
    fig,ax = plt.subplots(figsize=(10,7),subplot_kw=dict(polar=True),layout="constrained")
    x = np.linspace(0,2*np.pi,len(keys)+1)
    for m,color,y in zip(models,COLORS,data):
        ax.plot(x,np.r_[y,y[0]],label=str(m["root"]),lw=2,color=color)
        ax.fill(x,np.r_[y,y[0]],alpha=.05,color=color)
    ax.set_xticks(x[:-1],labels=["Points / 100","Triple share","Focus well","Vertical I","Successive clears","Holes"])
    ax.set_ylim(0,1)
    ax.tick_params(axis="x",pad=16)
    ax.set_title("Within-sample min–max scale   /   descriptive, not a performance grade",pad=28)
    ax.legend(loc="center left",bbox_to_anchor=(1.18,.5))
    write(path/"radar.png",fig)
