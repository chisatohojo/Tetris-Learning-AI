"""Season figures. Endurance and benchmark ceilings always have distinct labels."""
import numpy as np

from .phase5_plots import canvas
from .evolution_plots import plt, write
from .phase6_stats import OUT, DATA, ROOTS, rows, write_csv, roster

COLORS = ("#176087","#129580","#de7431","#8651a5","#a13452","#778396")
MILESTONES = {
    "0":"Environment + replay", "1":"Random + rules", "2":"DQN / DDQN",
    "2.1":"Five training seeds", "2.2":"Discount sweep", "2.6":"PER, masks + extension",
    "3.0":"Genetic algorithms", "3.1":"NEAT", "4":"Direct CNN",
    "5.3":"Long runs + stagnation", "5.5":"Survival + shaping",
    "5.6":"Afterstate", "5.7":"Long-run Afterstate", "5.8":"Clear interventions",
    "5.9":"Risk + recovery", "5.10":"Multi-step TD", "5.11":"Exploration cuts",
    "5.12":"Binary CNN Afterstate", "5.13":"100k endurance", "5.14":"1M endurance",
    "5.15":"Column preferences", "5.16":"Policy handovers",
    "5.17":"Line bonuses", "6":"Independent evaluation",
}


def figures(path,overview):
    main = OUT/"analysis"
    ordered = sorted(overview,key=lambda r:r["pieces"])
    fig,axes = plt.subplots(1,2,figsize=(13,.25*len(ordered)+1.6),layout="constrained",sharey=True)
    fig.suptitle("Season 1   /   L cap 10,000   /   label: archive, method, training budget")
    labels = [f'{r["phase"]}   {r["name"]}   '+("selected" if r["budget"]<0 else
              f'{r["budget"]/1e6:g}M' if r["budget"] else "rules") for r in ordered]
    for ax,k,title in zip(axes,("pieces","pooled"),("Mean locks (log)","Score / 100 locks (pooled within root)")):
        ax.barh(range(len(labels)),[r[k] for r in ordered],
                color=[COLORS[2] if r["phase"]=="6" else COLORS[0] for r in ordered])
        ax.set_yticks(range(len(labels)),labels,fontsize=8)
        ax.set_title(title)
        ax.grid(axis="x",alpha=.2)
    axes[0].set_xscale("log")
    write(path/"methods.png",fig)
    validation = [r for r in rows(DATA/"phase517/analysis/validation.csv") if r["method"]=="A"]
    fig,axes = canvas("CNN-Binary   /   development on validation environments only   /   1,000-lock cap",3)
    for ax,field,title in zip(axes,("pieces","lines","points100"),("Locks","Lines","Score / 100 locks")):
        for root,c in zip(ROOTS,COLORS):
            series = sorted((int(r["point"])/1000,float(r[field])) for r in validation if int(r["root"])==root)
            ax.plot(*zip(*series),label=root,color=c)
        ax.set(xlabel="Training locks (thousands)",ylabel=title)
    axes[0].legend(fontsize=8)
    write(path/"validation.png",fig)
    for timed in (False,True):
        fig,axes = canvas("Historical L   /   fixed budgets   /   upper limit 10,000",3)
        for i,name in enumerate(("DQN","DQN-dedup","GA-A","NEAT-C","AS C","AS D")):
            g = sorted((r for r in overview if r["name"]==name and r["phase"] in ("5","56","57")),
                       key=lambda r:r["budget"])
            if not g or timed and not g[0]["train_s"]:
                continue
            x = [r["train_s"]/60 if timed else r["budget"]/1e6 for r in g]
            for ax,k in zip(axes,("pieces","lines","pooled")):
                ax.plot(x,[r[k] for r in g],"o-",label=name,color=COLORS[i])
        for ax,y in zip(axes,("Locks","Lines","Pooled score / 100 locks")):
            ax.set(yscale="log",ylabel=y,xlabel="Training minutes" if timed else "Training locks (M)")
        axes[0].legend(fontsize=8,ncol=2)
        write(path/("compute.png" if timed else "growth.png"),fig)

    fig,axes = canvas("Observed survival   /   the ceiling changes between studies")
    for ax in axes:
        ax.tick_params(axis="x",rotation=30)
    for ax,k in zip(axes,("5","6")):
        items = [r for r in overview if r["phase"]==k and r["budget"]<=1000000 and
                 (k=="6" or r["name"] in ("R-B","DQN-dedup","H-B2","H-B3"))]
        if k=="5":
            items += [r for r in overview if r["name"] in ("AS D","Spatial CNN-Binary") and r["budget"]==1000000]
        ax.bar([r["name"] for r in items],[r["pieces"] for r in items],color=COLORS[:len(items)])
        ax.set(yscale="log",ylabel="Mean locks",title=("Historical" if k=="5" else "Independent")+" L / 10k cap")
    write(path/"baselines.png",fig)
    fig,axes = canvas("From direct values to endurance   /   distinct evaluation ceilings")
    development = []
    for label,p,name in (("Direct DQN","5","DQN-dedup"),("AS-D","56","AS D"),
                         ("AS CNN","512","Spatial CNN-Binary")):
        r = next(x for x in overview if x["phase"]==p and x["name"]==name and x["budget"]==1000000)
        development.append(dict(stage=label,cap=10000,pieces=r["pieces"],score100=r["pooled"]))
    for p,cap in (("513",100000),("514",1000000)):
        g = [r for r in rows(DATA/f"phase{p}/analysis/games.csv") if r["method"]=="D"]
        development.append(dict(stage=f"5.{p[1:]}",cap=cap,pieces=np.mean([float(r["pieces"]) for r in g]),
                                score100=np.mean([float(r["points100"]) for r in g])))
    write_csv(path/"development.csv",development)
    for ax,k in zip(axes,("pieces","score100")):
        ax.bar([r["stage"] for r in development],[r[k] for r in development],color=COLORS[:5])
        ax.set_ylabel("Observed locks" if k=="pieces" else "Score / 100 locks")
    axes[0].set_yscale("log")
    axes[0].plot([r["stage"] for r in development],[r["cap"] for r in development],"k--",label="Cap")
    axes[0].legend()
    write(path/"endurance.png",fig)

    roots = [r for r in rows(main/"roots.csv") if r["split"]=="L"]
    five = [r for r in roots if r["role"]=="final"]
    keys = ("empty1","use2","share3","op4","empty4","holes","consecutive","points100")
    z = np.array([[float(r[k]) for k in keys] for r in five])
    fig,ax = plt.subplots(figsize=(11,4),layout="constrained")
    ax.imshow((z-z.min(0))/np.maximum(1e-10,np.ptp(z,axis=0)),cmap="Blues",vmin=-.25,aspect="auto")
    ax.set_yticks(range(5),ROOTS)
    ax.set_xticks(range(len(keys)),keys)
    ax.set_title("Independent L   /   raw values, shading scaled within each column")
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>z[:,j].mean() else "black")
    write(path/"profiles.png",fig)
    fig,axes = canvas("Independent L   /   score efficiency and contribution by simultaneous lines")
    base = [r for r in roots if r["role"]!="selected"]
    for i,k in enumerate(("points100","points1")):
        ax = axes[i]
        labels = [r["root"] or "H-B3" for r in base]
        if i==0:
            ax.barh(labels,[float(r[k]) for r in base],color=COLORS)
            ax.set_xlabel("Real score / 100 locks")
        else:
            x = np.zeros(len(base))
            for j in range(1,5):
                v = np.array([float(r[f"points{j}"]) for r in base])
                ax.barh(labels,v,left=x,color=COLORS[j-1],label=str(j))
                x += v
            ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,-.08))
    write(path/"contributions.png",fig)
    fig,axes = canvas("Independent minus historical   /   paired roots, different environments")
    for ax,split in zip(axes,("S","L")):
        g = [r for r in rows(main/"paired.csv") if r["split"]==split]
        for j,role in enumerate(("final-old","selected-old")):
            ax.barh(np.arange(5)+j*.33,[float(r["difference"]) for r in g if r["pair"]==role],
                    height=.31,label=role,color=COLORS[j])
        ax.set_yticks(np.arange(5)+.16,ROOTS)
        ax.axvline(0,color="black",lw=.8)
        ax.set_xlabel(split+"  score difference / 100 locks")
        ax.legend()
    write(path/"shift.png",fig)

    g = list(rows(main/"games.csv"))
    fig,axes = plt.subplots(4,2,figsize=(11,9),layout="constrained",sharex=True,sharey=True)
    curves = []
    for ax,name in zip(axes.flat,roster()):
        x = np.sort([int(r["pieces"]) for r in g if r["model"]==name and r["split"]=="L"])
        t = np.unique(np.r_[0,x,10000])
        y = (len(x)-np.searchsorted(x,t,side="left"))/len(x)
        curves.extend(dict(model=name,lock=k,reach=v) for k,v in zip(t,y))
        ax.step(t,y,where="pre",color=COLORS[0],lw=2)
        ax.set(title=name,ylim=(0,1.05))
        ax.grid(alpha=.2)
    fig.suptitle("Independent L   /   fraction reaching each lock   /   censored at 10,000")
    write_csv(path/"survival.csv",curves)
    write(path/"survival.png",fig)
    fig,ax = plt.subplots(figsize=(15,6),layout="constrained")
    tests = list(rows(path/"timeline.csv"))
    events = [dict(**r,study=MILESTONES[r["phase"]]) for r in tests]
    write_csv(path/"milestones.csv",events)
    positions = np.arange(len(events))
    ax.plot(positions,[int(r["tests"]) for r in events],"o-",color=COLORS[0])
    ax.set_xticks(positions,[f'{r["phase"]}   {r["study"]}' for r in events],
                  rotation=55,ha="right",fontsize=9)
    ax.set(xlabel="Phase in research order",ylabel="Tests passed",title="Season 1   /   research and verification milestones")
    ax.grid(alpha=.25)
    write(path/"timeline.png",fig)
