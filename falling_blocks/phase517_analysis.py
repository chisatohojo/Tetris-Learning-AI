"""Environment then root summaries, never merging S and L observations."""
from statistics import mean
import numpy as np

from .experiment import write_csv
from .phase57_analysis import groups
from .phase515_analysis import ratio
from .phase516_tables import stats
from .phase517 import KEYS,ROOTS,OUT,M,LINE_TOTALS,panel,load,save,directory,check

ID = ("method","root","role","split")
ROLES = ("final","selected","common")
PAIRS = (("B","A"),("C","A"),("C","B"))


def rates(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n = total("pieces")
    events = sum(total(f"clear{i}") for i in range(1,5))
    limit = 10000 if rows[0]["split"]=="L" else 1000
    result = {k:mean(r[k] for r in rows) for k in
              ("score","pieces","points100","lines","lines100","danger","top_out")}
    result.update(reach=mean(int(r["pieces"]>=limit) for r in rows),
        capped=1-result["top_out"],pooled100=100*total("score")/n,
        deep1000=1000*total("entries")/n,deep_success=ratio(total("success"),total("observed")),
        deep_length=ratio(total("duration"),total("closed")),
        hole1000=1000*total("hole_runs")/n,hole_length=ratio(total("hole_duration"),total("hole_closed")),
        hold_i=total("held_i")/n,store_i=ratio(total("store_i"),total("current_i")),
        take_i=ratio(total("take_i"),total("use_i")),use_i1000=1000*total("use_i")/n,
        l_share=ratio(total("triple_l"),total("clear3")),l1000=1000*total("triple_l")/n,
        repeat_rate=mean(int(bool(r["repeat"])) for r in rows))
    for k in ("height","center","holes"):
        result[k] = sum(r[k]*r["pieces"] for r in rows)/n
    for i in range(1,5):
        count = total(f"clear{i}")
        result[f"share{i}"] = ratio(count,events)
        result[f"points{i}"] = ratio(count*10*i*i,total("score"))
        result[f"clear{i}"] = count/len(rows)
        result[f"op{i}"] = 1000*total(f"op{i}")/n
        result[f"skip{i}"] = ratio(total(f"skip{i}"),total(f"op{i}"))
        result[f"lower{i}"] = ratio(total(f"lower{i}"),total(f"op{i}"))
    return result


def roles(key,choices):
    code,s = key
    m,p,reward = code.split("_")
    if m==reward:
        if int(p)==M:
            yield "final"
        if int(p)==choices[f"{m}-{s}"]["point"]:
            yield "selected"
    if int(p)==M and reward=="A":
        yield "common"


def describe(roots):
    metrics = [k for k in roots[0] if k not in ID]
    for (m,role,split),g in groups(roots,("method","role","split")).items():
        if sorted(r["root"] for r in g)!=list(ROOTS):
            raise ValueError("Missing or duplicate training root")
        for k in metrics:
            yield dict(method=m,role=role,split=split,metric=k)|stats([r[k] for r in g])


def contrast(roots):
    metrics = [k for k in roots[0] if k not in ID]
    for (s,split),g in groups(roots,("root","split")).items():
        cells = {(r["method"],r["role"]):r for r in g}
        def compare(role,name,a,b):
            return dict(pair=name,role=role,split=split,root=s)|{
                k:a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in metrics}
        for role in ROLES:
            for m,n in PAIRS:
                yield compare(role,m+"-"+n,cells[m,role],cells[n,role])
        for m in "BC":
            yield compare("immediate",m+"-common",cells[m,"final"],cells[m,"common"])


def paired(deltas):
    for (pair,role,split),g in groups(deltas,("pair","role","split")).items():
        for k in g[0]:
            if k in ("pair","role","split","root"):
                continue
            v = [r[k] for r in g]
            yield dict(pair=pair,role=role,split=split,metric=k,positive=sum(x is not None and x>0 for x in v),
                       tied=v.count(0),negative=sum(x is not None and x<0 for x in v))|stats(v)


def analyze(path):
    choices = load(OUT/"selection.json")
    validation,training,roots,games = [],[],[],[]
    for k in KEYS:
        m,s = k
        result = load(directory("validation",k)/"done.json")
        validation.extend(dict(method=m,root=s,**r) for r in result["curve"])
        selected = choices[f"{m}-{s}"]
        training.append(dict(method=m,root=s,elapsed=check(k),**selected))
    write_csv(path/"validation.csv",validation)
    write_csv(path/"training.csv",training)
    write_csv(path/"rewards.csv",[dict(method=m,**{f"lines{i}":v for i,v in enumerate(t)})
                                 for m,t in LINE_TOTALS.items()])
    for key in panel(choices):
        code,s = key
        m,p,reward = code.split("_")
        rows = load(directory("strategy",key)/"done.json")["rows"]
        games.extend(dict(method=m,root=s,point=int(p),reward=reward,**r) for r in rows)
        for split in ("S","L"):
            g = [r for r in rows if r["split"]==split]
            if [r["seed"] for r in g]!=list(range(20000,20200 if split=="S" else 20050)):
                raise ValueError("Wrong benchmark seeds")
            for role in roles(key,choices):
                roots.append(dict(method=m,root=s,role=role,split=split,**rates(g)))
    write_csv(path/"games.csv",games)
    write_csv(path/"roots.csv",roots)
    save(path/"progress.json",dict(count=30))
    summary = list(describe(roots))
    deltas = list(contrast(roots))
    write_csv(path/"summary.csv",summary)
    write_csv(path/"deltas.csv",deltas)
    write_csv(path/"paired.csv",paired(deltas))
    save(path/"progress.json",dict(count=60))
    if (path/"pause.request").exists():
        return dict(paused=True,placements=60)
    figures(path,validation,roots)
    return dict(count=100,panels=len(games)//250,games=len(games),roots=len(roots))


def figures(path,curve,roots):
    from .phase5_plots import canvas
    from .evolution_plots import write
    colors = ("#175f88","#b6521f","#088572")
    names = ("A   Standard","B   Triple + four","C   Four")
    g = [r for r in roots if r["role"]=="final" and r["split"]=="L"]
    def series(method,k):
        return [next(r[k] for r in g if r["root"]==s and r["method"]==method) for s in ROOTS]
    fig,axes = canvas("Training rewards and validation progress   /   five paired roots",n=3)
    for m,c,name in zip("ABC",colors,names):
        axes[0].plot(range(5),LINE_TOTALS[m],"o-",color=c,label=name)
        for ax,key in zip(axes[1:],("points100","pieces")):
            x = sorted({r["point"] for r in curve})
            y = [mean(r[key] for r in curve if r["method"]==m and r["point"]==p) for p in x]
            ax.plot(np.array(x)/1000,y,"o-",color=c,ms=4)
            ax.set_xlabel("Training locks (thousands)")
    axes[0].set(xlabel="Cleared lines",ylabel="Training reward")
    axes[0].legend()
    axes[1].set_ylabel("Validation score / 100")
    axes[2].set_ylabel("Mean validation locks")
    write(path/"learning.png",fig)
    fig,axes = canvas("Final L   /   equal weight per training root")
    for ax,key,title in zip(axes,("share","points"),("Clear event mix","Real score contributions")):
        y = np.zeros(3)
        for i,c in enumerate(("#b3c5d7","#2679a0","#dc832c","#704995"),1):
            v = [mean(series(m,f"{key}{i}")) for m in "ABC"]
            ax.bar(names,v,bottom=y,color=c,label=str(i))
            y += v
        ax.set(title=title,ylim=(0,1.14))
        ax.legend(ncol=4)
    write(path/"mix.png",fig)
    for filename,fields in (("strategy",("points100","share3","share4","l_share")),
                            ("wells",("deep1000","deep_success","store_i","hold_i")),
                            ("stability",("holes","hole_length","pieces","danger"))):
        fig,axes = canvas("Final L   /   strategy by training seed",rows=2)
        for ax,k in zip(axes,fields):
            for i,(m,c) in enumerate(zip("ABC",colors)):
                ax.barh(np.arange(5)+.24*(i-1),series(m,k),height=.23,color=c,label=m)
            ax.set_yticks(range(5),labels=ROOTS)
            ax.set_xlabel(k)
        axes[0].legend(ncol=3)
        write(path/f"{filename}.png",fig)
    fig,axes = canvas("Final L   /   right-censored at 10,000 locks")
    for m,c,name,mark in zip("ABC",colors,names,"o^s"):
        for ax,k in zip(axes,("points100","holes")):
            ax.scatter(series(m,k),series(m,"pieces"),s=55,color=c,label=name,marker=mark,alpha=.8)
            ax.set(xlabel=k,ylabel="Mean locks")
    axes[0].legend()
    write(path/"survival.png",fig)
