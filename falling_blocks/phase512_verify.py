"""Read-only checks of selection, common probes, diagnostics and publication tables."""
from statistics import mean
from . import phase512 as study
from .phase512_report import read,check_report,DEST,lookup
from .phase510_verify import verify as verify_panels
from .phase58_audit import close


def verify():
    result = verify_panels(study,study.METHODS,read,check_report,DEST)
    from .phase57_analysis import groups
    diagnostics = read("diagnostics")
    if len(diagnostics)!=200:
        raise ValueError("Expected 10 windows per training root")
    for r in diagnostics:
        if float(r["effective"])!=1 or float(r["step_1"])!=1:
            raise ValueError("Expected 1-step only")
    summaries = lookup("diagnostic-summary","method point metric")
    for key,rows in groups(diagnostics,["method","point"]).items():
        for k in rows[0]:
            if k in ("method","root","point"):
                continue
            data = [float(r[k]) for r in rows if r[k]]
            stat = summaries[(*key,k)]
            close(len(data),stat["n"],k)
            if data:
                close(mean(data),stat["mean"],k)
    probes = read("probe")
    if len(probes)!=20*16*3:
        raise ValueError("Missing probe set")
    sums = lookup("probe-summary","method point scope metric")
    for key,rows in groups(probes,["method","point","scope"]).items():
        for r in rows:
            close(float(r["q"])-float(r["actual"]),r["bias"],"probe residual")
            if key[2]!="visited" and int(r["count"])!=100:
                raise ValueError("Missing fixed position")
        for k in ("count","q","actual","bias","mae","locks","censored"):
            close(mean(float(r[k]) for r in rows),sums[(*key,k)]["mean"],k)
    units = ["role","split","policy","root"]
    effects = lookup("effects","role split policy root effect")
    if len(effects)!=180:
        raise ValueError("Missing factorial cell")
    for key,rows in groups(read("roots"),units).items():
        for metric in ("pieces","lines","score","score_per_100"):
            a,b,c,d = [float(next(r[metric] for r in rows if r["method"]==m)) for m in study.METHODS]
            for name,x in zip(("cnn","binary","interaction"),((c+d-a-b)/2,(b+d-a-c)/2,d+a-b-c)):
                close(x,effects[(*key,name)][metric],name)
    by = groups(list(effects.values()),units[:3]+["effect"])
    for row in read("effect-summary"):
        g = by[tuple(row[k] for k in units[:3]+["effect"])]
        y = [float(r[row["metric"]]) for r in g if r[row["metric"]]]
        if y:
            close(mean(y),row["mean"],row["metric"])
        close(sum(i>0 for i in y),row["positive"],"positive contrasts")
    for r in read("representation"):
        if r["method"] in "BD" and float(r["id_max"])!=0:
            raise ValueError("Binary ID dependence")
    if len(read("rank-games"))!=3000 or len(read("cells"))!=4000:
        raise ValueError("Incomplete spatial diagnostics")
    return dict(result,windows=len(diagnostics),probes=len(probes))


if __name__=="__main__":
    print(verify())
