"""Read-only checks of selection, common probes, diagnostics and publication tables."""
from statistics import mean
from . import phase511 as study
from .phase511_report import read,check_report,DEST,lookup
from .phase510_verify import verify as verify_panels
from .phase58_audit import close


def verify():
    result = verify_panels(study,study.METHODS,read,check_report,DEST)
    from .phase57_analysis import groups
    diagnostics = read("diagnostics")
    if len(diagnostics)!=200:
        raise ValueError("Expected 10 windows per training root")
    for r in diagnostics:
        if r["method"] in "AB" and r["explore"]:
            raise ValueError("Missing historical flags cannot be imputed")
        if r["method"]=="F" and float(r["contaminated"])!=0:
            raise ValueError("F sampled an exploratory successor")
        close(sum(float(r["step_"+str(i)]) for i in range(1,4)),1.,"length mass")
        close(sum(i*float(r["step_"+str(i)]) for i in range(1,4)),r["effective"],"length mean")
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
    return dict(result,windows=len(diagnostics),probes=len(probes))


if __name__=="__main__":
    print(verify())
