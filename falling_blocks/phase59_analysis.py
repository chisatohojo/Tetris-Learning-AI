"""Produce statistics, figures and verified footage after evaluation."""
from .phase59 import OUT,primary,load,save
from .phase59_select import calibrate,adjust,select
from .phase59_panels import collect
from .phase59_risk import analyze as inspect_risk
from .phase59_clips import produce
from .phase59_plots import figures


def analyze(path):
    def progress(percent):
        save(path/"progress.json",dict(count=percent))
        return (path/"pause.request").exists()
    spec = load(OUT/"manifest.json")
    main = [m for m in spec["models"] if primary(m)]
    initial = calibrate(main)
    choice = select(main,initial,adjust(main,initial))
    result = collect(path,spec,choice,progress)
    if result is None:
        return dict(paused=True,placements=0)
    roots,survival = result
    risk = inspect_risk(path,spec,choice,progress)
    if not risk or progress(78):
        return dict(paused=True,placements=75)
    figures(path,roots,survival,risk,choice["winner"])
    if progress(90):
        return dict(paused=True,placements=90)
    clips = produce(path,spec,choice)
    return dict(roots=len(roots),clips=clips,winner=choice["winner"])
