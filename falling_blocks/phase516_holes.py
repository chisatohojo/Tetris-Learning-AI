"""Post-hoc decomposition of mean holes. Descriptive, outside the preregistered contrasts."""
import sys
from time import perf_counter,sleep
import numpy as np

from .experiment import write_csv
from .phase513_play import history
from .phase515_ledger import board_series,runs,avg
from .phase515_analysis import ratio
from .phase516 import OUT,CPU,jobs,base,load,run_lock
from .phase516_tables import means
from .q_study_scheduler import MINIMUM,Headroom,measure,GIB


def describe(holes,wells,lines):
    before = np.r_[0,holes[:-1]]
    change = holes-before
    start,end = runs(holes>0)
    closed = end<len(holes)
    deep = wells.max(1)>=4
    # Union of post-lock states up to 20 locks before each four. Overlaps counted once.
    ids = np.flatnonzero(lines==4)
    times = np.arange(len(lines))
    next_four = np.r_[ids,len(lines)+20][ids.searchsorted(times,side="right")]
    near = next_four-times<=20
    # Level decomposition: fraction positive × conditional magnitude.
    return dict(n=len(holes),holes=avg(holes),any_holes=avg(holes>0),conditional=avg(holes[holes>0]),
        start1000=1000*len(start)/len(holes),duration=avg((end-start)[closed]),censored=int((~closed).sum()),
        gain1000=1000*avg(change>0),added=avg(change[change>0]),
        deep_holes=avg(holes[deep]),other_holes=avg(holes[~deep]),
        share_deep=ratio(int(holes[deep].sum()),int(holes.sum())),
        near4=avg(near),near4_holes=avg(holes[near]),outside4=avg(holes[~near]),
        share_near4=ratio(int(holes[near].sum()),int(holes.sum())),
        outside_both=avg(holes[~near&~deep]))


def export(path):
    from .phase516 import save
    rows = []
    for job in jobs():
        f = path/f"{job[0]}-{job[1]}.json"
        if not f.exists():
            while not measure()[0].allows(MINIMUM,Headroom(GIB,GIB,0)):
                sleep(10)
            start = perf_counter()
            d = history(base.directory("games",job),base.source(job))
            _,holes,wells = board_series(d)
            row = describe(holes,wells,d["frame"][:,2])
            del d,_,holes,wells
            save(f,dict(root=int(job[0][2:]),seed=job[1],seconds=perf_counter()-start)|row)
        rows.append(load(f))
    write_csv(path/"games.csv",rows)
    write_csv(path/"models.csv",means(rows,("root",),("seed",)))


if __name__=="__main__":
    sys.path.insert(0,str(CPU))
    if load(OUT/"complete.json")["stage"]!="done":
        raise ValueError("Complete the main analysis first")
    panel = OUT/"holes"
    with run_lock(panel):
        export(panel)
