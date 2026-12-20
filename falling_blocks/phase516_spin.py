"""Shape census and a small reachability probe of the current, unmodified rules."""
from collections import deque
from copy import deepcopy
from time import perf_counter
import numpy as np

from .env import FallingBlocks,Settings,Input
from .baselines import SPAWN_CELLS,simulate
from .phase513_play import read
from .phase516 import jobs,previous,save
from .phase515_sample import heights


def pockets(boards):
    """Per board: distinct three-corner T centres, plus the vertically reachable subset."""
    b = np.pad(boards!=0,((0,0),(1,1),(1,1)),constant_values=True)
    b[:,0,1:-1] = False
    around = (b[:,:-2,:-2].astype(int)+b[:,2:,:-2]+b[:,:-2,2:]+b[:,2:,2:])>=3
    space = np.zeros_like(around)
    vertical = np.zeros_like(around)
    h,_ = heights(boards)
    for cells in SPAWN_CELLS[2]:
        # Re-centre using the unique cell touching all three arms.
        j = ((abs(cells[:,:,None]-cells[:,None,:]).sum(0)==1).sum(1)==3).argmax()
        dy,dx = cells-cells[:,j:j+1]
        off = np.arange(10)[:,None]+dx
        y = np.arange(20)[:,None]+dy
        valid = ((off>=0)&(off<10)).all(1)[None,:]&((y>=0)&(y<20)).all(1)[:,None]
        empty = ~b[:,y[:,None,:]+1,off[None,:,:]+1].any(-1)
        ok = valid&empty&around
        space |= ok
        landing = (19-h[:,off.clip(0,9)]-dy).min(-1)
        vertical |= ok&(landing[:,None,:]==np.arange(20)[None,:,None])
    return space.sum((1,2)),vertical.sum((1,2))


def reach(seed):
    """One piece only. Merge by location and orientation; no HOLD or spin scoring."""
    env = FallingBlocks()
    obs,_ = env.reset(seed=seed)
    if obs["current"]!=4:
        raise ValueError("Expected T")
    queue = deque([env])
    seen,ends = set(),set()
    start = perf_counter()
    edges = 0
    while queue:
        state = queue.popleft()
        e = state.engine
        k = e.x,e.y,e.active_tetromino.matrix.tobytes()
        if k in seen:
            continue
        seen.add(k)
        for a in Input:
            if a==Input.HOLD:
                continue
            clone = deepcopy(state)
            obs,_,_,_,info = clone.step(a)
            edges += 1
            if info["placed_delta"]:
                ends.add(obs["board"].tobytes())
            else:
                queue.append(clone)
    a_s = perf_counter()-start
    other = FallingBlocks(Settings("B"))
    obs,info = other.reset(seed=seed)
    start = perf_counter()
    c = simulate(obs,np.flatnonzero(info["action_mask"][:40]))
    vertical = {(u.astype(np.uint8)*4).tobytes() for u in c.occupied}
    return dict(seed=seed,states=len(seen),edges=edges,type_a=len(ends),type_b=len(vertical),
                common=len(ends&vertical),a_s=a_s,b_s=perf_counter()-start)


def probe(path):
    rows = []
    for n,job in enumerate(jobs()):
        items = [r for k in range(10) for r in read(previous.directory("common",job)/f"{k}.sample")]
        boards = np.stack([r["obs"]["board"] for r in items])
        if heights(boards)[0].max()>16:
            raise ValueError("Vertical path needs spawn check")
        shape,drop = pockets(boards)
        available = np.array([4 in r["piece"] for r in items])
        rows.append(dict(root=items[0]["source"],seed=job[1],n=len(items),
             boards=int((shape>0).sum()),centres=int(shape.sum()),vertical=int((drop>0).sum()),
             unreachable_centres=int((shape-drop).sum()),unreachable_boards=int((shape>drop).sum()),
             available=int(available.sum()),with_t=int((available&(shape>0)).sum()),
             vertical_t=int((available&(drop>0)).sum())))
        save(path/"progress.json",dict(count=3*n,root=items[0]["source"]))
        if (path/"pause.request").exists():
            return dict(paused=True,placements=n)
    seed = next(i for i in range(10000,10100) if FallingBlocks().reset(seed=i)[0]["current"]==4)
    return dict(count=100,rows=rows,probe=reach(seed))
