"""Read-only conversion from the season ledger to editorial decision frames."""
from dataclasses import dataclass
import json
import numpy as np

from .phase6_materials import DATA, OUT as SIX, digest, rows, stream, replay, restore, tape, load
from .baselines import simulate

OUT = DATA/"phase7"
INDEX = SIX/"season/materials.csv"
MODELS = {
    726215: ("レフトちゃん", "#5CE1EB"),
    170902193: ("ダブルちゃん", "#9BE88E"),
    454643389: ("トリプルちゃん", "#FFB760"),
    981238613: ("テトラちゃん", "#BB9BFF"),
    1742201237: ("クイックちゃん", "#FF8296"),
}


def catalog():
    data = list(rows(INDEX))
    result = {r["id"]:r for r in data}
    if len(result)!=len(data):
        raise ValueError("Duplicate ID")
    return result


def check_asset(r):
    if digest(DATA/r["file"])!=r["sha256"]:
        raise ValueError("Changed source "+r["id"])
    for name,h in zip(r["models"].split(";"),r["hashes"].split(";"),strict=True):
        if name and digest(DATA/name)!=h:
            raise ValueError("Changed model "+name)


def audit(update=lambda n:None):
    results = []
    for key,r in catalog().items():
        check_asset(r)
        count = sum(1 for _ in replay(r))
        if count!=int(r["frames"]):
            raise ValueError(key)
        results.append(dict(r,verified=count))
        update(len(results))
    return results


@dataclass
class Decision:
    before: dict
    after: dict
    prev: dict
    info: dict
    action: int
    ranking: list
    direct: bool
    selected: tuple = ()
    full: tuple = ()
    skipped: bool = False

    def __post_init__(self):
        n = self.info["lines_cleared"]
        if (self.info["score"]-self.prev["score"]!=10*n*n or
            self.info["lines"]-self.prev["lines"]!=n):
            raise ValueError("Score ledger mismatch")
        if self.direct:
            return
        options = simulate(self.before,np.flatnonzero(self.prev["action_mask"]))
        j = list(options.actions).index(self.action)
        self.selected = (options.rows[j],options.columns[j],int(options.pieces[j]))
        self.full = tuple(np.flatnonzero(options.full[j]))
        self.skipped = bool(options.lines.max() and not n)
        board = self.before["board"].copy()
        board[self.selected[:2]] = self.selected[2]
        board = np.pad(board[~options.full[j]],((n,0),(0,0)))
        if len(self.full)!=n or not np.array_equal(board,self.after["board"]):
            raise ValueError("Clear or board mismatch")
        if self.ranking and self.ranking[0]["action"]!=self.action:
            raise ValueError("Ranking mismatch")


def observation(d):
    return {k:np.array(v,dtype=np.uint8) for k,v in d.items()}


def window(r,first,last,receiver=None):
    """Inclusive absolute indices. Type A is indexed in recorded transitions."""
    check_asset(r)
    base = int(r["step"])
    if not base<=first<=last<base+int(r["length"]):
        raise ValueError(f"{r['id']} range {first}..{last}")
    f = DATA/r["file"]
    seed = int(r["seed"])
    if r["kind"]=="log":
        with stream(f) as fp:
            prev = json.loads(next(fp))
            direct = prev["settings"]["mode"]=="A"
            if prev["seed"]!=seed:
                raise ValueError("Wrong seed")
            for i in range(1,last+1):
                x = json.loads(next(fp))
                if i>=first:
                    yield Decision(observation(prev["observation"]),observation(x["observation"]),
                                   prev["info"],x["info"],x["action"],[],direct)
                prev = x
        return
    if r["kind"]=="history":
        job = f.parent.name.split("-")[0],seed
        actions = tape(job)
        env,obs,info,_ = restore(job,first-1)
        moves = enumerate(actions[first-1:last],first)
        ranking = []
    else:
        case = load(f)
        b = next(b for b in case["branches"] if b["receiver"]==receiver)
        env,obs,info,_ = restore((f'D_{case["source"]}',seed),base-1)
        moves = enumerate(b["actions"][:last-base+1],base)
        ranking = b["ranking"]
    for i,a in moves:
        before,prev = obs,info
        obs,_,_,_,info = env.step(int(a))
        if info["placed"]!=i:
            raise ValueError("Offset")
        if i>=first:
            yield Decision(before,obs,prev,info,int(a),ranking if i==base else [],False)


def tracks(scene):
    sources = catalog()
    result = []
    for spec in scene["tracks"]:
        r = sources[spec["id"]]
        first = spec.get("start",int(r["step"]))
        last = spec.get("end",int(r["step"])+int(r["length"])-1)
        rec = spec.get("receiver")
        data = list(window(r,first,last,rec))
        if len(data)!=last-first+1:
            raise ValueError("Incomplete source")
        result.append((spec,data))
    if len(result) not in (0,1,2,3,5):
        raise ValueError("Unsupported layout")
    return result
