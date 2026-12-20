import numpy as np
import pytest

from falling_blocks.phase513_play import initial, pack, play, chunks, history, seek, replay_steps, TRACE
from falling_blocks.phase514_replay import compare
from falling_blocks.phase514_strategy import context, metrics, peak_recovery
from falling_blocks.phase514_analysis import check_prefix
from falling_blocks.phase513_stats import balanced


def test_seven_digit_extension_and_resume(tmp_path):
    src, full, split = [tmp_path/k for k in ("source","full","split")]
    for folder in (src,full,split):
        folder.mkdir()
    key, seed = ("H",0),10000
    state = initial(key,seed)
    offset = 999000
    state[0].steps = state[0].engine.placed = offset
    state[2]["placed"] = state[2]["steps"] = offset
    # Synthetic prefix isolates the final thousand real decisions.
    (src/"999000.block").write_bytes(pack(np.zeros(offset,TRACE),state))
    (src/"actions.bin").write_bytes(bytes(offset))
    def run(folder):
        return play(folder,key,seed,None,True,1000000,src)
    (split/"pause.request").touch()
    assert run(split)["placements"]==999001
    (split/"pause.request").unlink()
    assert run(split)==run(full)
    assert [int(f.stem) for f in chunks(split,src)]==[999000,999001,1000000]
    assert (full/"actions.bin").read_bytes()==(split/"actions.bin").read_bytes()
    records = history(split,src)
    assert len(records)==1000000
    assert records["frame"][:,0].tobytes()==(full/"actions.bin").read_bytes()
    for n in (offset,offset+1,999999,1000000):
        state = replay_steps(state,records[state[2]["placed"]:n])
        compare(state,seek(split,key,seed,n,src))
        compare(state,seek(full,key,seed,n,src))


def test_overlapping_extension(tmp_path):
    src = tmp_path/"base"
    src.mkdir()
    (src/"100000.block").touch()
    (tmp_path/"099000.block").touch()
    with pytest.raises(ValueError):
        chunks(tmp_path,src)


def test_hold_and_intervals_across_boundary():
    d = np.zeros(5,TRACE)
    d["current"] = [2,4,3,2,8]
    d["piece"] = [7,4,2,2,8]
    d["frame"][:,0] = [40,0,40,0,0]
    d["frame"][:,2] = [0,1,4,0,3]
    d["possible"] = d["frame"][:,2]
    held,before,gaps = context(d)
    assert held.tolist()==[2,2,3,3,3] and gaps.tolist()==[0,0,1,0,2]
    row = metrics(d[2:],np.zeros((3,7)),held[2:],before[2:],gaps[2:])
    assert row["consecutive"]==.5 and row["i_retrieved"]==.5
    assert row["points_share4"]==pytest.approx(.64) and row["share4"]==.5
    check_prefix(row,row)
    with pytest.raises(ValueError):
        check_prefix(row,row|dict(score=9))
    d["piece"][2]=3
    with pytest.raises(ValueError):
        context(d)


def test_recovery_peak_and_interval_denominator():
    x = np.zeros((102,7))
    x[1:101,6]=17
    x[2,2]=30
    assert peak_recovery(x)==dict(step=3,priority=1.2,delay=99)
    assert peak_recovery(x[:101]) is None
    rows = [dict(method="D",root=1,seed=i,section=10,pieces=n) for i,n in enumerate([100000,456])]
    r = balanced(rows,["section"],100000)[0]
    assert r["complete"]==1 and r["games"]==2 and r["pieces"]==50228


def test_hidden_stream_corruption():
    a = initial(("B",1),10000)
    b = initial(("B",1),10000)
    compare(a,b)
    b[0].engine.randomizer.rng.random()
    with pytest.raises(ValueError):
        compare(a,b)
