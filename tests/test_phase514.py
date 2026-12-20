import numpy as np
import pytest

from falling_blocks.phase513_play import initial, pack, play, chunks, history, seek, replay_steps, TRACE
from falling_blocks.phase514_replay import compare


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
