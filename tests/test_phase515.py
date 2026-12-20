import numpy as np
import pytest

from falling_blocks.afterstate import options
from falling_blocks.phase513_play import initial, advance, record, TRACE
from falling_blocks.phase514_strategy import context
from falling_blocks.phase515_ledger import columns, next_ids, runs, changes
from falling_blocks.phase515_sample import indices, mapping, depth, heights, touch
from falling_blocks.phase515_common import matrix, choice
from falling_blocks.phase515_fork import opposite, partitions, shuffled, follow, HORIZONS
from falling_blocks.phase515_analysis import weighted,reduce_pairs
from falling_blocks.phase515 import jobs,ROOTS


def test_edges_holes_and_wells():
    b = np.zeros((20,10),np.uint8)
    b[-4:,1] = 2
    b[-2,1] = 0
    b[-2:,3] = 5
    h,holes = heights(b)
    assert h[1]==4 and holes==1
    assert depth(h).tolist()==[4,0,2,0,0,0,0,0,0,0]
    assert depth(h[::-1])[-1]==4
    assert changes(np.array([[2,2],[2,3],[0,0],[3,0]]))==dict(movable=1,moves=1)


def test_duration_and_right_censoring():
    start,end = runs([1,1,0,0,1])
    assert list(start)==[0,4] and list(end)==[2,5]
    d = np.zeros(20,TRACE)
    w = np.zeros((20,10),int)
    w[:3,0] = 2
    w[13:,0] = 4
    r = next(columns(d,w,w,np.ones(20),np.zeros(20,bool)))
    assert r["formed"]==2 and r["closed"]==1 and r["reformed"]==1
    assert r["duration3"]==1 and r["duration7"]==0 and r["exit_1_0"]==1


@pytest.mark.parametrize("seed",[10000,10001])
def test_preview_including_first_empty_hold(seed):
    state = initial(("H",0),seed)
    d = np.empty(250,TRACE)
    visible = []
    for r in d:
        visible.append(state[1]["next"].copy())
        state,details = advance(state,None)
        record(r,state,details)
    assert (d["frame"][:,0]>=40).any()
    np.testing.assert_array_equal(next_ids(d)[:-4],np.asarray(visible)[:-4])
    assert next_ids(d)[-1].tolist()==[0]*4
    context(d)


def test_balanced_common_indices():
    panel = jobs()
    assert len(panel)==25 and sorted(set(j[1] for j in panel))==list(range(20000,20005))
    a = np.stack(list(indices(ROOTS[0],20000)))
    assert a.shape==(10,40) and len(np.unique(a//1000))==400
    assert (a%1000<50).all()
    np.testing.assert_array_equal(a//100000,np.repeat(np.arange(10)[:,None],40,axis=1))
    np.testing.assert_array_equal(a,np.stack(list(indices(ROOTS[0],20000))))


def test_alias_and_ranking():
    _,obs,info,_ = initial(("D",1),10000)
    c = options(obs,info["action_mask"])
    full = options(obs,info["action_mask"],deduplicate=False)
    alias = mapping(c,full)
    np.testing.assert_array_equal(c.boards[alias[full.actions]],full.boards)
    assert (alias[info["action_mask"]==0]==-1).all()
    q = np.tile(np.arange(len(c.actions),dtype=float),(5,1))
    q[1] *= -1
    h,holes = heights(obs["board"])
    post,after = heights(c.boards)
    r = dict(actions=c.actions,alias=alias,q=q,lines=c.lines,piece=c.pieces,
             post=post,after=after,h=h,holes=holes,touch=touch(c))
    j,p,_ = matrix(r)
    assert p[0,1,2]==pytest.approx(-1)
    assert p[0,1,3]==0 and p[0,2,3]==1
    np.testing.assert_array_equal(p[:,:,0],p[:,:,1])
    assert not choice(r,j,False)[0].any()


def test_conditional_well_and_neutral_removal():
    r = dict(q=np.tile([4.,2.,3.],(5,1)),h=np.array([1,3]),post=np.array([[0,3],[2,3],[1,2]]),
             touch=np.array([[False,True],[True,False],[False,True]]))
    ok,out = choice(r,np.array([0,1,2,0,0]),False)
    assert ok[0] and not ok[1]
    assert out[2,0].tolist()==[0,0,1]
    assert out[1,0].tolist()==[0,1,1]


def test_intervention_selection_and_sampling():
    class Candidates:
        lines = np.array([0,2,3,4])
        actions = np.array([1,5,40,41])
    c = Candidates()
    for kind,j,expected in [("B",0,1),("C",0,2),("D",1,2),("E",0,3),("D",0,None)]:
        masks = partitions(kind,c,dict(current=2,hold=np.zeros(1)),0)
        assert opposite(masks,j,np.array([9,8,8,7]))==expected
    ids = list(shuffled(np.array([1,3,6,100003,300004]),np.random.default_rng(11)))
    assert ids[1:3]==[100003,300004] and len(set(ids))==5


def test_terminal_zero_tail():
    class End:
        def step(self,action):
            return dict(board=np.zeros((20,10))),10,True,False,dict(placed_delta=1,lines_cleared=1)
    data,tape = follow(End(),1,None,True)
    assert len(tape)==1 and tuple(r["horizon"] for r in data)==HORIZONS
    assert all(r["discounted"]==11 and r["alive"]==0 and r["steps"]==1 for r in data)


def test_event_weighting_and_signed_difference():
    data = [dict(root=1,seed=1,n=1,rate=0),dict(root=1,seed=2,n=3,rate=1)]
    assert weighted(data,["root"])[0]["rate"]==.75
    row = dict(kind="B",original_left=0,delta_score=20,q_gap=4,oriented_q=-4,
               discounted=1,alt_discounted=3,alive=1,alt_alive=1)
    result = reduce_pairs([row],["kind"])[0]
    assert result["actual"]==-2 and result["win"]==1 and result["q"]==-4


def test_archive_before_decision_with_irregular_blocks(tmp_path,monkeypatch):
    from falling_blocks import phase515_sample as sample
    from falling_blocks.phase513_play import pack
    from falling_blocks.phase514_replay import compare
    from falling_blocks.phase515 import save
    from copy import deepcopy
    files = []
    key,seed = ("H",0),10000
    state = initial(key,seed)
    snapshots = []
    for n in (4,1,5):
        d = np.empty(n,TRACE)
        for r in d:
            snapshots.append(deepcopy(state))
            state,details = advance(state,None)
            record(r,state,details)
        file = tmp_path/f"{len(snapshots)}.block"
        file.write_bytes(pack(d,state))
        files.append(file)
    monkeypatch.setattr(sample.base,"unpack",lambda j:(key,seed))
    monkeypatch.setattr(sample,"OUT",tmp_path)
    monkeypatch.setattr(sample,"chunks",lambda *args:files)
    save(tmp_path/"pilot.json",dict(fast=True))
    archive = sample.Archive(("H_0",seed))
    for i,expected in enumerate(snapshots):
        loaded,row = archive.get(i)
        compare(loaded,expected)
        assert row["current"]==expected[1]["current"]
    with pytest.raises(IndexError):
        archive.get(len(snapshots))


def test_assignment_filters_duplicates_and_does_not_pad(tmp_path,monkeypatch):
    from falling_blocks import phase515_design as design
    from falling_blocks.phase515 import save
    monkeypatch.setattr(design,"OUT",tmp_path)
    monkeypatch.setattr(design,"directory",lambda _,job:tmp_path/f"{job[0]}-{job[1]}")
    for job in design.jobs():
        path = design.directory("pool",job)
        path.mkdir()
        data = {k:[dict(step=i,kind=k,digest=f"{job}-{k}-{i}") for i in range(21)] for k in "EDABC"}
        data["D"] = [dict(step=1,kind="D",digest="shared")]
        save(path/"done.json",data)
    assigned = design.assign()
    assert sum(r["n"] for r in assigned["counts"])==2001
    assert len({r["digest"] for group in assigned["plans"].values() for r in group})==2001
    assert design.assign()==assigned


def test_saved_pair_aggregation_and_source_clip(tmp_path,monkeypatch):
    from falling_blocks import phase515_analysis as analysis
    from falling_blocks.phase515 import save
    from falling_blocks.phase515_sample import write_part
    monkeypatch.setattr(analysis,"OUT",tmp_path)
    monkeypatch.setattr(analysis,"jobs",lambda:[("test",20000)])
    monkeypatch.setattr(analysis,"directory",lambda stage,job:tmp_path)
    items = []
    for i,kind in enumerate(("B","D"),1):
        item = dict(kind=kind,step=i,digest=str(i))
        items.append(item)
        row = item|dict(root=ROOTS[2],seed=20000,chosen_lines=3 if kind=="D" else 0,
            original_left=1,delta_score=20,q_gap=4,oriented_q=4,discounted=3,
            alt_discounted=1,alive=1,alt_alive=1)
        write_part(tmp_path/f"{i}.pair",dict(rows=[row|dict(horizon=t) for t in HORIZONS]))
    save(tmp_path/"assignment.json",dict(plans={"test-20000":items},counts=[dict(n=2)]))
    clips = {}
    summary,n = analysis.pairs(tmp_path,clips)
    assert n==2 and len(summary)==12
    assert clips["skip"]["step"]==1 and clips["three-source"]["step"]==2
