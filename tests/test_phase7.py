"""No model weights, new evaluation games or production archive required."""
import numpy as np
import pytest

from falling_blocks.film_draw import geometry, track_times, sample, MODELS
from falling_blocks.film_post import timestamp, longest_hold, subtitles
from falling_blocks.phase7 import plan, DEFAULT, read
from falling_blocks.film_source import Decision
from falling_blocks.film_audio import soundtrack, SAMPLES


def test_edit_boundaries_and_subtitles(tmp_path):
    data = read(DEFAULT)
    edits = list(plan(data))
    assert [a//60 for a,_ in edits]==[0,10,25,40,53,60,64,80,90,100]
    assert sum(s["frames"] for _,s in edits)==6600
    assert set(len(s["tracks"]) for _,s in edits)=={0,1,2,3,5}
    assert [r["receiver"] for r in edits[6][1]["tracks"]]==list(MODELS)
    subtitles(tmp_path,data,[dict(start=a) for a,_ in edits])
    for k,phrase in [("ja","100万個"),("en","million")]:
        vtt = (tmp_path/(k+".vtt")).read_text(encoding="utf8")
        assert "00:01:50.000" in vtt and phrase in vtt
    assert timestamp(59)=="00:00:00.983"


@pytest.mark.parametrize("length,frames,slow,tail",[(1,240,1,0),(48,900,1,0),(11,600,3,55)])
def test_integer_sampling(length,frames,slow,tail):
    times = track_times(dict(frames=frames,slow=slow,tail=tail),length)
    k,p = zip(*(sample(times,i) for i in range(frames)))
    assert list(sorted(set(k)))==list(range(length))
    assert list(k)==sorted(k)
    assert p[-1]==1 and 0<min(p)<=max(p)<=1
    assert times[-1]==frames-tail


def test_reject_missing_frames_and_reversed_titles():
    with pytest.raises(ValueError):
        track_times(dict(frames=9),10)
    with pytest.raises(ValueError):
        list(plan(dict(fps=60,scenes=[dict(frames=40,captions=[dict(at=30),dict(at=10)])])))


def test_clear_geometry_and_score_ledger():
    board = np.zeros((20,10),np.uint8)
    board[-4:,1:] = 5
    obs = dict(board=board,current=2,hold=np.zeros((4,4),np.uint8),next=[3])
    mask = np.zeros(80,np.uint8)
    mask[10] = 1
    prev = dict(score=80,lines=4,action_mask=mask)
    after = dict(board=np.zeros_like(board))
    info = dict(score=240,lines=8,lines_cleared=4)
    e = Decision(obs,after,prev,info,10,[dict(action=10)],False)
    assert e.full==(16,17,18,19)
    assert geometry(board)[2][0]==4
    with pytest.raises(ValueError):
        Decision(obs,after,prev,info|dict(score=241),10,[],False)
    with pytest.raises(ValueError):
        Decision(obs,after,prev,info,10,[dict(action=1)],False)
    assert board[-1,0]==0


def test_holes_distinct_from_wells():
    board = np.zeros((20,10),np.uint8)
    board[-3:,::2] = 4
    board[-2,2] = 0
    holes,h,w = geometry(board)
    assert holes.sum()==1 and holes[-2,2] and h[2]==3 and w[1]==3


def test_freeze_detector_ignores_ruler():
    data = np.zeros((160,54,96),np.uint8)
    data[:,46:,0] = np.arange(160)[:,None]
    data[150:,1,1] = 1
    assert longest_hold(data)==150


def test_soundtrack_duration_and_independent_levels(tmp_path):
    settings = dict(original=True,effects=.5,music=0)
    cut = [dict(frames=120,start=0,events=[(60,3,0)])]
    path = tmp_path/"test.wav"
    result = soundtrack(path,dict(audio=settings),cut,[])
    assert result["samples"]==SAMPLES*120 and 0<result["peak"]<1
    assert soundtrack(path,dict(audio=settings|dict(effects=0)),cut,[])["peak"]==0
    assert soundtrack(path,{},cut,[]) is None
