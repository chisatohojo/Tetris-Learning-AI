"""Small, synthetic timelines only. No models or research files required."""
import numpy as np
import pytest

from falling_blocks.endurance_audio import blocks, effect
from falling_blocks.endurance_draw import layout, sweep, timecode
from falling_blocks.endurance_finish import duration, selections
from falling_blocks.endurance_source import DEFAULT, ROW, check_queue, validate, read
from falling_blocks.endurance_page import page
from falling_blocks.phase85 import names


def test_reels_and_timing():
    c = validate(read(DEFAULT))
    assert list(c["films"].values())==[[454643389],[981238613],[454643389,981238613]]
    assert duration(c)==120960
    assert timecode(duration(c)//60)=="33:36"
    assert timecode(72010)=="20:00:10"
    assert duration(dict(c,start=1001,end=1000000,locks_per_second=10))==999000*6+960
    assert duration(dict(c,start=1200,end=1200))==972
    assert len(names(c))==3


@pytest.mark.parametrize("changes",[{"seed":1},{"end":1000001},{"start":20000},
        {"locks_per_second":7},{"locks_per_second":60},{"effects":-1},
        {"segment_locks":0},{"films":{"../bad":[454643389]}},{"films":{"x":[1]}}])
def test_invalid_config(changes):
    with pytest.raises(ValueError):
        validate(dict(read(DEFAULT),**changes))


def test_hold_consumes_an_extra_piece_only_when_empty():
    check_queue([0,3,4,5,6,7],[0,4,5,6,7,8],False,3)
    check_queue([0,3,4,5,6,7],[3,5,6,7,8,2],True,4)
    check_queue([2,3,4,5,6,7],[3,4,5,6,7,8],True,2)
    with pytest.raises(ValueError):
        check_queue([0,3,4,5,6,7],[3,4,5,6,7,8],True,4)
    with pytest.raises(ValueError):
        check_queue([2,3,4,5,6,7],[3,4,5,6,7,8],True,3)


def test_frame_marker_and_viewports():
    for w in (280,432,500):
        x = np.array([sweep(i,w) for i in range(481)])
        assert x.min()==0 and x.max()==w-12 and np.all(np.diff(x)!=0)
    for count in (1,2,5):
        right = 0
        for j in range(count):
            x,y,k,*_ = layout(count,j)
            assert x>right and y>=0 and y+20*k<=1080
            right = x+10*k
            assert right<=1920


def test_sound_cues_align_and_stop():
    clips = []
    for n in range(5):
        data = np.zeros((10800,2),np.float32)
        effect(data,400,12,False,n,0,1,.5)
        assert not data[:3600].any() and data[3601:5000].any()
        assert not data[10000:].any()
        assert all(not np.array_equal(earlier,data) for earlier in clips)
        clips.append(data)
    data.fill(0)
    effect(data,400,12,True,4,0,2,.6)
    assert data[400:3000].any()
    assert np.abs(data[:,0]).max()>np.abs(data[:,1]).max()


def test_silent_and_music_only(tmp_path):
    c = dict(read(DEFAULT),start=2,end=8,music=0,effects=0,intro_seconds=1,outro_seconds=1)
    tr = [np.zeros(9,dtype=ROW)]
    silent = np.concatenate(list(blocks(c,tr)))
    assert not silent.any() and len(silent)==duration(c)*800
    assert any(data.any() for data in blocks(dict(c,music=.5),tr))
    assert any(data.any() for data in blocks(dict(c,effects=.5),tr))
    assert max(selections(c,tr))==duration(c)-1
    page(tmp_path,c)
    text = (tmp_path/"index.html").read_text(encoding="utf8")
    assert text.count("<button ")==3 and "@first@" not in text


def test_segments_start_from_settled_state():
    pytest.importorskip("av")
    from falling_blocks.endurance_draw import Screen
    c = dict(read(DEFAULT),start=1,end=2)
    t = np.zeros(3,dtype=ROW)
    t[1]["piece"] = t[2]["piece"] = 2
    for i in (1,2):
        t[i]["cells"] = [[19,4*i-4+j] for j in range(4)]
        t[i]["board"][19,:4*i] = 2
    roots = next(iter(c["films"].values()))
    import hashlib
    def fingerprints(first,last):
        return [hashlib.sha256(raw).digest() for raw in Screen(c,roots).frames([t],first,last)]
    full = fingerprints(1,2)
    assert len(set(full))==24
    assert full==fingerprints(1,1)+fingerprints(2,2)
