import numpy as np
import pytest
from hashlib import sha256

from falling_blocks.phase6_freeze import PLAN, ROOTS, load, ROOT
from falling_blocks.phase6_play import start, policy_seed, jobs, H
from falling_blocks.phase513_play import history, play, identity, replay_steps, read, chunks
from falling_blocks.phase6_stats import bootstrap, metrics, names
from falling_blocks.phase517_play import strategy
from falling_blocks.evaluation import jobs_for


def test_shared_paths():
    independent = load(ROOT/"configs/phase22.json")["reserved_evaluation"]
    for split,cap in load(PLAN)["splits"].items():
        assert [*independent[split]["seed_range"],independent[split]["piece_limit"]]==cap
    common = set(names("final"))&set(names("selected"))
    assert len(common)==3 and len(load(PLAN)["models"])==7
    assert names(H)==[H]
    tasks = [(m,i) for k in ("long","short") for (m,_),seeds in jobs(k).items() for i in seeds]
    assert len(tasks)==len(set(tasks))==1600
    assert set(tasks)=={(m,i) for (m,_),seeds in jobs("verify").items() for i in seeds}
    for name in set(names("final")+names("selected")+names(H)):
        assert sorted(i for m,i in tasks if m==name)==list(range(30000,30200))


def test_selection_keeps_paired_seeds():
    from falling_blocks.phase6_report import REPORT
    assert REPORT.name == "season1-final-report.md"
    plan = load(PLAN)
    assert plan["protocol_sha256"]==sha256((ROOT/"docs/phase6-protocol.md").read_text(encoding="utf8").encode()).hexdigest()
    for role in ("final","selected"):
        entries = [plan["models"][m] for m in names(role)]
        assert [x["root"] for x in entries]==list(ROOTS)
        assert all(role in x["roles"] and len(x["sha256"])==64 for x in entries)


def test_prior_audit_is_read_only_and_distinguishes_counts(tmp_path,monkeypatch):
    from falling_blocks import phase6_freeze as freeze
    dest = tmp_path/"phase6"
    dest.mkdir()
    monkeypatch.setattr(freeze,"DATA",tmp_path)
    monkeypatch.setattr(freeze,"OUT",dest)
    (tmp_path/"games.csv").write_text("seed,locks\n20001,30000\n30199,10\n")
    (tmp_path/"events.json").write_text('{"environment_seed": 30001}')
    freeze.scan()
    assert len(load(dest/"prior.json")["hits"])==2
    with pytest.raises(FileExistsError):
        freeze.scan()


def test_baseline_uses_original_seed_derivation():
    config = load(ROOT/"configs/phase1.json")
    for job in jobs_for(config,"pilot",H):
        assert policy_seed(job.seed)==job.policy_seed


def test_resume_keeps_random_ties_and_board(tmp_path):
    key = ("H",0)
    def run(path,pause=None):
        path.mkdir(exist_ok=True)
        return play(path,key,10014,None,False,cap=75,initialize=start,pause_file=pause)
    f = tmp_path/"pause"
    f.touch()
    d = tmp_path/"interrupted"
    assert run(d,f)["paused"]
    assert run(d)==run(tmp_path/"direct")
    data = history(d)
    assert np.array_equal(data,history(tmp_path/"direct"))
    state = replay_steps(start(key,10014),data)
    saved = read(chunks(d)[-1])[1]
    assert identity(*state[1:3])==identity(*saved[1:3])
    assert state[3].bit_generator.state==saved[3].bit_generator.state


def test_crossed_bootstrap_preserves_a_shared_control():
    h = np.arange(50,dtype=float)[None,:]
    x = dict(final=h+np.arange(5)[:,None],selected=h+np.arange(5)[:,None]+7)
    x[H] = h
    result = {r["contrast"]:r for r in bootstrap(x,x,"L",300)}
    assert result[H]["root_sd"] is None
    assert result["selected-final"]["low"]==pytest.approx(7)
    assert result["selected-final"]["high"]==pytest.approx(7)
    assert result["final-H-B3"]["environment_se"]==pytest.approx(0)
    assert result["final-old"]["combined_se"]>0


def test_censoring_and_undefined_rates():
    from falling_blocks.phase513_play import TRACE
    d = np.zeros(1000,TRACE)
    d["current"] = d["piece"] = 2
    r = metrics([strategy(d,False,10000)|dict(split="S",first=None,gaps=0,holds=0,consecutive=0,
         **{f"{k}{j}":0 for j in range(1,11) for k in ("empty","well","formed","left")})])
    assert r["reach1000"]==r["capped"]==1
    assert r["reach10000"] is None and r["skip"] is None and r["use3"] is None
    assert r["first"] is None and r["consecutive"] is None
