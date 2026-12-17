from dataclasses import asdict
from types import SimpleNamespace

from falling_blocks import q_study_scheduler
from falling_blocks.evolution_monitor import values
from falling_blocks.phase4 import Status
from falling_blocks.q_memory import COMMIT_EMERGENCY_RESERVE, COMMIT_START_RESERVE, GIB, Headroom


def test_dashboard_reports_live_commit_shortfall_and_resume_requirements():
    hardware = {"commit": int(4.25 * GIB), "ram": 6 * GIB, "vram": 6 * GIB, "cpu_pct": 10.,
                "commit_free": int(4.25 * GIB), "commit_limit": 20 * GIB, "ram_used": 10 * GIB, "ram_total": 16 * GIB}
    state = {}
    Status.waiting(state, hardware, "D-726215", Headroom(GIB, int(2.5 * GIB), GIB))
    _, snapshot = values(state, hardware, 0)
    assert snapshot["待機理由"] == "コミット残量不足"
    assert "4.50 GiB" in snapshot["再開条件"]
    assert "0.25 GiB" in snapshot["不足コミット容量"]
    assert "0.00 GiB" in values(state, {**hardware, "commit_free": 7 * GIB}, 0)[1]["不足コミット容量"]


def test_admission_uses_the_measured_peak_for_each_condition(tmp_path, monkeypatch):
    room = Headroom(6 * GIB, int(4.42 * GIB), 6 * GIB)
    peaks = {"B": Headroom(GIB, int(2.228 * GIB), GIB), "D": Headroom(GIB, int(2.528 * GIB), GIB)}
    budget = {"settings": {"scheduler": {"parallel": 3, "startup_seconds": 24,
                                         "max_failures": 3, "idle_timeout_seconds": 1}}}
    completed = []
    received = []
    ticks = iter(range(100))

    def launch(_folder, _output, job, _stage, _module):
        completed.append(job)
        return SimpleNamespace(poll=lambda: 0), {"pid": 1, "created": 0, "offset": 0}

    monkeypatch.setattr(q_study_scheduler, "launch", launch)
    monkeypatch.setattr(q_study_scheduler, "measure", lambda: (room, asdict(room)))
    monkeypatch.setattr(q_study_scheduler, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(q_study_scheduler, "sleep", lambda _: None)
    _, failed = q_study_scheduler.run_queue(tmp_path, budget, "training", [("D", 1), ("B", 1)],
                                            lambda job: tmp_path / job[0], lambda job: job in completed,
                                            factor_peaks=peaks, on_update=lambda _, _telemetry, p: received.append(p))
    assert completed == [("B", 1)] and failed == ["D-1"]
    assert received[0]["D-1"] == peaks["D"]


def test_emergency_save_does_not_wait_for_a_second_sample(tmp_path, monkeypatch):
    assert COMMIT_START_RESERVE == 2 * GIB and COMMIT_EMERGENCY_RESERVE == GIB
    high = Headroom(6 * GIB, 7 * GIB, 6 * GIB)
    low = Headroom(6 * GIB, GIB - 1, 6 * GIB)
    samples = iter((high, low))
    parent = tmp_path / "D"
    pause = parent / "pause.request"
    budget = {"settings": {"scheduler": {"parallel": 1, "startup_seconds": 24,
                                         "max_failures": 3, "idle_timeout_seconds": 60}}}

    def sample():
        room = next(samples)
        return room, asdict(room)

    monkeypatch.setattr(q_study_scheduler, "measure", sample)
    monkeypatch.setattr(q_study_scheduler, "sleep", lambda _: None)
    monkeypatch.setattr(q_study_scheduler, "launch", lambda *_: (
        SimpleNamespace(poll=lambda: 0 if pause.exists() else None), {"pid": 1, "created": 0, "offset": 0},
    ))
    _, failed = q_study_scheduler.run_queue(tmp_path, budget, "training", [("D", 1)],
                                            lambda _: parent, lambda _: pause.exists(), protect_single=True)
    assert not failed and pause.exists()
    assert '"reason": "commit_emergency"' in (tmp_path / "scheduler.jsonl").read_text(encoding="utf-8")
