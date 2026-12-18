"""Limit autonomous jobs by measured RAM, Windows commit and CUDA headroom."""

import json
import subprocess
import sys
from dataclasses import asdict
from time import monotonic, sleep, time

import psutil

from .phase21 import load, save
from .q_memory import (COMMIT_EMERGENCY_RESERVE, COMMIT_START_RESERVE, GIB, MIB, Headroom, allocation_failure,
                       lower_cap, measure, run_lock)

MINIMUM = Headroom(int(2.5 * GIB), COMMIT_START_RESERVE, 1900 * MIB)
INITIAL_PEAK = Headroom(int(0.7 * GIB), 2 * GIB, 400 * MIB)
CRITICAL = Headroom(GIB, COMMIT_EMERGENCY_RESERVE, 512 * MIB)
ZERO = Headroom(0, 0, 0)


def alive(entry):
    try:
        process = psutil.Process(entry["pid"])
        return abs(process.create_time() - entry["created"]) < 0.01 and process.is_running()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


def paths(folder, stage):
    return (folder / f"{stage}-worker-status.json", folder / f"{stage}-worker.log",
            folder / f"{stage}-worker.err")


def launch(folder, specification, job, stage, module="falling_blocks.q_study"):
    folder.mkdir(parents=True, exist_ok=True)
    marker, stdout, stderr = paths(folder, stage)
    marker.unlink(missing_ok=True)
    (folder / "pause.request").unlink(missing_ok=True)
    offset = stderr.stat().st_size if stderr.exists() else 0
    with stdout.open("ab") as out, stderr.open("ab") as err:
        argv = [sys.executable, "-u", "-m", module, "worker",
                "--output", str(specification), "--job", stage, "--factor", job[0], "--seed", str(job[1])]
        process = subprocess.Popen(argv, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    return process, {"pid": process.pid, "created": psutil.Process(process.pid).create_time(), "offset": offset}


def error_tail(path, offset):
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(offset, stream.tell() - 32768))
        return stream.read().decode("utf-8", errors="replace")


def run_queue(output, manifest, stage, jobs, directory, complete, *, module="falling_blocks.q_study",
              initial_peak=INITIAL_PEAK, on_update=None, protect_single=False, factor_peaks=None, profile=None):
    settings = manifest["settings"]["scheduler"]
    state_file = output / f"scheduler-{stage}.json"
    state = load(state_file) if state_file.exists() else {
        "active": {}, "failures": {}, "pauses": {}, "cap": settings["parallel"],
        "peak_delta": asdict(initial_peak), "wall_s": 0.,
    }
    if factor_peaks is not None:
        estimates = {factor: asdict(room) for factor, room in factor_peaks.items()}
        if "factor_peaks" in state and state.get("profile", "cuda") != profile and profile is not None:
            if any(alive(entry) for entry in state["active"].values()):
                raise RuntimeError("A collection profile can only change with all workers stopped")
            state["factor_peaks"] = estimates
            state["peak_delta"] = asdict(initial_peak)
        else:
            state.setdefault("factor_peaks", estimates)
        if profile is not None:
            state["profile"] = profile
    per_factor = state.get("factor_peaks")
    clock_start = monotonic()
    previous_wall = state["wall_s"]
    lookup = {f"{factor}-{seed}": (factor, seed) for factor, seed in jobs}
    proc = {}
    blocked_since = None
    critical_samples = 0

    def persist():
        state["wall_s"] = previous_wall + monotonic() - clock_start
        save(state_file, state)

    def record(event, **fields):
        with (output / "scheduler.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"stage": stage, "event": event, **fields}) + "\n")

    def required(key, peak):
        return Headroom(**per_factor[lookup[key][0]]) if per_factor is not None else peak

    def observe(key, measured):
        if per_factor is not None:
            factor = lookup[key][0]
            per_factor[factor] = asdict(Headroom(**per_factor[factor]).maximum(measured))

    while True:
        active = state["active"]
        for key, entry in list(active.items()):
            handle = proc.get(key)
            if handle is not None and handle.poll() is None or handle is None and alive(entry):
                continue
            proc.pop(key, None)
            del active[key]
            job = lookup[key]
            folder = directory(job)
            status_file, _, errors = paths(folder, stage)
            status = load(status_file) if status_file.exists() else {}
            if complete(job):
                record("completed", job=key)
            elif status.get("paused"):
                state["pauses"][key] = state["pauses"].get(key, 0) + 1
                record("paused", job=key, placements=status.get("placements"))
                stops = state["pauses"][key]
                if protect_single:
                    previous = state.setdefault("last_pause_placement", {})
                    stalled = state.setdefault("stalled_pauses", {})
                    point = status.get("placements", 0)
                    stalled[key] = 0 if point > previous.get(key, 0) else stalled.get(key, 0) + 1
                    previous[key], stops = point, stalled[key]
                if stops >= settings["max_failures"]:
                    state["failures"][key] = settings["max_failures"]
            else:
                state["failures"][key] = state["failures"].get(key, 0) + 1
                allocation = allocation_failure(error_tail(errors, entry["offset"]))
                if allocation:
                    state["cap"] = max(1, state["cap"] - 1)
                record("failed", job=key, attempt=state["failures"][key], allocation=allocation,
                       cap=state["cap"])
            persist()
        pending = [key for key, job in lookup.items() if key not in active and not complete(job)
                   and state["failures"].get(key, 0) < settings["max_failures"]]
        if not active and not pending:
            persist()
            failures = [key for key, job in lookup.items() if not complete(job)]
            return state["wall_s"], failures

        room, telemetry = measure()
        now = time()
        peak = Headroom(**state["peak_delta"])
        starting = False
        for key, entry in active.items():
            if now - entry["started"] < settings["startup_seconds"]:
                starting = True
                measured = room.peak_use_since(Headroom(**entry["before"]))
                peak = peak.maximum(measured)
                observe(key, measured)
        state["peak_delta"] = asdict(peak)
        record("memory", **telemetry, active=len(active), observed_peak=asdict(peak), cap=state["cap"])
        if on_update is not None:
            pending_peaks = {key: required(key, peak) for key in pending}
            on_update(state, telemetry, pending_peaks)
        critical_samples = critical_samples + 1 if not room.allows(CRITICAL, ZERO) else 0
        active_floor = 1 if protect_single else 2
        urgent = room.commit < COMMIT_EMERGENCY_RESERVE
        pausable = [key for key, entry in active.items() if not entry.get("pause")]
        if pausable and (urgent or critical_samples >= 2 and len(active) >= active_floor and len(pausable) == len(active)):
            key = max(pausable, key=lambda k: active[k]["started"])
            if len(active) == 1:
                measured = room.peak_use_since(Headroom(**active[key]["before"]))
                peak = peak.maximum(measured)
                observe(key, measured)
                state["peak_delta"] = asdict(peak)
            (directory(lookup[key]) / "pause.request").touch()
            active[key]["pause"] = True
            state["cap"] = lower_cap(state["cap"], len(active))
            record("checkpoint_pause_requested", job=key, cap=state["cap"],
                   reason="commit_emergency" if urgent else "RAM_or_VRAM_pressure")
            persist()
        eligible = [key for key in pending if room.allows(MINIMUM, required(key, peak))]
        if eligible and not starting and len(active) < state["cap"]:
            key = min(eligible, key=lambda k: (state["failures"].get(k, 0), pending.index(k)))
            folder = directory(lookup[key])
            try:
                with run_lock(folder):
                    handle, entry = launch(folder, output, lookup[key], stage, module)
            except OSError as error:
                if getattr(error, "errno", None) != 13:
                    raise
                # A surviving child owns this run's lock. Let it complete before retrying.
                record("already_locked", job=key)
            else:
                proc[key] = handle
                active[key] = entry | {"before": asdict(room), "started": now}
                blocked_since = None
                record("started", job=key, cap=state["cap"])
                persist()
        if not active:
            blocked_since = monotonic() if blocked_since is None else blocked_since
            if monotonic() - blocked_since > settings["idle_timeout_seconds"]:
                record("queue_blocked", jobs=pending, **telemetry)
                persist()
                return state["wall_s"], pending
        persist()
        interval = settings.get("poll_seconds", 8)
        sleep(min(2, interval) if protect_single and active and room.commit < COMMIT_START_RESERVE else interval)
