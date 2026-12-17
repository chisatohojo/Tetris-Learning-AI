"""Phase 5 CPU study. Run with python -m falling_blocks.phase5."""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from time import monotonic, sleep, time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import psutil

from .evolution_monitor import resources
from .evolution_pilot import measured, tasks_for
from .evolution_study import directory
from .evolution_training import Evaluators, train
from .phase21 import ROOT, load, save
from .phase5_restore import extend
from .q_memory import COMMIT_EMERGENCY_RESERVE, COMMIT_START_RESERVE, GIB, allocation_failure, run_lock, windows_commit

ART = ROOT / "artifacts"
OUT = ART / "phase5"
OLD = ART / "phase3"
CONFIG = load(ROOT / "configs/phase3.json")
NEAT = ROOT / "configs/phase3-neat.ini"
PROTOCOL = load(ROOT / "configs/phase1.json")
M = 1_000_000
METHODS = ("GA-A", "NEAT-C")
ROOTS = CONFIG["roots"]


def limits(n):
    return dict(commit_required_bytes=int(COMMIT_START_RESERVE + n * .15 * GIB),
                ram_required_bytes=int((2.5 + n * .10) * GIB), vram_required_mib=1900)


def capacity(hw, count):
    for n in range(count, 0, -1):
        req = limits(n)
        if (hw["commit_free"] >= req["commit_required_bytes"] and hw["ram_free"] >= req["ram_required_bytes"]
                and hw.get("vram_total", 0) - hw.get("vram_used", 0) >= req["vram_required_mib"]):
            return n
    return 0


class Emergency(MemoryError):
    pass


class Pool(Evaluators):
    """CPU-only workers. Replace both legacy hard-coded 4 GiB checks."""
    def __init__(self, workers, progress):
        super().__init__(workers, guard=False)
        self.progress = progress
        self.checked = -1e9

    def map(self, function, tasks):
        if monotonic() - self.checked >= 1:
            self.checked = monotonic()
            used, limit = windows_commit()
            if limit - used < COMMIT_EMERGENCY_RESERVE or psutil.virtual_memory().available < GIB:
                raise Emergency("コミット残量またはRAM不足")
            hw = self.progress.sample()
            if hw and hw.get("vram_total", 0) - hw.get("vram_used", 0) < 512:
                raise Emergency("VRAM不足")
        return super().map(function, tasks)


class Progress:
    def __init__(self):
        self.path = OUT / "status.json"
        self.state = dict(started=load(self.path)["started"] if self.path.exists() else time(),
                          phase="5.0", total_runs=10, total_pieces=40*M, placements=0, error=None)
        self.last = -1e9
        self.completed = 0
        self.rates = {}
        self.current = None

    def update(self, **fields):
        self.state.update(fields)
        save(self.path, self.state)

    def sample(self):
        if monotonic() - self.last < 7:
            return
        self.last = monotonic()
        hw = resources()
        with (OUT / "hardware.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(time=time(), **{k: self.state.get(k) for k in
                ("stage", "method", "seed", "workers", "placements")}, **hw)) + "\n")
        return hw

    def training(self, **fields):
        current = fields["run_pieces"]
        now = monotonic()
        if self.current is None:
            self.current = now, current
        start, base = self.current
        rate = (current - base) / max(.01, now - start) if current > base else self.rates[self.state["method"]]
        fields["pieces_per_s"] = rate
        self.rates[self.state["method"]] = rate
        pieces = self.completed * 4*M + max(0, current - M)
        remaining = sum(max(0, min(20*M, (i+1)*20*M - pieces)) / self.rates[method]
                        for i, method in enumerate(METHODS))
        self.update(placements=pieces, remaining_s=remaining, **fields)


def guarded(progress, requested, function):
    failures = 0
    while True:
        hw = resources()
        n = capacity(hw, requested)
        if not n:
            req = limits(1)
            progress.update(waiting_reason="起動後の安全余裕不足 / GPU計測待ち",
                            resume_condition="残量2.15 GiB、RAM 2.60 GiB、VRAM 1900 MiB以上", **req)
            sleep(8)
            continue
        progress.update(workers=n, waiting_reason=None)
        progress.current = None
        try:
            with Pool(n, progress) as pool:
                return function(pool)
        except (MemoryError, BrokenProcessPool, RuntimeError, OSError) as error:
            if not isinstance(error, (MemoryError, BrokenProcessPool, PermissionError)) and not allocation_failure(str(error)):
                raise
            if not isinstance(error, Emergency):
                failures += 1
                if failures >= 4:
                    raise
            requested = max(1, n // 2)
            progress.update(waiting_reason=f"保存点から復旧 {type(error).__name__}",
                            resume_condition="ワーカー解放後に安全余裕を再計測", **limits(1))
            sleep(10)


def pilot(progress):
    path = OUT / "pilot.json"
    if path.exists():
        return load(path)
    rows, choices = [], {}
    for method in METHODS:
        progress.update(stage="CPUパイロット", method=method)
        tasks = tasks_for(CONFIG, method, NEAT)
        reference = None

        def measure(pool):
            pool(tasks[:2 * pool.workers])
            timing, results = measured(pool, tasks)
            return dict(method=method, workers=pool.workers, **timing, hardware=resources()), results

        for workers in (1, 8, 12):
            timing, results = guarded(progress, workers, measure)
            if reference is not None and reference != results:
                raise ValueError("CPU pilot trajectories differ")
            reference = results
            rows.append(timing)
        choices[method] = max((r for r in rows if r["method"] == method), key=lambda r: r["pieces_per_s"])
    save(path, dict(rows=rows, selected=choices))
    return load(path)


def freeze():
    previous = load(OLD / "manifest.json")
    if (previous["settings"] != CONFIG or previous["protocol"] != PROTOCOL
            or previous["neat_config"] != NEAT.read_text(encoding="utf-8")
            or PROTOCOL["seeds"] != dict(train=[0, 9999], validation=[10000, 10099], final=[20000, 20199])
            or CONFIG["pieces"] != M or len(set(ROOTS)) != 5):
        raise ValueError("Phase 3 protocol mismatch")
    path = OUT / "manifest.json"
    manifest = dict(source=previous, base="e94ad52a264c4a3e4cb1d69c5a77db1d81fdd54d", methods=list(METHODS),
                    milestones=[i*M for i in range(1, 6)], selection="all full champions, validation100, lines/pieces/score/earliest")
    if path.exists() and load(path) != manifest:
        raise ValueError("Phase 5 settings changed")
    save(path, manifest)


def run(progress):
    freeze()
    choices = pilot(progress)["selected"]
    progress.rates = {m: row["pieces_per_s"] for m, row in choices.items()}
    settings = CONFIG | {"pieces": 5*M}
    for i, method in enumerate(METHODS):
        for seed in ROOTS:
            folder = directory(OUT, method, seed)
            source = directory(OLD, method, seed)
            if shutil.disk_usage(OUT).free < 8 * GIB:
                raise OSError("Low disk space")
            if not (folder / "done.json").exists():
                progress.update(stage="復元照合", method=method, seed=seed, phase=f"5.{i+1}",
                                run_pieces=M, run_budget=5*M, generation="—", done_runs=progress.completed,
                                max_score=0, mean_score=0, max_lines=0, pieces_per_s=0)

                def resume(pool):
                    spec = dict(settings=settings, protocol=PROTOCOL, method=method, seed=seed,
                                neat_config=NEAT.read_text(encoding="utf-8"))
                    extend(source, folder, spec, pool)
                    progress.update(stage="学習")
                    train(folder, settings, PROTOCOL, method, seed, NEAT, pool, progress.training)

                guarded(progress, choices[method]["workers"], resume)
            if load(folder / "done.json")["placements"] != 5*M:
                raise ValueError("Wrong budget")
            progress.completed += 1
            progress.update(done_runs=progress.completed, placements=progress.completed * 4*M, run_pieces=5*M)
    progress.update(stage="正式評価", phase="5.3", remaining_s=None, pieces_per_s=0)
    from .phase5_evaluation import evaluate_all
    evaluate_all(progress)
    progress.update(stage="集計", method="Phase 5", seed="—")
    from .phase5_analysis import analyze
    analyze()
    progress.update(stage="行動履歴の分析", remaining_s=None)
    from .phase5_actions import audit
    audit(progress)
    progress.update(stage="完了", ended=time(), error=None, remaining_s=0, pieces_per_s=0, workers=0)


def main():
    with run_lock(OUT):
        progress = Progress()
        if progress.path.exists() and load(progress.path)["stage"] == "完了":
            return
        try:
            run(progress)
        except Exception as error:
            progress.update(stage="異常停止", error=str(error))
            raise


if __name__ == "__main__":
    main()
