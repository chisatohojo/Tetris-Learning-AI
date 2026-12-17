"""Run both Phase 3 studies, resume interrupted runs, and publish verified results."""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from time import sleep, time

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import psutil

from .evolution_monitor import DEFAULT
from .phase21 import ROOT, load, save
from .q_memory import GIB, allocation_failure, run_lock


def run_command(*arguments, capture=False):
    completed = subprocess.run(arguments, cwd=ROOT, check=True, capture_output=capture, text=capture,
                               encoding="utf-8" if capture else None)
    return completed.stdout.strip() if capture else None


def wait_for_pilot(pid):
    if not pid:
        return
    try:
        process = psutil.Process(pid)
        if "falling_blocks.evolution_pilot" not in process.cmdline():
            raise ValueError("Requested pilot PID belongs to another program")
        while process.is_running():
            sleep(5)
    except psutil.NoSuchProcess:
        pass


def recoverable(function, requested):
    workers = requested
    for attempt in range(3):
        try:
            return function(workers)
        except (BrokenProcessPool, MemoryError, OSError, RuntimeError) as error:
            if attempt == 2 or not (isinstance(error, (BrokenProcessPool, MemoryError, PermissionError))
                                    or allocation_failure(str(error))):
                raise
            workers = max(1, workers // 2)
            sleep(10 * (attempt + 1))


class Progress:
    def __init__(self, output, settings):
        self.output = output
        path = output / "status.json"
        old = load(path) if path.exists() else {}
        self.state = {"started": old.get("started", time()), "total_runs": len(settings["conditions"]) * len(settings["roots"]),
                      "total_pieces": settings["pieces"] * len(settings["conditions"]) * len(settings["roots"])}
        self.total_done = self.pieces_done = 0
        self.current_family = None
        self.remaining = {}
        self.rates = {}

    def update(self, **fields):
        self.state.update(fields)
        ongoing = self.state.get("run_pieces", 0) if self.state.get("stage") == "学習" else 0
        self.state.update(done_runs=self.total_done, placements=self.pieces_done + ongoing)
        rate = self.state.get("pieces_per_s") if ongoing >= 3000 else None
        self.state["remaining_s"] = sum(max(0, left - (ongoing if family == self.current_family else 0)) /
                                       ((rate if family == self.current_family else None) or self.rates.get(family, 1))
                                       for family, left in self.remaining.items()) if self.rates else None
        save(self.output / "status.json", self.state)


def directory(output, method, seed):
    return output / "runs" / method / f"seed-{seed}"


def run(output, settings, protocol, neat_source, progress, publish, pilot_pid):
    from .evolution_evaluation import evaluate_run
    from .evolution_training import Evaluators, train

    progress.update(phase="3.0–3.1", stage="パイロット", method="GA / NEAT", error=None)
    wait_for_pilot(pilot_pid)
    pilot_marker = output / "pilot/done.json"
    if not pilot_marker.exists():
        run_command(sys.executable, "-u", "-m", "falling_blocks.evolution_pilot", "--output", str(output))
    pilot = load(pilot_marker)
    if pilot["configuration"] != settings or pilot["neat_config"] != neat_source.read_text(encoding="utf-8"):
        raise ValueError("Formal experiment settings differ from the completed pilot")
    frozen = {"settings": settings, "protocol": protocol, "backend": pilot["selected"],
              "neat_config": pilot["neat_config"], "base": settings["base_commit"]}
    manifest = output / "manifest.json"
    if manifest.exists() and load(manifest) != frozen:
        raise ValueError("Formal experiment manifest changed")
    if not manifest.exists():
        save(manifest, frozen)
    jobs = {family: [(method, seed) for method in settings["conditions"] if method.startswith(family)
                     for seed in settings["roots"]] for family in ("GA", "NEAT")}
    progress.rates = pilot["rates"]
    for family, pairs in jobs.items():
        complete = sum((directory(output, *job) / "done.json").exists() for job in pairs)
        progress.total_done += complete
        progress.pieces_done += complete * settings["pieces"]
        progress.remaining[family] = (len(pairs) - complete) * settings["pieces"]
    for family, pairs in jobs.items():
        progress.current_family = family
        phase = "3.0" if family == "GA" else "3.1"
        selected = pilot["selected"][family]
        for method, seed in pairs:
            folder = directory(output, method, seed)
            if (folder / "done.json").exists():
                continue
            progress.update(phase=phase, stage="学習", method=method, seed=seed, run_pieces=0,
                            run_budget=settings["pieces"], generation=0, pieces_per_s=0, max_score=0, max_lines=0,
                            mean_score=0, error=None)
            if shutil.disk_usage(output).free < 8 * GIB:
                raise OSError("Fewer than 8 GiB remain on the artifact drive")

            def train_with(workers):
                with Evaluators(workers, selected["backend"]) as pool:
                    return train(folder, settings, protocol, method, seed, neat_source, pool, status=progress.update)

            result = recoverable(train_with, selected["workers"])
            if result["placements"] != settings["pieces"]:
                raise ValueError("Formal training budget is incomplete")
            progress.total_done += 1
            progress.pieces_done += result["placements"]
            progress.remaining[family] -= result["placements"]
        eval_workers = max(4, selected["workers"])
        for method, seed in pairs:
            folder = directory(output, method, seed)
            if (folder / "evaluation/done.json").exists():
                continue
            progress.update(phase=phase, stage="正式評価", method=method, seed=seed, error=None)

            def evaluate_with(workers):
                with Evaluators(workers) as pool:
                    return evaluate_run(folder, protocol, pool)

            recoverable(evaluate_with, eval_workers)
        progress.update(phase=phase, stage="集計とテスト", method=family, seed="—", error=None)
        run_command(sys.executable, "-m", "falling_blocks.evolution_report", "--output", str(output),
                    "--family", family, *(["--publish"] if publish else []))
    progress.update(phase="3.0–3.1", stage="完了", method="GA / NEAT", seed="—", run_pieces=0,
                    run_budget=0, generation="—", max_score="—", mean_score="—", max_lines="—", ended=time(), error=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT, type=Path)
    parser.add_argument("--adopt-pilot", type=int)
    parser.add_argument("--no-monitor", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT / "artifacts" or not output.is_relative_to(ROOT / "artifacts"):
        parser.error("Use an artifact directory under this repository")
    if any(output == ROOT / "artifacts" / name or (ROOT / "artifacts" / name) in output.parents
           for name in ("phase1-formal", "phase2-formal", "phase21", "phase22", "phase23-26")):
        parser.error("Use a separate Phase 3 output directory")
    settings = load(ROOT / "configs/phase3.json")
    protocol = load(ROOT / "configs/phase1.json")
    neat_source = ROOT / "configs/phase3-neat.ini"
    if settings["reserved"] != [30000, 30199] or any(end >= 30000 for _, end in protocol["seeds"].values()):
        raise ValueError("Independent evaluation seeds must remain reserved")
    if settings["pieces"] != 1_000_000 or len(settings["roots"]) != 5 or len(settings["conditions"]) != 6:
        raise ValueError("Unexpected Phase 3 formal budget")
    with run_lock(output):
        progress = Progress(output, settings)
        if (not args.no_monitor and sys.platform == "win32"):
            pythonw = Path(sys.executable).with_name("pythonw.exe")
            if pythonw.exists():
                subprocess.Popen([str(pythonw), "-m", "falling_blocks.evolution_monitor", "--output", str(output)],
                                 cwd=ROOT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            run(output, settings, protocol, neat_source, progress, args.publish, args.adopt_pilot)
        except Exception as error:
            progress.update(stage="異常停止", error=str(error))
            raise


if __name__ == "__main__":
    main()
