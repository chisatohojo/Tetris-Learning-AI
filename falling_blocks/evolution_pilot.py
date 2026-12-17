"""Measure CPU parallelism and CUDA GA batching before the formal runs."""

import argparse
import os
import subprocess
import sys
from dataclasses import replace as dataclass_replace
from pathlib import Path
from time import perf_counter

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

from .evolution_monitor import resources
from .evolution_rollout import evaluate_cuda
from .evolution_training import Evaluators, dump, fresh, models_for, restore, train
from .phase21 import ROOT, load, save


def tasks_for(settings, method, neat_source):
    state = fresh(settings, method, 314159, neat_source)
    return [(model, (118, 2989, 4672, 7003), 1000, 4000, ()) for model in models_for(state["population"]).values()]


def totals(results):
    return tuple(tuple(tuple(g[:3]) for g in group) for group in results)


def measured(pool, tasks):
    wall = perf_counter()
    result = []
    for start in range(0, len(tasks), 32):
        result.extend(pool(tasks[start:start + 32]))
    elapsed = perf_counter() - wall
    pieces = sum(g[2] for group in result for g in group)
    return {"placements": pieces, "elapsed_s": elapsed, "pieces_per_s": pieces / elapsed}, totals(result)


def gpu(path):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    tasks = restore(path)
    assert torch.cuda.is_available()
    evaluate_cuda(tasks[:4])
    timing, results = measured(evaluate_cuda, tasks)
    save(path.with_suffix(".json"), timing)
    dump(path.with_name("gpu-results.pkl"), results)


def pilot(output, settings, protocol, neat_source):
    folder = output / "pilot"
    folder.mkdir(parents=True, exist_ok=True)
    finished = folder / "done.json"
    if finished.exists():
        return load(finished)
    bench = folder / "benchmarks.json"
    rows = load(bench) if bench.exists() else []
    chosen = {}
    for family, method in (("GA", "GA-B"), ("NEAT", "NEAT-B")):
        existing = [row for row in rows if row["family"] == family]
        if len(existing) == (5 if family == "GA" else 4):
            chosen[family] = max((row for row in existing if row["same_outcomes"]), key=lambda row: row["pieces_per_s"])
            continue
        rows = [row for row in rows if row["family"] != family]
        tasks = tasks_for(settings, method, neat_source)
        reference = None
        for workers in (1, 4, 8, 12):
            with Evaluators(workers) as pool:
                pool(tasks[:min(2 * workers, 24)])
                timing, results = measured(pool, tasks)
                rows.append({"family": family, "backend": "cpu", "workers": pool.workers, **timing,
                             "memory": resources(), "same_outcomes": reference is None or reference == results})
            if reference is None:
                reference = results
        if family == "GA":
            path = folder / "gpu-input.pkl"
            dump(path, tasks)
            gpu_rows = path.with_suffix(".json")
            # CUDA imports and its Windows DLLs are released when the subprocess exits.
            try:
                budgets = resources()
                if budgets["commit_free"] < 12 * 2**30 or budgets["ram_free"] < 3 * 2**30:
                    raise MemoryError("CUDA pilot blocked by RAM/commit guard")
                result = subprocess.run([sys.executable, "-m", __name__ if __name__ != "__main__" else
                                         "falling_blocks.evolution_pilot", "--gpu", str(path)],
                                        capture_output=True, timeout=180)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
                timing = load(gpu_rows)
                rows.append({"family": family, "backend": "cuda", "workers": 1, **timing,
                             "same_outcomes": restore(folder / "gpu-results.pkl") == reference})
            except (MemoryError, RuntimeError, subprocess.TimeoutExpired) as error:
                rows.append({"family": family, "backend": "cuda", "workers": 1, "error": str(error),
                             "same_outcomes": False})
        chosen[family] = max((row for row in rows if row["family"] == family and row["same_outcomes"]),
                             key=lambda row: row["pieces_per_s"])
        save(bench, rows)
    exploration = {}
    for method in settings["conditions"]:
        family = method.split("-")[0]
        route = chosen[family]
        trial = dict(settings, pieces=45000)
        with Evaluators(route["workers"], route["backend"]) as pool:
            result = train(folder / "training" / method, trial, protocol, method, 314159, neat_source, pool)
        full = [row for row in result["generations"] if row["full"]]
        if len(full) < 2:
            raise ValueError(f"Pilot did not cover two complete generations: {method}")
        exploration[method] = dict(generations=len(full), score_initial=full[0]["best_score"],
                                   score_peak=max(r["best_score"] for r in full),
                                   tied_generations=sum(r["all_tied"] for r in full),
                                   species=[r.get("species") for r in full] if family == "NEAT" else [],
                                   placements=result["placements"], elapsed_s=result["elapsed_s"],
                                   pieces_per_s=result["placements"] / result["elapsed_s"])
    rates = {family: min(exploration[m]["pieces_per_s"] for m in exploration if m.startswith(family))
             for family in chosen}
    estimate = sum(15 * settings["pieces"] / rate for rate in rates.values())
    result = {"configuration": settings, "neat_config": neat_source.read_text(encoding="utf-8"),
              "benchmarks": rows, "selected": chosen, "exploration": exploration, "rates": rates,
              "estimated_training_s": estimate}
    save(finished, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase3")
    args = parser.parse_args()
    if args.gpu:
        gpu(args.gpu)
    else:
        result = pilot(args.output, load(ROOT / "configs/phase3.json"), load(ROOT / "configs/phase1.json"),
                       ROOT / "configs/phase3-neat.ini")
        print(result["rates"], round(result["estimated_training_s"]))


if __name__ == "__main__":
    main()
