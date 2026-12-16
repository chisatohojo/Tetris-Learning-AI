"""Read a fixed protocol, pilot on validation seeds, or run the formal evaluation."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil

from .baselines import POLICIES
from .evaluation import evaluate, jobs_for, read_protocol, run_episode
from .replay import verify, versions


class MemoryMonitor:
    """Sample the RSS sum of this process and its children throughout each group."""

    def __init__(self):
        self.process = psutil.Process()
        self.stopped = Event()
        self.peak_rss = self.peak_host_used = 0
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stopped.is_set():
            rss = 0
            for process in [self.process, *self.process.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            memory = psutil.virtual_memory()
            self.peak_rss = max(self.peak_rss, rss)
            self.peak_host_used = max(self.peak_host_used, memory.total - memory.available)
            self.stopped.wait(0.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def timed_group(jobs, workers, audit):
    start = perf_counter()
    with MemoryMonitor() as memory:
        results = list(evaluate(jobs, workers, audit_duplicates=audit))
    elapsed = perf_counter() - start
    rows = [row for row, _ in results]
    pieces = sum(row["pieces"] for row in rows)
    transitions = sum(row["transitions"] for row in rows)
    timing = {
        "condition": jobs[0].condition, "policy": jobs[0].policy, "workers": workers,
        "episodes": len(rows), "pieces": pieces, "transitions": transitions,
        "wall_s": elapsed, "pieces_per_s": pieces / elapsed,
        "transitions_per_s": transitions / elapsed,
        "policy_s_sum": sum(row["policy_s"] for row in rows),
        "env_s_sum": sum(row["env_s"] for row in rows),
        "peak_rss_bytes": memory.peak_rss, "peak_host_used_bytes": memory.peak_host_used,
    }
    return results, timing


def pilot(protocol, output):
    timings = []
    selection = {}
    projected = {}
    for policy, mode in POLICIES.items():
        jobs = list(jobs_for(protocol, "pilot", policy))
        trials = []
        for workers in ([1] if mode == "A" else protocol["pilot"]["workers"]):
            results, timing = timed_group(jobs, workers, policy == "R-B")
            trials.append(timing)
            print(json.dumps(timing), flush=True)
        timings.extend(trials)
        best = max(trials, key=lambda row: row["pieces_per_s"])
        selection[policy] = best["workers"]
        # Censored pilot episodes are projected up to each formal placement budget.
        rows = [row for row, _ in results]
        projected[policy] = {
            name: sum(
                limit["piece_limit"] if row["budget_reached"] else row["pieces"] for row in rows
            ) / len(rows) * limit["episodes"] / best["pieces_per_s"]
            for name, limit in protocol["conditions"].items()
        }
    write_csv(output / "timing.csv", timings)
    write_json(output / "workers.json", selection)
    write_json(output / "projected_wall_s.json", projected)


def summarize(rows):
    names = [key for key, value in rows[0].items()
             if isinstance(value, (int, float)) and key not in {"seed", "policy_seed"}]
    summary = []
    for name in names:
        values = np.asarray([row[name] for row in rows if row[name] is not None], dtype=float)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        summary.append({
            "condition": rows[0]["condition"], "policy": rows[0]["policy"], "metric": name,
            "n": len(values), "mean": float(values.mean()), "median": float(median),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "q1": float(q1), "q3": float(q3), "min": float(values.min()), "max": float(values.max()),
        })
    return summary


def survival(rows):
    """Kaplan–Meier by number of placed pieces; a budget stop is right-censored."""
    times, inverse = np.unique([row["pieces"] for row in rows], return_inverse=True)
    events = np.bincount(inverse, weights=[row["top_out"] for row in rows])
    counts = np.bincount(inverse)
    risk, probability = len(rows), 1.0
    for count, deaths, total in zip(times, events.astype(int), counts):
        probability *= 1 - deaths / risk
        yield {
            "condition": rows[0]["condition"], "policy": rows[0]["policy"], "pieces": int(count),
            "at_risk": risk, "top_out": int(deaths), "censored": int(total - deaths),
            "survival": probability,
        }
        risk -= int(total)


def representatives(rows):
    ordered = sorted(range(len(rows)), key=lambda i: (
        rows[i]["score"], rows[i]["lines"], rows[i]["pieces"], rows[i]["seed"],
    ))
    return {"low": ordered[0], "median": ordered[(len(rows) - 1) // 2], "high": ordered[-1]}


def save_replay(output, job, role, expected):
    path = output / "replays" / f"{job.condition}_{job.policy}_{role}_seed{job.seed}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        recorded, _ = run_episode(job, stream=stream)
    for name in ("score", "lines", "pieces", "transitions", "end_reason"):
        if recorded[name] != expected[name]:
            raise ValueError(f"Representative episode diverged on {name}")
    with path.open(encoding="utf-8") as stream:
        verify(stream)
    return {
        **asdict(job), "role": role, "path": path.relative_to(output).as_posix(),
        **{key: expected[key] for key in ("score", "lines", "pieces", "end_reason")},
    }


def formal(protocol, workers, output):
    all_rows, summaries, timing, examples, survivals, trajectories, audits = (
        [], [], [], [], [], [], []
    )
    with (output / "trajectory_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "policy", "seed", "pieces", "height", "holes"])
        for condition in ("S", "L"):
            for policy in POLICIES:
                jobs = list(jobs_for(protocol, condition, policy))
                results, speed = timed_group(jobs, workers[policy], policy == "R-B")
                timing.append(speed)
                print(json.dumps(speed), flush=True)
                rows = [row for row, _ in results]
                all_rows.extend(rows)
                summaries.extend(summarize(rows))
                survivals.extend(survival(rows))
                if policy == "R-B":
                    states = sum(row["audit_states"] for row in rows)
                    ids = sum(row["audit_ids"] for row in rows)
                    outcomes = sum(row["audit_outcomes"] for row in rows)
                    audits.append({
                        "condition": condition, "states": states, "legal_ids": ids,
                        "outcomes": outcomes, "surplus_id_fraction": (ids - outcomes) / ids,
                        "duplicate_state_fraction": sum(row["duplicate_states"] for row in rows) / states,
                        "max_multiplicity": max(row["audit_max_multiplicity"] for row in rows),
                        "mean_total_variation": sum(row["audit_tv_sum"] for row in rows) / states,
                    })
                horizon = max(len(values) for _, values in results)
                risk = np.zeros(horizon, dtype=np.int64)
                totals = np.zeros((horizon, 2), dtype=np.int64)
                for row, values in results:
                    risk[:len(values)] += 1
                    totals[:len(values)] += values
                    writer.writerows((condition, policy, row["seed"], i, h, holes)
                                     for i, (h, holes) in enumerate(values.tolist()))
                trajectories.extend(
                    {"condition": condition, "policy": policy, "pieces": i, "n": int(n),
                     "mean_height": float(values[0] / n), "mean_holes": float(values[1] / n)}
                    for i, (n, values) in enumerate(zip(risk, totals))
                )
                for role, index in representatives(rows).items():
                    examples.append(save_replay(output, jobs[index], role, rows[index]))
                stream.flush()
    for name, rows in {
        "episodes": all_rows, "summary": summaries, "timing": timing, "representatives": examples,
        "survival": survivals, "trajectory": trajectories, "duplicate_audit": audits,
    }.items():
        write_csv(output / f"{name}.csv", rows)
    from .evaluation_plots import plot_results

    plot_results(output, all_rows, timing, survivals, trajectories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "formal"])
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers-file", type=Path)
    args = parser.parse_args()
    protocol = read_protocol(args.config)
    if args.stage == "formal" and not args.workers_file:
        parser.error("formal evaluation requires --workers-file from the validation pilot")
    workers = None
    if args.workers_file:
        workers = json.loads(args.workers_file.read_text(encoding="utf-8"))
        if set(workers) != set(POLICIES) or any(type(n) is not int or n < 1 for n in workers.values()):
            parser.error("workers file must give a positive worker count per policy")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    write_json(args.output / "protocol.json", protocol)
    metadata = {
        "stage": args.stage, "environment": versions(), "workers": workers,
        "packages": {name: version(name) for name in ("psutil", "matplotlib")},
        "sources_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    if args.stage == "pilot":
        pilot(protocol, args.output)
    else:
        formal(protocol, workers, args.output)
    metadata["total_wall_s"] = perf_counter() - start
    write_json(args.output / "manifest.json", metadata)


if __name__ == "__main__":
    main()
