"""Measure environment, rendering, recording, and Windows spawn vector throughput."""

import argparse
import json
import tempfile
from contextlib import closing
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

from .__main__ import Window, random_action
from .env import FallingBlocks, Settings
from .replay import Recorder, versions


def run_scalar(mode, count, *, window=None, directory=None):
    env = FallingBlocks(Settings(mode))
    rng = np.random.default_rng(123)
    observation, info = env.reset(seed=123)
    episode = placed = 0
    start = perf_counter()
    stream = recorder = None
    try:
        for _ in range(count):
            if directory is not None and stream is None:
                stream = (directory / f"{episode}.jsonl").open("w", encoding="utf-8")
                recorder = Recorder(stream, env, observation, info, {"policy": "benchmark"})
            action = random_action(env, info, rng)
            result = env.step(action)
            observation, _, _, _, info = result
            placed += info["placed_delta"]
            if window is not None:
                if not window.poll():
                    raise RuntimeError("Benchmark window closed early")
                window.draw(observation, info)
            if recorder:
                recorder.step(action, result)
            if info["end_reason"]:
                if recorder:
                    recorder.finish(info["end_reason"], info["steps"])
                    stream.close()
                    stream = recorder = None
                episode += 1
                observation, info = env.reset(seed=123 + episode)
        if recorder:
            recorder.finish("user_quit", info["steps"])
    finally:
        if stream is not None:
            stream.close()
    return count, placed, perf_counter() - start


def run_vector(mode, count, workers):
    factory = partial(FallingBlocks, Settings(mode))
    with closing(AsyncVectorEnv([factory] * workers, context="spawn",
                                autoreset_mode=AutoresetMode.SAME_STEP)) as vector:
        _, info = vector.reset(seed=123)
        rng = np.random.default_rng(123)
        placed = 0
        start = perf_counter()
        for _ in range(count):
            if mode == "A":
                actions = rng.integers(8, size=workers)
            else:
                actions = np.asarray([rng.choice(np.flatnonzero(mask))
                                      for mask in info["action_mask"]])
            _, _, terminated, truncated, info = vector.step(actions)
            done = terminated | truncated
            placed += int(info["placed_delta"][~done].sum())
            if done.any():
                placed += int(info["final_info"]["placed_delta"][done].sum())
        return count * workers, placed, perf_counter() - start


def summarize(label, samples):
    return {
        "case": label,
        "transitions_per_s": round(median(steps / sec for steps, _, sec in samples), 1),
        "placements_per_s": round(median(placed / sec for _, placed, sec in samples), 1),
        "samples": [
            {"transitions": steps, "placements": placed, "elapsed_s": sec}
            for steps, placed, sec in samples
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.repeats, *args.workers) < 1:
        parser.error("counts must be positive")
    results = []
    scratch = Path("artifacts")
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        directory = Path(temporary)
        for mode in ("A", "B"):
            run_scalar(mode, 100)
            for recorded in (False, True):
                samples = [run_scalar(mode, args.steps, directory=directory if recorded else None)
                           for _ in range(args.repeats)]
                results.append(summarize(f"{mode} {'JSONL' if recorded else 'headless'}", samples))
            if args.display:
                with Window() as window:
                    run_scalar(mode, 40, window=window)
                    samples = [run_scalar(mode, args.steps, window=window)
                               for _ in range(args.repeats)]
                    results.append(summarize(f"{mode} window", samples))
            for workers in args.workers:
                samples = [run_vector(mode, max(1, args.steps // workers), workers)
                           for _ in range(args.repeats)]
                results.append(summarize(f"{mode} async {workers}", samples))
    result = {"versions": versions(), "settings": vars(args) | {"output": None}, "results": results}
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
