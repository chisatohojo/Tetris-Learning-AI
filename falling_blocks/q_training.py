"""Recoverable GPU training and comparable CPU/GPU collection pilots."""

import json
import msvcrt
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
import torch

from .atomic import replace
from .q_collection import Collector, Lane
from .q_learning import Learner
from .replay import versions


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    replace(temporary, path)


def atomic_save(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    replace(temporary, path)


@contextmanager
def exclusive(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


class Monitor:
    def __init__(self, output, enabled):
        self.output, self.enabled = output, enabled
        self.stopped = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.process = psutil.Process()

    def run(self):
        psutil.cpu_percent()
        while not self.stopped.is_set():
            memory = psutil.virtual_memory()
            rss = 0
            for process in [self.process, *self.process.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            sample = {
                "cpu_pct": psutil.cpu_percent(), "ram_used_bytes": memory.total - memory.available,
                "process_tree_rss_bytes": rss, "disk_free_bytes": shutil.disk_usage(self.output).free,
            }
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True,
                    check=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
                )
                values = [int(part.strip()) for part in result.stdout.splitlines()[0].split(",")]
                sample.update(zip(("gpu_pct", "gpu_used_mib", "gpu_free_mib"), values))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            with (self.output / "hardware.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(sample) + "\n")
            self.stopped.wait(15)

    def __enter__(self):
        if self.enabled:
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.enabled:
            self.stopped.set()
            self.thread.join()


def rewind_log(path, placements):
    if not path.exists():
        return
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return
            if not line.endswith(b"\n") or json.loads(line)["placements"] > placements:
                stream.truncate(start)
                return


def seeds_for(config, condition, workers):
    root = np.random.SeedSequence(config["seed"])
    initialization, exploration, replay, environments = root.spawn(4)
    index = tuple(config["conditions"]).index(condition)
    return (
        int(initialization.spawn(len(config["conditions"]))[index].generate_state(1)[0]),
        int(exploration.generate_state(1)[0]),
        int(replay.generate_state(1)[0]),
        environments.spawn(workers),
    )


def make_checkpoint(learner, collector, counters, metadata):
    return {
        "metadata": metadata, "counters": counters, "lanes": collector.snapshot(),
        "online": learner.online.state_dict(), "target": learner.target.state_dict(),
        "optimizer": learner.optimizer.state_dict(), "replay": learner.replay.snapshot(),
        "exploration": learner.exploration.bit_generator.state,
        "sampler": learner.sampler.bit_generator.state,
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(learner.device) if learner.device.type == "cuda" else None,
        "updates": learner.updates, "window": learner.window.cpu(),
    }


def restore_checkpoint(path, learner, metadata):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["metadata"] != metadata:
        raise ValueError("Checkpoint settings differ from the requested experiment")
    learner.online.load_state_dict(state["online"])
    learner.target.load_state_dict(state["target"])
    learner.optimizer.load_state_dict(state["optimizer"])
    learner.replay.restore(state["replay"])
    learner.exploration.bit_generator.state = state["exploration"]
    learner.sampler.bit_generator.state = state["sampler"]
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], learner.device)
    learner.updates = state["updates"]
    learner.window.copy_(state["window"])
    return state["lanes"], state["counters"]


def train(config, condition, output, workers, inference, seed_range, *,
          device_name="cuda", until=None, monitor=True, checkpoints=True, on_checkpoint=None):
    device = torch.device(device_name)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if device.type == "cuda" else "highest")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Phase 2 experiment")
    algorithm, gamma = config["conditions"][condition]
    network, exploration, sampling, env_seeds = seeds_for(config, condition, workers)
    metadata = {
        "config": config, "condition": condition, "workers": workers, "inference": inference,
        "seed_range": list(seed_range), "environment": versions(), "torch": str(torch.__version__),
        "device": device_name,
    }
    goal = min(config["pieces"], until) if until is not None else config["pieces"]
    with exclusive(output), Monitor(output, monitor):
        learner = Learner(config, algorithm, gamma, device, inference, (network, exploration, sampling))
        pointer = output / "progress.json"
        models = output / "models"
        recovery = output / "recovery"
        for path in (models, recovery):
            path.mkdir(exist_ok=True)
        if pointer.exists():
            progress = json.loads(pointer.read_text(encoding="utf-8"))
            lanes, counters = restore_checkpoint(output / progress["checkpoint"], learner, metadata)
        else:
            lanes = [Lane(seed, seed_range) for seed in env_seeds]
            counters = {"placements": 0, "first_clear": None, "rewarded": 0, "elapsed_s": 0.,
                        "last_logged_updates": 0, "window_stats": [0] * 20}
        placements = counters["placements"]
        if placements > goal:
            raise ValueError("Requested stop precedes saved placement count")
        if (output / "done.json").exists():
            done = json.loads((output / "done.json").read_text(encoding="utf-8"))
            if placements == goal and done.get("metadata") == metadata:
                return done
            raise ValueError("Completed run differs from requested experiment")
        milestones = set(config["checkpoints"])
        interval = config["log_interval"]
        loop_start = window_start = perf_counter()
        prior_time = counters["elapsed_s"]
        window_placements = placements
        for name in ("training.jsonl", "episodes.jsonl"):
            rewind_log(output / name, placements)
        with Collector(lanes) as collector, (
            output / "training.jsonl"
        ).open("a", encoding="utf-8") as log, (
            output / "episodes.jsonl"
        ).open("a", encoding="utf-8") as episodes:
            observations, masks = map(np.stack, zip(*(lane.state() for lane in lanes)))

            def save():
                counters["elapsed_s"] = prior_time + perf_counter() - loop_start
                milestone = placements in milestones
                if milestone:
                    atomic_save(models / f"{placements:07}.pt", {
                        "metadata": metadata, "placements": placements, "online": learner.online.state_dict(),
                    })
                path = recovery / (f"{placements:07}.pt" if milestone else "rolling.pt")
                atomic_save(path, make_checkpoint(learner, collector, counters, metadata))
                atomic_json(pointer, {"placements": placements, "checkpoint": path.relative_to(output).as_posix()})

            if checkpoints and not pointer.exists():
                save()
            if on_checkpoint is not None and placements in milestones:
                on_checkpoint(placements)
            while placements < goal:
                boundary = min(goal, *(m for m in milestones | {goal} if m > placements),
                               (placements // interval + 1) * interval)
                count = min(workers, boundary - placements)
                actions = learner.actions(observations[:count], masks[:count], placements)
                results = collector.step(actions.tolist())
                after, next_masks, rewards, terminated, live, live_masks, stats = zip(*results)
                observations_next = np.stack(after)
                mask_next = np.stack(next_masks)
                terminal = np.asarray(terminated)
                truncation = (~terminal) if placements + count == config["pieces"] else np.zeros(count, bool)
                stats_array = np.asarray(stats, dtype=np.int64)
                for done_index in np.flatnonzero(terminal):
                    end = stats[done_index]
                    episodes.write(json.dumps({
                        "placements": placements + int(done_index) + 1, "score": end[-3],
                        "lines": end[-2], "pieces": end[-1], "lines_per_100": 100 * end[-2] / end[-1],
                    }) + "\n")
                rewarded = np.flatnonzero(np.asarray(rewards))
                if len(rewarded) and counters["first_clear"] is None:
                    counters["first_clear"] = placements + int(rewarded[0]) + 1
                counters["rewarded"] += len(rewarded)
                window = counters["window_stats"]
                window[0] += len(rewarded)
                for index, value in enumerate(np.bincount(stats_array[:, 0], minlength=5)[1:], 1):
                    window[index] += int(value)
                window[5:9] = [int(a + b) for a, b in zip(
                    window[5:9], (*stats_array[:, 1:4].sum(axis=0), (actions >= 40).sum())
                )]
                for i, value in enumerate(np.bincount(stats_array[:, 4], minlength=10), 9):
                    window[i] += int(value)
                window[19] += count

                begin = 0
                for start in range(count):
                    # Insert in groups bounded by update ticks so sampling never sees a future transition.
                    tick = placements + start + 1
                    if start + 1 < count and tick % config["train_frequency"]:
                        continue
                    segment = slice(begin, start + 1)
                    learner.replay.append(
                        board=observations[segment], next_board=observations_next[segment],
                        mask=mask_next[segment], action=actions[segment], reward=np.asarray(rewards)[segment],
                        terminated=terminal[segment], truncated=truncation[segment],
                    )
                    begin = start + 1
                    if tick > config["learning_starts"] and tick % config["train_frequency"] == 0:
                        learner.update()
                    if tick % config["target_interval"] == 0:
                        learner.target.load_state_dict(learner.online.state_dict())
                observations[:count], masks[:count] = np.stack(live), np.stack(live_masks)
                placements += count
                counters["placements"] = placements
                if placements == boundary:
                    delta = learner.updates - counters["last_logged_updates"]
                    sample = learner.metrics(delta)
                    elapsed = perf_counter() - window_start
                    event = {
                        "placements": placements, "elapsed_s": prior_time + perf_counter() - loop_start,
                        "pieces_per_s": (placements - window_placements) / elapsed,
                        "updates": learner.updates, "epsilon": learner.epsilon(placements),
                        "buffer_count": learner.replay.count, "buffer_nonzero": learner.replay.nonzero,
                        "first_clear": counters["first_clear"], "reward_rate": counters["rewarded"] / placements,
                        "interval_reward_rate": window[0] / window[19], "clears": window[1:5],
                        "height": window[5] / window[19], "holes": window[6] / window[19],
                        "bumpiness": window[7] / window[19], "hold_rate": window[8] / window[19],
                        "columns": window[9:19], **sample,
                    }
                    log.write(json.dumps(event, allow_nan=False) + "\n")
                    log.flush()
                    episodes.flush()
                    counters["last_logged_updates"] = learner.updates
                    counters["window_stats"] = [0] * 20
                    if placements % (10 * interval) == 0 or placements == goal:
                        print(condition, json.dumps(event, allow_nan=False), flush=True)
                    if checkpoints and (placements in milestones or placements == goal
                                        or placements % config["recovery_interval"] == 0):
                        save()
                    if on_checkpoint is not None and placements in milestones:
                        on_checkpoint(placements)
                    window_start, window_placements = perf_counter(), placements
        elapsed = prior_time + perf_counter() - loop_start
        result = {
            **counters, "elapsed_s": elapsed, "updates": learner.updates,
            "epsilon": learner.epsilon(placements), "buffer_count": learner.replay.count,
            "buffer_nonzero": learner.replay.nonzero, "pieces_per_s": placements / elapsed,
            "parameters": sum(p.numel() for p in learner.online.parameters()),
            "peak_torch_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "metadata": metadata,
        }
        if placements == config["pieces"]:
            atomic_json(output / "done.json", result)
        return result
