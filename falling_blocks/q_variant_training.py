"""Phase 2 research variants with safe continuation and versioned recovery."""

import json
import pickle
from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch

from .env import FallingBlocks, Settings
from .q_collection import Collector
from .q_equivalence import ResearchLane
from .q_learning import Learner
from .q_priority import PriorityLearner
from .q_training import atomic_json, atomic_save, exclusive, make_checkpoint, rewind_log, seeds_for
from .replay import Recorder, verify, versions


def check_extension(old, new):
    allowed = {"pieces", "checkpoints"}
    before, after = old["config"], new["config"]
    if ({k: v for k, v in old.items() if k != "config"} !=
            {k: v for k, v in new.items() if k != "config"}
            or {k: v for k, v in before.items() if k not in allowed} !=
            {k: v for k, v in after.items() if k not in allowed}):
        raise ValueError("Continuation allows only budget and checkpoint changes")
    point = before["pieces"]
    if point >= after["pieces"] or point not in after["checkpoints"] or point % old["workers"]:
        raise ValueError("Continuation requires the original aligned terminal milestone")
    if after["pieces"] not in after["checkpoints"] or any(p < point for p in after["checkpoints"]):
        raise ValueError("Invalid extended checkpoint schedule")


def extend_replay(state, old, new):
    check_extension(old, new)
    before = old["config"]
    point = before["pieces"]
    expected = max(0, point // before["train_frequency"] -
                   before["learning_starts"] // before["train_frequency"])
    if state["counters"]["placements"] != point or state["updates"] != expected:
        raise ValueError("Source checkpoint is not fully trained to the original budget")
    replay = state["replay"]
    storage = replay["storage"]
    # The original terminal collection does not reset surviving lanes. Only the
    # replay's experiment-boundary truncation bits need to be removed.
    count = min(old["workers"], before["capacity"], before["log_interval"],
                point % before["log_interval"] or before["log_interval"])
    tail = (np.arange(-count, 0) + replay["cursor"]) % before["capacity"]
    if "afterstate" in before:
        from .after_learning import DeltaReplay
        from .afterstate import AfterLane, WIDTH
        if (count != old["workers"] or len(state["lanes"]) != count
                or replay["cursor"] != point % before["capacity"]
                or storage.shape != (min(point, before["capacity"]), DeltaReplay.WIDTH)
                or replay["count"] != len(storage)
                or int(storage[:, -1].sum()) != int(storage[tail, -1].sum())):
            raise ValueError("Unexpected afterstate ring at extension boundary")
        for lane, row in zip(state["lanes"], storage[tail]):
            if not isinstance(lane, AfterLane) or not torch.equal(
                    torch.from_numpy(lane.observation), torch.from_numpy(lane.packed[:222])):
                raise ValueError("Incomplete afterstate lane")
            if not row[-2] and not torch.equal(row[:WIDTH], torch.from_numpy(lane.packed)):
                raise ValueError("Live lane differs from replay successor")
    if not torch.equal(storage[tail, -1].bool(), ~storage[tail, -2].bool()):
        raise ValueError("Original budget truncation markers do not match live successors")
    storage[tail, -1] = 0


def recovery_metadata_matches(previous, current, allow_collector_change):
    if allow_collector_change and previous.get("model") and current.get("model"):
        return ({key: value for key, value in previous.items() if key != "collector_processes"} ==
                {key: value for key, value in current.items() if key != "collector_processes"})
    return previous == current


def restore(state, learner, metadata, extend=False, allow_collector_change=False):
    if extend:
        extend_replay(state, state["metadata"], metadata)
    elif not recovery_metadata_matches(state["metadata"], metadata, allow_collector_change):
        raise ValueError("Recovery metadata differs")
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
    return [ResearchLane.upgrade(lane) for lane in state["lanes"]], state["counters"]


def load_recovery(directory):
    paths = sorted(directory.glob("*.pt"), key=lambda p: int(p.stem.removeprefix("r-")), reverse=True)
    attempts = []
    for path in paths:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            attempts.append(f"{path.name}: {error}")
    if attempts:
        raise RuntimeError(f"No readable recovery file: {'; '.join(attempts)}")
    return None


def persist(learner, collector, state, metadata, output, milestones, retain_history):
    placements = state["placements"]
    if placements in milestones:
        atomic_save(output / "models" / f"{placements:07}.pt", {
            "metadata": metadata, "placements": placements, "online": learner.online.state_dict(),
        })
    keep = placements == metadata["config"]["pieces"] or retain_history and placements in milestones
    directory = output / "recovery"
    file = directory / f"{'' if keep else 'r-'}{placements:07}.pt"
    atomic_save(file, make_checkpoint(learner, collector, state, metadata))
    atomic_json(output / "progress.json", {"placements": placements, "checkpoint": file.relative_to(output).as_posix()})
    for stale in sorted(directory.glob("r-*.pt"), reverse=True)[2:]:
        stale.unlink()


def learn_batch(learner, state, count, observations, masks, collector, config, episodes, journal=None):
    placements = state["placements"]
    actions = learner.actions(observations[:count], masks[:count], placements)
    after, after_mask, reward, terminal, live, masks_live, stats, events = zip(*collector.step(actions.tolist()))
    after, after_mask = np.stack(after), np.stack(after_mask)
    reward, terminal = np.asarray(reward), np.asarray(terminal)
    truncation = (~terminal) if placements + count == config["pieces"] else np.zeros(count, bool)
    window = state["window_stats"]
    stats_array = np.asarray(stats)
    if "afterstate" in config:
        learner.generation_s += stats_array[:, -1].sum()
        stats_array = stats_array[:, :-1].astype(int)
    if journal is not None:
        training_reward = journal.append(stats_array, reward, terminal, truncation)
    for i in np.flatnonzero(terminal):
        score, lines, pieces = map(int, stats_array[i, -3:])
        episodes.write(json.dumps({"placements": placements + int(i) + 1, "score": score,
                                   "lines": lines, "pieces": pieces, "lines_per_100": 100 * lines / pieces}) + "\n")
    for i, lane_events in enumerate(events):
        for label, seed, trace, cleared in lane_events:
            state["events"].setdefault(label, (placements + i + 1, seed, trace, int(cleared)))
    positives = np.flatnonzero(reward)
    if len(positives) and state["first_clear"] is None:
        state["first_clear"] = placements + int(positives[0]) + 1
    state["rewarded"] += len(positives)
    window[0] += len(positives)
    for i, value in enumerate(np.bincount(stats_array[:, 0], minlength=5)[1:], 1):
        window[i] += int(value)
    for i, value in enumerate((*stats_array[:, 1:4].sum(axis=0), (actions >= 40).sum()), 5):
        window[i] += int(value)
    for i, value in enumerate(np.bincount(stats_array[:, 4], minlength=10), 9):
        window[i] += int(value)
    window[19] += count
    begin = 0
    for end in range(1, count + 1):
        tick = placements + end
        update = tick % config["train_frequency"] == 0
        if end < count and not update:
            continue
        segment = slice(begin, end)
        learner.replay.append(board=observations[segment], next_board=after[segment],
                              mask=after_mask[segment], action=actions[segment], reward=reward[segment],
                              terminated=terminal[segment], truncated=truncation[segment],
                              **({"lane_offset": begin} if config.get("after_td") in ("B", "C", "D") else {}),
                              **({"cuts": learner.cuts[segment]} if "cut" in config else {}),
                              **({"training_reward": training_reward[segment]} if journal is not None else {}))
        begin = end
        if update and tick > config["learning_starts"]:
            if isinstance(learner, PriorityLearner):
                learner.update(tick)
            else:
                learner.update()
        if tick % config["target_interval"] == 0:
            learner.target.load_state_dict(learner.online.state_dict())
    observations[:count], masks[:count] = np.stack(live), np.stack(masks_live)
    state["placements"] += count


def export_events(events, output):
    destination = output / "events"
    destination.mkdir(exist_ok=True)
    rows = {}
    for label, (tick, seed, actions, cleared) in events.items():
        path = destination / f"{label}.jsonl"
        if not path.exists():
            env = FallingBlocks(Settings("B"))
            observation, info = env.reset(seed=int(seed))
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                recorder = Recorder(stream, env, observation, info, {"event": label, "training_placements": tick})
                total = 0
                for action in actions:
                    result = env.step(int(action))
                    recorder.step(action, result)
                    info = result[4]
                    count = info["lines"] - total
                    total = info["lines"]
                if not actions or count != cleared:
                    raise ValueError("Historical event replay does not match its line clear")
                recorder.finish(info["end_reason"] or "user_quit", info["steps"])
            with temporary.open(encoding="utf-8") as stream:
                verify(stream)
            temporary.replace(path)
        rows[label] = {"placements": tick, "environment_seed": int(seed), "lines": cleared,
                       "replay": path.relative_to(output).as_posix()}
    return rows


def training_metadata(config, workers, inference, seed_range, device):
    metadata = {"config": config, "condition": "DQN-C", "workers": workers, "inference": inference,
                "seed_range": list(seed_range), "environment": versions(), "torch": str(torch.__version__),
                "device": str(device)}
    if "afterstate" in config:
        metadata["condition"] = "AS-" + config["afterstate"]
    if "model" in config:
        metadata["model"] = config["model"]
        if device.type == "cuda" and config["model"]["architecture"] == "cnn":
            metadata["deterministic_convolutions"] = True
            metadata["cudnn_enabled"] = True
    return metadata


def train(config, output, workers, inference, seed_range, *, source=None, device_name="cuda", until=None,
          on_checkpoint=None, retain_full_milestones=None, collector_processes=True, allow_collector_change=False):
    device = torch.device(device_name)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if device.type == "cuda" else "highest")
    metadata = training_metadata(config, workers, inference, seed_range, device)
    if not collector_processes:
        metadata["collector_processes"] = False
    goal = config["pieces"] if until is None else min(until, config["pieces"])
    with exclusive(output), ExitStack() as stack:
        if metadata.get("deterministic_convolutions"):
            stack.enter_context(torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True))
        done = output / "done.json"
        if done.exists():
            result = json.loads(done.read_text(encoding="utf-8"))
            if not recovery_metadata_matches(result["metadata"], metadata, allow_collector_change):
                raise ValueError("Completed experiment uses different settings")
            return result
        for name in ("models", "recovery"):
            (output / name).mkdir(exist_ok=True)
        state = load_recovery(output / "recovery")
        network, exploration, sampling, lanes_seed = seeds_for(config, "DQN-C", workers)
        cls = PriorityLearner if "per" in config else Learner
        lane_type = ResearchLane
        if "afterstate" in config:
            from .after_learning import ValueLearner
            from .afterstate import AfterLane
            cls, lane_type = ValueLearner, AfterLane
            if "after_td" in config:
                from .after_td import TDLearner
                if source is not None or workers != config["td_lanes"] or config["pieces"] % workers:
                    raise ValueError("TD runs require aligned independent lanes and no extension")
                cls = TDLearner
                if "cut" in config:
                    from .after_cut import CutLearner
                    cls = CutLearner
        learner = cls(config, "DQN", config["conditions"]["DQN-C"][1], device, inference,
                      (network, exploration, sampling))
        fresh = state is None
        if state is not None:
            lanes, counters = restore(state, learner, metadata, allow_collector_change=allow_collector_change)
        elif source is not None:
            state = torch.load(source, map_location="cpu", weights_only=False)
            lanes, counters = restore(state, learner, metadata, extend=True)
            counters["start_placements"] = counters["placements"]
            counters["inherited_elapsed_s"] = counters["elapsed_s"]
            if "reward_experiment" in config:
                counters["journal_start"] = counters["placements"]
                counters["diagnostic_start"] = counters["diagnostic_batches"]
        else:
            lanes = [lane_type(seed, seed_range, config.get("deduplicate", False)) for seed in lanes_seed]
            counters = {"placements": 0, "first_clear": None, "rewarded": 0, "elapsed_s": 0.,
                        "last_logged_updates": 0, "window_stats": [0] * 20}
        del state
        counters.setdefault("events", {})
        start = counters.setdefault("start_placements", 0)
        inherited = counters.setdefault("inherited_elapsed_s", 0.)
        keep_full = not start if retain_full_milestones is None else retain_full_milestones
        if counters["placements"] > goal:
            raise ValueError("Requested stop precedes recovery state")
        milestones = set(config["checkpoints"])
        interval = config["log_interval"]
        for name in ("training.jsonl", "episodes.jsonl"):
            rewind_log(output / name, counters["placements"])
        collector = stack.enter_context(Collector(lanes, use_processes=collector_processes))
        log = stack.enter_context((output / "training.jsonl").open("a", encoding="utf-8"))
        episodes = stack.enter_context((output / "episodes.jsonl").open("a", encoding="utf-8"))
        journal = None
        if "reward_experiment" in config:
            from .q_rewards import Journal
            journal = Journal(stack, output, counters, config, workers)
            if "cut" in config:
                learner.open_journal(stack, output, counters["placements"])
                if counters["placements"]:
                    learner.cut_rng.bit_generator.state = counters["cut_rng"]
        observations, masks = map(np.stack, zip(*(lane.state() for lane in lanes)))
        initial_time = counters["elapsed_s"]
        started = previous = perf_counter()
        previous_placements = placements = counters["placements"]
        pause = output / "pause.request"
        if fresh:
            persist(learner, collector, counters, metadata, output, milestones, keep_full)
        if on_checkpoint is not None and placements in milestones:
            on_checkpoint(placements)
        while placements < goal:
            boundary = min(goal, (placements // interval + 1) * interval,
                           min(p for p in milestones | {goal} if p > placements))
            count = min(workers, boundary - placements)
            learn_batch(learner, counters, count, observations, masks, collector, config, episodes, journal)
            placements = counters["placements"]
            if placements != boundary:
                continue
            length = placements - previous_placements
            now = perf_counter()
            counters["elapsed_s"] = initial_time + now - started
            updates = learner.updates
            metrics = learner.metrics(updates - counters["last_logged_updates"])
            window = counters["window_stats"]
            record = {
                "placements": placements, "elapsed_s": counters["elapsed_s"], "updates": updates,
                "pieces_per_s": length / max(now - previous, 1e-9),
                "epsilon": learner.epsilon(placements), "buffer_count": learner.replay.count,
                "buffer_nonzero": learner.replay.nonzero, "first_clear": counters["first_clear"],
                "reward_rate": counters["rewarded"] / placements, "interval_reward_rate": window[0] / window[19],
                "clears": window[1:5], "columns": window[9:19], "height": window[5] / window[19],
                "holes": window[6] / window[19], "bumpiness": window[7] / window[19],
                "hold_rate": window[8] / window[19], **metrics,
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            episodes.flush()
            if journal is not None:
                journal.flush(learner, updates - counters["last_logged_updates"])
                if "cut" in config:
                    learner.flush_journal()
                    counters["cut_rng"] = learner.cut_rng.bit_generator.state
            counters["last_logged_updates"] = updates
            counters["window_stats"] = [0] * 20
            stop = pause.exists()
            if placements in milestones or placements == goal or placements % config["recovery_interval"] == 0 or stop:
                persist(learner, collector, counters, metadata, output, milestones, keep_full)
            if stop and placements < goal:
                pause.unlink(missing_ok=True)
                return {"paused": True, "placements": placements}
            if on_checkpoint is not None and placements in milestones:
                on_checkpoint(placements)
            if placements % 100_000 == 0 or placements == goal:
                print(json.dumps(record, allow_nan=False), flush=True)
            previous_placements, previous = placements, perf_counter()
        elapsed = initial_time + perf_counter() - started
        result = {
            **{key: value for key, value in counters.items() if key != "events"},
            "elapsed_s": elapsed, "new_elapsed_s": elapsed - inherited, "updates": learner.updates,
            "epsilon": learner.epsilon(placements), "buffer_count": learner.replay.count,
            "buffer_nonzero": learner.replay.nonzero,
            "pieces_per_s": (placements - start) / max(elapsed - inherited, 1e-9),
            "peak_torch_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "metadata": metadata,
        }
        if placements == config["pieces"]:
            if hasattr(learner.replay, "audit"):
                result["flush"] = learner.replay.audit(placements)
            result["events"] = export_events(counters["events"], output)
            atomic_json(done, result)
        return result
