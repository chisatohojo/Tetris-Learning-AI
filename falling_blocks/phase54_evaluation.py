"""Two preregistered validation rankings and score-only benchmark play."""

from time import perf_counter

import numpy as np

from .atomic import replace
from .baselines import simulate
from .evolution_evaluation import panel, replay
from .experiment import write_csv
from .phase21 import load, save
from .phase54 import A, OUTPUT, PREVIOUS, baseline_folder, config_for, location
from .phase5 import OUT as PHASE5
from .phase5_actions import inspect_game
from .phase5_evaluation import play


def source(factor, seed):
    return baseline_folder(PREVIOUS, seed) if factor == A else location(OUTPUT, factor, seed)


def select(rows):
    def best(first, second):
        return max(rows, key=lambda r: (r[first], r[second], r["score"], -r["placements"]))["placements"]
    return dict(million=1000000, clearance=best("lines", "pieces"), survival=best("pieces", "lines"))


def check_panel(rows, first, count):
    if first not in (10000, 20000) or [r["seed"] for r in rows] != list(range(first, first+count)):
        raise ValueError("Unexpected or incomplete evaluation seeds")


def key_for(factor, seed, point):
    return f"DQN-dedup-{seed}-{point}" if factor == A else f"{factor}-{seed}-{point}"


def panel_root(key, split):
    if key.startswith("DQN-dedup-") and (PHASE5 / "panels" / key / f"{split}.json").exists():
        return PHASE5
    return OUTPUT


class Opportunity:
    def __init__(self, policy):
        self.policy = policy
        self.possible = []
        self.seconds = 0.

    def __call__(self, obs, mask, rng):
        start = perf_counter()
        action = self.policy(obs, mask, rng)
        self.seconds += perf_counter() - start
        self.possible.append(simulate(obs, np.flatnonzero(mask)).lines.max() > 0)
        return action


def count_actions(frames, available):
    clear = frames[:, 2] > 0
    previous = np.r_[False, np.maximum.accumulate(clear)[:-1]]
    if np.any(clear & ~available):
        raise ValueError("Impossible observed clear")
    return [len(clear), int(available.sum()), int(clear.sum()),
            int(previous.sum()), int(available[previous].sum()), int(clear[previous].sum())]


def formal(folder, policy, key, split, protocol):
    dest = OUTPUT / "panels" / key
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"opportunities-{split}.json"
    if path.exists():
        return
    limits = protocol["conditions"][split]
    jobs = panel(split, key, 20000, limits["episodes"], limits["piece_limit"])
    root = panel_root(key, split)
    old = root / "panels" / key / f"{split}.json"
    counts = []
    if old.exists():
        rows = load(old)["rows"]
        with np.load(old.with_suffix(".npz")) as data:
            frames = data["boards"]
        offset = 0
        for r in rows:
            game = frames[offset:offset+r["pieces"]]
            available = np.array([v[1] for _, _, v in inspect_game(r["seed"], game)], bool)
            counts.append(count_actions(game, available))
            offset += len(game)
    else:
        rows, locks = [], []
        for job in jobs:
            tracker = Opportunity(policy)
            row, game, _ = play(job, tracker)
            row["policy_s"] = tracker.seconds
            counts.append(count_actions(game, np.array(tracker.possible, bool)))
            rows.append(row)
            locks.append(game)
        frames = np.concatenate(locks)
        tmp = dest / f"{split}.tmp"
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, boards=frames, actions=frames[:, 0])
        replace(tmp, dest / f"{split}.npz")
        save(old, dict(archive=False, rows=rows))
    check_panel(rows, 20000, len(jobs))
    if any(r["score"] != sum(10*i*i*r[f"clears_{i}"] for i in range(1, 5)) for r in rows):
        raise ValueError("Shaped reward leaked into benchmark score")
    # Comparable video on the first formal environment, checked against the panel.
    if split == "S":
        replay(folder / f"replays/{key}-S.jsonl", jobs[0], policy, rows[0])
    save(path, counts)


def evaluate(manifest, factor, seed):
    import torch
    from .q_study_evaluation import checkpoint, StudyPolicy
    from .q_training import exclusive
    from .q_analysis import score_summary
    from .evaluation import run_episode
    from .phase54_diagnostics import audit_training

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    parent = location(OUTPUT, factor, seed)
    folder = parent / "evaluation"
    original = source(factor, seed)
    done = load(original / "done.json")
    config = config_for(manifest, factor, seed)
    if factor == A:
        del config["reward_experiment"]
    if done["metadata"]["config"] != config or done["placements"] != 1000000 or done["updates"] != 247500:
        raise ValueError("Wrong training recipe or budget")
    with exclusive(folder):
        def paused():
            if (parent / "pause.request").exists():
                return dict(paused=True, placements=len(list(folder.glob("validation-*.json"))))
        if not (folder / "diagnostics.json").exists():
            audit_training(folder, original, factor, seed)
        rows = []
        for step in config["checkpoints"]:
            if signal := paused():
                return signal
            path = (original / "evaluation" if factor == A else folder) / f"validation-{step:07}.json"
            if path.exists():
                item = load(path)
                games = item["100"]["rows"] if factor == A else item
            else:
                if factor == A:
                    raise ValueError("Missing archived validation")
                policy = StudyPolicy(checkpoint(original, step))
                games = [run_episode(job, policy)[0] for job in panel("validation", str(step), 10000, 100, 1000)]
                save(path, games)
            check_panel(games, 10000, 100)
            rows.append(dict(placements=step, **score_summary(games)))
        write_csv(folder / "validation.csv", rows)
        choice = select(rows)
        lock = folder / "choice.json"
        if lock.exists() and load(lock) != choice:
            raise ValueError("Frozen ranking changed")
        save(lock, choice)
        videos = []
        for point in sorted({0, 500000, *choice.values()}):
            key = key_for(factor, seed, point)
            policy = StudyPolicy(checkpoint(original, point))
            if point in choice.values():
                for split in "SL":
                    if signal := paused():
                        return signal
                    formal(folder, policy, key, split, manifest["protocol"])
                videos.append(dict(step=point, seed=20000, file=f"replays/{key}-S.jsonl"))
            name = f"replays/{key}-growth.jsonl"
            validation = original / "evaluation" if factor == A else folder
            raw = load(validation / f"validation-{point:07}.json")
            expected = (raw["100"]["rows"] if factor == A else raw)[0]
            replay(folder / name, panel("validation", key, 10000, 1, 1000)[0], policy, expected)
            videos.append(dict(step=point, seed=10000, file=name))
        result = dict(choice=choice, videos=videos)
        save(folder / "done.json", result)
        return result
