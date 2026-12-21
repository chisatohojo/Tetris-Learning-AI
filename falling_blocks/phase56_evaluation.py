"""Validation, original-score S/L panels, and reconstructible decision records."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from .phase56 import OUTPUT, location, load, save

import numpy as np
import torch

from .after_learning import value_network, reward_spec
from .q_rewards import line_lut
from .afterstate import options, best
from .atomic import replace as publish
from .evaluation import jobs_for, run_episode
from .evolution_evaluation import panel, replay
from .experiment import write_csv, representatives
from .phase54_evaluation import check_panel, select, count_actions
from .phase5_evaluation import play
from .q_analysis import score_summary
from .q_training import exclusive
from .replay import verify

TRACE = np.dtype([("count", "u1"), ("max_score", "u1"), ("reward", "<f4"),
                  ("future", "<f4"), ("advantage", "<f4"), ("generation_us", "<f4"),
                  ("inference_us", "<f4")])


class Policy:
    def __init__(self, file=None):
        self.trace = None
        self.net = None
        self.alpha = 0
        self.lut = None
        if file is not None:
            model = torch.load(file, map_location="cpu", weights_only=True)
            config = model["metadata"]["config"]
            factor = config["afterstate"]
            self.extended = factor in ("C", "D")
            self.alpha = reward_spec(factor)["alpha"]
            if "line_rewards" in config:
                self.lut = line_lut(config["line_rewards"])
            self.net = value_network(config).eval()
            self.net.load_state_dict(model["online"])

    @torch.inference_mode()
    def score(self, c):
        r = self.lut[c.score] if self.lut is not None else c.score.astype(np.float32) + self.alpha
        v = np.zeros(len(r), np.float32)
        if self.net is not None:
            v = self.net(torch.from_numpy(c.inputs(self.extended))).numpy()
        future = .995 * np.where(c.terminal, 0., v)
        q = r + future
        if not np.isfinite(q).all():
            raise FloatingPointError("Non-finite afterstate estimate")
        return r, v, future, q

    def __call__(self, obs, mask, rng):
        start = perf_counter()
        c = options(obs, mask)
        mid = perf_counter()
        r, _, future, q = self.score(c)
        end = perf_counter()
        action = (best(c.actions, q) if self.net is not None else
                  int(rng.choice(c.actions[q == q.max()])))
        if self.trace is not None:
            i = c.actions.searchsorted(action)
            # Relative future contribution vs the best continuation among max-score moves.
            self.trace.append((len(q), c.score.max(), r[i], future[i], future[i]-future[r == r.max()].max(),
                               (mid-start)*1e6, (end-mid)*1e6))
        return action


def formal(folder, policy, key, split, protocol):
    dest = OUTPUT / "panels" / key
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"{split}.json"
    limits = protocol["conditions"][split]
    jobs = panel(split, key, 20000, limits["episodes"], limits["piece_limit"])
    if policy.net is None:
        jobs = [replace(job, policy=key) for job in jobs_for(protocol, split, "H-B1")]
    if path.exists():
        rows = load(path)["rows"]
    else:
        rows, locks, counts, traces = [], [], [], []
        for job in jobs:
            policy.trace = []
            row, game, _ = play(job, policy)
            trace = np.array(policy.trace, TRACE)
            policy.trace = None
            np.testing.assert_array_equal(10*game[:, 2]**2 + policy.alpha, trace["reward"])
            counts.append(count_actions(game, trace["max_score"] > 0))
            rows.append(row)
            locks.append(game)
            traces.append(trace)
        check_panel(rows, 20000, len(jobs))
        if any(r["score"] != sum(10*i*i*r[f"clears_{i}"] for i in range(1, 5)) for r in rows):
            raise ValueError("Score accounting error")
        frames = np.concatenate(locks)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, boards=frames, actions=frames[:, 0], decisions=np.concatenate(traces))
        publish(tmp, path.with_suffix(".npz"))
        save(path, dict(archive=False, rows=rows, counts=counts))
    videos = []
    if split == "S":
        for role, i in dict(common=0, **representatives(rows)).items():
            name = f"replays/{key}-S-{role}.jsonl"
            replay(folder / name, jobs[i], policy, rows[i])
            videos.append(dict(seed=jobs[i].seed, file=name))
    return videos


def evaluate(manifest, factor, seed):
    torch.set_num_threads(1)
    parent = location(OUTPUT, factor, seed)
    folder = parent / "evaluation"
    control = factor == "immediate"
    with exclusive(folder):
        def paused():
            if (parent / "pause.request").exists():
                return dict(paused=True, placements=len(list(folder.glob("validation-*.json"))))
        if control:
            choice = dict(control=0)
        else:
            done = load(parent / "done.json")
            config = done["metadata"]["config"]
            if (done["updates"] != 247500 or done["placements"] != 1000000 or config["seed"] != seed
                    or config["afterstate"] != factor or config["reward_experiment"] != reward_spec(factor)
                    or config["checkpoints"] != manifest["base"]["checkpoints"]):
                raise ValueError("Wrong training recipe or budget")
            scores = []
            for step in config["checkpoints"]:
                if signal := paused():
                    return signal
                path = folder / f"validation-{step:07}.json"
                if not path.exists():
                    policy = Policy(parent / f"models/{step:07}.pt")
                    games = [run_episode(j, policy)[0] for j in panel("validation", str(step), 10000, 100, 1000)]
                    save(path, games)
                games = load(path)
                check_panel(games, 10000, 100)
                scores.append(dict(placements=step, **score_summary(games)))
            write_csv(folder / "validation.csv", scores)
            choice = select(scores)
        frozen = folder / "choice.json"
        if frozen.exists() and load(frozen) != choice:
            raise ValueError("Changed ranking")
        save(frozen, choice)
        videos = []
        for step in sorted(set(choice.values()) | (set() if control else {0, 500000})):
            key = f"{factor}-{seed}-{step}"
            policy = Policy(None if control else parent / f"models/{step:07}.pt")
            if step in choice.values():
                for split in "SL":
                    if signal := paused():
                        return signal
                    clips = formal(folder, policy, key, split, manifest["protocol"])
                    videos.extend(dict(step=step, **v) for v in clips)
            if not control:
                name = f"replays/{key}-growth.jsonl"
                expected = load(folder / f"validation-{step:07}.json")[0]
                replay(folder / name, panel("validation", key, 10000, 1, 1000)[0], policy, expected)
                videos.append(dict(step=step, seed=10000, file=name))
        result = dict(choice=choice, videos=videos)
        save(folder / "done.json", result)
        return result


def explain(path, step):
    """Recompute a one-based decision from an indexed video and its checkpoint."""
    with path.open(encoding="utf-8") as stream:
        verify(stream)
        stream.seek(0)
        rows = list(map(json.loads, stream))
    if not 1 <= step < len(rows)-1:
        raise IndexError("Decision outside replay")
    factor, _, point = path.stem.split("-")[:3]
    file = path.parents[2] / f"models/{int(point):07}.pt"
    policy = Policy(None if factor == "immediate" else file)
    state = rows[step-1]
    obs = {k: np.asarray(v, dtype=np.uint8) for k, v in state["observation"].items()}
    c = options(obs, np.asarray(state["info"]["action_mask"]))
    r, v, future, q = policy.score(c)
    action = rows[step]["action"]
    event = rows[0]["experiment"].get("intervention", {})
    forced = event.get("branch") == "B" and event.get("step") == step
    if forced:
        immediate = np.flatnonzero(r == r.max())
        expected = c.actions[immediate[future[immediate].argmax()]]
        if expected != action:
            raise ValueError("Forced action mismatch")
    elif policy.net is not None and best(c.actions, q) != action:
        raise ValueError("Reconstructed action mismatch")
    ranking = []
    for rank, i in enumerate(np.lexsort((c.actions, -q)), 1):
        ranking.append(dict(rank=rank, action=int(c.actions[i]), selected=bool(c.actions[i] == action),
                            locked=c.locked[i].tolist(), board=c.boards[i].tolist(), lines=int(c.lines[i]),
                            terminal=bool(c.terminal[i]), score=int(c.score[i]), reward=float(r[i]),
                            prediction=float(v[i]), discounted_future=float(future[i]), q=float(q[i]),
                            auxiliary=c.aux[int(c.actions[i] >= 40)].tolist()))
    return dict(step=step, observation=state["observation"], action=action, forced=forced, ranking=ranking)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("step", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(explain(args.replay, args.step), allow_nan=False))
