"""Versioned, streaming JSONL episodes with deterministic state verification."""

import json
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter

from .env import ENV_VERSION, UPSTREAM_COMMIT, FallingBlocks, Settings

SCHEMA = 1


def versions():
    return {
        "adapter": ENV_VERSION,
        "upstream_sha": UPSTREAM_COMMIT,
        **{name: version(name) for name in ("tetris-gymnasium", "gymnasium", "numpy")},
    }


def snapshot(observation, info):
    return {
        "observation": {key: value.tolist() for key, value in observation.items()},
        "info": {key: value.tolist() if key == "action_mask" else value
                 for key, value in info.items()},
    }


class Recorder:
    def __init__(self, stream, env, observation, info, experiment):
        self.stream = stream
        self.start = perf_counter()
        self._write({
            "kind": "episode",
            "schema": SCHEMA,
            "versions": versions(),
            "seed": env.episode_seed,
            "settings": asdict(env.settings),
            "experiment": experiment,
            **snapshot(observation, info),
        })

    def _write(self, row):
        self.stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def step(self, action, result):
        observation, reward, terminated, truncated, info = result
        self._write({
            "kind": "transition",
            "action": int(action),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "elapsed_s": perf_counter() - self.start,
            **snapshot(observation, info),
        })

    def finish(self, reason, steps):
        self._write({
            "kind": "end", "reason": reason, "steps": steps,
            "elapsed_s": perf_counter() - self.start,
        })
        self.stream.flush()


def verify(stream, present=None):
    """Re-execute an episode and compare every observation and outcome."""
    rows = (json.loads(line) for line in stream)
    header = next(rows, {})
    if (header.get("kind") != "episode" or header.get("schema") != SCHEMA
            or header.get("versions") != versions()):
        raise ValueError("Unsupported replay schema or environment versions")
    env = FallingBlocks(Settings(**header["settings"]))
    experiment = header.get("experiment")
    evaluation = experiment.get("evaluation") if isinstance(experiment, dict) else None
    piece_limit = evaluation.get("piece_limit") if isinstance(evaluation, dict) else None
    if piece_limit is not None and (type(piece_limit) is not int or piece_limit < 1):
        raise ValueError("Invalid evaluation piece limit")
    observation, info = env.reset(seed=header["seed"])
    if any(header.get(key) != value for key, value in snapshot(observation, info).items()):
        raise ValueError("Replay diverged at reset")
    if present:
        present(observation, info)
    for row in rows:
        reason = info["end_reason"]
        if reason is None and info["placed"] == piece_limit:
            reason = "piece_limit"
        if row.get("kind") == "end":
            if row.get("steps") != info["steps"] or row.get("reason") != (reason or "user_quit"):
                raise ValueError("Replay footer does not match the episode")
            if next(rows, None) is not None:
                raise ValueError("Unexpected data after footer")
            return row
        if row.get("kind") != "transition" or reason is not None:
            raise ValueError("Unexpected replay transition")
        observation, reward, terminated, truncated, info = env.step(row["action"])
        expected = {
            **snapshot(observation, info), "reward": reward,
            "terminated": terminated, "truncated": truncated,
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Replay diverged at step {info['steps']}")
        if present:
            present(observation, info)
    raise ValueError("Replay ended without an episode footer")
