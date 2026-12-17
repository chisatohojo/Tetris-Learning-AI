"""Phase 2 collection with independent Type B lanes and explicit final observations."""

from multiprocessing import get_context

import numpy as np

from .env import FallingBlocks, Settings, board_features

INPUTS = 222
ACTIONS = 80


def encode(observation):
    """Serialize only the published Type B fields used by the MLP."""
    return np.concatenate((
        observation["board"].ravel(), observation["current"].reshape(1),
        observation["next"], observation["hold"].ravel(),
        observation["can_hold"].reshape(1),
    ))


class Lane:
    def __init__(self, seed, allowed_range):
        self.rng = np.random.default_rng(seed)
        self.range = allowed_range
        self.env = FallingBlocks(Settings("B"))
        self.reset()

    def reset(self):
        observation, info = self.env.reset(seed=int(self.rng.integers(self.range[0], self.range[1] + 1)))
        self.observation = encode(observation)
        self.mask = info["action_mask"].astype(bool)

    def state(self):
        return self.observation, self.mask

    def step(self, action):
        if not 0 <= action < ACTIONS or not self.mask[action]:
            raise ValueError(f"Illegal policy action {action}")
        observation, reward, terminated, truncated, info = self.env.step(action)
        if info["placed_delta"] != 1 or truncated:
            raise RuntimeError("Unexpected transition from an uncapped Type B lane")
        after = encode(observation)
        after_mask = info["action_mask"].astype(bool)
        if not terminated and not after_mask.any():
            raise RuntimeError("Non-terminal Type B state has no legal action")
        features = board_features(observation["board"])
        stats = (info["lines_cleared"], features[-5], features[-3], features[-2],
                 self.env.engine.last_lock_column, info["score"], info["lines"], info["placed"])
        self.observation, self.mask = after, after_mask
        if terminated:
            self.reset()
        return after, after_mask, int(reward), terminated, self.observation, self.mask, stats


def worker(connection, lane):
    with connection:
        while True:
            command, value = connection.recv()
            if command == "close":
                return
            if command == "step":
                connection.send(lane.step(value))
            elif command == "snapshot":
                connection.send(lane)


class Collector:
    def __init__(self, lanes, use_processes=True):
        self.lanes = lanes
        self.use_processes = use_processes
        self.processes = []
        self.connections = []

    def __enter__(self):
        if self.use_processes and len(self.lanes) > 1:
            ctx = get_context("spawn")
            for lane in self.lanes:
                parent, child = ctx.Pipe()
                process = ctx.Process(target=worker, args=(child, lane), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        return self

    def step(self, actions):
        if not self.connections:
            return [self.lanes[i].step(action) for i, action in enumerate(actions)]
        connections = self.connections[:len(actions)]
        for connection, action in zip(connections, actions):
            connection.send(("step", action))
        return [connection.recv() for connection in connections]

    def snapshot(self):
        for connection in self.connections:
            connection.send(("snapshot", None))
        return [connection.recv() for connection in self.connections] if self.connections else self.lanes

    def __exit__(self, *_):
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            connection.close()
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
