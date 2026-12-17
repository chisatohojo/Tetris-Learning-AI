"""Lightweight, budgeted training episodes and replay export."""

from dataclasses import dataclass, field

import numpy as np

from .atomic import replace
from .env import FallingBlocks, Settings
from .evolution_policy import actor
from .q_collection import encode
from .q_equivalence import representative_mask
from .replay import Recorder, verify

EVENTS = {"first_clear": 1, "first_multi_clear": 2}


@dataclass
class Game:
    seed: int
    cap: int
    wanted: tuple
    env: FallingBlocks = field(init=False)
    observation: dict = field(init=False)
    info: dict = field(init=False)
    trace: bytearray = field(default_factory=bytearray)
    events: dict = field(default_factory=dict)
    done: bool = False

    def __post_init__(self):
        self.env = FallingBlocks(Settings("B"))
        self.observation, self.info = self.env.reset(seed=self.seed)

    def step(self, action):
        if len(self.events) < len(self.wanted):
            self.trace.append(action)
        self.observation, _, terminated, truncated, self.info = self.env.step(action)
        self.done = terminated or truncated or self.info["placed"] >= self.cap
        for label in self.wanted:
            if label not in self.events and self.info["lines_cleared"] >= EVENTS[label]:
                self.events[label] = (self.seed, bytes(self.trace), int(self.info["lines_cleared"]))

    def result(self, boundary=False):
        return (self.info["score"], self.info["lines"], self.info["placed"], self.events, boundary)


def evaluate(task):
    model, seeds, cap, budget, wanted = task
    games = []
    for seed in seeds:
        if budget <= 0:
            break
        game = Game(seed, min(cap, budget), wanted)
        while not game.done:
            game.step(actor(model, game.observation, game.info["action_mask"]))
        boundary = game.cap < cap and game.info["placed"] == game.cap and game.info["end_reason"] is None
        games.append(game.result(boundary))
        budget -= game.info["placed"]
    return games


def evaluate_cuda(tasks):
    """Batched GA inference with CPU game states, restricted to fully budgeted tasks."""
    import torch

    if not tasks:
        return []
    games = [[Game(seed, cap, wanted) for seed in seeds] for _, seeds, cap, _, wanted in tasks]
    if any(budget < cap * len(seeds) for _, seeds, cap, budget, _ in tasks):
        raise ValueError("Budget boundary must use the sequential evaluator")
    layers = [(torch.from_numpy(np.stack([task[0].layers[i][0] for task in tasks])).cuda(),
               torch.from_numpy(np.stack([task[0].layers[i][1] for task in tasks])).cuda()[:, None, :])
              for i in range(len(tasks[0][0].layers))]
    slots = [game for group in games for game in group]
    batch = len(games[0])
    observation = np.zeros((len(games), batch, 222), dtype=np.float32)
    with torch.inference_mode():
        active = list(enumerate(slots))
        while active:
            masks = []
            for i, game in active:
                observation[i // batch, i % batch] = encode(game.observation) / 8.
                masks.append(representative_mask(game.observation, game.info["action_mask"]))
            scores = torch.from_numpy(observation).cuda()
            for i, (weight, bias) in enumerate(layers):
                scores = torch.bmm(scores, weight.transpose(1, 2)) + bias
                if i + 1 < len(layers):
                    scores.relu_()
            raw = scores.cpu().numpy().reshape(-1, 80)
            for (index, game), mask in zip(active, masks):
                game.step(int(np.where(mask, raw[index], -np.inf).argmax()))
            active = [(i, game) for i, game in active if not game.done]
    return [[game.result() for game in group] for group in games]


def event_replay(folder, label, event, meta):
    seed, actions, cleared = event
    path = folder / "events" / f"{label}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    env = FallingBlocks(Settings("B"))
    observation, info = env.reset(seed=seed)
    with temporary.open("w", encoding="utf-8") as stream:
        recorder = Recorder(stream, env, observation, info, meta)
        for action in actions:
            result = env.step(action)
            recorder.step(action, result)
            info = result[4]
        if info["lines_cleared"] != cleared:
            raise ValueError("Training event does not match the replay")
        recorder.finish(info["end_reason"] or "user_quit", info["steps"])
    with temporary.open(encoding="utf-8") as stream:
        verify(stream)
    replace(temporary, path)
    return path.relative_to(folder).as_posix()
