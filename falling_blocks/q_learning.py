"""Shared MLP, masked TD targets and compact replay for DQN and Double DQN."""

import numpy as np
import torch
from torch import nn

from .q_collection import ACTIONS, INPUTS
from .env import HEIGHT, WIDTH

BOARD = HEIGHT * WIDTH


def network_inputs(inputs, representation):
    if representation == "raw":
        return inputs.float() / 8
    if representation == "binary":
        board = inputs[..., :BOARD].ne(0).float()
        auxiliary = inputs[..., BOARD:].float() / 8
        return torch.cat((board, auxiliary), dim=-1)
    raise ValueError(f"Unknown board representation: {representation}")


class QNetwork(nn.Sequential):
    def __init__(self, representation="raw"):
        super().__init__(
            nn.Linear(INPUTS, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, ACTIONS),
        )
        self.representation = representation

    def forward(self, inputs):
        return super().forward(network_inputs(inputs, self.representation))


class SpatialQNetwork(nn.Module):
    def __init__(self, representation):
        super().__init__()
        self.representation = representation
        self.spatial = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(16, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(8 * BOARD + INPUTS - BOARD, 168), nn.ReLU(), nn.Linear(168, ACTIONS))

    def forward(self, inputs):
        prepared = network_inputs(inputs, self.representation)
        board = prepared[..., :BOARD].reshape(-1, 1, HEIGHT, WIDTH)
        features = self.spatial(board).flatten(1).reshape(*prepared.shape[:-1], 8 * BOARD)
        return self.head(torch.cat((features, prepared[..., BOARD:]), dim=-1))


def network_for(config):
    spec = config.get("model", {"architecture": "mlp", "board": "raw"})
    representation = spec["board"]
    if representation not in ("raw", "binary"):
        raise ValueError(f"Unknown board representation: {representation}")
    if spec["architecture"] == "mlp":
        return QNetwork(representation)
    if spec["architecture"] == "cnn":
        return SpatialQNetwork(representation)
    raise ValueError(f"Unknown network architecture: {spec['architecture']}")


def validate_scores(scores, mask):
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Greedy action requires a legal action in every row")
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError("Non-finite Q value")


def greedy(scores, mask, *, validate=True):
    if validate:
        validate_scores(scores, mask)
    return scores.masked_fill(~mask, -torch.inf).argmax(dim=1)


def td_target(rewards, terminated, next_mask, target_q, gamma, online_q=None, *, validate=True):
    if validate:
        if bool((~terminated & ~next_mask.any(dim=1)).any()):
            raise ValueError("Non-terminal successor has no legal action")
        if not bool(torch.isfinite(target_q).all() & torch.isfinite(rewards).all()):
            raise FloatingPointError("Non-finite TD input")
        if online_q is not None and not bool(torch.isfinite(online_q).all()):
            raise FloatingPointError("Non-finite online successor Q")
    if online_q is None:
        continuation = target_q.masked_fill(~next_mask, -torch.inf).amax(dim=1)
    else:
        action = greedy(online_q, next_mask, validate=False)
        continuation = target_q.gather(1, action[:, None]).squeeze(1)
    return rewards + gamma * torch.where(terminated, 0.0, continuation)


class Replay:
    WIDTH = 2 * INPUTS + ACTIONS + 4

    def __init__(self, capacity, device, *, float_rewards=False):
        self.capacity = capacity
        self.device = device
        self.count = self.cursor = self.nonzero = 0
        self.reward_occupied = np.zeros(capacity, dtype=bool)
        self.storage = torch.empty((capacity, self.WIDTH), dtype=torch.uint8, device=device)
        self.training_rewards = torch.empty(capacity, dtype=torch.float32, device=device) if float_rewards else None

    def append(self, **batch):
        size = len(batch["action"])
        if size < 1 or size > self.capacity:
            raise ValueError("Invalid replay insertion size")
        if np.any(~np.isin(batch["reward"], (0, 10, 40, 90, 160))):
            raise ValueError("Unexpected score reward")
        if np.any(np.asarray(batch["action"]) < 0) or np.any(np.asarray(batch["action"]) >= ACTIONS):
            raise ValueError("Action outside replay range")
        if np.any(~np.asarray(batch["terminated"]) & ~np.asarray(batch["mask"]).any(axis=1)):
            raise ValueError("Invalid successor mask")
        packed = np.column_stack(tuple(batch[name] for name in (
            "board", "next_board", "mask", "action", "reward", "terminated", "truncated",
        ))).astype(np.uint8, copy=False)
        transfer = torch.from_numpy(packed)
        totals = None
        if self.training_rewards is not None:
            values = np.asarray(batch.get("training_reward", batch["reward"]), dtype=np.float32)
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError("Invalid float replay reward")
            totals = torch.from_numpy(values)
        elif "training_reward" in batch:
            raise ValueError("Training rewards require a float replay")
        self._insert(transfer, batch["reward"], totals)

    def _insert(self, transfer, reward, totals=None):
        size = len(transfer)
        first = min(self.capacity - self.cursor, size)
        for begin, end, source in ((self.cursor, self.cursor + first, slice(0, first)),
                                   (0, size - first, slice(first, size))):
            if begin == end:
                continue
            previous = self.reward_occupied[begin:end]
            new = np.asarray(reward)[source] != 0
            self.nonzero += int(new.sum()) - int(previous.sum())
            previous[:] = new
            self.storage[begin:end].copy_(transfer[source], non_blocking=True)
            if totals is not None:
                self.training_rewards[begin:end].copy_(totals[source], non_blocking=True)
        self.cursor = (self.cursor + size) % self.capacity
        self.count = min(self.count + size, self.capacity)

    def sample(self, size, rng):
        if size < 1 or self.count < 1:
            raise ValueError("Replay sample needs existing transitions")
        indices = torch.as_tensor(rng.integers(self.count, size=size), device=self.device)
        return self.gather(indices)

    def gather(self, indices):
        rows = self.storage[indices]
        return {
            "board": rows[:, :INPUTS], "next_board": rows[:, INPUTS:2 * INPUTS],
            "mask": rows[:, 2 * INPUTS:-4].bool(), "action": rows[:, -4],
            "reward": rows[:, -3] if self.training_rewards is None else self.training_rewards[indices],
            "terminated": rows[:, -2].bool(), "truncated": rows[:, -1].bool(),
        }

    def snapshot(self):
        return {
            "cursor": self.cursor, "count": self.count, "nonzero": self.nonzero,
            "reward_occupied": self.reward_occupied.copy(),
            "storage": self.storage[:self.count].to("cpu", copy=True),
            **({"training_rewards": self.training_rewards[:self.count].to("cpu", copy=True)}
               if self.training_rewards is not None else {}),
        }

    def restore(self, state):
        self.count, self.cursor, self.nonzero = state["count"], state["cursor"], state["nonzero"]
        self.reward_occupied = state["reward_occupied"].copy()
        self.storage[:self.count].copy_(state["storage"])
        if self.training_rewards is not None:
            self.training_rewards[:self.count].copy_(state.get("training_rewards", state["storage"][:, -3]))
        elif "training_rewards" in state:
            raise ValueError("Refusing to drop float replay rewards")


class Learner:
    network = staticmethod(network_for)
    replay_class = Replay

    def __init__(self, config, algorithm, gamma, device, inference, seeds):
        self.config, self.algorithm, self.gamma, self.device = config, algorithm, gamma, device
        torch.manual_seed(seeds[0])
        self.online = self.network(config).to(device)
        self.target = self.network(config).to(device)
        if device.type == "cuda" and isinstance(self.online, SpatialQNetwork):
            self.online.to(memory_format=torch.channels_last)
            self.target.to(memory_format=torch.channels_last)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"],
                                          fused=device.type == "cuda", capturable=device.type == "cuda")
        self.actor = self.online if inference == device.type else self.network(config)
        self.actor_dirty = True
        audit = "reward_experiment" in config
        self.replay = self.replay_class(config["capacity"], device, float_rewards=audit)
        self.diagnostic = torch.empty((3, config["batch_size"]), device=device) if audit else None
        self.exploration = np.random.default_rng(seeds[1])
        self.sampler = np.random.default_rng(seeds[2])
        self.updates = 0
        self.window = torch.zeros(5, device=device)
        self.use_graph = device.type == "cuda" and config.get("cuda_graph", False)
        self.graph = None
        self.warm_updates = 0
        if self.use_graph:
            self.warm_stream = torch.cuda.Stream(device=device)
            self.indices = torch.zeros(config["batch_size"], dtype=torch.int64, device=device)

    def epsilon(self, placements):
        c = self.config
        fraction = min(placements / c["epsilon_decay"], 1)
        return c["epsilon_start"] + fraction * (c["epsilon_end"] - c["epsilon_start"])

    @torch.no_grad()
    def actions(self, observations, masks, placements):
        if not masks.any(axis=1).all():
            raise ValueError("Empty live action mask")
        explore = [self.exploration.random() < self.epsilon(placements + i)
                   for i in range(len(masks))]
        actions = np.empty(len(masks), dtype=np.int64)
        for i, random in enumerate(explore):
            if random:
                actions[i] = self.exploration.choice(np.flatnonzero(masks[i]))
        predict = ~np.asarray(explore)
        if predict.any():
            if self.actor is not self.online and self.actor_dirty:
                self.actor.load_state_dict(self.online.state_dict())
                self.actor_dirty = False
            device = next(self.actor.parameters()).device
            scores = self.actor(torch.as_tensor(observations[predict], device=device))
            mask = torch.as_tensor(masks[predict], device=device)
            choices = greedy(scores, mask, validate=False)
            # One device synchronization serves both integrity checking and action transfer.
            packed = torch.cat((choices, torch.isfinite(scores).all()[None])).cpu().numpy()
            if not packed[-1]:
                raise FloatingPointError("Non-finite acting Q value")
            actions[predict] = packed[:-1]
        return actions

    def _optimize(self, batch):
        with torch.no_grad():
            target_q = self.target(batch["next_board"])
            online_q = self.online(batch["next_board"]) if self.algorithm == "DDQN" else None
            target = td_target(batch["reward"].float(), batch["terminated"], batch["mask"],
                               target_q, self.gamma, online_q, validate=False)
        scores = self.online(batch["board"])
        predicted = scores.gather(1, batch["action"].long()[:, None]).squeeze(1)
        if self.diagnostic is not None:
            # A fixed device address is updated on every CUDA graph replay.
            self.diagnostic[0].copy_(predicted.detach())
            self.diagnostic[1].copy_(target - predicted.detach())
            self.diagnostic[2].copy_(batch["terminated"])
        loss = nn.functional.smooth_l1_loss(predicted, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(self.online.parameters(), self.config["gradient_clip"])
        self.optimizer.step()
        self.window += torch.stack((loss.detach(), scores.detach().mean(), scores.detach().amax(),
                                    (target - predicted.detach()).abs().mean(), gradient))

    def update(self):
        if not self.use_graph:
            self._optimize(self.replay.sample(self.config["batch_size"], self.sampler))
        else:
            self.indices.copy_(torch.from_numpy(self.sampler.integers(
                self.replay.count, size=self.config["batch_size"])), non_blocking=True)
            if self.warm_updates < 3:
                stream = torch.cuda.current_stream(self.device)
                self.warm_stream.wait_stream(stream)
                with torch.cuda.stream(self.warm_stream):
                    self._optimize(self.replay.gather(self.indices))
                stream.wait_stream(self.warm_stream)
                self.warm_updates += 1
            else:
                if self.graph is None:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph):
                        self._optimize(self.replay.gather(self.indices))
                self.graph.replay()
        self.updates += 1
        self.actor_dirty = True

    def metrics(self, update_delta):
        metrics = self.window.cpu().numpy() / max(update_delta, 1)
        if not np.isfinite(metrics).all():
            raise FloatingPointError("Non-finite optimization metric")
        self.window.zero_()
        return dict(zip(("loss", "mean_q", "mean_batch_max_q", "td_error", "gradient_norm"),
                        (float(v) if update_delta else None for v in metrics)))
