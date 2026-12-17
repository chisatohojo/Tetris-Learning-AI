"""Proportional priority sampling and weighted DQN updates."""

import numpy as np
import torch
from torch import nn

from .q_learning import Learner, Replay, td_target


class PriorityTree:
    """Three reductions over the same leaves, with inactive leaves excluded."""

    def __init__(self, capacity, alpha):
        self.capacity, self.alpha = capacity, alpha
        self.offset = 1 << (capacity - 1).bit_length()
        self.sum = np.zeros(self.offset * 2)
        self.min = np.full(self.offset * 2, np.inf)
        self.max = np.zeros(self.offset * 2)

    def update(self, indices, priorities):
        ids = np.asarray(indices, dtype=np.int64)
        values = np.asarray(priorities, dtype=np.float64)
        if (ids.shape != values.shape or ids.ndim != 1 or not len(ids)
                or np.any((ids < 0) | (ids >= self.capacity))
                or not np.isfinite(values).all() or np.any(values <= 0)):
            raise ValueError("Invalid priority update")
        order = ids.argsort(kind="stable")
        ids, values = ids[order], values[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
        nodes = ids[starts] + self.offset
        # Duplicate sampled indices use the greatest absolute TD error in that update.
        raw = np.maximum.reduceat(values, starts)
        mass = raw ** self.alpha
        self.sum[nodes] = self.min[nodes] = mass
        self.max[nodes] = raw
        while nodes[0] > 1:
            parents = nodes // 2
            nodes = parents[np.r_[True, np.diff(parents) != 0]]
            left = nodes * 2
            right = left + 1
            self.sum[nodes] = self.sum[left] + self.sum[right]
            self.min[nodes] = np.minimum(self.min[left], self.min[right])
            self.max[nodes] = np.maximum(self.max[left], self.max[right])

    def draw(self, count, rng, beta):
        total = self.sum[1]
        if total <= 0 or count < 1 or not 0 <= beta <= 1:
            raise ValueError("Cannot sample the priority tree")
        remaining = rng.random(count) * total
        nodes = np.ones(count, dtype=np.int64)
        while nodes[0] < self.offset:
            left = 2 * nodes
            mass = self.sum[left]
            right = remaining >= mass
            remaining -= np.where(right, mass, 0)
            nodes = left + right
        weights = (self.min[1] / self.sum[nodes]) ** beta
        return nodes - self.offset, weights.astype(np.float32)


class PriorityReplay(Replay):
    def __init__(self, capacity, device, alpha):
        super().__init__(capacity, device)
        self.priorities = PriorityTree(capacity, alpha)

    def append(self, **batch):
        first = self.cursor
        super().append(**batch)
        count = len(batch["action"])
        highest = self.priorities.max[1] or 1.
        self.priorities.update((first + np.arange(count)) % self.capacity, np.full(count, highest))

    def snapshot(self):
        tree = self.priorities
        return {**super().snapshot(), "priority_tree": (tree.sum.copy(), tree.min.copy(), tree.max.copy())}

    def restore(self, state):
        super().restore(state)
        tree = self.priorities
        for target, values in zip((tree.sum, tree.min, tree.max), state["priority_tree"]):
            target[:] = values


def importance_huber(predicted, target, weights):
    return (nn.functional.smooth_l1_loss(predicted, target, reduction="none") * weights).mean()


class PriorityLearner(Learner):
    """The graph gathers externally sampled indices and uses live IS weights."""

    def __init__(self, config, algorithm, gamma, device, inference, seeds):
        super().__init__(config, algorithm, gamma, device, inference, seeds)
        per = config["per"]
        self.replay = PriorityReplay(config["capacity"], device, per["alpha"])
        size = config["batch_size"]
        self.weights = torch.ones(size, device=device)
        self.errors = torch.zeros(size, device=device)
        self.sampled_rewards = 0
        self.sampled = 0
        self.weight_samples = []
        self.last_beta = per["beta_start"]

    def beta(self, placements):
        settings = self.config["per"]
        fraction = min(placements / settings["beta_until"], 1.)
        return settings["beta_start"] + fraction * (1 - settings["beta_start"])

    def _optimize(self, batch):
        with torch.no_grad():
            target = td_target(batch["reward"].float(), batch["terminated"], batch["mask"],
                               self.target(batch["next_board"]), self.gamma, validate=False)
        scores = self.online(batch["board"])
        predicted = scores.gather(1, batch["action"].long()[:, None]).squeeze(1)
        loss = importance_huber(predicted, target, self.weights)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(self.online.parameters(), self.config["gradient_clip"])
        self.optimizer.step()
        self.errors.copy_((target - predicted.detach()).abs())
        self.window += torch.stack((loss.detach(), scores.detach().mean(), scores.detach().amax(),
                                    self.errors.mean(), gradient))

    def update(self, placements):
        self.last_beta = self.beta(placements)
        indices, weights = self.replay.priorities.draw(self.config["batch_size"], self.sampler, self.last_beta)
        self.weights.copy_(torch.from_numpy(weights), non_blocking=True)
        if not self.use_graph:
            self._optimize(self.replay.gather(torch.as_tensor(indices, device=self.device)))
        else:
            self.indices.copy_(torch.from_numpy(indices), non_blocking=True)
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
        errors = self.errors.detach().cpu().numpy()
        self.replay.priorities.update(indices, errors + self.config["per"]["epsilon"])
        self.sampled_rewards += int(self.replay.reward_occupied[indices].sum())
        self.sampled += len(indices)
        self.weight_samples.append(weights)
        self.updates += 1
        self.actor_dirty = True

    def metrics(self, update_delta):
        result = super().metrics(update_delta)
        tree = self.replay.priorities
        priorities = tree.max[tree.offset:tree.offset + self.replay.count]
        result.update({
            "beta": self.last_beta,
            "sampled_reward_rate": self.sampled_rewards / self.sampled if self.sampled else None,
            "priority_percentiles": np.percentile(priorities, (0, 10, 50, 90, 99, 100)).tolist()
            if len(priorities) else None,
            "importance_percentiles": np.percentile(np.concatenate(self.weight_samples),
                                                    (0, 10, 50, 90, 99, 100)).tolist()
            if self.weight_samples else None,
        })
        self.sampled_rewards = self.sampled = 0
        self.weight_samples.clear()
        return result
