"""Learn V after a lock. Only successor rewards enter the bootstrap target."""
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .afterstate import HEADER, LIMIT, ROWS, SCORES, WIDTH
from .q_learning import Replay, Learner, network_inputs
from .q_rewards import recipe, line_lut


def reward_spec(factor):
    return recipe("E" if factor in ("B", "D") else "A")


class ValueNet(nn.Sequential):
    def __init__(self, config):
        inputs = 225 if config["afterstate"] in ("C", "D") else 200
        super().__init__(nn.Linear(inputs, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
                         nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.board = config.get("model",{}).get("board","raw")

    def forward(self, x):
        return super().forward(network_inputs(x,self.board)).squeeze(-1)


class SpatialValue(nn.Module):
    """Convolve the locked cells only, preserving any leading candidate axes."""

    def __init__(self, spec):
        super().__init__()
        self.board = spec["board"]
        self.spatial = nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU(),
                                     nn.Conv2d(16,16,3,padding=1), nn.ReLU(),
                                     nn.Conv2d(16,8,3,padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1625,170), nn.ReLU(), nn.Linear(170,1))
        self.channels_last = spec.get("channels_last",True)
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def forward(self, x):
        prepared = network_inputs(x,self.board).reshape(-1,225)
        board = prepared[:,:200].reshape(-1,1,20,10)
        if self.channels_last:
            board = board.contiguous(memory_format=torch.channels_last)
        spatial = self.spatial(board).flatten(1)
        return self.head(torch.cat((spatial,prepared[:,200:]),1)).reshape(x.shape[:-1])


def value_network(config):
    spec = config.get("model",{"architecture":"mlp","board":"raw"})
    if spec["architecture"]=="mlp":
        return ValueNet(config)
    if spec["architecture"]=="cnn" and config["afterstate"]=="D":
        return SpatialValue(spec)
    raise ValueError("Unsupported Afterstate model")


class DeltaReplay(Replay):
    # actual successor shares the selected board, but its newly revealed NEXT
    # must never enter the selected afterstate's auxiliary input.
    WIDTH = WIDTH + 25 + 4

    def __init__(self, capacity, device, *, float_rewards=False):
        # Only the integral score delta is needed for audit. Journal stores
        # the current total separately. Targets use the next candidates.
        super().__init__(capacity, device)

    def append(self, *, board, next_board, mask, action, reward, terminated, truncated, training_reward=None):
        if np.any(~terminated & ~mask.any(1)) or np.any(terminated & truncated):
            raise ValueError("Invalid successor")
        indices = (action >= 40).astype(int)
        aux = board[:, 222:HEADER].reshape(-1, 2, 25)[np.arange(len(board)), indices]
        data = np.column_stack((next_board, aux, action, reward, terminated, truncated))
        self._insert(torch.from_numpy(data.astype(np.uint8)), reward)

    def gather(self, indices):
        return self.storage[indices]


def backup(q, done):
    return torch.where(done, 0., q.amax(1))


class Decoder:
    def __init__(self, factor, device, totals=None):
        self.maps = torch.as_tensor(ROWS, device=device)
        self.rewards = torch.as_tensor(SCORES, device=device).float() + reward_spec(factor)["alpha"]
        if totals is not None:
            self.rewards = torch.as_tensor(line_lut(totals)[SCORES], device=device)
        self.extended = factor in ("C", "D")

    def expand(self, batch):
        n = len(batch)
        delta = batch[:, HEADER:WIDTH].reshape(n, LIMIT, 7)
        piece, code, flags = delta[:, :, 4], delta[:, :, 5].long(), delta[:, :, 6]
        padded = nn.functional.pad(batch[:, :200], (0, 10))
        board = padded[:, None, :].expand(-1, LIMIT, -1).clone()
        board.scatter_(2, delta[:, :, :4].long(), piece[:, :, None].expand(-1, -1, 4))
        rows = self.maps[code][..., None].expand(-1, -1, -1, 10)
        x = board.view(n, LIMIT, 21, 10).gather(2, rows).flatten(2)
        if self.extended:
            branch = ((flags & 127) >= 40).long()
            aux = batch[:, 222:HEADER].reshape(n, 2, 25)
            extra = aux.gather(1, branch[..., None].expand(-1, -1, 25))
            x = torch.cat((x, extra), 2)
        return x, self.rewards[code], flags, piece != 0

    def scores(self, batch, network, gamma):
        x, rewards, flags, valid = self.expand(batch)
        values = network(x)
        q = rewards + gamma*torch.where(flags >= 128, 0., values)
        return q.masked_fill(~valid, -torch.inf), flags & 127


class ValueLearner(Learner):
    network = staticmethod(value_network)
    replay_class = DeltaReplay

    def __init__(self, *args):
        super().__init__(*args)
        if self.config.get("reward_experiment") != reward_spec(self.config["afterstate"]):
            raise ValueError("Inconsistent reward accounting")
        self.decoder = Decoder(self.config["afterstate"], self.device, self.config.get("line_rewards"))
        self.generation_s = self.inference_s = self.update_s = 0.
        self.samples = []
        self.decisions = self.candidates = 0

    @torch.no_grad()
    def actions(self, observations, masks, placements):
        start = perf_counter()
        explore = [self.exploration.random() < self.epsilon(placements+i) for i in range(len(masks))]
        selected = np.empty(len(masks), int)
        for i, random in enumerate(explore):
            if random:
                selected[i] = self.exploration.choice(np.flatnonzero(masks[i]))
        predict = ~np.asarray(explore)
        if predict.any():
            batch = torch.as_tensor(observations[predict], device=self.device)
            q, ids = self.decoder.scores(batch, self.online, self.gamma)
            # Sorted IDs, padded scores -inf. Smallest ID wins exact ties.
            best, index = q.max(1)
            chosen = ids.gather(1, index[:, None]).flatten()
            result = chosen.masked_fill(~best.isfinite(), 255).cpu().numpy()
            if result.max() == 255:
                raise FloatingPointError("Invalid greedy value")
            selected[predict] = result
        if "cut" in self.config:
            self.observe_decisions(placements, observations, selected, explore)
        self.inference_s += perf_counter() - start
        self.decisions += len(masks)
        self.candidates += int(masks.sum())
        return selected

    @torch.no_grad()
    def targets(self, batch):
        def one(rows):
            q, _ = self.decoder.scores(rows, self.target, self.gamma)
            return backup(q, rows[:, -2].bool())

        chunk = self.config.get("target_chunk", len(batch))
        if chunk < len(batch):
            return torch.cat([one(b) for b in batch.split(chunk)])
        return one(batch)

    def selected_input(self, batch):
        x = batch[:, :200]
        if self.decoder.extended:
            x = torch.cat((x, batch[:, WIDTH:WIDTH+25]), 1)
        return x

    def _optimize(self, batch):
        with torch.no_grad():
            target = self.targets(batch)
        predicted = self.online(self.selected_input(batch))
        self.diagnostic[0].copy_(predicted.detach())
        self.diagnostic[1].copy_(target - predicted.detach())
        self.diagnostic[2].copy_(batch[:, -2])
        loss = nn.functional.smooth_l1_loss(predicted, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(self.online.parameters(), self.config["gradient_clip"])
        self.optimizer.step()
        v = predicted.detach()
        self.window += torch.stack((loss.detach(), v.mean(), v.amax(), (target-v).abs().mean(), gradient))

    def update(self):
        if self.use_graph:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            super().update()
            end.record()
            self.samples.append((start, end))
        else:
            start = perf_counter()
            super().update()
            self.update_s += perf_counter() - start

    def metrics(self, update_delta):
        row = super().metrics(update_delta)
        self.update_s += sum(a.elapsed_time(b) for a, b in self.samples) / 1000
        self.samples.clear()
        row["mean_value"] = row.pop("mean_q")
        row["mean_batch_max_value"] = row.pop("mean_batch_max_q")
        row.update(generation_s=self.generation_s, acting_wall_s=self.inference_s, update_s=self.update_s,
                   mean_candidates=self.candidates / self.decisions)
        self.decisions = self.candidates = 0
        self.generation_s = self.inference_s = self.update_s = 0.
        return row
