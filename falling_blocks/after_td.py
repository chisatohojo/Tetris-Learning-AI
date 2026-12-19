"""Afterstate n-step returns and Double selection. The lock that produced x is excluded."""
from copy import deepcopy
from functools import partial

import numpy as np
import torch

from .after_learning import DeltaReplay, ValueLearner, backup
from .afterstate import HEADER, WIDTH

STEPS = dict(B=3, C=5, D=10, E=1)
REWARDS = WIDTH + 225


class HistoryReplay(DeltaReplay):
    def __init__(self, capacity, device, *, n, lanes, float_rewards=False):
        self.n = n
        # successor | original x | n-1 rewards | k | end-of-path | original metadata
        self.WIDTH = REWARDS + n-1 + 6
        super().__init__(capacity, device)
        self.pending = [[] for _ in range(lanes)]
        self.lengths = {kind: [0]*n for kind in ("full", "terminal", "truncated")}

    def append(self, *, board, next_board, mask, action, reward, terminated, truncated,
               training_reward, lane_offset, cuts=None):
        if (np.any(~terminated & ~mask.any(1)) or np.any(terminated & truncated)
                or not np.array_equal(training_reward, reward+1)):
            raise ValueError("Requires valid AS-D transitions")
        rows = []
        for j, a in enumerate(action):
            queue = self.pending[lane_offset+j]
            aux = board[j, 222:HEADER].reshape(2,25)[int(a>=40)]
            # The selected auxiliary input predates the newly revealed tail.
            queue.append((next_board[j].copy(), aux.copy(), int(a), int(reward[j]),
                          bool(terminated[j]), bool(truncated[j]), bool(cuts[j]) if cuts is not None else False))
            kind = "terminal" if terminated[j] else "truncated" if truncated[j] else "full"
            while queue and (len(queue)==self.n or kind!="full"):
                # A cut changes only the bootstrap point. Admission to the
                # uniform ring still waits for the entire original window.
                k = len(queue)-1
                if cuts is not None:
                    k = next((i-1 for i in range(1,len(queue)) if queue[i][6]),k)
                head, extra, *metadata = queue[0][:6]
                row = np.zeros(self.WIDTH, dtype=np.uint8)
                row[:WIDTH] = queue[k][0]
                row[WIDTH:WIDTH+200] = head[:200]
                row[WIDTH+200:REWARDS] = extra
                row[REWARDS:REWARDS+k] = [step[3]+1 for step in queue[1:k+1]]
                row[-6:] = (k, queue[k][4], *metadata)
                rows.append(row)
                self.lengths[kind][k] += 1
                queue.pop(0)
        if rows:
            data = np.asarray(rows)
            self._insert(torch.from_numpy(data), data[:, -3])

    def snapshot(self):
        return dict(super().snapshot(), pending=deepcopy(self.pending), lengths=deepcopy(self.lengths))

    def restore(self, state):
        super().restore(state)
        if len(state["pending"])!=len(self.pending) or any(len(q)>=self.n for q in state["pending"]):
            raise ValueError("Invalid lane history")
        self.pending = deepcopy(state["pending"])
        self.lengths = deepcopy(state["lengths"])

    def audit(self, total):
        if (any(self.pending) or sum(map(sum,self.lengths.values()))!=total
                or self.count!=min(total,self.capacity) or self.cursor!=total%self.capacity):
            raise ValueError("Incomplete n-step flush")
        return self.lengths


class TDLearner(ValueLearner):
    def __init__(self, config, *args):
        if config["afterstate"]!="D":
            raise ValueError("Expected AS-D inputs and reward")
        self.n = STEPS[config["after_td"]]
        if self.n>1:
            self.replay_class = partial(HistoryReplay, n=self.n, lanes=config["td_lanes"])
        super().__init__(config,*args)
        self.discount = torch.tensor([self.gamma**i for i in range(self.n)], device=self.device)

    def selected_input(self, batch):
        if self.n==1:
            return super().selected_input(batch)
        return batch[:, WIDTH:REWARDS]

    @torch.no_grad()
    def targets(self, batch):
        if self.n>1:
            q, _ = self.decoder.scores(batch,self.target,self.gamma)
            prefix = (batch[:, REWARDS:-6]*self.discount[:-1]).sum(1)
            return prefix + self.discount[batch[:, -6].long()]*backup(q,batch[:, -5].bool())

        x, rewards, flags, valid = self.decoder.expand(batch)
        values = torch.where(flags>=128, 0., self.online(x))
        index = (rewards+self.gamma*values).masked_fill(~valid,-torch.inf).argmax(1)
        rows = torch.arange(len(batch),device=self.device)
        v = self.target(x[rows,index])
        q = rewards[rows,index]+self.gamma*torch.where(flags[rows,index]>=128,0.,v)
        return torch.where(batch[:, -2].bool(),0.,q)
