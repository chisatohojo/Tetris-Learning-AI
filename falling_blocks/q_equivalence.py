"""Conservative Type B equivalence and compact training event traces."""

import numpy as np

from .baselines import simulate
from .env import HEIGHT, WIDTH
from .q_collection import Lane


def representative_mask(observation, mask):
    legal = np.flatnonzero(mask)
    if not len(legal):
        return np.zeros_like(mask, dtype=bool)
    candidates = simulate(observation, legal)
    return representatives(observation, mask, candidates)


def representatives(observation, mask, candidates):
    """Reuse an ascending, already simulated set of legal placements."""
    legal = candidates.actions
    full = candidates.full
    clearing = full.any(axis=1)
    ordinary = ~clearing
    result = np.zeros_like(mask, dtype=bool)
    holding = legal >= 40
    cells = np.sort(candidates.rows * WIDTH + candidates.columns, axis=1).astype(np.uint64)
    # Four 8-bit cell IDs and one branch bit uniquely encode ordinary landings.
    key = (cells[ordinary] << np.array([0, 8, 16, 24], dtype=np.uint64)).sum(axis=1)
    key += holding[ordinary].astype(np.uint64) << np.uint64(32)
    if len(key):
        _, first = np.unique(key, return_index=True)
        result[legal[ordinary][first]] = True
    seen = set()
    for i in np.flatnonzero(clearing):
        board = observation["board"].copy()
        board[candidates.rows[i], candidates.columns[i]] = candidates.pieces[i]
        # HOLD paths are distinct even if their visible landing board happens to be equal.
        outcome = (bool(holding[i]), int(full[i].sum()), board[~full[i]].tobytes())
        if outcome not in seen:
            result[legal[i]] = True
            seen.add(outcome)
    return result


def from_encoded(values):
    end = HEIGHT * WIDTH
    return {"board": values[:end].reshape(HEIGHT, WIDTH), "current": values[end],
            "next": values[end + 1:end + 5], "hold": values[end + 5:end + 21].reshape(4, 4)}


class ResearchLane(Lane):
    def __init__(self, seed, allowed_range, deduplicate):
        self.deduplicate = deduplicate
        self.seen_events = set()
        super().__init__(seed, allowed_range)

    @classmethod
    def upgrade(cls, lane):
        if isinstance(lane, cls):
            return lane
        current = cls.__new__(cls)
        current.__dict__.update(lane.__dict__)
        current.deduplicate = False
        current.seen_events = set()
        # Earlier actions of the legacy in-flight episode were not logged.
        current.history = None
        return current

    def reset(self):
        super().reset()
        self.history = bytearray() if len(self.seen_events) < 2 else None
        if self.deduplicate:
            self.mask = representative_mask(from_encoded(self.observation), self.mask)

    def step(self, action):
        trace, seed = self.history, self.env.episode_seed
        if trace is not None:
            trace.append(action)
        after, mask, reward, terminal, live, live_mask, stats = super().step(action)
        if self.deduplicate and not terminal:
            mask = representative_mask(from_encoded(after), mask)
            self.mask = live_mask = mask
        events = []
        for label, required in (("first_clear", 1), ("first_multi_clear", 2)):
            if trace is not None and stats[0] >= required and label not in self.seen_events:
                self.seen_events.add(label)
                events.append((label, seed, bytes(trace), stats[0]))
        if len(self.seen_events) == 2:
            self.history = None
        return after, mask, reward, terminal, live, live_mask, stats, events
