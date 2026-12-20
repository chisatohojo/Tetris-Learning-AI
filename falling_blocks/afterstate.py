"""Public Type B afterstates and compact landing deltas. No engine or RNG access."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .baselines import simulate
from .env import Engine
from .q_equivalence import ResearchLane, from_encoded, representatives

# At most 34 distinct landings per HOLD branch (J, L, T).
LIMIT = 68
HEADER = 222 + 2 * 25
WIDTH = HEADER + LIMIT * 7
SHAPES = np.zeros((9, 4, 4), np.uint8)
SPAWN = np.zeros((9, 4), int)
for pid, piece in enumerate(Engine.TETROMINOES, 2):
    h, w = piece.matrix.shape
    SHAPES[pid, :h, :w] = piece.matrix * pid
    y, x = np.nonzero(piece.matrix)
    SPAWN[pid] = 10*y + x + 5 - w//2


def row_maps():
    # A newly completed row must intersect this placement, spanning <= 4 rows.
    maps = [list(range(20))]
    for first in range(20):
        for bits in range(8):
            removed = {first} | {first+i+1 for i in range(3) if bits & (1 << i)}
            keep = [i for i in range(20) if i not in removed]
            maps.append([20]*(20-len(keep)) + keep)
    return np.array(maps)


ROWS = row_maps()
SCORES = (10 * (ROWS == 20).sum(1)**2).astype(np.uint8)


def branches(obs):
    data = np.zeros((2, 25), np.uint8)
    data[0, :16] = obs["hold"].ravel()
    data[1, :16] = SHAPES[int(obs["current"])].ravel()
    for use, consumed in enumerate((1, 1 if data[0, :16].any() else 2)):
        known = 4 - consumed
        data[use, 16:17+known] = obs["next"][consumed-1:]
        data[use, 21:21+known] = 8  # known bit normalized to one
    return data


@dataclass
class Options:
    actions: np.ndarray
    cells: np.ndarray
    pieces: np.ndarray
    locked: np.ndarray
    boards: np.ndarray
    codes: np.ndarray
    aux: np.ndarray
    terminal: np.ndarray

    @property
    def score(self):
        return SCORES[self.codes]

    @property
    def lines(self):
        return (ROWS[self.codes] == 20).sum(1)

    def inputs(self, extended):
        board = self.boards.reshape(len(self.actions), 200)
        return np.column_stack((board, self.aux[(self.actions >= 40).astype(int)])) if extended else board

    def pack(self, observation):
        data = np.zeros(WIDTH, np.uint8)
        data[:222] = observation
        data[222:HEADER] = self.aux.ravel()
        delta = data[HEADER:].reshape(LIMIT, 7)[:len(self.actions)]
        delta[:, :4] = self.cells
        delta[:, 4] = self.pieces
        delta[:, 5] = self.codes
        delta[:, 6] = self.actions + 128*self.terminal
        return data


def options(obs, mask, *, deduplicate=True, vectorized=False):
    legal = np.flatnonzero(mask)
    if not len(legal):
        raise ValueError("Empty decision")
    c = simulate(obs, legal)
    if deduplicate:
        take = representatives(obs, mask, c)[legal]
        legal = legal[take]
    else:
        take = slice(None)
    n = len(legal)
    cells = 10*c.rows[take] + c.columns[take]
    pieces = c.pieces[take]
    locked = np.broadcast_to(obs["board"], (n, 20, 10)).copy()
    locked.reshape(n, 200)[np.arange(n)[:, None], cells] = pieces[:, None]
    cleared = locked
    codes = np.zeros(n, np.uint8)
    full = c.full[take]
    if vectorized and full.any():
        idx, rows = np.nonzero(full)
        start = full.argmax(1)
        bits = (1 << (rows-start[idx])) >> 1
        codes[idx] = 1+8*start[idx]
        np.add.at(codes,idx,bits)
        cleared = locked.copy()
        hit = np.flatnonzero(codes)
        source = ROWS[codes[hit]]
        cleared[hit] = locked[hit[:,None],source % 20]
        cleared[hit] *= (source!=20)[...,None]
    elif full.any():
        cleared = locked.copy()
        for i in np.flatnonzero(full.any(1)):
            rows = np.flatnonzero(full[i])
            codes[i] = 1 + 8*rows[0] + (1 << (rows[1:] - rows[0] - 1)).sum()
            cleared[i, :len(rows)] = 0
            cleared[i, len(rows):] = locked[i, ~full[i]]
    aux = branches(obs)
    incoming = aux[(legal >= 40).astype(int), 16]
    terminal = cleared.reshape(n, 200)[np.arange(n)[:, None], SPAWN[incoming]].any(1)
    return Options(legal, cells, pieces, locked, cleared, codes, aux, terminal)


def best(actions, scores):
    return int(actions[scores == scores.max()].min())


class AfterLane(ResearchLane):
    def __init__(self, seed, allowed_range, deduplicate):
        if not deduplicate:
            raise ValueError("Representative actions required")
        super().__init__(seed, allowed_range, False)

    def prepare(self):
        start = perf_counter()
        candidates = options(from_encoded(self.observation), self.mask)
        self.packed = candidates.pack(self.observation)
        self.mask.fill(False)
        self.mask[candidates.actions] = True
        self.generation_time = perf_counter() - start

    def reset(self):
        super().reset()
        self.prepare()

    def state(self):
        return self.packed, self.mask

    def step(self, action):
        after, mask, reward, terminal, _, _, stats, events = super().step(action)
        if terminal:
            final = np.zeros(WIDTH, np.uint8)
            final[:222] = after
        else:
            self.prepare()
            final = self.packed
        return final, mask, reward, terminal, self.packed, self.mask, (*stats, self.generation_time), events
