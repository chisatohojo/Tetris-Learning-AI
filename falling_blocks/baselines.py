"""One-step Type B simulation from the public observation and legal mask."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .env import HEIGHT, WIDTH, Engine

POLICIES = {"R-A": "A", "R-B": "B", "H-B1": "B", "H-B2": "B", "H-B3": "B"}


def rotation_cells(matrix):
    rotations = []
    for turns in range(4):
        rows, columns = np.nonzero(np.rot90(matrix, -turns))
        rotations.append((rows, columns - columns.min()))
    return np.asarray(rotations)


SPAWN_CELLS = tuple(rotation_cells(piece.matrix) for piece in Engine.TETROMINOES)
SPAWN_WIDTHS = tuple(piece.matrix.shape[1] for piece in Engine.TETROMINOES)


@lru_cache(maxsize=32)
def held_cells(visible_hold):
    matrix = np.frombuffer(visible_hold, dtype=np.uint8).reshape(4, 4)
    piece_id = int(matrix.max())
    width = SPAWN_WIDTHS[piece_id - 2]
    return piece_id, rotation_cells(matrix[:width, :width])


@dataclass
class Candidates:
    actions: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    pieces: np.ndarray
    occupied: np.ndarray
    full: np.ndarray

    @property
    def lines(self):
        return self.full.sum(axis=1)

    def features(self):
        """Return aggregate height, maximum height, holes and bumpiness after clearing."""
        remaining = self.occupied & ~self.full[..., None]
        heights = np.where(remaining.any(axis=1),
                           HEIGHT - remaining.argmax(axis=1), 0)
        # A full row below a column's first surviving block reduces its height by one.
        distance_from_floor = np.arange(HEIGHT, 0, -1)
        heights -= (self.full[..., None] &
                    (distance_from_floor[:, None] <= heights[:, None, :])).sum(axis=1)
        aggregate = heights.sum(axis=1)
        holes = aggregate - remaining.sum(axis=(1, 2))
        return aggregate, heights.max(axis=1), holes, np.abs(np.diff(heights)).sum(axis=1)

    def outcome_counts(self, board):
        """Multiplicity of each colored post-clear board, holding choice and line count."""
        painted = np.broadcast_to(board, self.occupied.shape).copy()
        painted[np.arange(len(self.actions))[:, None], self.rows, self.columns] = self.pieces[:, None]
        groups = Counter()
        for action, cells, full in zip(self.actions, painted, self.full):
            # The line count determines the number of leading zero rows omitted from this key.
            groups[(action >= 40, int(full.sum()), cells[~full].tobytes())] += 1
        return tuple(groups.values())


def simulate(observation, actions):
    """Drop each legal ID without accessing or advancing the live environment."""
    board = observation["board"]
    current = int(observation["current"])
    use_hold = actions >= 40
    pieces = np.full(len(actions), current, dtype=np.uint8)
    rotations = (actions // WIDTH) % 4
    cells = SPAWN_CELLS[current - 2][rotations]
    if use_hold.any():
        if observation["hold"].any():
            held, hold_shapes = held_cells(observation["hold"].tobytes())
        else:
            held = int(observation["next"][0])
            hold_shapes = SPAWN_CELLS[held - 2]
        pieces[use_hold] = held
        cells[use_hold] = hold_shapes[rotations[use_hold]]
    rows = cells[:, 0]
    columns = cells[:, 1] + (actions % WIDTH)[:, None]
    occupied = board != 0
    row_numbers = np.arange(HEIGHT)[:, None]
    first_below = np.minimum.accumulate(np.where(occupied, row_numbers, HEIGHT)[::-1], axis=0)[::-1]
    distance = (first_below[rows, columns] - rows).min(axis=1) - 1
    rows = rows + distance[:, None]
    after = np.broadcast_to(occupied, (len(actions), HEIGHT, WIDTH)).copy()
    after[np.arange(len(actions))[:, None], rows, columns] = True
    return Candidates(actions, rows, columns, pieces, after, after.all(axis=2))


def candidate_values(policy, candidates):
    if policy == "H-B1":
        return candidates.lines
    aggregate, maximum, holes, bumpiness = candidates.features()
    if policy == "H-B2":
        return -(aggregate + maximum + holes + bumpiness)
    if policy == "H-B3":
        # Integer units of 10^-6 preserve exact ties for the published decimal coefficients.
        return -510066 * aggregate + 760666 * candidates.lines - 356630 * holes - 184483 * bumpiness
    raise ValueError(f"Not a heuristic policy: {policy}")


def choose_action(policy, observation, mask, rng):
    """Choose one ID using a caller-owned RNG and only public policy inputs."""
    if policy == "R-A":
        return int(rng.integers(8))
    legal = np.flatnonzero(mask)
    if policy == "R-B":
        return int(rng.choice(legal))
    values = candidate_values(policy, simulate(observation, legal))
    return int(rng.choice(legal[values == values.max()]))
