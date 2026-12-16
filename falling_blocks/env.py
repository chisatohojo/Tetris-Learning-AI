"""Gymnasium adapter around the pinned imperative Tetris Gymnasium engine."""

from dataclasses import dataclass
from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from tetris_gymnasium.envs import Tetris

ENV_VERSION = "phase0-v1"
UPSTREAM_VERSION = "0.3.1"
UPSTREAM_COMMIT = "070ba153471ae884607a0c34b1b18e6c78598c82"
WIDTH, HEIGHT = 10, 20
TICK_RATE = 8


class Input(IntEnum):
    LEFT = 0
    RIGHT = 1
    SOFT_DROP = 2
    COUNTERCLOCKWISE = 3
    CLOCKWISE = 4
    HARD_DROP = 5
    HOLD = 6
    NOOP = 7


@dataclass(frozen=True)
class Settings:
    mode: str = "A"
    reward: str = "score"
    max_steps: int | None = None

    def __post_init__(self):
        if self.mode not in {"A", "B"}:
            raise ValueError("mode must be A or B")
        if self.reward not in {"score", "lines", "shaped"}:
            raise ValueError("reward must be score, lines or shaped")
        if self.max_steps is not None and (
            type(self.max_steps) is not int or self.max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer")


class Engine(Tetris):
    def place_active_tetromino(self):
        self.last_lock_column = (
            self.x - self.padding + int(self.active_tetromino.matrix.any(axis=0).argmax())
        )
        super().place_active_tetromino()
        self.placed += 1

    def reset(self, *, seed=None, options=None):
        self.placed = 0
        self.last_lock_column = None
        if seed == 0:
            # Upstream only reinitializes its generator for strictly positive seeds.
            self.randomizer.rng = np.random.default_rng(0)
        return super().reset(seed=seed, options=options)

    def hold(self):
        if self.has_swapped:
            return
        self.active_tetromino = self.holder.swap(self.active_tetromino)
        self.has_swapped = True
        if self.active_tetromino is None:
            self.game_over = not self.spawn_tetromino()
        else:
            self.reset_tetromino_position()
            self.game_over = bool(self.collision(self.active_tetromino, self.x, self.y))

    def _get_obs(self):
        # Replace the upstream projection with separate locked and moving pieces.
        board = self.crop_padding(self.board).copy()
        piece = self.active_tetromino
        active = np.zeros_like(board)
        if not self.game_over and not self.collision(piece, self.x, self.y):
            active = self.crop_padding(self.project_tetromino() - self.board).copy()
        holder = self.holder.get_tetrominoes()
        held = holder[0].matrix if holder else None
        hold = np.zeros((4, 4), dtype=np.uint8)
        if held is not None:
            height, width = held.shape
            hold[:height, :width] = held
        return {
            "board": board,
            "active": active,
            "current": np.asarray(piece.id, dtype=np.uint8),
            "next": np.asarray(self.queue.get_queue(), dtype=np.uint8) + 2,
            "hold": hold,
            "can_hold": np.asarray(not self.has_swapped and not self.game_over, dtype=np.uint8),
        }


def board_features(board, lines_cleared=0):
    occupied = board != 0
    heights = np.where(occupied.any(axis=0), HEIGHT - occupied.argmax(axis=0), 0)
    holes = (~occupied & np.maximum.accumulate(occupied, axis=0)).sum()
    return np.asarray(
        [*heights, heights.max(), heights.sum(), holes,
         np.abs(np.diff(heights)).sum(), lines_cleared],
        dtype=np.int32,
    )


class FallingBlocks(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, settings: Settings = Settings()):
        self.settings = settings
        self.engine = Engine(gravity=settings.mode == "A")
        self.action_space = spaces.Discrete(8 if settings.mode == "A" else 80)
        self.observation_space = spaces.Dict({
            "board": spaces.Box(0, 8, (HEIGHT, WIDTH), np.uint8),
            "active": spaces.Box(0, 8, (HEIGHT, WIDTH), np.uint8),
            "current": spaces.Box(2, 8, (), np.uint8),
            "next": spaces.Box(2, 8, (4,), np.uint8),
            "hold": spaces.Box(0, 8, (4, 4), np.uint8),
            "can_hold": spaces.Box(0, 1, (), np.uint8),
        })
        self._finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.episode_seed = int(seed) if seed is not None else int(
            self.np_random.integers(0, 2**63)
        )
        self.steps = self.lines = self.score = self.last_lines = 0
        self._potential = 0.0
        self._finished = False
        observation, _ = self.engine.reset(seed=self.episode_seed, options=options)
        return observation, self._info(0)

    def _enumerate_placements(self):
        engine = self.engine
        placements = {}
        held = engine.holder.get_tetrominoes()
        choices = [(False, engine.active_tetromino)]
        if not engine.has_swapped:
            incoming = held[0] if held else engine.tetrominoes[engine.queue.get_queue()[0]]
            spawn_x = engine.width_padded // 2 - incoming.matrix.shape[1] // 2
            if not engine.collision(incoming, spawn_x, 0):
                choices.append((True, incoming))
        top = engine.crop_padding(engine.board)[:engine.padding] != 0
        for use_hold, piece in choices:
            for rotation in range(4):
                rows, columns = np.nonzero(piece.matrix)
                left = columns.min()
                offsets = columns - left
                targets = np.arange(WIDTH - offsets.max())
                blocked = top[rows[:, None], offsets[:, None] + targets].any(axis=0)
                for column in targets[~blocked]:
                    action = (int(use_hold) * 4 + rotation) * WIDTH + column
                    placements[int(action)] = (use_hold, piece, int(column - left + engine.padding))
                if rotation < 3:
                    piece = engine.rotate(piece, clockwise=False)
        return placements

    def _info(self, placed_delta, reason=None):
        info = {
            "steps": self.steps,
            "placed": self.engine.placed,
            "placed_delta": placed_delta,
            "score": self.score,
            "lines": self.lines,
            "lines_cleared": self.last_lines,
            "game_time_s": self.steps / TICK_RATE if self.settings.mode == "A" else None,
            "end_reason": reason,
        }
        if self.settings.mode == "B":
            self._placements = {} if self._finished else self._enumerate_placements()
            mask = np.zeros(self.action_space.n, dtype=np.int8)
            mask[list(self._placements)] = 1
            info["action_mask"] = mask
        return info

    def step(self, action):
        if self._finished:
            raise gym.error.ResetNeeded("Reset before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Action outside action space: {action!r}")
        engine = self.engine
        placed_before = engine.placed
        if self.settings.mode == "B":
            if action not in self._placements:
                raise ValueError(f"Action is masked: {action}")
            use_hold, piece, x = self._placements[action]
            if use_hold:
                engine.hold()
            engine.active_tetromino, engine.x, engine.y = piece, x, 0
            action = Input.HARD_DROP
        elif action == Input.HOLD:
            engine.hold()
            action = Input.NOOP

        if engine.game_over:
            observation, terminated, self.last_lines = engine._get_obs(), True, 0
        else:
            observation, _, terminated, _, info = engine.step(action)
            self.last_lines = int(info["lines_cleared"])
        self.steps += 1
        self.lines += self.last_lines
        score_delta = int(engine.score(self.last_lines))
        self.score += score_delta
        reward = self.last_lines if self.settings.reward != "score" else score_delta
        if self.settings.reward == "shaped":
            features = board_features(observation["board"])
            potential = -0.01 * float(features[-4] + 4 * features[-3] + features[-2])
            reward += potential - self._potential
            self._potential = potential
        terminated = bool(terminated)
        limit = self.settings.max_steps
        truncated = not terminated and limit is not None and self.steps >= limit
        self._finished = terminated or truncated
        reason = "top_out" if terminated else "step_limit" if truncated else None
        return observation, float(reward), terminated, truncated, self._info(
            engine.placed - placed_before, reason
        )


class FeatureObservation(gym.ObservationWrapper):
    """Optional Type C observation for controlled comparisons."""

    def __init__(self, env: FallingBlocks):
        super().__init__(env)
        high = [HEIGHT] * WIDTH + [HEIGHT, WIDTH * HEIGHT, WIDTH * HEIGHT,
                                  (WIDTH - 1) * HEIGHT, HEIGHT]
        self.observation_space = spaces.Box(
            np.zeros(len(high), dtype=np.int32), np.asarray(high, dtype=np.int32),
            dtype=np.int32,
        )

    def observation(self, observation):
        return board_features(observation["board"], self.env.unwrapped.last_lines)
