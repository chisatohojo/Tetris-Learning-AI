import io
import json

import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from falling_blocks.__main__ import Window, play_episode, random_action
from falling_blocks.env import FallingBlocks, FeatureObservation, Input, Settings, board_features
from falling_blocks.replay import Recorder, verify


def set_piece(env, name):
    env.engine.active_tetromino = env.engine.tetrominoes["IOTSZJL".index(name)]
    env.engine.reset_tetromino_position()


@pytest.mark.parametrize("mode", ["A", "B"])
def test_spaces_and_steps(mode):
    env = FallingBlocks(Settings(mode))
    if mode == "A":
        check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=0)
    assert env.observation_space.contains(observation)
    assert env.action_space.n == (8 if mode == "A" else 80)
    action = random_action(env, info, np.random.default_rng(9))
    assert env.action_space.contains(action)
    observation, reward, terminated, truncated, _ = env.step(action)
    assert env.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert not terminated and not truncated
    with pytest.raises(ValueError, match="outside"):
        env.step(env.action_space.n)


def test_seven_bag_and_visible_queue():
    env = FallingBlocks()
    observation, _ = env.reset(seed=25)
    queue = env.engine.queue
    pieces = [int(observation["current"]), *(int(queue.get_next_tetromino()) + 2
                                             for _ in range(20))]
    assert observation["next"].tolist() == pieces[1:5]
    for start in (0, 7, 14):
        assert sorted(pieces[start:start + 7]) == list(range(2, 9))


def test_collision_rotation_and_gravity():
    env = FallingBlocks()
    env.reset(seed=4)
    set_piece(env, "T")
    engine = env.engine
    original = engine.active_tetromino.matrix.copy()
    env.step(Input.CLOCKWISE)
    np.testing.assert_array_equal(engine.active_tetromino.matrix, np.rot90(original, -1))
    assert engine.y == 1
    env.step(Input.SOFT_DROP)
    assert engine.y == 3
    set_piece(env, "I")
    engine.active_tetromino = engine.rotate(engine.active_tetromino, clockwise=False)
    engine.x = engine.padding - 2
    assert not engine.collision(engine.active_tetromino, engine.x, engine.y)
    assert engine.collision(engine.active_tetromino, engine.x - 1, engine.y)
    orientation = engine.active_tetromino.matrix.copy()
    env.step(Input.LEFT)
    env.step(Input.CLOCKWISE)
    assert engine.x == engine.padding - 2
    np.testing.assert_array_equal(engine.active_tetromino.matrix, orientation)


@pytest.mark.parametrize(("reward_mode", "expected"), [("score", 10), ("lines", 1), ("shaped", 1)])
def test_drop_line_clear_and_score(reward_mode, expected):
    env = FallingBlocks(Settings(reward=reward_mode))
    env.reset(seed=2)
    set_piece(env, "I")
    engine = env.engine
    board = engine.crop_padding(engine.board)
    board[-1] = 3
    column = engine.x - engine.padding
    board[-1, column:column + 4] = 0
    observation, reward, terminated, _, info = env.step(Input.HARD_DROP)
    assert info["placed_delta"] == 1
    assert info["lines"] == 1 and info["score"] == 10
    assert reward == expected
    assert not terminated and not observation["board"].any()


def test_hold_limit_swap_and_orientation():
    env = FallingBlocks()
    env.reset(seed=1)
    set_piece(env, "T")
    env.step(Input.CLOCKWISE)
    saved = env.engine.active_tetromino.matrix.copy()
    observation, _, _, _, info = env.step(Input.HOLD)
    np.testing.assert_array_equal(observation["hold"][:3, :3], saved)
    assert info["placed"] == 0 and not observation["can_hold"]
    current = observation["current"]
    observation, *_ = env.step(Input.HOLD)
    assert observation["current"] == current
    observation, *_ = env.step(Input.HARD_DROP)
    assert observation["can_hold"]
    env.step(Input.HOLD)
    np.testing.assert_array_equal(env.engine.active_tetromino.matrix, saved)


@pytest.mark.parametrize("action", [Input.HARD_DROP, Input.HOLD])
def test_spawn_collision_terminates_and_counts_lock(action):
    env = FallingBlocks()
    env.reset(seed=5)
    engine = env.engine
    set_piece(env, "O")
    engine.x = engine.padding
    engine.crop_padding(engine.board)[:4, 3:8] = 2
    observation, _, terminated, truncated, info = env.step(action)
    assert terminated and not truncated and info["end_reason"] == "top_out"
    assert info["placed"] == int(action == Input.HARD_DROP)
    assert not observation["active"].any()
    with pytest.raises(ResetNeeded):
        env.step(action)


def test_placement_mask_against_collision_and_hold():
    env = FallingBlocks(Settings("B"))
    env.reset(seed=5)
    set_piece(env, "I")
    engine = env.engine
    engine.crop_padding(engine.board)[1, 0] = 2
    mask = env._info(0)["action_mask"]
    for action in range(80):
        use_hold, remainder = divmod(action, 40)
        rotation, column = divmod(remainder, 10)
        piece = engine.tetrominoes[engine.queue.get_queue()[0]] if use_hold else engine.active_tetromino
        use_hold_blocked = use_hold and engine.collision(
            piece, engine.width_padded // 2 - piece.matrix.shape[1] // 2, 0
        )
        for _ in range(rotation):
            piece = engine.rotate(piece, clockwise=False)
        occupied_columns = np.nonzero(piece.matrix)[1]
        x = engine.padding + column - occupied_columns.min()
        assert bool(mask[action]) == (
            not use_hold_blocked and not engine.collision(piece, x, 0)
        )
    assert mask[0] == mask[9] == 0
    with pytest.raises(ValueError, match="masked"):
        env.step(0)
    observation, _, _, _, info = env.step(41)
    assert info["placed_delta"] == 1
    assert np.count_nonzero(observation["hold"]) == 4


def test_features_and_time_limit():
    env = FeatureObservation(FallingBlocks(Settings("A", max_steps=1)))
    observation, _ = env.reset(seed=0)
    assert env.observation_space.contains(observation)
    _, _, terminated, truncated, info = env.step(Input.NOOP)
    assert not terminated and truncated and info["end_reason"] == "step_limit"
    assert info["game_time_s"] == 0.125
    board = np.zeros((20, 10), np.uint8)
    board[-3, 0] = 2
    assert board_features(board, 2)[-5:].tolist() == [3, 3, 2, 3, 2]


@pytest.mark.parametrize("mode", ["A", "B"])
@pytest.mark.parametrize("seed", [0, 9182])
def test_reproducibility_and_replay(mode, seed):
    env = FallingBlocks(Settings(mode, max_steps=50))
    headless = io.StringIO()
    play_episode(env, seed, 1, np.random.default_rng(seed), stream=headless)
    env.reset(seed=144)
    second = io.StringIO()
    play_episode(env, seed, 1, np.random.default_rng(seed), stream=second)
    def stable_rows(stream):
        return [{key: value for key, value in json.loads(line).items() if key != "elapsed_s"}
                for line in stream.getvalue().splitlines()]
    assert stable_rows(headless) == stable_rows(second)
    headless.seek(0)
    footer = verify(headless)
    assert footer["reason"] in {"step_limit", "top_out"}
    rows = stable_rows(second)
    rows[1]["reward"] += 1
    with pytest.raises(ValueError, match="diverged at step 1"):
        verify(io.StringIO("\n".join(map(json.dumps, rows))))


def test_rendering_does_not_change_replay():
    from falling_blocks.render import Renderer, VIDEO_SIZE

    env = FallingBlocks(Settings("B", max_steps=10))
    seed = 13
    stream = io.StringIO()
    play_episode(env, seed, 1, np.random.default_rng(seed), stream=stream)
    stream.seek(0)
    viewer = Renderer(VIDEO_SIZE)
    frames = []
    def present(observation, info):
        frames.append(viewer.rgb(observation, info).shape)
    footer = verify(stream, present)
    assert frames == [(1080, 1920, 3)] * (footer["steps"] + 1)


def test_manual_keyboard_event_loop(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = FallingBlocks(Settings(max_steps=3))
    stream = io.StringIO()
    with Window() as window:
        pg = window.pygame
        for key in (pg.K_LEFT, pg.K_c, pg.K_SPACE):
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))
        result = play_episode(env, 1, 1, None, manual=True, window=window, stream=stream)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [row["action"] for row in rows[1:-1]] == [Input.LEFT, Input.HOLD, Input.HARD_DROP]
    assert result["placed"] == 1


def test_quit_replay_and_missing_footer():
    env = FallingBlocks()
    observation, info = env.reset(seed=1)
    stream = io.StringIO()
    recorder = Recorder(stream, env, observation, info, {"policy": "manual"})
    result = env.step(Input.LEFT)
    recorder.step(Input.LEFT, result)
    with pytest.raises(ValueError, match="footer"):
        verify(io.StringIO(stream.getvalue()))
    recorder.finish("user_quit", 1)
    stream.seek(0)
    assert verify(stream)["reason"] == "user_quit"


@pytest.mark.parametrize("mode", ["A", "B"])
def test_long_random_run(mode):
    env = FallingBlocks(Settings(mode))
    rng = np.random.default_rng(356)
    observation, info = env.reset(seed=101)
    episodes = placements = 0
    for _ in range(12_000):
        action = random_action(env, info, rng)
        observation, _, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(observation)
        placements += info["placed_delta"]
        if terminated or truncated:
            episodes += 1
            observation, info = env.reset()
    assert episodes > 5 and placements > 100
