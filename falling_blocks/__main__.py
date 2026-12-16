"""Manual play, random play and replay verification."""

import argparse
import json
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from .env import TICK_RATE, FallingBlocks, Input, Settings
from .replay import Recorder, verify


def random_action(env, info, rng):
    if env.settings.mode == "B":
        return int(rng.choice(np.flatnonzero(info["action_mask"])))
    return int(rng.integers(env.action_space.n))


class Window:
    def __enter__(self):
        import pygame
        from .render import Renderer, SIZE

        self.pygame = pygame
        pygame.display.init()
        self.screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Falling Blocks Lab")
        self.renderer = Renderer()
        self.clock = pygame.time.Clock()
        self.keys = deque(maxlen=32)
        self.controls = {
            pygame.K_LEFT: Input.LEFT, pygame.K_RIGHT: Input.RIGHT,
            pygame.K_DOWN: Input.SOFT_DROP, pygame.K_UP: Input.CLOCKWISE,
            pygame.K_z: Input.COUNTERCLOCKWISE, pygame.K_SPACE: Input.HARD_DROP,
            pygame.K_c: Input.HOLD,
        }
        return self

    def __exit__(self, *_):
        self.pygame.display.quit()

    def poll(self):
        pg = self.pygame
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                return False
            if event.type == pg.KEYDOWN and event.key in self.controls:
                self.keys.append(self.controls[event.key])
        return True

    def draw(self, observation, info, **kwargs):
        self.screen.blit(self.renderer.draw(observation, info, **kwargs), (0, 0))
        self.pygame.display.flip()


def play_episode(env, seed, episode, rng, *, manual=False, window=None, stream=None):
    observation, info = env.reset(seed=seed)
    policy = "manual" if manual else "random"
    recorder = Recorder(stream, env, observation, info, {
        "policy": policy, "policy_seed": None if manual else seed,
        "episode": episode, "window": window is not None,
    }) if stream is not None else None
    tick = 1 / TICK_RATE
    start = perf_counter()
    deadline = start + tick
    while not info["end_reason"]:
        if window is not None:
            if not window.poll():
                break
            window.draw(observation, info, episode=episode, manual=manual)
            if perf_counter() < deadline:
                window.clock.tick(60)
                continue
            deadline = perf_counter() + tick
        if manual:
            action = window.keys.popleft() if window.keys else Input.NOOP
        else:
            action = random_action(env, info, rng)
        result = env.step(action)
        observation, _, _, _, info = result
        if recorder:
            recorder.step(action, result)
    if window is not None and info["end_reason"]:
        window.draw(observation, info, episode=episode, manual=manual)
    reason = info["end_reason"] or "user_quit"
    if recorder:
        recorder.finish(reason, info["steps"])
    return {
        **{key: value for key, value in info.items() if key != "action_mask"},
        "end_reason": reason, "episode": episode, "seed": env.episode_seed,
        "elapsed_s": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("manual", "random"):
        play = commands.add_parser(command)
        play.add_argument("--seed", type=int, default=0)
        play.add_argument("--max-steps", type=int)
        play.add_argument("--reward", choices=["score", "lines", "shaped"], default="score")
        play.add_argument("--record", type=Path)
        if command == "random":
            play.add_argument("--mode", choices=["A", "B"], default="A")
            play.add_argument("--show", action="store_true")
            play.add_argument("--episodes", type=int, default=1)
    replay = commands.add_parser("replay")
    replay.add_argument("path", type=Path)
    replay.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.command == "replay":
        with args.path.open(encoding="utf-8") as stream:
            if args.show:
                with Window() as window:
                    def present(observation, info):
                        if not window.poll():
                            raise KeyboardInterrupt
                        window.draw(observation, info)
                        window.clock.tick(TICK_RATE)

                    try:
                        result = verify(stream, present)
                    except KeyboardInterrupt:
                        print("Playback stopped")
                        return
            else:
                result = verify(stream)
        print(json.dumps(result))
        return
    manual = args.command == "manual"
    episodes = getattr(args, "episodes", 1)
    if args.seed < 0 or episodes < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("seed must be non-negative, episodes and max-steps must be positive")
    if args.record and episodes != 1:
        parser.error("--record requires a single episode")
    env = FallingBlocks(Settings(getattr(args, "mode", "A"), args.reward, args.max_steps))
    record_file = nullcontext()
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        record_file = args.record.open("x", encoding="utf-8")
    with record_file as stream, (Window() if manual or args.show else nullcontext()) as window:
        for index in range(episodes):
            seed = args.seed + index
            result = play_episode(env, seed, index + 1, np.random.default_rng(seed),
                                  manual=manual, window=window, stream=stream)
            print(json.dumps(result))
            if result["end_reason"] == "user_quit":
                break


if __name__ == "__main__":
    main()
