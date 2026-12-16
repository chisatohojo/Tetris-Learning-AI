"""Original procedural artwork. Draw to a surface independently of the window."""

import pygame

from .env import HEIGHT, WIDTH, Engine

SIZE = (960, 540)
VIDEO_SIZE = (1920, 1080)
VIDEO_FPS = 60

BACKGROUND = "#182023"
PANEL = "#263136"
WELL = "#101719"
GRID = "#2c393c"
INK = "#f3ecdc"
MUTED = "#aebcb5"
PALETTE = ("", "", "#e5b979", "#bc7a87", "#83bdb0", "#a8afdf",
           "#c1c984", "#df9274", "#86a5b9")


class Renderer:
    def __init__(self, size=SIZE):
        pygame.font.init()
        self.surface = pygame.Surface(size)
        self.scale = min(size[0] / SIZE[0], size[1] / SIZE[1])
        self.offset = tuple(round((actual - base * self.scale) / 2)
                            for actual, base in zip(size, SIZE))
        self.fonts = {
            px: pygame.font.SysFont("segoeui", round(px * self.scale), bold=px >= 25)
            for px in (15, 17, 20, 25, 36)
        }
        self.previews = tuple(piece.matrix * (index + 2)
                              for index, piece in enumerate(Engine.TETROMINOES))

    def _position(self, x, y):
        return (self.offset[0] + round(x * self.scale),
                self.offset[1] + round(y * self.scale))

    def _rect(self, color, x, y, width, height, radius=0):
        pygame.draw.rect(
            self.surface, color,
            (*self._position(x, y), round(width * self.scale), round(height * self.scale)),
            border_radius=round(radius * self.scale),
        )

    def _text(self, value, x, y, size=17, color=INK):
        self.surface.blit(self.fonts[size].render(str(value), True, color),
                          self._position(x, y))

    def _tiles(self, matrix, x, y, cell):
        for row, column in zip(*matrix.nonzero()):
            tile = int(matrix[row, column])
            self._rect(PALETTE[tile], x + int(column) * cell + 1,
                       y + int(row) * cell + 1, cell - 2, cell - 2, 3)

    def draw(self, observation, info, *, episode=1, manual=False):
        self.surface.fill(BACKGROUND)
        self._text("FALLING BLOCKS", 46, 26, 36)
        self._text(f"EPISODE {episode:02d}", 730, 40, 17, MUTED)
        self._rect(PANEL, 46, 104, 260, 360, 12)
        self._rect(WELL, 352, 76, 256, 444, 12)
        self._rect(PANEL, 650, 104, 264, 360, 12)
        cell, x, y = 21, 375, 88
        for row in range(HEIGHT):
            for column in range(WIDTH):
                self._rect(GRID, x + column * cell, y + row * cell, cell - 1, cell - 1, 2)
        self._tiles(observation["board"], x, y, cell)
        self._tiles(observation["active"], x, y, cell)
        for row, (label, key) in enumerate((("Score", "score"), ("Lines", "lines"),
                                            ("Pieces placed", "placed"), ("Steps", "steps"))):
            top = 124 + row * 59
            self._text(label, 68, top, 15, MUTED)
            self._text(info[key], 68, top + 19, 25)
        state = {"top_out": "Top out", "step_limit": "Step limit"}.get(info["end_reason"])
        if state:
            self._text(state, 68, 381, 20)
        elif info["game_time_s"] is not None:
            self._text(f"Game time  {info['game_time_s']:.1f} s", 68, 381, 17)
        self._text("HOLD", 672, 124, 17, MUTED)
        self._tiles(observation["hold"], 672, 158, 16)
        self._text("Ready" if observation["can_hold"] else "Locked", 760, 162, 15, MUTED)
        self._text("NEXT", 672, 235, 17, MUTED)
        for index, piece in enumerate(observation["next"]):
            left, top = 672 + 112 * (index % 2), 275 + 57 * (index // 2)
            self._text('IOTSZJL'[int(piece) - 2], left, top, 20)
            self._tiles(self.previews[int(piece) - 2], left + 24, top, 12)
        if manual:
            self._text("Arrows: move / rotate / down", 46, 476, 15, MUTED)
            self._text("Z: rotate   Space: drop   C: hold", 46, 502, 15, MUTED)
            self._text("Esc: quit", 650, 476, 15, MUTED)
        return self.surface

    def rgb(self, observation, info, **kwargs):
        """Copy a scene into an H×W×3 RGB array for off-screen frame consumers."""
        return pygame.surfarray.array3d(self.draw(observation, info, **kwargs)).swapaxes(0, 1)
