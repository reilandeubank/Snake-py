"""Pygame front-end. Imported lazily so headless training never touches SDL."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

from .game import Direction, SnakeGame  # noqa: E402

BG = (24, 26, 33)
GRID = (32, 35, 44)
SNAKE_HEAD = (120, 230, 120)
SNAKE_BODY = (40, 170, 70)
FOOD = (230, 70, 70)
TEXT = (220, 220, 220)
DIM = (130, 130, 140)

HUD_HEIGHT = 56

KEY_DIRECTIONS = {
    pygame.K_UP: Direction.UP,
    pygame.K_w: Direction.UP,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_s: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
    pygame.K_a: Direction.LEFT,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_d: Direction.RIGHT,
}


class Renderer:
    def __init__(self, width: int, height: int, cell: int = 28, title: str = "Snake") -> None:
        pygame.init()
        self.cell = cell
        self.size = (width * cell, height * cell + HUD_HEIGHT)
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("monospace", 18, bold=True)
        self.small = pygame.font.SysFont("monospace", 14)
        self.clock = pygame.time.Clock()

    def poll(self) -> list:
        """Return a list of events: 'quit', 'faster', 'slower', 'toggle', 'pause',
        'restart', or a Direction for movement keys."""
        out: list = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                out.append("quit")
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k in (pygame.K_ESCAPE, pygame.K_q):
                    out.append("quit")
                elif k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_PERIOD):
                    out.append("faster")
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_COMMA):
                    out.append("slower")
                elif k == pygame.K_v:
                    out.append("toggle")
                elif k in (pygame.K_SPACE, pygame.K_p):
                    out.append("pause")
                elif k == pygame.K_r:
                    out.append("restart")
                elif k in KEY_DIRECTIONS:
                    out.append(KEY_DIRECTIONS[k])
        return out

    def draw(self, game: SnakeGame, hud: str = "", sub: str = "", banner: str = "") -> None:
        c = self.cell
        s = self.screen
        s.fill(BG)
        top = HUD_HEIGHT
        for x in range(game.width):
            for y in range(game.height):
                if (x + y) % 2:
                    pygame.draw.rect(s, GRID, (x * c, top + y * c, c, c))

        fx, fy = game.food
        if fx >= 0:
            pygame.draw.rect(s, FOOD, (fx * c + 3, top + fy * c + 3, c - 6, c - 6), border_radius=c // 3)

        for i, (x, y) in enumerate(game.body):
            color = SNAKE_HEAD if i == 0 else SNAKE_BODY
            pygame.draw.rect(s, color, (x * c + 1, top + y * c + 1, c - 2, c - 2), border_radius=5)

        s.blit(self.font.render(hud or f"Score {game.score}", True, TEXT), (10, 8))
        if sub:
            s.blit(self.small.render(sub, True, DIM), (10, 32))

        if banner:
            text = self.font.render(banner, True, TEXT)
            rect = text.get_rect(center=(self.size[0] // 2, top + game.height * c // 2))
            pygame.draw.rect(s, BG, rect.inflate(24, 16), border_radius=8)
            s.blit(text, rect)

        pygame.display.flip()

    def draw_paused(self, message: str) -> None:
        self.screen.fill(BG)
        text = self.font.render(message, True, DIM)
        self.screen.blit(text, text.get_rect(center=(self.size[0] // 2, self.size[1] // 2)))
        pygame.display.flip()

    def tick(self, fps: float) -> None:
        self.clock.tick(fps)

    def close(self) -> None:
        pygame.quit()
