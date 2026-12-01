"""Turn a game state into the feature vector the Q-network sees."""

from __future__ import annotations

import numpy as np

from .game import Action, Direction, Point, SnakeGame, apply_action

_NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))
ACTIONS = (Action.STRAIGHT, Action.RIGHT, Action.LEFT)

# Keep this in sync with encode_state().
STATE_SIZE = 3 + 4 + 4 + 3 + 3 + 1  # danger, dir, food, space, tail, length


def _flood(game: SnakeGame, new_head: Point) -> tuple[int, bool]:
    """Simulate moving the head to ``new_head``; return (reachable cells, can reach tail).

    Reaching your own tail is the classic "I'm not trapped" signal: as long as
    you can follow it, you can keep surviving.
    """
    ate = new_head == game.food
    blocked = set(game.occupied)
    if not ate:
        blocked.discard(game.tail)
    blocked.add(new_head)
    # Tail after the move (the old tail is gone unless we grew).
    new_tail = game.body[-1] if ate else game.body[-2]

    w, h = game.width, game.height
    seen = {new_head}
    stack = [new_head]
    count = 0
    tail_reachable = False
    while stack:
        x, y = stack.pop()
        for dx, dy in _NEIGHBORS:
            n = (x + dx, y + dy)
            if n == new_tail:
                tail_reachable = True
            if n in seen or n in blocked or not (0 <= n[0] < w and 0 <= n[1] < h):
                continue
            seen.add(n)
            stack.append(n)
            count += 1
    return count, tail_reachable


def encode_state(game: SnakeGame) -> np.ndarray:
    hx, hy = game.head
    fx, fy = game.food
    d = game.direction
    free_total = max(1, game.width * game.height - len(game.body))

    danger = []
    space = []
    tail = []
    for action in ACTIONS:
        nd = apply_action(d, action)
        p = game.next_point(nd)
        blocked = game.is_blocked(p)
        danger.append(float(blocked))
        if blocked:
            space.append(0.0)
            tail.append(0.0)
        else:
            reach, tail_ok = _flood(game, p)
            space.append(reach / free_total)
            tail.append(float(tail_ok))

    direction = [float(d == x) for x in Direction]
    food = [
        float(fx < hx),  # food left
        float(fx > hx),  # food right
        float(fy < hy),  # food up
        float(fy > hy),  # food down
    ]
    length = [len(game.body) / (game.width * game.height)]

    return np.array(danger + direction + food + space + tail + length, dtype=np.float32)
