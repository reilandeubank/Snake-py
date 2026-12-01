"""Pure-Python Snake logic on a grid. No pygame here, so training can run headless."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from enum import IntEnum


class Direction(IntEnum):
    # Ordered clockwise so that "turn right" is +1 and "turn left" is -1.
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3

    @property
    def delta(self) -> tuple[int, int]:
        return _DELTAS[self]

    def turn_right(self) -> Direction:
        return Direction((self + 1) % 4)

    def turn_left(self) -> Direction:
        return Direction((self - 1) % 4)

    def opposite(self) -> Direction:
        return Direction((self + 2) % 4)


_DELTAS = {
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.UP: (0, -1),
}


class Action(IntEnum):
    """Relative actions used by the agent."""

    STRAIGHT = 0
    RIGHT = 1
    LEFT = 2


def apply_action(direction: Direction, action: int) -> Direction:
    if action == Action.STRAIGHT:
        return direction
    if action == Action.RIGHT:
        return direction.turn_right()
    if action == Action.LEFT:
        return direction.turn_left()
    raise ValueError(f"invalid action {action!r}")


@dataclass(frozen=True)
class Rewards:
    food: float = 10.0
    death: float = -10.0
    # Small shaping term for moving toward/away from the food. Keeps early
    # learning from being purely random-walk, but small enough that it never
    # outweighs survival.
    closer: float = 0.1
    farther: float = -0.15


@dataclass
class StepResult:
    reward: float
    done: bool
    ate: bool
    reason: str = ""  # "wall", "self", "starved" when done


Point = tuple[int, int]


class SnakeGame:
    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        rewards: Rewards | None = None,
        seed: int | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.rewards = rewards or Rewards()
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        cx, cy = self.width // 2, self.height // 2
        self.direction = Direction.UP
        # Head is body[0].
        self.body: deque[Point] = deque([(cx, cy), (cx, cy + 1), (cx, cy + 2)])
        self.occupied: set[Point] = set(self.body)
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self.food: Point = self._place_food()

    def _place_food(self) -> Point:
        free = self.width * self.height - len(self.body)
        if free <= 0:
            return (-1, -1)
        # Rejection sampling is fast while the board is mostly empty...
        if free > len(self.body):
            while True:
                p = (self.rng.randrange(self.width), self.rng.randrange(self.height))
                if p not in self.occupied:
                    return p
        # ...and an explicit list is better once it's mostly full.
        cells = [
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) not in self.occupied
        ]
        return self.rng.choice(cells)

    # ---------------------------------------------------------------- queries
    @property
    def head(self) -> Point:
        return self.body[0]

    @property
    def tail(self) -> Point:
        return self.body[-1]

    @property
    def starve_limit(self) -> int:
        # Long snakes legitimately need more steps to reach food.
        return max(100, 2 * len(self.body)) + self.width * self.height // 2

    def in_bounds(self, p: Point) -> bool:
        return 0 <= p[0] < self.width and 0 <= p[1] < self.height

    def is_blocked(self, p: Point, *, tail_moves: bool = True) -> bool:
        """Would moving the head onto ``p`` next step kill the snake?

        The tail vacates its cell on the same tick the head moves (unless the
        snake is eating), so stepping onto the current tail is safe.
        """
        if not self.in_bounds(p):
            return True
        if p in self.occupied:
            return not (tail_moves and p == self.tail and p != self.food)
        return False

    def next_point(self, direction: Direction, origin: Point | None = None) -> Point:
        x, y = origin or self.head
        dx, dy = direction.delta
        return (x + dx, y + dy)

    # ------------------------------------------------------------------ step
    def step(self, action: int) -> StepResult:
        return self.step_direction(apply_action(self.direction, action))

    def step_direction(self, new_dir: Direction) -> StepResult:
        """Advance one tick moving in an absolute direction (used for human play)."""
        if self.done:
            raise RuntimeError("step() called on a finished game; call reset()")
        if new_dir == self.direction.opposite():
            new_dir = self.direction  # can't reverse into yourself

        old_dist = self._food_distance(self.head)
        self.direction = new_dir
        new_head = self.next_point(new_dir)
        self.steps += 1
        self.steps_since_food += 1

        if not self.in_bounds(new_head):
            return self._die("wall")

        ate = new_head == self.food
        if new_head in self.occupied and not (new_head == self.tail and not ate):
            return self._die("self")

        if not ate:
            self.occupied.discard(self.body.pop())
        self.body.appendleft(new_head)
        self.occupied.add(new_head)

        if ate:
            self.score += 1
            self.steps_since_food = 0
            if len(self.body) == self.width * self.height:
                self.done = True
                return StepResult(self.rewards.food * 10, True, True, "won")
            self.food = self._place_food()
            return StepResult(self.rewards.food, False, True)

        if self.steps_since_food > self.starve_limit:
            return self._die("starved")

        new_dist = self._food_distance(new_head)
        reward = self.rewards.closer if new_dist < old_dist else self.rewards.farther
        return StepResult(reward, False, False)

    def _die(self, reason: str) -> StepResult:
        self.done = True
        return StepResult(self.rewards.death, True, False, reason)

    def _food_distance(self, p: Point) -> int:
        return abs(p[0] - self.food[0]) + abs(p[1] - self.food[1])
