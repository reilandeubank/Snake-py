import numpy as np
import pytest

from snake_rl.agent import AgentConfig, DQNAgent
from snake_rl.features import STATE_SIZE, encode_state
from snake_rl.game import Action, Direction, SnakeGame


def test_all_three_actions_change_heading():
    # Regression: the original only applied the "turn left" branch, so the
    # agent effectively had two actions and could only learn to circle.
    for action, expected in [
        (Action.STRAIGHT, Direction.UP),
        (Action.RIGHT, Direction.RIGHT),
        (Action.LEFT, Direction.LEFT),
    ]:
        g = SnakeGame(seed=0)
        g.step(action)
        assert g.direction == expected


def test_wall_death():
    g = SnakeGame(10, 10, seed=0)
    for _ in range(20):
        r = g.step(Action.STRAIGHT)
        if r.done:
            break
    assert r.done and r.reason == "wall"


def test_self_collision():
    g = SnakeGame(10, 10, seed=0)
    g.body.extend([(5, 8), (5, 9), (6, 9)])  # make it long enough to bite itself
    g.occupied = set(g.body)
    g.food = (0, 0)
    g.step(Action.RIGHT)
    g.step(Action.RIGHT)
    r = g.step(Action.RIGHT)
    assert r.done and r.reason == "self"


def test_moving_into_tail_is_safe():
    g = SnakeGame(10, 10, seed=0)
    # 2x2 loop: head (5,5) up-facing, tail at (4,5) -> turning left hits tail cell.
    g.body.clear()
    g.body.extend([(5, 5), (5, 6), (4, 6), (4, 5)])
    g.occupied = set(g.body)
    g.direction = Direction.UP
    g.food = (0, 0)
    r = g.step(Action.LEFT)
    assert not r.done


def test_eating_grows_and_respawns_food_off_snake():
    g = SnakeGame(10, 10, seed=0)
    g.food = g.next_point(g.direction)
    n = len(g.body)
    r = g.step(Action.STRAIGHT)
    assert r.ate and g.score == 1 and len(g.body) == n + 1
    assert g.food not in g.occupied


def test_cannot_reverse():
    g = SnakeGame(seed=0)
    g.step_direction(Direction.DOWN)
    assert g.direction == Direction.UP


def test_features_shape_and_danger():
    g = SnakeGame(10, 10, seed=0)
    s = encode_state(g)
    assert s.shape == (STATE_SIZE,)
    g.body.clear()
    g.body.extend([(5, 0), (5, 1), (5, 2)])
    g.occupied = set(g.body)
    g.food = (9, 9)
    s = encode_state(g)
    assert s[0] == 1.0  # wall straight ahead


def test_checkpoint_roundtrip(tmp_path):
    import torch

    a = DQNAgent(AgentConfig(state_size=STATE_SIZE, warmup_steps=10, batch_size=8), seed=0)
    s = np.zeros(STATE_SIZE, np.float32)
    for _ in range(20):
        a.observe(s, 1, 1.0, s, False)
    p = tmp_path / "c.pt"
    torch.save(a.state_dict(), p)
    b = DQNAgent.from_checkpoint(p)
    assert b.env_steps == 20 and b.buffer.size == 20
    for k, v in a.online.state_dict().items():
        assert torch.equal(v, b.online.state_dict()[k])
    assert a.act(s, greedy=True) == b.act(s, greedy=True)
