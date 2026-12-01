# Snake-py

Snake in Python with PyGame, plus a Deep Q-Network (PyTorch) that learns to play it.

## Setup

With Nix (Python, uv and the shared libraries the wheels need):

```sh
nix develop        # or `direnv allow` to use the included .envrc
```

The shell hook runs `uv sync` and activates `.venv`. Without Nix, any Python ≥ 3.12 plus [uv](https://docs.astral.sh/uv/) works:

```sh
uv sync
```

Torch comes from the CPU-only index, because the network is tiny. To use CUDA wheels instead, remove the `[tool.uv.sources]`/`[[tool.uv.index]]` sections in `pyproject.toml`.

## Usage

```sh
snake play                      # play it yourself (arrows/WASD, R restart, Q quit)

snake train                     # train run "default"; Ctrl-C saves a checkpoint
snake train                     # ...run it again and it resumes where it left off
snake train --run big --width 30 --height 30 --episodes 3000
snake train --render            # watch while it trains; press V to toggle fast mode

snake watch                     # watch the best saved model play
snake eval --games 200          # headless benchmark of the best model
snake plot                      # regenerate runs/<run>/progress.png
```

Outside the dev shell, use `uv run snake ...`.

Window keys: `+`/`-` change speed, `space` pauses, `V` toggles rendering while training, `Q`/`Esc` quits.

### What gets saved

Each run lives in `runs/<name>/`:

| file | contents |
| --- | --- |
| `checkpoint.pt` | everything needed to resume: online and target nets, optimizer, epsilon schedule position, replay buffer, RNG, stats |
| `best.pt` | the weights with the best 100-game rolling average (used by `watch`/`eval`) |
| `metrics.csv` | one row per episode (score, cause of death, epsilon, loss, …) |
| `progress.png` | score plot, refreshed every `--save-every` episodes |
| `config.json` | board size and hyperparameters |

## How the agent works

- **Actions** are relative: straight, turn right, turn left.
- **State** (18 features): danger straight/right/left, heading, which way the food is, and for each of the 3 moves a flood fill of how much free space is still reachable and whether the tail can still be reached. The flood-fill features keep the snake from turning into pockets of its own body.
- **Rewards**: +10 for an apple, −10 for dying (or starving if it goes too long without eating), plus a small ±0.1 for moving toward or away from the food.
- **Learning**: Double DQN with a target network, Huber loss, a 100k replay buffer, and epsilon annealed linearly from 1.0 to 0.01.

## Tests

```sh
uv run pytest
```
