"""Double DQN agent with a target network, replay buffer, and full checkpointing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AgentConfig:
    state_size: int
    n_actions: int = 3
    hidden: int = 256
    lr: float = 5e-4
    gamma: float = 0.95
    batch_size: int = 256
    buffer_size: int = 100_000
    warmup_steps: int = 2_000  # random-ish experience before learning starts
    train_every: int = 1  # gradient step every N env steps
    target_sync: int = 2_000  # hard-copy online -> target every N gradient steps
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 60_000
    grad_clip: float = 10.0


class QNet(nn.Module):
    def __init__(self, state_size: int, hidden: int, n_actions: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


@dataclass
class ReplayBuffer:
    capacity: int
    state_size: int
    pos: int = 0
    size: int = 0
    states: np.ndarray = field(init=False)
    actions: np.ndarray = field(init=False)
    rewards: np.ndarray = field(init=False)
    next_states: np.ndarray = field(init=False)
    dones: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.states = np.zeros((self.capacity, self.state_size), np.float32)
        self.next_states = np.zeros((self.capacity, self.state_size), np.float32)
        self.actions = np.zeros(self.capacity, np.int64)
        self.rewards = np.zeros(self.capacity, np.float32)
        self.dones = np.zeros(self.capacity, np.float32)

    def add(self, s, a, r, s2, done) -> None:
        i = self.pos
        self.states[i], self.actions[i], self.rewards[i] = s, a, r
        self.next_states[i], self.dones[i] = s2, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=n)
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_states[idx]),
            torch.from_numpy(self.dones[idx]),
        )

    def state_dict(self) -> dict:
        n = self.size
        # Store in chronological-ish order; only the filled part.
        return {
            "pos": self.pos,
            "size": n,
            "states": self.states[:n].copy(),
            "actions": self.actions[:n].copy(),
            "rewards": self.rewards[:n].copy(),
            "next_states": self.next_states[:n].copy(),
            "dones": self.dones[:n].copy(),
        }

    def load_state_dict(self, d: dict) -> None:
        n = min(d["size"], self.capacity)
        for name in ("states", "actions", "rewards", "next_states", "dones"):
            getattr(self, name)[:n] = d[name][:n]
        self.size = n
        self.pos = d["pos"] % self.capacity if n == self.capacity else n


class DQNAgent:
    def __init__(self, config: AgentConfig, seed: int | None = None) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.online = QNet(config.state_size, config.hidden, config.n_actions)
        self.target = QNet(config.state_size, config.hidden, config.n_actions)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size, config.state_size)
        self.env_steps = 0
        self.grad_steps = 0

    # ---------------------------------------------------------------- acting
    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.env_steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.cfg.n_actions))
        q = self.online(torch.from_numpy(state).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    # -------------------------------------------------------------- learning
    def observe(self, s, a, r, s2, done) -> float | None:
        """Store a transition and (maybe) take a gradient step. Returns loss if trained."""
        self.buffer.add(s, a, r, s2, done)
        self.env_steps += 1
        if self.buffer.size < max(self.cfg.warmup_steps, self.cfg.batch_size):
            return None
        if self.env_steps % self.cfg.train_every:
            return None
        return self._learn()

    def _learn(self) -> float:
        c = self.cfg
        s, a, r, s2, d = self.buffer.sample(c.batch_size, self.rng)

        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Double DQN: online net picks the action, target net evaluates it.
            best = self.online(s2).argmax(dim=1, keepdim=True)
            q_next = self.target(s2).gather(1, best).squeeze(1)
            target = r + c.gamma * q_next * (1.0 - d)

        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % c.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    # ----------------------------------------------------------- persistence
    def state_dict(self, include_buffer: bool = True) -> dict:
        d = {
            "config": asdict(self.cfg),
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "env_steps": self.env_steps,
            "grad_steps": self.grad_steps,
            "rng": self.rng.bit_generator.state,
        }
        if include_buffer:
            d["buffer"] = self.buffer.state_dict()
        return d

    def load_state_dict(self, d: dict) -> None:
        self.online.load_state_dict(d["online"])
        self.target.load_state_dict(d.get("target", d["online"]))
        if "optimizer" in d:
            self.optimizer.load_state_dict(d["optimizer"])
        self.env_steps = d.get("env_steps", 0)
        self.grad_steps = d.get("grad_steps", 0)
        if "rng" in d:
            self.rng.bit_generator.state = d["rng"]
        if "buffer" in d:
            self.buffer.load_state_dict(d["buffer"])

    @classmethod
    def from_checkpoint(cls, path, **overrides) -> DQNAgent:
        d = torch.load(path, map_location="cpu", weights_only=False)
        cfg = AgentConfig(**{**d["config"], **overrides})
        agent = cls(cfg)
        agent.load_state_dict(d)
        return agent
