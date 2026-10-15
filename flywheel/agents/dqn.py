"""A small double-DQN, sized for the PointMaze norm experiments.

Nothing exotic: an MLP Q-network, a target network, uniform replay and
epsilon-greedy exploration.  The point of these experiments is what the
*reward* does when norms are added, so the learner is kept deliberately
plain and identical across every condition.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DQNConfig:
    obs_dim: int = 4
    n_actions: int = 8
    hidden: int = 128
    gamma: float = 0.98
    lr: float = 1e-3
    buffer_size: int = 200_000
    batch_size: int = 128
    warmup: int = 2_000
    train_every: int = 2
    target_every: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 40_000
    grad_clip: float = 10.0
    seed: int = 0


class ReplayBuffer:
    """Fixed-capacity uniform replay, backed by preallocated arrays."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.n = 0
        self.ptr = 0
        self.rng = np.random.RandomState(seed)

    def push(self, obs, act, rew, next_obs, done):
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.done[i] = float(done)
        self.ptr = (i + 1) % self.capacity
        self.n = min(self.n + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.randint(0, self.n, size=batch_size)
        return (self.obs[idx], self.act[idx], self.rew[idx],
                self.next_obs[idx], self.done[idx])

    def __len__(self) -> int:
        return self.n


class DQNAgent:
    """Double DQN with a target network and epsilon-greedy exploration."""

    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.rng = np.random.RandomState(cfg.seed)

        def make_net():
            return nn.Sequential(
                nn.Linear(cfg.obs_dim, cfg.hidden), nn.ReLU(),
                nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU(),
                nn.Linear(cfg.hidden, cfg.n_actions),
            )

        self.q = make_net()
        self.target = make_net()
        self.target.load_state_dict(self.q.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.obs_dim, cfg.seed)
        self.steps = 0
        self.updates = 0
        self.last_loss = float("nan")

    # -- policy ----------------------------------------------------
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def act(self, obs: np.ndarray, eps: Optional[float] = None) -> int:
        eps = self.epsilon() if eps is None else eps
        if self.rng.rand() < eps:
            return int(self.rng.randint(self.cfg.n_actions))
        return self.act_greedy(obs)

    def act_greedy(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            q = self.q(torch.from_numpy(
                np.asarray(obs, dtype=np.float32)[None, :]))
        return int(q.argmax(dim=1).item())

    def act_batch(self, obs: np.ndarray, eps: Optional[float] = None) -> np.ndarray:
        """Vectorised epsilon-greedy over a stack of observations."""
        eps = self.epsilon() if eps is None else eps
        obs = np.asarray(obs, dtype=np.float32)
        with torch.no_grad():
            q = self.q(torch.from_numpy(obs))
        acts = q.argmax(dim=1).numpy().astype(np.int64)
        explore = self.rng.rand(len(obs)) < eps
        if explore.any():
            acts[explore] = self.rng.randint(
                self.cfg.n_actions, size=int(explore.sum()))
        return acts

    # -- learning --------------------------------------------------
    def observe(self, obs, act, rew, next_obs, done):
        self.buffer.push(obs, act, rew, next_obs, done)
        self.steps += 1

    def maybe_train(self) -> None:
        c = self.cfg
        if len(self.buffer) < max(c.warmup, c.batch_size):
            return
        if self.steps % c.train_every != 0:
            return
        self.train_step()

    def train_step(self) -> float:
        c = self.cfg
        obs, act, rew, next_obs, done = self.buffer.sample(c.batch_size)
        obs_t = torch.from_numpy(obs)
        next_t = torch.from_numpy(next_obs)
        act_t = torch.from_numpy(act)
        rew_t = torch.from_numpy(rew)
        done_t = torch.from_numpy(done)

        q_sa = self.q(obs_t).gather(1, act_t[:, None]).squeeze(1)
        with torch.no_grad():
            # Double DQN: online net picks the action, target net scores it.
            best = self.q(next_t).argmax(dim=1, keepdim=True)
            q_next = self.target(next_t).gather(1, best).squeeze(1)
            target = rew_t + c.gamma * (1.0 - done_t) * q_next

        loss = nn.functional.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.opt.step()

        self.updates += 1
        if self.updates % c.target_every == 0:
            self.target.load_state_dict(self.q.state_dict())

        self.last_loss = float(loss.item())
        return self.last_loss
