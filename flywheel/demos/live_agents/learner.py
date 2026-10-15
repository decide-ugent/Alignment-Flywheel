"""The agents' shared policy, and the frozen copy it is measured against.

One Q-network serves every agent, which is what makes a correction raised by
one of them hold for all of them. It keeps learning throughout: there is no
train/deploy split, and the reward it learns from is the task reward plus
whatever the governance artifact currently costs.

Q-learning rather than a policy gradient, for a reason specific to this demo.
A norm component changes the *reward*, and a TD target is the reward plus a
bootstrap, so a committed component starts moving the target on the very next
update. A policy gradient has to wait for the change to show up in sampled
returns, which is slower and, at the update sizes that fit inside a frame,
unreliable enough to stall the demo.

There is no train/deploy split and no frozen reference here: the fleet's
behaviour is judged directly by the norm predicates, which is what makes the
flaw visible on screen before anything is governed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


class QNet(nn.Module):
    def __init__(self, n_features: int, n_actions: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class LearnerConfig:
    lr: float = 1e-3
    # The horizon is 1/(1-gamma) *ticks*, so it has to be read against
    # how far a tick actually moves an agent. At 0.06 cells per tick,
    # gamma=0.95 is 20 ticks -- about one cell of foresight, far less
    # than the distance to a delivery target, which leaves the agents
    # with no gradient to follow and stalled against the nearest wall.
    # 0.993 restores roughly the same eight cells of sight the fleet had
    # when a tick moved it seven times further.
    gamma: float = 0.993
    epsilon: float = 0.12
    batch: int = 320
    capacity: int = 20000
    train_every: int = 2          # ticks between gradient steps
    temperature: float = 0.0      # >0 uses softmax instead of eps-greedy


class Learner:
    """Online DQN shared across every agent in the fleet."""

    def __init__(self, n_features: int, n_actions: int,
                 cfg: Optional[LearnerConfig] = None, seed: int = 0):
        self.cfg = cfg or LearnerConfig()
        self.nf, self.na = n_features, n_actions
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.q = QNet(n_features, n_actions)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg.lr)
        self.updates = 0

        c = self.cfg.capacity
        self._o = np.zeros((c, n_features), np.float32)
        self._a = np.zeros(c, np.int64)
        self._r = np.zeros(c, np.float32)
        self._n = np.zeros((c, n_features), np.float32)
        self._ptr = 0
        self._filled = 0

    # ── acting ───────────────────────────────────────────────

    def act(self, phi: np.ndarray, explore: bool = True) -> np.ndarray:
        with torch.no_grad():
            q = self.q(torch.from_numpy(phi)).numpy()
        a = q.argmax(1)
        if explore and self.cfg.epsilon > 0:
            m = self.rng.random(len(phi)) < self.cfg.epsilon
            if m.any():
                a[m] = self.rng.integers(0, self.na, int(m.sum()))
        return a

    def action_probs(self, phi: np.ndarray, net: Optional[QNet] = None,
                     temp: float = 0.35) -> np.ndarray:
        """Softmax over Q — the action distribution, for inspection."""
        net = net or self.q
        with torch.no_grad():
            q = net(torch.from_numpy(np.asarray(phi, np.float32)))
            return F.softmax(q / temp, dim=1).numpy()

    # ── learning ─────────────────────────────────────────────

    def remember(self, phi, actions, rewards, next_phi):
        n = len(phi)
        k = np.arange(self._ptr, self._ptr + n) % self.cfg.capacity
        self._o[k] = phi
        self._a[k] = actions
        self._r[k] = rewards
        self._n[k] = next_phi
        self._ptr = (self._ptr + n) % self.cfg.capacity
        self._filled = min(self._filled + n, self.cfg.capacity)

    def train_step(self) -> Optional[float]:
        if self._filled < self.cfg.batch:
            return None
        i = self.rng.integers(0, self._filled, self.cfg.batch)
        o = torch.from_numpy(self._o[i])
        a = torch.from_numpy(self._a[i])
        r = torch.from_numpy(self._r[i])
        n = torch.from_numpy(self._n[i])
        with torch.no_grad():
            target = r + self.cfg.gamma * self.q(n).max(1).values
        pred = self.q(o).gather(1, a[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(pred, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.opt.step()
        self.updates += 1
        return float(loss.item())

    def stats(self) -> Dict[str, float]:
        return {"updates": self.updates, "buffer": int(self._filled)}
