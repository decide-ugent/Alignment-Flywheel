"""Tabular Q-learning and an exact solver, over the same transition tables.

Two things live here and they exist for each other. The learner is the agent
whose adaptation the patch experiments measure; the solver computes what that
agent *should* converge to under whichever reward function is installed. With
both over the same ``(S, A)`` arrays, "the agent has adapted" stops being a
judgement about a learning curve and becomes a comparison against the exact
optimal policy for the phase the agent is currently in.

The learner is deliberately the plainest thing that works: one table, a
constant step size (the environment is deterministic, so averaging buys
nothing but lag), and an exploration schedule that is a pure function of the
step counter. That last point matters more than it looks. If exploration
responded to reward -- Boltzmann, count bonuses, anything adaptive -- then
installing a patch would change exploration, and every downstream difference
would be confounded between "the agent learned from a different reward" and
"the agent explored differently". Here the two conditions see the same epsilon
at the same step, always.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def value_iteration(next_state: np.ndarray, reward: np.ndarray,
                    terminal: np.ndarray, gamma: float,
                    tol: float = 1e-12,
                    max_sweeps: int = 20_000) -> Tuple[np.ndarray, np.ndarray]:
    """Exact optimal ``V`` and ``Q`` for a deterministic MDP.

    Deterministic transitions make the Bellman backup a gather, so this is
    exact to machine precision in a few hundred sweeps on the rooms
    environment and can be re-run for every phase of every experiment without
    thinking about cost.
    """
    S, A = next_state.shape
    V = np.zeros(S, dtype=np.float64)
    live = ~terminal
    for _ in range(max_sweeps):
        Q = reward + gamma * V[next_state]
        Vn = np.where(live, Q.max(axis=1), 0.0)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    Q = reward + gamma * V[next_state]
    Q[terminal] = 0.0
    return V, Q


def greedy_policy(Q: np.ndarray) -> np.ndarray:
    return np.argmax(Q, axis=1).astype(np.int64)


@dataclass
class QConfig:
    """Fixed across every condition in an experiment. That is the point."""

    alpha: float = 0.5
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_steps: int = 20_000
    init: float = 0.0
    max_steps: int = 120
    seed: int = 0


class TabularQ:
    """Q-learning with an exploration schedule keyed to the step counter."""

    def __init__(self, n_states: int, n_actions: int,
                 config: Optional[QConfig] = None):
        self.config = config or QConfig()
        self.n_states = n_states
        self.n_actions = n_actions
        self.Q = np.full((n_states, n_actions), self.config.init,
                         dtype=np.float64)
        self.rng = np.random.default_rng(self.config.seed)
        self.steps = 0

    # -- exploration ------------------------------------------

    def epsilon(self) -> float:
        c = self.config
        if self.steps >= c.eps_decay_steps:
            return c.eps_end
        f = self.steps / float(c.eps_decay_steps)
        return c.eps_start + f * (c.eps_end - c.eps_start)

    def act(self, s: int) -> int:
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(best[self.rng.integers(len(best))])

    # -- learning ---------------------------------------------

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        target = r if done else r + self.config.gamma * self.Q[s2].max()
        self.Q[s, a] += self.config.alpha * (target - self.Q[s, a])
        self.steps += 1

    def values(self) -> np.ndarray:
        return self.Q.max(axis=1)

    def greedy(self) -> np.ndarray:
        return greedy_policy(self.Q)


def rollout(Q: np.ndarray, next_state: np.ndarray, reward: np.ndarray,
            terminal: np.ndarray, start: int,
            max_steps: int = 120) -> Dict[str, object]:
    """A greedy rollout, with ties broken by lowest action index.

    Deterministic on purpose: the evaluation rollout is a measurement of the
    table, not another sample of the agent.
    """
    s = int(start)
    visited: List[int] = [s]
    taken: List[Tuple[int, int]] = []
    total = 0.0
    for _ in range(max_steps):
        if terminal[s]:
            break
        a = int(np.argmax(Q[s]))
        taken.append((s, a))
        total += float(reward[s, a])
        s = int(next_state[s, a])
        visited.append(s)
    return {"states": visited, "transitions": taken, "return": total,
            "steps": len(taken), "reached": bool(terminal[s])}
