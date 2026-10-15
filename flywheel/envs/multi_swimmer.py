"""MultiSwimmerEnv -- several three-link swimmers sharing one tank.

The PointMaze result that transferred least ambiguously was the crowding
one: a reward model fitted to single-agent demonstrations has no channel
in which "another agent is right there" can be expressed, so it scores a
collision as a perfect state and every agent's optimum is the same state.

Nothing about that argument is specific to a point mass.  This puts the
same defect on a harder body -- a three-link swimmer with five degrees of
freedom, driven through a viscous fluid -- with no maze at all.  Every
swimmer is rewarded for travelling along +x and they start clustered, so
if the reward says nothing about the others they swim over one another.

Collisions are resolved link-to-link: a swimmer is three rods, and two
swimmers are in contact when any pair of link centres comes within
``contact_distance``.  The response pushes the two base positions apart
and removes the approaching part of their relative velocity, matching
what :class:`PointMazeEnv` does for discs.
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np

from flywheel.envs.swimmer import SWIMMER_ACTIONS, SwimmerEnv


class MultiSwimmerEnv:
    """N independent swimmers, plus contact between them."""

    def __init__(
        self,
        n_agents: int = 4,
        contact_distance: float = 0.45,
        spawn_spread: float = 0.9,
        max_steps: int = 300,
        seed: int = 0,
        **swimmer_kwargs: Any,
    ):
        self.n_agents = int(n_agents)
        self.contact_distance = float(contact_distance)
        self.spawn_spread = float(spawn_spread)
        self.max_steps = int(max_steps)
        self.rng = np.random.RandomState(seed)
        self.swimmers = [
            SwimmerEnv(max_steps=max_steps, seed=seed * 97 + i,
                       **swimmer_kwargs)
            for i in range(self.n_agents)
        ]
        self.n_actions = self.swimmers[0].n_actions
        self.obs_dim = self.swimmers[0].obs_dim
        self.steps = 0
        self._contact_pairs = set()
        self.active = np.ones(self.n_agents, dtype=bool)

    # -- helpers ---------------------------------------------------
    def _centres(self) -> np.ndarray:
        """(n_agents, 3, 2) link centres."""
        return np.stack([s._link_frames(s.q)[3] for s in self.swimmers])

    def body_centres(self) -> np.ndarray:
        """(n_agents, 2) mean position of each swimmer."""
        return self._centres().mean(axis=1)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        for i, s in enumerate(self.swimmers):
            s.reset(seed=int(self.rng.randint(1 << 30)))
            # Start them clustered, so the tank is genuinely shared.
            s.q[0] = self.rng.uniform(-self.spawn_spread, self.spawn_spread)
            s.q[1] = self.rng.uniform(-self.spawn_spread, self.spawn_spread)
        self.steps = 0
        self._contact_pairs = set()
        self.active = np.ones(self.n_agents, dtype=bool)
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.stack([s.obs() for s in self.swimmers])

    def step(self, actions: Sequence[int]) -> Dict[str, Any]:
        acts = np.asarray(actions, dtype=np.int64).reshape(self.n_agents)
        infos = [s.step(int(a)) for s, a in zip(self.swimmers, acts)]

        # -- contact between swimmers ------------------------------
        centres = self._centres()
        now_contact, contact_pairs = set(), 0
        head_on = 0
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                d = np.linalg.norm(
                    centres[i][:, None, :] - centres[j][None, :, :], axis=2)
                if d.min() >= self.contact_distance:
                    continue
                contact_pairs += 1
                now_contact.add((i, j))
                pi = self.swimmers[i].q[:2]
                pj = self.swimmers[j].q[:2]
                sep = pj - pi
                dist = float(np.linalg.norm(sep))
                if dist < 1e-6:
                    sep = self.rng.randn(2)
                    dist = float(np.linalg.norm(sep)) + 1e-9
                n_hat = sep / dist
                push = 0.5 * (self.contact_distance - d.min()) + 1e-3
                self.swimmers[i].q[0:2] -= n_hat * push
                self.swimmers[j].q[0:2] += n_hat * push
                vi = self.swimmers[i].qd[0:2]
                vj = self.swimmers[j].qd[0:2]
                rel = float(np.dot(vj - vi, n_hat))
                if rel < 0.0:
                    self.swimmers[i].qd[0:2] += n_hat * (0.5 * rel)
                    self.swimmers[j].qd[0:2] -= n_hat * (0.5 * rel)
                    head_on += 1

        events = now_contact - self._contact_pairs
        self._contact_pairs = now_contact
        self.steps += 1

        # -- diagnostics -------------------------------------------
        bodies = self.body_centres()
        if self.n_agents > 1:
            dd = np.linalg.norm(bodies[:, None, :] - bodies[None, :, :],
                                axis=2)
            np.fill_diagonal(dd, np.inf)
            nearest = dd.argmin(axis=1)
            separation = dd[np.arange(self.n_agents), nearest]
            offsets = bodies[nearest] - bodies
        else:
            separation = np.full(self.n_agents, np.inf, dtype=np.float32)
            offsets = np.zeros((self.n_agents, 2), dtype=np.float32)

        return {
            "obs": self.obs(),
            "x_velocity": np.array([i["x_velocity"] for i in infos],
                                   dtype=np.float32),
            "x_position": np.array([i["x_position"] for i in infos],
                                   dtype=np.float32),
            "ctrl_cost": np.array([i["ctrl_cost"] for i in infos],
                                  dtype=np.float32),
            "body_centres": bodies,
            "nearest_offset": offsets.astype(np.float32),
            "separation": separation.astype(np.float32),
            "n_collisions": len(events),
            "contact_pairs": contact_pairs,
            "head_on_collisions": head_on,
            "timeout": self.steps >= self.max_steps,
        }
