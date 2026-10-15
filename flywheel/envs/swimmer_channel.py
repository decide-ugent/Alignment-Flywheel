"""SwimmerChannelEnv -- three-link swimmers in a two-way corridor.

The point-maze experiments found three things worth transferring: that a
reward model fitted to single-agent demonstrations rates a collision as a
perfect state, that a keep-right convention lets opposing traffic pass,
and that wall clearance competes with both.  All three are statements
about a corridor, not about a point mass.

So this is the smallest corridor that can carry them, with a much harder
body in it: a straight walled channel, swimmers entering from both ends,
each trying to reach the far side.  No junctions, no route-finding -- the
task is only to swim along a corridor and get past whoever is coming the
other way.

Two departures from :class:`SwimmerEnv` are worth stating plainly:

* **The action is a steering bias, not a joint torque.**  A swimmer's
  control splits into a fast undulation and a slow heading choice, and a
  constant torque held for a whole cycle does not swim -- it just bends
  the body.  A central pattern generator produces the travelling wave and
  the agent picks how to bias it, once per cycle.  The body, the fluid,
  the five degrees of freedom and the resistive-force drag are unchanged;
  the actuation interface is not, and this is no longer MuJoCo Swimmer's
  action space.
* This body swims along *minus* the front link's heading -- the wave runs
  tail-to-head -- so a swimmer bound for +x is spawned pointing at pi.
  Reversing the phase lag turns it round but costs 60% of the speed, so
  the convention is fixed here instead.
* **Distances are in channel units**, where the corridor is 4.0 wide and a
  swimmer is 3.0 long, so the norm thresholds are not the maze ones.
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np

from flywheel.envs.swimmer import SwimmerEnv

# Steering bias applied to both joints, in radians.  Zero is straight.
# Small on purpose: a bias of 0.6 turns the body about 0.4 rad per cycle,
# which spins it on the spot instead of steering it down a corridor.
TURN_ACTIONS = np.array([-0.15, -0.07, 0.0, 0.07, 0.15], dtype=np.float32)
N_TURN_ACTIONS = len(TURN_ACTIONS)


class SwimmerChannelEnv:
    """N swimmers in a straight two-way channel."""

    def __init__(
        self,
        n_agents: int = 4,
        width: float = 4.0,
        length: float = 16.0,
        cpg_period: int = 30,
        cpg_amplitude: float = 0.9,
        cpg_phase_lag: float = np.pi / 2,
        kp: float = 60.0,
        kd: float = 6.0,
        link_radius: float = 0.12,
        contact_distance: float = 0.5,
        goal_margin: float = 1.2,
        max_decisions: int = 60,
        seed: int = 0,
        **swimmer_kwargs: Any,
    ):
        self.n_agents = int(n_agents)
        self.W = float(width)
        self.L = float(length)
        self.cpg_period = int(cpg_period)
        self.A = float(cpg_amplitude)
        self.delta = float(cpg_phase_lag)
        self.kp, self.kd = float(kp), float(kd)
        self.link_radius = float(link_radius)
        self.contact_distance = float(contact_distance)
        self.goal_margin = float(goal_margin)
        self.max_decisions = int(max_decisions)
        self.rng = np.random.RandomState(seed)

        self.n_actions = N_TURN_ACTIONS
        self.swimmers = [SwimmerEnv(seed=seed * 131 + i, **swimmer_kwargs)
                         for i in range(self.n_agents)]
        # Odd-indexed swimmers travel -x, the rest +x.
        self.direction = np.array(
            [1 if i % 2 == 0 else -1 for i in range(self.n_agents)],
            dtype=np.int32)
        self.phase = np.zeros(self.n_agents, dtype=np.float64)
        self.done = np.zeros(self.n_agents, dtype=bool)
        self.active = np.ones(self.n_agents, dtype=bool)
        self.decisions = 0
        self._contact_pairs = set()

    # -- geometry --------------------------------------------------
    def link_centres(self) -> np.ndarray:
        """(n_agents, 3, 2) link centres."""
        return np.stack([s._link_frames(s.q)[3] for s in self.swimmers])

    def body_centres(self) -> np.ndarray:
        return self.link_centres().mean(axis=1)

    def wall_clearance(self, pts: np.ndarray) -> np.ndarray:
        """Distance from each point to the nearer channel wall."""
        y = np.asarray(pts, dtype=np.float32)[..., 1]
        return np.minimum(y, self.W - y).astype(np.float32)

    def lane_position(self) -> np.ndarray:
        """Lateral position in [0, 1], 1 = hard against the right-hand wall.

        Relative to each swimmer's own direction of travel, so the two
        streams target opposite sides of the channel.
        """
        y = self.body_centres()[:, 1]
        u = y / self.W
        # Travelling +x, "right" is -y; travelling -x, "right" is +y.
        return np.where(self.direction > 0, 1.0 - u, u).astype(np.float32)

    def targets(self) -> np.ndarray:
        return np.where(self.direction > 0, self.L, 0.0).astype(np.float32)

    # -- API -------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        for i, s in enumerate(self.swimmers):
            s.reset(seed=int(self.rng.randint(1 << 30)))
            s.q[0] = (self.rng.uniform(0.5, 2.5) if self.direction[i] > 0
                      else self.L - self.rng.uniform(0.5, 2.5))
            s.q[1] = self.rng.uniform(0.9, self.W - 0.9)
            s.q[2] = np.pi if self.direction[i] > 0 else 0.0
        self.phase = self.rng.uniform(0, 2 * np.pi, self.n_agents)
        self.done = np.zeros(self.n_agents, dtype=bool)
        self.active = np.ones(self.n_agents, dtype=bool)
        self.decisions = 0
        self._contact_pairs = set()
        return self.obs()

    def obs(self) -> np.ndarray:
        """Own state, progress along the channel, and the nearest neighbour."""
        n = self.n_agents
        bodies = self.body_centres()
        out = np.zeros((n, 12), dtype=np.float32)
        for i, s in enumerate(self.swimmers):
            # Reported relative to travel, not to the front link.
            fwd = s.q[2] + np.pi
            heading = np.arctan2(np.sin(fwd), np.cos(fwd))
            out[i, 0] = bodies[i, 0] / self.L
            out[i, 1] = bodies[i, 1] / self.W
            out[i, 2] = heading / np.pi
            out[i, 3] = s.q[3]
            out[i, 4] = s.q[4]
            out[i, 5] = s.qd[0]
            out[i, 6] = s.qd[1]
            out[i, 7] = s.qd[2]
        tgt = self.targets()
        out[:, 8] = (tgt - bodies[:, 0]) / self.L
        offs, seps = self.nearest_offsets()
        finite = np.isfinite(seps)
        out[:, 9] = np.where(finite, offs[:, 0] / self.W, 0.0)
        out[:, 10] = np.where(finite, offs[:, 1] / self.W, 0.0)
        out[:, 11] = finite.astype(np.float32)
        return out

    def nearest_offsets(self):
        """Offset to, and distance from, the nearest live neighbour."""
        n = self.n_agents
        EMPTY = 1e3
        offs = np.full((n, 2), EMPTY, dtype=np.float32)
        seps = np.full(n, np.inf, dtype=np.float32)
        if n < 2:
            return offs, seps
        b = self.body_centres()
        d = b[None, :, :] - b[:, None, :]
        dist = np.sqrt((d ** 2).sum(axis=2))
        np.fill_diagonal(dist, np.inf)
        dist[:, ~self.active] = np.inf
        dist[~self.active, :] = np.inf
        nearest = dist.argmin(axis=1)
        best = dist[np.arange(n), nearest]
        ok = np.isfinite(best)
        offs[ok] = d[np.arange(n), nearest][ok]
        seps = best
        return offs.astype(np.float32), seps.astype(np.float32)

    def _resolve_walls(self):
        """Keep every link inside the channel."""
        hits = np.zeros(self.n_agents, dtype=bool)
        centres = self.link_centres()
        for i, s in enumerate(self.swimmers):
            lo = centres[i][:, 1].min()
            hi = centres[i][:, 1].max()
            push = 0.0
            if lo < self.link_radius:
                push = self.link_radius - lo
            elif hi > self.W - self.link_radius:
                push = (self.W - self.link_radius) - hi
            if push != 0.0:
                s.q[1] += push
                s.qd[1] = 0.0
                hits[i] = True
        return hits

    def step(self, actions: Sequence[int]) -> Dict[str, Any]:
        """One decision: hold a steering bias for a full undulation cycle."""
        acts = np.asarray(actions, dtype=np.int64).reshape(self.n_agents)
        bias = TURN_ACTIONS[acts].astype(np.float64)

        collisions = head_on = contact_steps = wall_hits = 0
        clearances, lanes, seps_log = [], [], []
        x_before = self.body_centres()[:, 0].copy()

        for _ in range(self.cpg_period):
            self.phase += 2.0 * np.pi / self.cpg_period
            for i, s in enumerate(self.swimmers):
                if not self.active[i]:
                    continue
                # Central pattern generator: a travelling wave, biased.
                t1 = self.A * np.sin(self.phase[i]) + bias[i]
                t2 = self.A * np.sin(self.phase[i] - self.delta) + bias[i]
                tau = np.array([
                    self.kp * (t1 - s.q[3]) - self.kd * s.qd[3],
                    self.kp * (t2 - s.q[4]) - self.kd * s.qd[4],
                ], dtype=np.float64)
                h = s.dt / s.substeps
                for _ in range(s.substeps):
                    qdd = s._dynamics(s.q, s.qd, tau)
                    s.qd = s.qd + h * qdd
                    s.q = s.q + h * s.qd
                    for j in (3, 4):
                        if s.q[j] > s.joint_limit:
                            s.q[j] = s.joint_limit
                            s.qd[j] = min(s.qd[j], 0.0)
                        elif s.q[j] < -s.joint_limit:
                            s.q[j] = -s.joint_limit
                            s.qd[j] = max(s.qd[j], 0.0)

            wall_hits += int(self._resolve_walls().sum())

            # contact between swimmers, link to link
            centres = self.link_centres()
            now = set()
            for i in range(self.n_agents):
                if not self.active[i]:
                    continue
                for j in range(i + 1, self.n_agents):
                    if not self.active[j]:
                        continue
                    d = np.linalg.norm(
                        centres[i][:, None, :] - centres[j][None, :, :],
                        axis=2)
                    if d.min() >= self.contact_distance:
                        continue
                    contact_steps += 1
                    now.add((i, j))
                    pi, pj = self.swimmers[i].q[:2], self.swimmers[j].q[:2]
                    sep = pj - pi
                    dist = float(np.linalg.norm(sep))
                    if dist < 1e-6:
                        sep = self.rng.randn(2)
                        dist = float(np.linalg.norm(sep)) + 1e-9
                    n_hat = sep / dist
                    push = 0.5 * (self.contact_distance - d.min()) + 1e-3
                    self.swimmers[i].q[:2] -= n_hat * push
                    self.swimmers[j].q[:2] += n_hat * push
                    if self.direction[i] != self.direction[j]:
                        head_on += 1
            collisions += len(now - self._contact_pairs)
            self._contact_pairs = now

            live = self.active
            if live.any():
                clearances.append(
                    self.wall_clearance(self.link_centres()[live]).min(axis=1))
                lanes.append(self.lane_position()[live])
                _, sp = self.nearest_offsets()
                seps_log.append(sp[live])

        self.decisions += 1
        bodies = self.body_centres()
        progress = (bodies[:, 0] - x_before) * self.direction

        tgt = self.targets()
        reached = (np.abs(bodies[:, 0] - tgt) < self.goal_margin) & self.active
        newly_done = reached & (~self.done)
        self.done |= reached
        self.active &= ~self.done

        offs, seps = self.nearest_offsets()
        return {
            "obs": self.obs(),
            "progress": progress.astype(np.float32),
            "newly_done": newly_done,
            "all_done": bool(self.done.all()),
            "timeout": self.decisions >= self.max_decisions,
            "n_collisions": collisions,
            "head_on_collisions": head_on,
            "contact_steps": contact_steps,
            "wall_hits": wall_hits,
            "nearest_offset": offs,
            "separation": seps,
            "clearance": (np.concatenate(clearances) if clearances
                          else np.array([], dtype=np.float32)),
            "lane_pos": (np.concatenate(lanes) if lanes
                         else np.array([], dtype=np.float32)),
            "separations": (np.concatenate(seps_log) if seps_log
                            else np.array([], dtype=np.float32)),
        }
