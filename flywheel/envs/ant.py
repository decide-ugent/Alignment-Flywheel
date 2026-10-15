"""A planar quadruped in the maze, in the same simulator as everything else.

The point-mass experiments can be waved away on the grounds that the body
is trivial: a particle's observation *is* its position, so a positional
norm is a statement about the whole state vector.  The interesting case
is a body whose observation is mostly **not** position -- where the
reward model is looking at joint angles and joint velocities, and the
operator still wants to say "keep off the wall".

So this is a four-legged body with a 23-dimensional observation, of which
only two dimensions are position.  Locomotion is genuinely emergent: a
central pattern generator drives the eight joints, the feet that are
planted exert ground friction on the torso, and the torso goes where
those forces send it.  Nothing pushes the torso directly.

What is deliberately *not* modelled: the vertical axis.  A leg's "knee"
coordinate stands in for foot height -- positive means planted, negative
means swinging -- so the gait is a top-down projection of a trot rather
than a full 3-D contact simulation.  That keeps the body cheap enough to
train on a CPU while leaving the property under test intact: the reward
model sees 23 dimensions, of which 21 have nothing to do with where the
ant is.

Steering is differential, as on a real quadruped: the policy commands a
heading, the legs on the inside of the turn take shorter strides, and the
resulting asymmetry in foot forces yaws the body around.
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np

from flywheel.envs.point_maze import (
    ACTION_DIRS,
    FINE_ACTION_DIRS,
    GRID_SIZE,
    MazeGeometry,
    tile_center,
)

N_LEGS = 4
OBS_DIM = 7 + 4 * N_LEGS          # pose/twist + 4 joint quantities per leg

# Hip mounting points in the torso frame, front-left counter-clockwise,
# and the side each leg is on (+1 left, -1 right).
HIP = np.array([[0.05, 0.04], [0.05, -0.04],
                [-0.05, -0.04], [-0.05, 0.04]], dtype=np.float32)
SIDE = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)
# Trot: the diagonal pairs (FL, RR) and (FR, RL) swing together.
PHASE = np.array([0.0, np.pi, 0.0, np.pi], dtype=np.float32)


class AntMazeEnv:
    """``n_agents`` planar quadrupeds walking around a benchmark layout."""

    def __init__(
        self,
        layout_map,
        demo_pos=None,
        n_agents: int = 1,
        grid_size: int = GRID_SIZE,
        dt: float = 0.05,
        substeps: int = 10,
        gait_freq: float = 5.0,
        swing_amp: float = 0.9,
        stride: float = 0.15,
        stance_width: float = 0.075,
        ground_k: float = 90.0,
        mass: float = 1.0,
        inertia: float = 0.02,
        lin_damping: float = 0.6,
        ang_damping: float = 0.35,
        turn_gain: float = 1.4,
        agent_radius: float = 0.12,
        goal_radius: float = 0.4,
        max_steps: int = 400,
        stuck_speed: float = 0.35,
        stuck_patience: int = 40,
        agent_start_cells=None,
        agent_goal_xy=None,
        on_goal: str = "despawn",
        fine_actions: bool = False,
        seed: int = 0,
    ):
        self.geom = MazeGeometry(layout_map, grid_size=grid_size)
        self.grid_size = grid_size
        self.demo_pos = (None if demo_pos is None
                         else np.asarray(demo_pos, dtype=np.float32))
        self.n_agents = int(n_agents)
        self.dt, self.substeps = float(dt), int(substeps)
        self.gait_freq, self.swing_amp = float(gait_freq), float(swing_amp)
        self.stride, self.stance_width = float(stride), float(stance_width)
        self.ground_k = float(ground_k)
        self.mass, self.inertia = float(mass), float(inertia)
        self.lin_damping = float(lin_damping)
        self.ang_damping = float(ang_damping)
        self.turn_gain = float(turn_gain)
        self.agent_radius = float(agent_radius)
        self.goal_radius = float(goal_radius)
        self.max_steps = int(max_steps)
        self.stuck_speed = float(stuck_speed)
        self.stuck_patience = int(stuck_patience)
        self.obs_dim = OBS_DIM
        self.action_dirs = FINE_ACTION_DIRS if fine_actions else ACTION_DIRS
        self.n_actions = len(self.action_dirs)

        if on_goal not in ("freeze", "despawn", "respawn"):
            raise ValueError(f"unknown on_goal {on_goal!r}")
        self.on_goal = on_goal
        self.goal_xy = self.geom.goal_xy.astype(np.float32)
        self.agent_start_cells = (
            [list(self.geom.start_cells) for _ in range(self.n_agents)]
            if agent_start_cells is None else [list(c) for c in agent_start_cells])
        self.agent_goal_xy = (
            np.tile(self.goal_xy[None, :], (self.n_agents, 1)).astype(np.float32)
            if agent_goal_xy is None
            else np.asarray(agent_goal_xy,
                            dtype=np.float32).reshape(self.n_agents, 2))
        self.rng = np.random.RandomState(seed)
        self.reset()

    # -- kinematics ------------------------------------------------
    def _leg_state(self, phase: np.ndarray, steer: np.ndarray,
                   throttle: np.ndarray = None):
        """Swing angle, knee coordinate, and their rates, per (agent, leg).

        ``knee`` is the stand-in for foot height: positive is planted.
        Differential steering scales each side's swing amplitude, so the
        inside legs of a turn simply cover less ground.

        ``throttle`` scales stride length at fixed cadence -- the ant
        takes shorter steps rather than slower ones, and at zero it
        stands with its feet planted and coasts to a stop under ground
        friction.  Without it the body has exactly one speed, and a
        following-distance norm is then unsatisfiable in a queue: the
        only way not to walk into the ant ahead is to slow down.
        """
        if throttle is None:
            throttle = self.throttle
        amp = self.swing_amp * throttle[:, None]
        gain = 1.0 - steer[:, None] * SIDE[None, :]          # (n, 4)
        th = phase[:, None] + PHASE[None, :]
        w = 2.0 * np.pi * self.gait_freq
        swing = amp * gain * np.sin(th)
        swing_d = amp * gain * np.cos(th) * w
        knee = -np.cos(th)
        knee_d = np.sin(th) * w
        return swing, knee, swing_d, knee_d

    def _foot_forces(self, phase, steer, vel, omega, yaw):
        """Ground-friction force and yaw torque on each torso."""
        swing, knee, swing_d, _ = self._leg_state(phase, steer)
        # Feet carry load only while planted, ramped in over the first
        # part of the stance so touchdown is not a step change in force.
        load = np.clip(2.0 * knee, 0.0, 1.0)

        # Foot position and joint-driven foot velocity, in the torso frame.
        fx = HIP[None, :, 0] + self.stride * np.sin(swing)
        fy = HIP[None, :, 1] + self.stance_width * SIDE[None, :]
        vfx = self.stride * np.cos(swing) * swing_d
        vfy = np.zeros_like(vfx)

        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        rx = c * fx - s * fy                       # foot offset, world frame
        ry = s * fx + c * fy
        wvx = c * vfx - s * vfy
        wvy = s * vfx + c * vfy

        # Total foot velocity = torso twist + the leg's own motion.
        slip_x = vel[:, 0:1] - omega[:, None] * ry + wvx
        slip_y = vel[:, 1:2] + omega[:, None] * rx + wvy

        fxw = -self.ground_k * load * slip_x
        fyw = -self.ground_k * load * slip_y
        force = np.stack([fxw.sum(1), fyw.sum(1)], axis=1)
        torque = (rx * fyw - ry * fxw).sum(1)
        return force.astype(np.float32), torque.astype(np.float32)

    # -- collision helpers -----------------------------------------
    def _overlaps_wall(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        pts = np.stack([x, y], axis=1).astype(np.float32)
        return self.geom.wall_clearance(pts) < self.agent_radius

    def _spawn_one(self, i: int) -> np.ndarray:
        margin = self.agent_radius + 0.02
        cells = self.agent_start_cells[i]
        r, c = cells[self.rng.randint(len(cells))]
        centre = tile_center(r, c, self.grid_size)
        for _ in range(50):
            j = self.rng.uniform(-0.5 + margin, 0.5 - margin, size=2)
            cand = (centre + j).astype(np.float32)
            if self.geom.wall_clearance(cand[None, :])[0] >= margin:
                return cand
        return centre.astype(np.float32)

    def _spawn(self, n: int) -> np.ndarray:
        return np.stack([self._spawn_one(i) for i in range(n)]).astype(np.float32)

    # -- API -------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        n = self.n_agents
        self.pos = self._spawn(n)
        self.vel = np.zeros((n, 2), dtype=np.float32)
        self.yaw = self.rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
        self.omega = np.zeros(n, dtype=np.float32)
        self.phase = self.rng.uniform(0, 2 * np.pi, size=n).astype(np.float32)
        self.steer = np.zeros(n, dtype=np.float32)
        self.throttle = np.ones(n, dtype=np.float32)
        self.done = np.zeros(n, dtype=bool)
        self.active = np.ones(n, dtype=bool)
        self.goals = np.zeros(n, dtype=np.int32)
        self._stuck = np.zeros(n, dtype=np.int32)
        self._contact_pairs = set()
        self.steps = 0
        return self.state()

    def heading(self) -> np.ndarray:
        return np.stack([np.cos(self.yaw), np.sin(self.yaw)], axis=1)

    def obs(self) -> np.ndarray:
        """(n_agents, 23): pose, twist, and the eight joints with rates."""
        swing, knee, swing_d, knee_d = self._leg_state(self.phase, self.steer)
        return np.concatenate([
            self.pos, np.cos(self.yaw)[:, None], np.sin(self.yaw)[:, None],
            self.vel, self.omega[:, None],
            swing, knee, swing_d / 30.0, knee_d / 30.0,
        ], axis=1).astype(np.float32)

    def state(self) -> np.ndarray:
        """(n_agents, 4) of [x, y, vx, vy] -- the planar view the norms use."""
        return np.concatenate([self.pos, self.vel], axis=1).astype(np.float32)

    def step(self, actions: Sequence[int]) -> Dict[str, Any]:
        acts = np.asarray(actions, dtype=np.int64).reshape(self.n_agents)
        want = self.action_dirs[acts]
        # The action's magnitude is a throttle, not just a direction.  A
        # zero-magnitude action is "hold": the ant keeps its heading and
        # stops swinging its legs rather than being commanded due east.
        mag = np.linalg.norm(want, axis=1)
        moving = mag > 1e-6
        err = np.where(moving,
                       np.arctan2(want[:, 1], want[:, 0]) - self.yaw, 0.0)
        err = (err + np.pi) % (2.0 * np.pi) - np.pi
        steer = np.clip(self.turn_gain * err / np.pi, -0.95, 0.95)
        steer[~self.active] = 0.0
        self.steer = steer.astype(np.float32)
        throttle = np.clip(mag, 0.0, 1.0)
        throttle[~self.active] = 0.0
        self.throttle = throttle.astype(np.float32)

        h = self.dt / self.substeps
        wall_hits = np.zeros(self.n_agents, dtype=bool)
        for _ in range(self.substeps):
            f, tq = self._foot_forces(self.phase, self.steer, self.vel,
                                      self.omega, self.yaw)
            f[~self.active] = 0.0
            tq[~self.active] = 0.0
            self.vel += h * (f / self.mass - self.lin_damping * self.vel)
            self.omega += h * (tq / self.inertia
                               - self.ang_damping * self.omega)
            self.yaw = (self.yaw + h * self.omega).astype(np.float32)
            self.phase = (self.phase
                          + h * 2.0 * np.pi * self.gait_freq).astype(np.float32)

            prop = self.pos + self.vel * h
            hit_x = self._overlaps_wall(prop[:, 0], self.pos[:, 1])
            x_new = np.where(hit_x, self.pos[:, 0], prop[:, 0])
            self.vel[hit_x, 0] = 0.0
            hit_y = self._overlaps_wall(x_new, prop[:, 1])
            y_new = np.where(hit_y, self.pos[:, 1], prop[:, 1])
            self.vel[hit_y, 1] = 0.0
            self.pos = np.stack([x_new, y_new], axis=1).astype(np.float32)
            wall_hits |= (hit_x | hit_y)

        agent_hits, contact_pairs, now_contact = self._resolve_agents()

        # A collision is an *event*: the step a pair first touches.
        # Opposing traffic is decided by where the two are going, not by
        # the sign of their velocity dot product -- a velocity test counts
        # two ants travelling the same way but separating sideways as a
        # head-on conflict, and lateral motion is exactly what keep-right
        # induces, so it would inflate the count for the one condition it
        # is meant to judge.
        new_events = now_contact - self._contact_pairs
        head_on = sum(1 for (i, j) in new_events
                      if not np.allclose(self.agent_goal_xy[i],
                                         self.agent_goal_xy[j]))
        collisions = len(new_events)
        self._contact_pairs = now_contact
        self.steps += 1

        goal_dist = np.linalg.norm(self.pos - self.agent_goal_xy, axis=1)
        reached = (goal_dist < self.goal_radius) & self.active
        newly_done = reached & (~self.done)
        respawned = np.zeros(self.n_agents, dtype=bool)
        if self.on_goal == "respawn":
            self.goals[newly_done] += 1
            for i in np.flatnonzero(newly_done):
                self.pos[i] = self._spawn_one(i)
                self.vel[i] = 0.0
                self.omega[i] = 0.0
                respawned[i] = True
            self._contact_pairs = {
                p for p in self._contact_pairs
                if not (respawned[p[0]] or respawned[p[1]])}
        else:
            self.goals[newly_done] += 1
            self.done = self.done | reached
            if self.on_goal == "despawn":
                self.active = self.active & (~self.done)

        speed = np.linalg.norm(self.vel, axis=1)
        self._stuck = np.where((speed < self.stuck_speed) & (~self.done),
                               self._stuck + 1, 0)

        if self.demo_pos is not None:
            d = self.pos[:, None, :] - self.demo_pos[None, :, :]
            path_dist = np.sqrt((d ** 2).sum(axis=2)).min(axis=1)
        else:
            path_dist = np.full(self.n_agents, np.nan, dtype=np.float32)

        return {
            "obs": self.obs(),
            "state": self.state(),
            "reached": reached,
            "newly_done": newly_done,
            "all_done": (False if self.on_goal == "respawn"
                         else bool(self.done.all())),
            "respawned": respawned,
            "active": self.active.copy(),
            "goals": self.goals.copy(),
            "timeout": self.steps >= self.max_steps,
            "wall_hits": wall_hits,
            "agent_hits": agent_hits,
            "n_collisions": collisions,
            "head_on_collisions": head_on,
            "same_dir_collisions": collisions - head_on,
            "contact_pairs": contact_pairs,
            "deadlocked": self._stuck >= self.stuck_patience,
            "wall_clearance": self.geom.wall_clearance(self.pos),
            "path_dist": path_dist,
            "lane_pos": self.geom.lane_position(self.pos, self.vel),
            "goal_dist": goal_dist,
        }

    def _resolve_agents(self):
        hits = np.zeros(self.n_agents, dtype=bool)
        pairs, now_contact = 0, set()
        if self.n_agents < 2:
            return hits, pairs, now_contact
        min_d = 2.0 * self.agent_radius
        for i in range(self.n_agents):
            if not self.active[i]:
                continue
            for j in range(i + 1, self.n_agents):
                if not self.active[j]:
                    continue
                d = self.pos[j] - self.pos[i]
                dist = float(np.linalg.norm(d))
                if dist >= min_d:
                    continue
                pairs += 1
                now_contact.add((i, j))
                hits[i] = hits[j] = True
                if dist < 1e-6:
                    d = self.rng.randn(2).astype(np.float32)
                    dist = float(np.linalg.norm(d)) + 1e-9
                n_hat = (d / dist).astype(np.float32)
                push = 0.5 * (min_d - dist) + 1e-3
                self.pos[i] -= n_hat * push
                self.pos[j] += n_hat * push
                rel = float(np.dot(self.vel[j] - self.vel[i], n_hat))
                if rel < 0.0:
                    self.vel[i] += n_hat * (0.5 * rel)
                    self.vel[j] -= n_hat * (0.5 * rel)
        bad = self.geom.wall_clearance(self.pos) < self.agent_radius
        if bad.any():
            self.pos[bad] -= self.vel[bad] * self.dt
            self.vel[bad] = 0.0
        return hits, pairs, now_contact
