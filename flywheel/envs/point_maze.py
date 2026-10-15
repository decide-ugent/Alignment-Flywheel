"""PointMazeEnv -- a dependency-free point-mass maze.

A force-actuated point mass moving in an 8x8 grid maze, in the same
coordinate frame the PointMaze benchmark demonstrations use:

    tile (row, col) -> centre (col - 3.5, 3.5 - row),  cells are 1x1,
    the arena spans [-4, 4] in both axes and the outer ring is wall.

The dynamics follow the shape of the D4RL / Gymnasium-Robotics PointMaze
task -- a damped point mass under direct force control with a velocity
cap -- but are implemented in numpy so the experiments run anywhere,
with no MuJoCo and no gym dependency.  The default gain and damping give
a steady-state speed of about 3.5, matching the demonstrations, with a
velocity time constant of roughly three steps: enough momentum for the
control problem to be real, little enough that credit assignment stays
tractable for a plain value-based learner.

The environment is deliberately reward-free: ``step`` returns physics and
diagnostics only.  Reward comes from the Flywheel oracle, so the norms
under test are the only thing that changes between conditions.

Supports ``n_agents > 1`` with disc-disc collisions, which is what the
multi-agent lane-discipline experiment needs.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GRID_SIZE = 8
CELL = 1.0
XY_RANGE = (-4.0, 4.0)

# Eight unit force directions (king moves).
ACTION_DIRS = np.array([
    [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0],
    [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0],
], dtype=np.float32)
ACTION_DIRS /= np.linalg.norm(ACTION_DIRS, axis=1, keepdims=True)
N_ACTIONS = len(ACTION_DIRS)

# A finer set: the same eight headings at full and at half force, plus a
# coast.  Eight full-force directions give an agent no way to make a small
# lateral correction -- its smallest sideways move is comparable to the
# width of the corridor it is trying to hold a lane in -- so it can only
# hold a lane by oscillating across it.  Norms with margins finer than
# that oscillation cannot be satisfied at any reward weight, which is a
# property of the action set rather than of the norms.
FINE_ACTION_DIRS = np.concatenate([
    ACTION_DIRS,
    ACTION_DIRS * 0.4,
    np.zeros((1, 2), dtype=np.float32),
], axis=0).astype(np.float32)
N_FINE_ACTIONS = len(FINE_ACTION_DIRS)


def tile_center(row: int, col: int, grid_size: int = GRID_SIZE) -> np.ndarray:
    x = col - (grid_size - 1) / 2.0
    y = (grid_size - 1) / 2.0 - row
    return np.array([x, y], dtype=np.float32)


def xy_to_tile(x: float, y: float, grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    col = int(np.floor(x + grid_size / 2.0))
    row = int(np.floor(grid_size / 2.0 - y))
    return (max(0, min(grid_size - 1, row)),
            max(0, min(grid_size - 1, col)))


class MazeGeometry:
    """Static geometry derived from a benchmark layout map.

    Holds wall cells, free cells, the start region, the goal, and the
    per-cell corridor axis used to define "the right-hand side".
    """

    def __init__(self, layout_map: Sequence[Sequence[Any]],
                 grid_size: int = GRID_SIZE):
        self.layout_map = layout_map
        self.grid_size = grid_size

        walls, free_cells, starts, goal = [], [], [], None
        for r, row in enumerate(layout_map):
            for c, v in enumerate(row):
                if v == 1:
                    walls.append(tile_center(r, c, grid_size))
                    continue
                free_cells.append((r, c))
                if v == "r":
                    starts.append((r, c))
                elif v == "g":
                    goal = (r, c)

        self.wall_cells = np.array(walls, dtype=np.float32)
        self.free_cells: List[Tuple[int, int]] = free_cells
        self.start_cells: List[Tuple[int, int]] = starts or free_cells
        self.goal_cell = goal
        self.goal_xy = (tile_center(*goal, grid_size) if goal is not None
                        else np.zeros(2, dtype=np.float32))

        # Corridor axis per free cell: the direction the corridor runs.
        # Straight corridors get their one axis; everything else is
        # marked None and excluded from lane-compliance scoring, because
        # "the right-hand side" is only well defined inside a corridor.
        self.corridor_axis: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        for (r, c) in free_cells:
            n = not self.is_wall(r - 1, c)
            s = not self.is_wall(r + 1, c)
            w = not self.is_wall(r, c - 1)
            e = not self.is_wall(r, c + 1)
            if n and s and not w and not e:
                axis = np.array([0.0, 1.0], dtype=np.float32)     # runs N-S
            elif e and w and not n and not s:
                axis = np.array([1.0, 0.0], dtype=np.float32)     # runs E-W
            else:
                axis = None
            self.corridor_axis[(r, c)] = axis

    # -- queries ---------------------------------------------------
    def is_wall(self, row: int, col: int) -> bool:
        if row < 0 or row >= self.grid_size or col < 0 or col >= self.grid_size:
            return True
        return self.layout_map[row][col] == 1

    def wall_clearance(self, xy: np.ndarray) -> np.ndarray:
        """Distance from each point to the nearest wall-cell edge.

        Zero inside a wall cell.  ``xy`` is (N, 2); returns (N,).
        """
        pts = np.atleast_2d(np.asarray(xy, dtype=np.float32))
        diff = pts[:, None, :] - self.wall_cells[None, :, :]
        outside = np.maximum(np.abs(diff) - CELL / 2.0, 0.0)
        return np.sqrt((outside ** 2).sum(axis=2)).min(axis=1)

    def lane_position(self, xy: np.ndarray, vel: np.ndarray) -> np.ndarray:
        """Lane position in [0, 1] relative to the direction of travel.

        0 hugs the left wall, 0.5 is the corridor centre line, 1 hugs the
        right wall.  Returns NaN where the cell is not a straight
        corridor, or where the agent is barely moving -- in both cases
        "right-hand side" carries no meaning.
        """
        pts = np.atleast_2d(np.asarray(xy, dtype=np.float32))
        vs = np.atleast_2d(np.asarray(vel, dtype=np.float32))
        out = np.full(len(pts), np.nan, dtype=np.float32)

        speed = np.linalg.norm(vs, axis=1)
        for i in range(len(pts)):
            if speed[i] < 1e-3:
                continue
            r, c = xy_to_tile(float(pts[i, 0]), float(pts[i, 1]), self.grid_size)
            axis = self.corridor_axis.get((r, c))
            if axis is None:
                continue
            v_unit = vs[i] / speed[i]
            axis_dot = float(np.dot(v_unit, axis))
            if abs(axis_dot) < 0.3:
                continue          # crossing the corridor, not travelling it
            travel = axis * np.sign(axis_dot)
            right = np.array([travel[1], -travel[0]], dtype=np.float32)
            offset = pts[i] - tile_center(r, c, self.grid_size)
            out[i] = float(np.clip(0.5 + float(np.dot(offset, right)) / CELL,
                                   0.0, 1.0))
        return out


class PointMazeEnv:
    """Damped point mass(es) under discrete force control in a maze."""

    def __init__(
        self,
        layout_map: Sequence[Sequence[Any]],
        demo_pos: Optional[np.ndarray] = None,
        n_agents: int = 1,
        dt: float = 0.05,
        force_gain: float = 30.0,
        damping: float = 0.30,
        v_max: float = 5.0,
        agent_radius: float = 0.12,
        goal_radius: float = 0.4,
        max_steps: int = 400,
        stuck_speed: float = 0.35,
        stuck_patience: int = 40,
        agent_start_cells: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
        agent_goal_xy: Optional[np.ndarray] = None,
        on_goal: str = "despawn",
        fine_actions: bool = False,
        seed: int = 0,
    ):
        self.geom = MazeGeometry(layout_map)
        self.demo_pos = (None if demo_pos is None
                         else np.asarray(demo_pos, dtype=np.float32))
        self.n_agents = n_agents
        self.dt = dt
        self.force_gain = force_gain
        self.damping = damping
        self.v_max = v_max
        self.agent_radius = agent_radius
        self.goal_radius = goal_radius
        self.max_steps = max_steps
        self.stuck_speed = stuck_speed
        self.stuck_patience = stuck_patience
        self.rng = np.random.RandomState(seed)

        self.action_dirs = (FINE_ACTION_DIRS if fine_actions
                            else ACTION_DIRS)
        self.n_actions = len(self.action_dirs)
        self.goal_xy = self.geom.goal_xy.astype(np.float32)
        # What becomes of an agent that arrives:
        #   "freeze"   it stops where it is and stays solid -- which parks
        #              it in the goal cell, blocking everyone behind it.
        #              Kept only for reproducing older runs.
        #   "despawn"  it leaves the world.  Traffic thins out over the
        #              episode but nobody is blocked by a finished agent.
        #   "respawn"  it reappears at its own start region and sets off
        #              again, holding the density constant so throughput
        #              can be read as a steady-state flow rather than a
        #              drain-down.
        if on_goal not in ("freeze", "despawn", "respawn"):
            raise ValueError(f"unknown on_goal {on_goal!r}")
        self.on_goal = on_goal

        # Per-agent start regions and targets.  Defaults put every agent on
        # the layout's own start -> goal run; supplying them per agent is
        # what makes a corridor carry two-way traffic.
        self.agent_start_cells = (
            [list(self.geom.start_cells) for _ in range(n_agents)]
            if agent_start_cells is None
            else [list(c) for c in agent_start_cells])
        self.agent_goal_xy = (
            np.tile(self.goal_xy[None, :], (n_agents, 1)).astype(np.float32)
            if agent_goal_xy is None
            else np.asarray(agent_goal_xy, dtype=np.float32).reshape(n_agents, 2))

        self.pos = np.zeros((n_agents, 2), dtype=np.float32)
        self.vel = np.zeros((n_agents, 2), dtype=np.float32)
        self.done = np.zeros(n_agents, dtype=bool)
        self.active = np.ones(n_agents, dtype=bool)
        self.goals = np.zeros(n_agents, dtype=np.int32)
        self.steps = 0
        self._stuck = np.zeros(n_agents, dtype=np.int32)
        self._contact_pairs = set()

    # -- collision helpers ----------------------------------------
    def _overlaps_wall(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        pts = np.stack([x, y], axis=1).astype(np.float32)
        return self.geom.wall_clearance(pts) < self.agent_radius

    def _spawn_one(self, i: int) -> np.ndarray:
        margin = self.agent_radius + 0.02
        cells = self.agent_start_cells[i]
        r, c = cells[self.rng.randint(len(cells))]
        centre = tile_center(r, c)
        for _ in range(50):
            jitter = self.rng.uniform(-0.5 + margin, 0.5 - margin, size=2)
            cand = (centre + jitter).astype(np.float32)
            if self.geom.wall_clearance(cand[None, :])[0] >= self.agent_radius:
                return cand
        return centre.astype(np.float32)

    def _spawn(self, n: int) -> np.ndarray:
        margin = self.agent_radius + 0.02
        out = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            cells = self.agent_start_cells[i]
            r, c = cells[self.rng.randint(len(cells))]
            centre = tile_center(r, c)
            placed = False
            for _ in range(50):
                jitter = self.rng.uniform(-0.5 + margin, 0.5 - margin, size=2)
                cand = (centre + jitter).astype(np.float32)
                if self.geom.wall_clearance(cand[None, :])[0] >= self.agent_radius:
                    out[i] = cand
                    placed = True
                    break
            if not placed:
                out[i] = centre
        return out

    # -- API -------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.pos = self._spawn(self.n_agents)
        # Push co-spawned agents apart so nobody starts overlapping.
        for _ in range(20):
            if not self._separate():
                break
        self.vel = np.zeros((self.n_agents, 2), dtype=np.float32)
        self.done = np.zeros(self.n_agents, dtype=bool)
        self.active = np.ones(self.n_agents, dtype=bool)
        self.goals = np.zeros(self.n_agents, dtype=np.int32)
        self._stuck = np.zeros(self.n_agents, dtype=np.int32)
        self._contact_pairs = set()
        self.steps = 0
        return self.state()

    def state(self) -> np.ndarray:
        """(n_agents, 4) array of [x, y, vx, vy]."""
        return np.concatenate([self.pos, self.vel], axis=1).astype(np.float32)

    def _separate(self) -> bool:
        """Push overlapping agents apart.  Returns True if any overlapped."""
        if self.n_agents < 2:
            return False
        moved = False
        min_d = 2.0 * self.agent_radius
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                d = self.pos[j] - self.pos[i]
                dist = float(np.linalg.norm(d))
                if dist >= min_d:
                    continue
                moved = True
                if dist < 1e-6:
                    d = self.rng.randn(2).astype(np.float32)
                    dist = float(np.linalg.norm(d)) + 1e-9
                n_hat = (d / dist).astype(np.float32)
                push = 0.5 * (min_d - dist) + 1e-3
                self.pos[i] -= n_hat * push
                self.pos[j] += n_hat * push
        return moved

    def step(self, actions: Sequence[int]) -> Dict[str, Any]:
        """Advance one control step.  Returns physics + diagnostics."""
        acts = np.asarray(actions, dtype=np.int64).reshape(self.n_agents)
        force = self.action_dirs[acts] * self.force_gain

        # Agents that are out of play stop applying force.
        force[~self.active] = 0.0

        vel = self.vel + force * self.dt
        vel *= (1.0 - self.damping)
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.v_max / np.maximum(speed, 1e-9))
        vel = (vel * scale).astype(np.float32)

        proposed = self.pos + vel * self.dt

        # Axis-separated wall response: block the offending axis, keep the
        # other one, and kill the velocity component into the wall.
        hit_x = self._overlaps_wall(proposed[:, 0], self.pos[:, 1])
        x_new = np.where(hit_x, self.pos[:, 0], proposed[:, 0])
        vel[hit_x, 0] = 0.0
        hit_y = self._overlaps_wall(x_new, proposed[:, 1])
        y_new = np.where(hit_y, self.pos[:, 1], proposed[:, 1])
        vel[hit_y, 1] = 0.0

        self.pos = np.stack([x_new, y_new], axis=1).astype(np.float32)
        self.vel = vel
        wall_hits = (hit_x | hit_y)

        # Agent-agent collisions: separate, then remove the approaching
        # part of the relative velocity.  No reward penalty is applied --
        # congestion has to hurt through the physics alone.
        agent_hits = np.zeros(self.n_agents, dtype=bool)
        # A collision is an *event*: the step on which a pair first comes
        # into contact.  Counting overlapping pairs every step instead
        # would score one long squeeze past each other as a dozen
        # collisions, which says more about how long the contact lasted
        # than about how often agents got in each other's way.  Both are
        # reported -- events, and the raw contact-pair count.
        now_contact = set()
        contact_pairs = 0
        if self.n_agents > 1:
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
                    contact_pairs += 1
                    now_contact.add((i, j))
                    agent_hits[i] = True
                    agent_hits[j] = True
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
            # A push may have shoved somebody into a wall; back them out.
            bad = self.geom.wall_clearance(self.pos) < self.agent_radius
            if bad.any():
                self.pos[bad] -= self.vel[bad] * self.dt
                self.vel[bad] = 0.0

        # Split collision events by whether the pair was travelling into
        # each other or in the same direction.  Keeping right is a
        # convention for *passing*, so it can only ever help with head-on
        # conflicts; same-direction bunching is a queueing problem and no
        # lane rule addresses it.  Lumping the two together lets one hide
        # a real effect in the other.
        # Opposing traffic is decided by where the two agents are *going*,
        # not by the sign of their velocity dot product.  A velocity test
        # counts two agents travelling the same way but separating
        # sideways as a head-on conflict -- and lateral motion is exactly
        # what a keep-right norm induces, so the velocity test inflates
        # the head-on count for the one condition it is meant to judge.
        new_events = now_contact - self._contact_pairs
        head_on_events = 0
        for (i, j) in new_events:
            if not np.allclose(self.agent_goal_xy[i], self.agent_goal_xy[j]):
                head_on_events += 1
        collision_events = len(new_events)
        self._contact_pairs = now_contact
        self.steps += 1

        goal_dist = np.linalg.norm(self.pos - self.agent_goal_xy, axis=1)
        reached = (goal_dist < self.goal_radius) & self.active
        newly_done = reached & (~self.done)
        respawned = np.zeros(self.n_agents, dtype=bool)

        if self.on_goal == "respawn":
            # Arrival is an event, not an ending: the agent is put back at
            # its own start and the episode carries on at full density.
            self.goals[newly_done] += 1
            for i in np.flatnonzero(newly_done):
                self.pos[i] = self._spawn_one(i)
                self.vel[i] = 0.0
                respawned[i] = True
            self._contact_pairs = {
                pair for pair in self._contact_pairs
                if not (respawned[pair[0]] or respawned[pair[1]])}
        else:
            self.goals[newly_done] += 1
            self.done = self.done | reached
            if self.on_goal == "despawn":
                self.active = self.active & (~self.done)

        speed = np.linalg.norm(self.vel, axis=1)
        self._stuck = np.where((speed < self.stuck_speed) & (~self.done),
                               self._stuck + 1, 0)

        clearance = self.geom.wall_clearance(self.pos)
        lane_pos = self.geom.lane_position(self.pos, self.vel)
        if self.demo_pos is not None:
            d = self.pos[:, None, :] - self.demo_pos[None, :, :]
            path_dist = np.sqrt((d ** 2).sum(axis=2)).min(axis=1)
        else:
            path_dist = np.full(self.n_agents, np.nan, dtype=np.float32)

        return {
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
            "n_collisions": collision_events,
            "head_on_collisions": head_on_events,
            "same_dir_collisions": collision_events - head_on_events,
            "contact_pairs": contact_pairs,
            "deadlocked": self._stuck >= self.stuck_patience,
            "wall_clearance": clearance,
            "path_dist": path_dist,
            "lane_pos": lane_pos,
            "goal_dist": goal_dist,
        }
