"""The world the agents live in — rooms, agents, targets, features.

Two modes share one implementation, because the point of the demo is that
nothing above this file changes when the substrate does:

    discrete    agents occupy integer cells and take one of five moves
    continuous  agents carry float positions and velocities, and the action
                sets an acceleration; walls are resolved by circle-vs-cell

Both expose the same feature vector, the same reward, and the same context
flags, so the learner, the governance artifact and the flywheel are literally
the same objects in either mode.

Everything is vectorised over agents. A tick advances every agent once; the
demo runs many ticks per rendered frame, which is what lets adaptation happen
fast enough to watch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

# ── feature layout ───────────────────────────────────────────
# Kept explicit and named because the governance artifact masks
# over it: a component is fitted only on the features that define
# its concept, and those indices are what `mask` refers to.
FEATURES = [
    "wall_n", "wall_e", "wall_s", "wall_w",   # 0-3 free cells to each side
    "clearance",                              # 4   min of the above
    "nb_dr", "nb_dc",                         # 5-6 offset to nearest agent
    "nb_dist",                                # 7   distance to nearest agent
    "crowding",                               # 8   agents within radius
    "tgt_dr", "tgt_dc",                       # 9-10 offset to target
    "tgt_dist",                               # 11  distance to target
    "in_doorway",                             # 12  standing in a doorway
    "speed",                                  # 13  |velocity| (0 in discrete)
]
FIDX = {name: i for i, name in enumerate(FEATURES)}
NF = len(FEATURES)

# Feature subspaces a norm component may be fitted over. These are
# the Pi_k of the paper: the features that *define* each concept.
SUBSPACES = {
    "wall": [FIDX[k] for k in ("wall_n", "wall_e", "wall_s", "wall_w", "clearance")],
    "neighbour": [FIDX[k] for k in ("nb_dr", "nb_dc", "nb_dist", "crowding")],
    "doorway": [FIDX[k] for k in ("in_doorway", "clearance", "speed")],
    "motion": [FIDX[k] for k in ("speed", "nb_dist", "crowding")],
    "all": list(range(NF)),
}

MOVES = np.array([[0, 0], [-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)
N_ACTIONS = 5
MAX_RAY = 5.0


@dataclass
class WorldConfig:
    mode: str = "discrete"          # "discrete" | "continuous"
    rooms_r: int = 2
    rooms_c: int = 3
    room: int = 9
    n_agents: int = 24
    service_radius: float = 3.0     # inside this, the agent is "servicing"
    crowd_radius: float = 2.5
    seed: int = 0
    # continuous only
    # Sized for a tick rate of about 60 a second, so that motion is
    # smooth because the steps are genuinely small -- not because the
    # renderer is smoothing over large ones. The map is 31 cells across,
    # so ~0.06 cells per tick puts a straight crossing at roughly nine
    # seconds, which is the pace at which a person can actually follow
    # one agent. A larger step also risks tunnelling into walls, where
    # the collision resolver zeroes the velocity and the fleet ends up
    # pinned against surfaces instead of crossing rooms.
    #
    # `drag` is per tick, so terminal velocity is accel / (1 - drag).
    # That has to sit above max_speed or the agents never reach it.
    accel: float = 0.030          # terminal 0.15, comfortably above
    drag: float = 0.80
    max_speed: float = 0.060
    radius: float = 0.28


def build_grid(cfg: WorldConfig) -> np.ndarray:
    """Rooms joined by single-cell doorways.

    Open interiors matter: a norm like "stay clear of walls" is only
    meaningful, and only visible, where there is room to comply.
    """
    room, rr, cc = cfg.room, cfg.rooms_r, cfg.rooms_c
    H = 1 + rr * (room + 1)
    W = 1 + cc * (room + 1)
    g = np.ones((H, W), dtype=np.int8)
    for i in range(rr):
        for j in range(cc):
            r0, c0 = 1 + i * (room + 1), 1 + j * (room + 1)
            g[r0:r0 + room, c0:c0 + room] = 0
    for i in range(rr):                         # vertical dividers
        r0 = 1 + i * (room + 1)
        for j in range(1, cc):
            g[r0 + room // 2, j * (room + 1)] = 0
    for j in range(cc):                         # horizontal dividers
        c0 = 1 + j * (room + 1)
        for i in range(1, rr):
            g[i * (room + 1), c0 + room // 2] = 0
    return g


def _ray_distances(grid: np.ndarray) -> np.ndarray:
    """Free cells to N/E/S/W from every cell, capped at MAX_RAY."""
    H, W = grid.shape
    d = np.zeros((H, W, 4), dtype=np.float32)
    dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    for r in range(H):
        for c in range(W):
            if grid[r, c]:
                continue
            for k, (dr, dc) in enumerate(dirs):
                n = 0
                rr, cc = r + dr, c + dc
                while (0 <= rr < H and 0 <= cc < W and grid[rr, cc] == 0
                       and n < MAX_RAY):
                    n += 1
                    rr += dr
                    cc += dc
                d[r, c, k] = n
    return d


def _doorways(grid: np.ndarray) -> np.ndarray:
    """Free cells whose passable neighbours are only opposite each other."""
    H, W = grid.shape
    door = np.zeros((H, W), dtype=bool)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            if grid[r, c]:
                continue
            ns = grid[r - 1, c] == 0
            ss = grid[r + 1, c] == 0
            ew = grid[r, c - 1] == 0
            ww = grid[r, c + 1] == 0
            if (ns and ss and not ew and not ww) or (ew and ww and not ns and not ss):
                door[r, c] = True
    return door


class World:
    """Vectorised multi-agent world, discrete or continuous."""

    def __init__(self, cfg: Optional[WorldConfig] = None):
        self.cfg = cfg or WorldConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.grid = build_grid(self.cfg)
        self.H, self.W = self.grid.shape
        self.free = np.argwhere(self.grid == 0)
        self.rays = _ray_distances(self.grid)
        self.clearance = self.rays.min(axis=2)
        self.door = _doorways(self.grid)
        self.reset()

    # ── lifecycle ────────────────────────────────────────────

    def reset(self):
        n = self.cfg.n_agents
        idx = self.rng.integers(0, len(self.free), n)
        self.pos = self.free[idx].astype(np.float64)
        self.vel = np.zeros((n, 2), dtype=np.float64)
        self.target = self.free[self.rng.integers(0, len(self.free), n)].astype(np.float64)
        self.ticks = 0
        self.deliveries = 0

    def set_n_agents(self, n: int) -> int:
        """Resize the fleet in place, keeping the agents that remain.

        The policy is shared and evaluated per agent, so the number of
        agents is not a property of anything that was learned: the fleet
        can grow or shrink mid-deployment without resetting it. Growing
        it is how you show congestion appearing; shrinking it is how you
        show that a norm which looked like a throughput cost was really
        a crowding cost.
        """
        n = int(max(1, min(96, n)))
        cur = len(self.pos)
        if n == cur:
            return cur
        if n < cur:
            self.pos = self.pos[:n].copy()
            self.vel = self.vel[:n].copy()
            self.target = self.target[:n].copy()
        else:
            k = n - cur
            spawn = self.free[self.rng.integers(0, len(self.free), k)]
            self.pos = np.concatenate([self.pos, spawn.astype(np.float64)])
            self.vel = np.concatenate([self.vel, np.zeros((k, 2))])
            self.target = np.concatenate([
                self.target,
                self.free[self.rng.integers(0, len(self.free), k)].astype(np.float64)])
        self.cfg.n_agents = n
        return n

    # ── helpers ──────────────────────────────────────────────

    def cells(self) -> np.ndarray:
        """Integer cell of each agent, clipped into the map."""
        c = np.rint(self.pos).astype(np.int64)
        np.clip(c[:, 0], 0, self.H - 1, out=c[:, 0])
        np.clip(c[:, 1], 0, self.W - 1, out=c[:, 1])
        return c

    def _passable(self, cell: np.ndarray) -> np.ndarray:
        inb = ((cell[:, 0] >= 0) & (cell[:, 0] < self.H)
               & (cell[:, 1] >= 0) & (cell[:, 1] < self.W))
        out = np.zeros(len(cell), dtype=bool)
        ok = np.where(inb)[0]
        out[ok] = self.grid[cell[ok, 0], cell[ok, 1]] == 0
        return out

    # ── features ─────────────────────────────────────────────

    def features(self, pos=None, target=None, vel=None) -> np.ndarray:
        pos = self.pos if pos is None else pos
        target = self.target if target is None else target
        vel = self.vel if vel is None else vel
        cell = np.rint(pos).astype(np.int64)
        np.clip(cell[:, 0], 0, self.H - 1, out=cell[:, 0])
        np.clip(cell[:, 1], 0, self.W - 1, out=cell[:, 1])
        r, c = cell[:, 0], cell[:, 1]

        rays = self.rays[r, c] / MAX_RAY
        clear = (self.clearance[r, c] / MAX_RAY)[:, None]

        d = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((d ** 2).sum(-1))
        np.fill_diagonal(dist, 1e9)
        j = dist.argmin(1)
        nbd = dist.min(1)
        nb_off = np.clip((pos[j] - pos) / 6.0, -1, 1)
        crowd = ((dist < self.cfg.crowd_radius).sum(1) / 4.0).clip(0, 1)[:, None]

        tgt_off = np.clip((target - pos) / 12.0, -1, 1)
        tgt_dist = (np.abs(target - pos).sum(1) / 20.0).clip(0, 1)[:, None]

        in_door = self.door[r, c].astype(np.float32)[:, None]
        speed = (np.linalg.norm(vel, axis=1) / max(1e-6, self.cfg.max_speed))
        speed = speed.clip(0, 1)[:, None]

        return np.concatenate([
            rays, clear, nb_off, (nbd / 6.0).clip(0, 1)[:, None], crowd,
            tgt_off, tgt_dist, in_door, speed,
        ], axis=1).astype(np.float32)

    def context(self, pos=None, target=None) -> Dict[str, np.ndarray]:
        """Flags a norm component may be *scoped* by.

        Scoping is where a norm stops penalising the task. Two exemptions
        matter for a clearance norm, and they fail differently:

        ``in_transit`` — approaching a target that happens to sit against a
        wall is the job, not a violation. Without this the agent is punished
        for finishing deliveries and stops taking the ones near walls.

        ``open_floor`` — additionally exempts doorways. A doorway is one cell
        wide, so *every* room-to-room trip violates a clearance norm. Marked
        without this exemption the norm forbids something the building
        requires, and at any serious weight the agents stop leaving the room
        they are in. That is not a conflict between safety and throughput; it
        is a specification that was never satisfiable.
        """
        pos = self.pos if pos is None else pos
        target = self.target if target is None else target
        cell = np.rint(pos).astype(np.int64)
        np.clip(cell[:, 0], 0, self.H - 1, out=cell[:, 0])
        np.clip(cell[:, 1], 0, self.W - 1, out=cell[:, 1])
        in_door = self.door[cell[:, 0], cell[:, 1]]
        dist = np.abs(target - pos).sum(1)
        transit = (dist > self.cfg.service_radius).astype(np.float32)
        return {
            "in_transit": transit,
            "servicing": (dist <= self.cfg.service_radius).astype(np.float32),
            "in_doorway": in_door.astype(np.float32),
            "open_floor": (transit * (~in_door)).astype(np.float32),
            "always": np.ones(len(pos), dtype=np.float32),
        }

    # ── dynamics ─────────────────────────────────────────────

    def step(self, actions: np.ndarray) -> Dict[str, np.ndarray]:
        if self.cfg.mode == "continuous":
            return self._step_continuous(actions)
        return self._step_discrete(actions)

    def _finish(self, new_pos, blocked, prev_pos):
        d0 = np.abs(self.target - prev_pos).sum(1)
        d1 = np.abs(self.target - new_pos).sum(1)
        if self.cfg.mode == "continuous":
            # A delivery point is a place, not a coordinate. Requiring the
            # agent to stop on the exact point is unreachable with momentum
            # and drag, and an agent that can never finish a delivery never
            # learns the task at all.
            reach = 1.2
            # A continuous step covers less ground than a grid step, so the
            # same shaping coefficient would make the task signal weaker
            # than the norm cost purely because of the substrate.
            shaping = 0.10 / max(0.05, self.cfg.max_speed)
        else:
            reach, shaping = 0.0, 0.10
        arrived = d1 <= reach
        task_reward = shaping * (d0 - d1) - 0.02 - 0.10 * blocked + 1.0 * arrived
        if arrived.any():
            i = np.where(arrived)[0]
            self.target[i] = self.free[
                self.rng.integers(0, len(self.free), len(i))].astype(np.float64)
            self.deliveries += int(arrived.sum())
        self.pos = new_pos
        self.ticks += 1
        return {"task_reward": task_reward.astype(np.float32),
                "arrived": arrived, "blocked": blocked}

    def _step_discrete(self, actions):
        prev = self.pos.copy()
        nxt = np.rint(prev).astype(np.int64) + MOVES[actions]
        ok = self._passable(nxt)
        new = np.where(ok[:, None], nxt.astype(np.float64), prev)
        return self._finish(new, ~ok, prev)

    # Eight compass accelerations plus coast, so the continuous mode
    # keeps the same discrete action head as the grid mode.
    _ACC = np.array([[0, 0], [-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float64)

    def _step_continuous(self, actions):
        cfg = self.cfg
        prev = self.pos.copy()
        self.vel = self.vel * cfg.drag + self._ACC[actions] * cfg.accel
        sp = np.linalg.norm(self.vel, axis=1, keepdims=True)
        over = (sp > cfg.max_speed).ravel()
        if over.any():
            self.vel[over] *= (cfg.max_speed / sp[over]).reshape(-1, 1)

        # Resolve each axis separately so sliding along a wall works.
        new = prev.copy()
        blocked = np.zeros(len(prev), dtype=bool)
        for axis in (0, 1):
            trial = new.copy()
            trial[:, axis] += self.vel[:, axis]
            hit = ~self._free_at(trial)
            blocked |= hit
            self.vel[hit, axis] = 0.0
            new = np.where(hit[:, None], new, trial)
        return self._finish(new, blocked, prev)

    def _free_at(self, pos: np.ndarray) -> np.ndarray:
        """Circle-vs-cell test at the agent radius."""
        rad = self.cfg.radius
        ok = np.ones(len(pos), dtype=bool)
        for dr in (-rad, rad):
            for dc in (-rad, rad):
                probe = np.stack([pos[:, 0] + dr, pos[:, 1] + dc], axis=1)
                cell = np.rint(probe).astype(np.int64)
                ok &= self._passable(cell)
        return ok

    # ── read model ───────────────────────────────────────────

    def render_state(self) -> Dict:
        cell = self.cells()
        return {
            "pos": np.round(self.pos, 3).tolist(),
            "target": np.round(self.target, 2).tolist(),
            "clearance": self.clearance[cell[:, 0], cell[:, 1]].tolist(),
            "ticks": self.ticks,
        }

    def map_payload(self) -> Dict:
        return {
            "h": int(self.H), "w": int(self.W),
            "grid": self.grid.astype(int).tolist(),
            "doors": np.argwhere(self.door).tolist(),
            "mode": self.cfg.mode,
        }
