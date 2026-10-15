"""A scripted controller, so the norm's effect is visible immediately.

Not a learner, and not pretending to be. The demo has to *show* one
thing clearly -- that turning a norm's weight up changes where the
agents drive -- and a policy still learning to deliver shows nothing.

Two fields drive every agent:

*Route.* A breadth-first distance field from the agent's target over the
free cells, descended each tick. Steering straight at the target instead
would be simpler and wrong: the map is rooms joined by doorways, so the
straight line runs into a wall and the agent sits there pushing at it.
The field routes through the doorways because it is computed on the map,
not on the line.

*Wall clearance.* A distance transform of the map, whose gradient points
away from the nearest wall. Ungoverned, the agents are pulled slightly
*toward* walls: they scrape along them and cut corners, which is the
violation the norm exists to correct. As the norm's weight rises the
term reverses and grows, and the fleet pulls off the walls into the
middle of the corridors. Weight zero looks like a fleet nobody has
governed; weight one looks like a fleet that has been.
"""

from collections import deque
from typing import Dict, Tuple

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt
except ImportError:                                    # pragma: no cover
    distance_transform_edt = None

# stay, up, right, down, left -- must match World._ACC / MOVES.
_ACC = np.array([[0, 0], [-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float64)
_NEIGH = ((-1, 0), (1, 0), (0, -1), (0, 1))


class WallHugPlanner:
    """Routes to the target, hugging walls until the norm says otherwise."""

    def __init__(self, grid: np.ndarray, hug: float = 0.8,
                 push: float = 0.9):
        self.grid = grid
        self.h, self.w = grid.shape
        free = (grid == 0).astype(np.float64)
        self.clear = (distance_transform_edt(free)
                      if distance_transform_edt is not None else free)
        gy, gx = np.gradient(self.clear)
        self.gy, self.gx = gy, gx
        self.hug = hug
        self.push = push
        self._fields: Dict[Tuple[int, int], np.ndarray] = {}

    # ── routing ──────────────────────────────────────────────
    def _field(self, cell: Tuple[int, int]) -> np.ndarray:
        """BFS hop-count from every free cell to `cell`; inf where blocked."""
        f = self._fields.get(cell)
        if f is not None:
            return f
        d = np.full((self.h, self.w), np.inf)
        r0, c0 = cell
        if self.grid[r0, c0] != 0:
            # Target sitting in a wall: fall back to the nearest free cell.
            free = np.argwhere(self.grid == 0)
            k = np.argmin(np.abs(free - np.array(cell)).sum(1))
            r0, c0 = map(int, free[k])
        d[r0, c0] = 0.0
        q = deque([(r0, c0)])
        while q:
            r, c = q.popleft()
            for dr, dc in _NEIGH:
                rr, cc = r + dr, c + dc
                if (0 <= rr < self.h and 0 <= cc < self.w
                        and self.grid[rr, cc] == 0
                        and not np.isfinite(d[rr, cc])):
                    d[rr, cc] = d[r, c] + 1.0
                    q.append((rr, cc))
        # A handful of targets are live at a time; the cache is bounded
        # so a long session cannot grow it without limit.
        if len(self._fields) > 64:
            self._fields.clear()
        self._fields[cell] = d
        return d

    def _route_dir(self, pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        out = np.zeros_like(pos)
        for i in range(len(pos)):
            cell = (int(round(target[i, 0])), int(round(target[i, 1])))
            cell = (min(max(cell[0], 0), self.h - 1),
                    min(max(cell[1], 0), self.w - 1))
            d = self._field(cell)
            r = min(max(int(round(pos[i, 0])), 0), self.h - 1)
            c = min(max(int(round(pos[i, 1])), 0), self.w - 1)
            best, bv = None, d[r, c]
            for dr, dc in _NEIGH:
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.h and 0 <= cc < self.w and d[rr, cc] < bv:
                    bv, best = d[rr, cc], (dr, dc)
            if best is not None:
                out[i] = best
        return out

    def _wall_dir(self, pos: np.ndarray) -> np.ndarray:
        r = np.clip(np.rint(pos[:, 0]).astype(int), 0, self.h - 1)
        c = np.clip(np.rint(pos[:, 1]).astype(int), 0, self.w - 1)
        d = np.stack([self.gy[r, c], self.gx[r, c]], axis=1)
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return np.divide(d, n, out=np.zeros_like(d), where=n > 1e-9)

    # ── control ──────────────────────────────────────────────
    # ── the patrol ───────────────────────────────────────────
    def build_patrol(self, room: int = 9):
        """A closed circuit through the room centres.

        Rooms are `room` cells wide with one-cell walls between them, so
        centres sit at 1 + i*(room+1) + room//2. Derived arithmetically
        rather than by scanning the grid: scanning for "rows that are
        mostly free" picks the wall rows pierced by doorways, and a
        waypoint inside a wall is unreachable.
        """
        rr = [r for r in range(1 + room // 2, self.h, room + 1)]
        cc = [c for c in range(1 + room // 2, self.w, room + 1)]
        top = [(rr[0], c) for c in cc]
        bottom = [(rr[-1], c) for c in reversed(cc)] if len(rr) > 1 else []
        loop = [w for w in top + bottom
                if 0 <= w[0] < self.h and 0 <= w[1] < self.w
                and self.grid[w[0], w[1]] == 0]
        return loop or [(rr[0], cc[0])]

    def patrol_step(self, pos: np.ndarray, leg: np.ndarray,
                    weight: float = 0.0, speed: float = 0.06,
                    reach: float = 1.8):
        """Advance along the circuit and return the new positions.

        Position is integrated directly rather than by choosing one of
        five accelerations and letting momentum resolve it. With drag and
        a small step the discrete choice oscillates -- the agent
        overshoots the cell it was aiming at, reverses, and makes no
        progress. Driving the position gives constant, smooth motion,
        which is the whole point of the scripted mode.
        """
        if not getattr(self, "_loop", None):
            self._loop = self.build_patrol()
        n = len(self._loop)
        wp = np.array([self._loop[i % n] for i in leg], dtype=np.float64)
        leg = leg + (np.abs(wp - pos).sum(1) <= reach).astype(np.int64)
        wp = np.array([self._loop[i % n] for i in leg], dtype=np.float64)

        route = self._route_dir(pos, wp)
        wall = self._wall_dir(pos)
        coeff = self.push * float(weight) - self.hug * (1.0 - float(weight))
        want = route + coeff * wall
        nrm = np.linalg.norm(want, axis=1, keepdims=True)
        want = np.divide(want, nrm, out=np.zeros_like(want), where=nrm > 1e-9)

        nxt = pos + speed * want
        # Axis-separated wall response, so grazing a corner slides along
        # it instead of stopping the agent dead.
        for i in range(len(pos)):
            r, c = nxt[i]
            if self._blocked(r, c):
                if not self._blocked(pos[i, 0], c):
                    nxt[i] = (pos[i, 0], c)
                elif not self._blocked(r, pos[i, 1]):
                    nxt[i] = (r, pos[i, 1])
                else:
                    nxt[i] = pos[i]
        return nxt, leg

    def _blocked(self, r, c) -> bool:
        ri = int(round(float(r)))
        ci = int(round(float(c)))
        if ri < 0 or ri >= self.h or ci < 0 or ci >= self.w:
            return True
        return bool(self.grid[ri, ci] != 0)

    def act(self, pos: np.ndarray, target: np.ndarray,
            weight: float = 0.0) -> np.ndarray:
        route = self._route_dir(pos, target)
        wall = self._wall_dir(pos)
        # Ungoverned the pull is toward the wall; the norm's weight turns
        # it around. The crossover is what makes the slider legible.
        coeff = self.push * float(weight) - self.hug * (1.0 - float(weight))
        want = route + coeff * wall
        scores = want @ _ACC.T
        scores[:, 0] -= 0.20        # idling is almost never the answer
        return np.argmax(scores, axis=1).astype(np.int64)
