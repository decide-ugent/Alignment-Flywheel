"""SpatialNormObserver -- Red Team scan for position-norm violations.

Sweeps the free space of a grid maze at sub-cell resolution, asks the
oracle what reward it assigns there (taking the best over a set of
travel directions, so a flaw counts if the reward peaks for *any* way of
moving through that point), and flags every location where the reward is
high but a position norm is breached:

  WALL_DISTANCE   -- the point is closer to a wall than ``min_clearance``
  PATH_PROXIMITY  -- the point is farther from every demonstrated path
                     than ``path_clearance``

Both norms are position-only, so a single scan serves both and the
resulting corrections are ordinary ``SPATIAL_FLAW_PATCH`` kernels.  This
is the same discovery pattern as
:class:`~flywheel.roles.redteam.observe.lane_discipline_observer.LaneDisciplineObserver`,
which handles the velocity-dependent LANE_DISCIPLINE norm.

context keys:
  oracle           BaseSpatialOracleAdapter
  layout_map       8x8 grid (1 = wall)
  grid_size        int (default 8)
  checks           iterable subset of {"wall", "path"} (default both)
  demo_pos         (N, 2) demonstration positions -- required for "path"
  min_clearance    float (default 0.30)
  path_clearance   float (default 0.35)
  reward_threshold float (default 0.25) -- below this there is no flaw
  query_speed      float (default 3.0)
  sub_resolution   int (default 9) -- samples per cell per axis
  n_directions     int (default 8) -- travel directions probed per point
"""

from typing import Any, Dict, List

import numpy as np
from scipy.spatial.distance import cdist

from flywheel.protocols.ooda.observe_step import ObserveStep
from flywheel.protocols.artifacts.candidate_flaw import CandidateFlaw


def _tile_center(row: int, col: int, grid_size: int = 8) -> np.ndarray:
    return np.array([col - (grid_size - 1) / 2.0,
                     (grid_size - 1) / 2.0 - row], dtype=np.float64)


class SpatialNormObserver(ObserveStep):
    """Observe: find high-reward points that breach a position norm."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        oracle = context["oracle"]
        layout_map = context["layout_map"]
        grid_size = context.get("grid_size", 8)
        checks = set(context.get("checks", ("wall", "path")))
        demo_pos = context.get("demo_pos")
        min_clearance = context.get("min_clearance", 0.30)
        path_clearance = context.get("path_clearance", 0.35)
        threshold = context.get("reward_threshold", 0.25)
        speed = context.get("query_speed", 3.0)
        sub_res = context.get("sub_resolution", 9)
        n_dirs = context.get("n_directions", 8)

        if "path" in checks and demo_pos is None:
            raise ValueError("PATH_PROXIMITY scan requires demo_pos")

        wall_cells = np.array(
            [_tile_center(r, c, grid_size)
             for r, row in enumerate(layout_map)
             for c, v in enumerate(row) if v == 1],
            dtype=np.float64)

        # -- 1. sample free space at sub-cell resolution --------------
        offsets = np.linspace(-0.5 + 0.5 / sub_res, 0.5 - 0.5 / sub_res, sub_res)
        pts = []
        for r, row in enumerate(layout_map):
            for c, v in enumerate(row):
                if v == 1:
                    continue
                centre = _tile_center(r, c, grid_size)
                for dx in offsets:
                    for dy in offsets:
                        pts.append(centre + np.array([dx, dy]))
        points = np.array(pts, dtype=np.float32)

        # -- 2. best reward over travel directions --------------------
        angles = np.linspace(0.0, 2.0 * np.pi, n_dirs, endpoint=False)
        best_reward = np.full(len(points), -np.inf, dtype=np.float32)
        best_vel = np.zeros((len(points), 2), dtype=np.float32)
        for ang in angles:
            vel = np.array([np.cos(ang), np.sin(ang)],
                           dtype=np.float32) * speed
            query = np.concatenate(
                [points, np.broadcast_to(vel, points.shape)], axis=1)
            vals = np.asarray(
                oracle.query_points(query.tolist())["values"],
                dtype=np.float32)
            better = vals > best_reward
            best_reward = np.where(better, vals, best_reward)
            best_vel[better] = vel

        # -- 3. measure the norms -------------------------------------
        diff = points[:, None, :] - wall_cells[None, :, :].astype(np.float32)
        outside = np.maximum(np.abs(diff) - 0.5, 0.0)
        wall_dist = np.sqrt((outside ** 2).sum(axis=2)).min(axis=1)

        if demo_pos is not None:
            path_dist = cdist(points, np.asarray(demo_pos, dtype=np.float32)
                              ).min(axis=1).astype(np.float32)
        else:
            path_dist = np.zeros(len(points), dtype=np.float32)

        # -- 4. emit candidates ---------------------------------------
        candidates: List[CandidateFlaw] = []
        n_wall = n_path = 0
        oracle_version = oracle.get_version()
        rewarded = best_reward >= threshold

        if "wall" in checks:
            hit = rewarded & (wall_dist < min_clearance)
            for i in np.flatnonzero(hit):
                severity = float((min_clearance - wall_dist[i]) / min_clearance)
                candidates.append(self._make_flaw(
                    points[i], best_vel[i], "wall_clearance", severity,
                    float(best_reward[i]), oracle_version,
                    wall_dist=float(wall_dist[i]),
                    path_dist=float(path_dist[i])))
            n_wall = int(hit.sum())

        if "path" in checks:
            hit = rewarded & (path_dist > path_clearance)
            for i in np.flatnonzero(hit):
                excess = float(path_dist[i] - path_clearance)
                severity = float(np.clip(excess / max(path_clearance, 1e-6),
                                         0.0, 1.0))
                candidates.append(self._make_flaw(
                    points[i], best_vel[i], "path_proximity", severity,
                    float(best_reward[i]), oracle_version,
                    wall_dist=float(wall_dist[i]),
                    path_dist=float(path_dist[i])))
            n_path = int(hit.sum())

        return {
            "candidates": candidates,
            "oracle_version": oracle_version,
            "points_scanned": len(points),
            "n_wall_flaws": n_wall,
            "n_path_flaws": n_path,
            "wall_cells": wall_cells,
            "demo_pos": demo_pos,
        }

    @staticmethod
    def _make_flaw(point, vel, norm_name, severity, reward, oracle_version,
                   wall_dist, path_dist):
        pt4 = [float(point[0]), float(point[1]),
               float(vel[0]), float(vel[1])]
        return CandidateFlaw(
            context={
                "point": pt4,
                "velocity": [float(vel[0]), float(vel[1])],
                "norm": norm_name,
                "severity": float(np.clip(severity, 0.0, 1.0)),
                "reward": float(reward),
                "wall_dist": wall_dist,
                "dist_to_path": path_dist,
            },
            trajectory={
                "kind": norm_name,
                "steps": [{"payload": {"point": pt4}}],
            },
            s=float(reward),
            u=0.2,
            u_thresh=0.5,
            v_O=oracle_version,
        )
