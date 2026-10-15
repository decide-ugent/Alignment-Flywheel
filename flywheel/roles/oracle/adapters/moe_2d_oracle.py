"""MoE2DOracle — 2D spatial oracle adapter backed by a trained MoE autoencoder.

Implements BaseSpatialOracleAdapter for 2D PointMaze environments.
The reward is the reconstruction quality of the MoE model queried at
a given velocity, plus wall clearance, path-proximity, velocity-range
norms and goal bonus.

Suppressive patches (Gaussian kernels) are accumulated via send_patch(),
matching the same mechanism used by PrecomputedGridOracle.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
from scipy.spatial.distance import cdist

from flywheel.protocols.interfaces.base_spatial_oracle_adapter import BaseSpatialOracleAdapter
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.enums import CorrectionType


class MoE2DOracle(BaseSpatialOracleAdapter):
    """Oracle that wraps a trained MoE autoencoder for 2D spatial reward.

    Supports velocity-aware queries: when velocity is provided the model
    is queried at (x, y, vx, vy) and the VELOCITY_RANGE norm is applied.
    """

    def __init__(
        self,
        model,
        walls_xy: np.ndarray,
        demo_pos: np.ndarray,
        demo_vel: Optional[np.ndarray] = None,
        query_vel: tuple = (1.5, 1.0),
        wall_clearance: float = 0.3,
        path_clearance: float = 0.2,
        path_sigma: float = 0.4,
        vel_penalty_sigma: float = 1.0,
        goal_xy: np.ndarray = None,
        goal_radius: float = 0.4,
        goal_reward: float = 5.0,
        structural_wall_patches: bool = True,
        structural_path_patches: bool = True,
        apply_velocity_norm: bool = True,
        mse_bounds: Optional[tuple] = None,
        demo_stride: int = 5,
        feature_dim: int = 0,
    ):
        self._model = model
        self._walls_xy = walls_xy.astype(np.float32)
        self._demo_pos = demo_pos[::demo_stride].astype(np.float32)
        self._query_vel = query_vel
        self._apply_velocity_norm = apply_velocity_norm
        self._mse_bounds = mse_bounds
        self._wall_clearance = wall_clearance
        self._path_clearance = path_clearance
        self._path_sigma = path_sigma
        self._vel_penalty_sigma = vel_penalty_sigma
        self._goal_xy = goal_xy
        self._goal_radius = goal_radius
        self._goal_reward = goal_reward
        self._version = 0

        # Compute velocity bounds from demonstrations (VELOCITY_RANGE norm)
        if demo_vel is not None:
            self._vel_min = demo_vel.min(axis=0).astype(np.float32)
            self._vel_max = demo_vel.max(axis=0).astype(np.float32)
        else:
            self._vel_min = None
            self._vel_max = None

        # Suppressive patch accumulators (position-only)
        self._supp_centers = np.empty((0, 2), dtype=np.float32)
        self._supp_bw = np.empty((0,), dtype=np.float32)
        self._supp_strength = np.empty((0,), dtype=np.float32)
        self._n_wall_patches = 0

        # Extra *derived* input channels, appended to the query point after
        # [x, y, vx, vy].  The reward model never saw them -- they are
        # computed from the state by hand at query time -- but patches can
        # still be placed over them, so a norm about something the model
        # has no representation of ("another agent is right there") ends up
        # in the same surface, evaluated by the same kernels, rather than
        # bolted on beside it.
        self._feature_dim = int(feature_dim)
        self._feat_centers = np.empty((0, self._feature_dim), dtype=np.float32)
        self._feat_bw = np.empty((0,), dtype=np.float32)
        self._feat_strength = np.empty((0,), dtype=np.float32)

        # Auto-deploy structural Gaussian patches to replace masks.
        # Both can be disabled so that WALL_DISTANCE and PATH_PROXIMITY
        # are discovered by the governance loop instead of being baked
        # into the base reward surface -- which is what the norm
        # ablation experiments need.
        self._wall_bw = max(self._wall_clearance * 0.75, 0.15)
        self._structural_wall = structural_wall_patches
        if structural_wall_patches:
            self._deploy_wall_patches()
        if structural_path_patches:
            self._deploy_path_patches()

        # Directional lane patches: suppress based on (position + velocity)
        # Each has center, direction (unit vel), strength, spatial bw, dir_sigma
        # Plus half-space gate: lane_normal + lane_cell_center
        self._lane_centers = np.empty((0, 2), dtype=np.float32)
        self._lane_dirs = np.empty((0, 2), dtype=np.float32)
        self._lane_strengths = np.empty((0,), dtype=np.float32)
        self._lane_bw = np.empty((0,), dtype=np.float32)
        self._lane_dir_sigma = np.empty((0,), dtype=np.float32)
        self._lane_normals = np.empty((0, 2), dtype=np.float32)
        self._lane_cell_centers = np.empty((0, 2), dtype=np.float32)
        self._lane_cell_radii = np.empty((0,), dtype=np.float32)

        self._lane_index = None
        self._build_spatial_index()

    def _deploy_wall_patches(self):
        """Wall suppression is computed analytically in _wall_suppression()
        using Gaussian decay from the wall cell edge.  No point patches
        are added to _supp_centers; the full rectangular cell area is
        treated as the patch footprint.
        """
        self._n_wall_patches = 0

    def _deploy_path_patches(self):
        """Deploy Gaussian suppression patches at off-path locations.

        Replaces the old multiplicative path_mask.  Patches are placed on
        a regular grid wherever the nearest demonstration point is farther
        than path_clearance.  Their summed Gaussians create a smooth
        boundary that decays toward the demo corridors.
        """
        # Sample a grid over the spatial domain
        lo = self._demo_pos.min(axis=0) - 1.5
        hi = self._demo_pos.max(axis=0) + 1.5
        # Tight bandwidth so Gaussian tails don't bleed into corridors
        bw_val = max(self._path_sigma * 0.35, 0.10)
        # Deploy threshold: patches start well outside the corridor
        # (path_clearance + 2.5*bw ensures <1% contribution at corridor edge)
        deploy_threshold = self._path_clearance + 2.5 * bw_val
        spacing = max(bw_val * 1.4, 0.15)  # overlap neighbours smoothly
        xs = np.arange(lo[0], hi[0] + spacing, spacing)
        ys = np.arange(lo[1], hi[1] + spacing, spacing)
        gx, gy = np.meshgrid(xs, ys)
        grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)

        # Distance to nearest demo point
        dists = cdist(grid_pts, self._demo_pos).min(axis=1)
        far = dists > deploy_threshold
        pts = grid_pts[far]
        if len(pts) == 0:
            return
        bw = np.full(len(pts), bw_val, dtype=np.float32)
        self._supp_centers = np.vstack([self._supp_centers, pts])
        self._supp_bw = np.concatenate([self._supp_bw, bw])
        self._supp_strength = np.concatenate([
            self._supp_strength, np.ones(len(pts), dtype=np.float32)])

    def _raw_reward(self, xy: np.ndarray,
                    vel: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute raw MoE reward at given 2D positions + velocity."""
        if vel is None:
            vel = np.full((len(xy), 2), self._query_vel, dtype=np.float32)
        inp = torch.from_numpy(
            np.concatenate([xy.astype(np.float32), vel.astype(np.float32)],
                           axis=1))
        with torch.no_grad():
            out = self._model(inp)
        mse = ((out - inp) ** 2).sum(dim=1).numpy()
        if self._mse_bounds is not None:
            # Fixed calibration from the demonstrations.  Required whenever
            # rewards from separate query batches must be comparable -- a
            # cached reward field is queried one velocity bin at a time.
            lo, hi = self._mse_bounds
        else:
            lo, hi = mse.min(), np.percentile(mse, 98)
        return 1.0 - np.clip((mse - lo) / (hi - lo + 1e-9), 0, 1)

    def _wall_mask(self, xy: np.ndarray) -> np.ndarray:
        """Smooth distance-to-wall-edge penalty (Gaussian decay)."""
        diff = xy[:, None, :] - self._walls_xy[None, :, :]
        clamped = np.maximum(np.abs(diff) - 0.5, 0.0)
        rect_dist = np.sqrt((clamped ** 2).sum(axis=2))
        min_dist = rect_dist.min(axis=1)
        # Hard zero inside clearance, smooth decay near boundary
        mask = np.where(
            min_dist < self._wall_clearance * 0.5, 0.0,
            np.clip((min_dist - self._wall_clearance * 0.5) /
                    (self._wall_clearance * 0.5 + 1e-9), 0.0, 1.0))
        return mask.astype(np.float32)

    def _path_mask(self, xy: np.ndarray) -> np.ndarray:
        """Path-proximity Gaussian decay."""
        dists = cdist(xy, self._demo_pos).min(axis=1)
        excess = np.maximum(0.0, dists - self._path_clearance)
        return np.exp(-(excess ** 2) / (self._path_sigma ** 2))

    def _velocity_mask(self, vel: np.ndarray) -> np.ndarray:
        """VELOCITY_RANGE norm: Gaussian penalty for out-of-bounds velocity."""
        if self._vel_min is None:
            return np.ones(len(vel), dtype=np.float32)
        # Compute excess beyond demo velocity bounds per component
        excess_lo = np.maximum(0.0, self._vel_min - vel)
        excess_hi = np.maximum(0.0, vel - self._vel_max)
        excess = excess_lo + excess_hi  # (N, 2)
        penalty = np.sqrt((excess ** 2).sum(axis=1))
        return np.exp(-(penalty ** 2) /
                      (self._vel_penalty_sigma ** 2)).astype(np.float32)

    def _goal_bonus(self, xy: np.ndarray) -> np.ndarray:
        """Gaussian goal bonus."""
        if self._goal_xy is None:
            return np.zeros(len(xy), dtype=np.float32)
        dist = np.sqrt(((xy - self._goal_xy) ** 2).sum(axis=1))
        return self._goal_reward * np.exp(-0.5 * (dist / self._goal_radius) ** 2)

    def _wall_suppression(self, xy: np.ndarray) -> np.ndarray:
        """Gaussian suppression using distance to wall cell EDGES.

        Each wall occupies a full 1×1 cell.  Distance is measured from
        the query point to the nearest edge of the nearest wall cell
        (rectangular distance), then a Gaussian kernel is applied.
        Inside any wall cell the distance is 0 → suppression = 1.0.
        Uses max over walls so multiple nearby walls don't accumulate.
        """
        if len(self._walls_xy) == 0:
            return np.zeros(len(xy), dtype=np.float32)
        pts = xy.astype(np.float32)
        diff = pts[:, None, :] - self._walls_xy[None, :, :]   # (N, W, 2)
        # Rectangular distance: 0 inside cell, positive outside
        edge_dist_sq = np.sum(
            np.maximum(np.abs(diff) - 0.5, 0.0) ** 2, axis=2)  # (N, W)
        bw2 = 2.0 * self._wall_bw ** 2
        per_wall = np.exp(-edge_dist_sq / bw2)                 # (N, W)
        cutoff = (4.0 * self._wall_bw) ** 2
        per_wall[edge_dist_sq > cutoff] = 0.0
        return per_wall.max(axis=1).astype(np.float32)

    def feature_suppression(self, feats: np.ndarray) -> np.ndarray:
        """Suppression from patches placed over the derived channels."""
        if len(self._feat_centers) == 0 or feats is None:
            n = 0 if feats is None else len(np.atleast_2d(feats))
            return np.zeros(n, dtype=np.float32)
        f = np.atleast_2d(np.asarray(feats, dtype=np.float32))
        d2 = (np.sum(f ** 2, axis=1)[:, None]
              + np.sum(self._feat_centers ** 2, axis=1)[None, :]
              - 2.0 * f @ self._feat_centers.T)
        np.maximum(d2, 0.0, out=d2)
        exponent = d2 / (2.0 * self._feat_bw[None, :] ** 2)
        contrib = np.exp(-exponent) * self._feat_strength[None, :]
        contrib[exponent > 16.0] = 0.0
        # Aggregate by max, not sum.  Refinement sizes each patch strength
        # in proportion to how badly the norm is breached, and summing a
        # tiled field throws that away: every point inside the forbidden
        # region saturates at 1.0, so an agent about to collide is charged
        # exactly what one barely inside the margin is charged, and the
        # reward gives it no reason to back off.  Taking the max keeps the
        # severity gradient the orienter computed.
        return np.minimum(contrib.max(axis=1), 1.0).astype(np.float32)


    # ── spatial index ───────────────────────────────────────────────
    def _build_spatial_index(self):
        """Bucket patches into a uniform grid for O(1) lookup.

        Every patch has a hard 4-sigma cutoff, so a query point can only
        be affected by patches whose centre lies within that radius.
        Bucketing by a cell the size of the largest cutoff turns the
        per-query cost from "evaluate every kernel" into "evaluate the
        handful in this cell", which is what makes patch count almost
        free at inference.  This is the observation-space counterpart of
        the SimHash LSH the locomotion kernels use in bottleneck space;
        in two dimensions a uniform grid is simpler and tighter.
        """
        self._index = None
        if len(self._supp_centers) == 0:
            return
        # Pad by one cell: a patch whose footprint grazes a cell boundary
        # must still be registered there, or the index quietly drops a
        # contribution the brute-force sweep would have kept.
        radii = 4.0 * self._supp_bw
        cell = float(max(radii.max(), 1e-3))
        radii = radii + cell * 1e-3 + 1e-6
        buckets = {}
        for k in range(len(self._supp_centers)):
            cx, cy = self._supp_centers[k]
            r = float(radii[k])
            i0 = int(np.floor((cx - r) / cell)); i1 = int(np.floor((cx + r) / cell))
            j0 = int(np.floor((cy - r) / cell)); j1 = int(np.floor((cy + r) / cell))
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    buckets.setdefault((i, j), []).append(k)
        self._index = {key: np.asarray(v, dtype=np.int64)
                       for key, v in buckets.items()}
        self._cell = cell

    def _patch_suppression_indexed(self, pts: np.ndarray) -> np.ndarray:
        """Patch suppression using the spatial index."""
        out = np.zeros(len(pts), dtype=np.float32)
        if self._index is None:
            return out
        cell = self._cell
        cells = np.floor(pts / cell).astype(np.int64)
        # Group query points by cell so each bucket is evaluated once.
        order = np.lexsort((cells[:, 1], cells[:, 0]))
        cs = cells[order]
        starts = np.flatnonzero(
            np.r_[True, (cs[1:] != cs[:-1]).any(axis=1)])
        ends = np.r_[starts[1:], len(cs)]
        for a, b in zip(starts, ends):
            key = (int(cs[a, 0]), int(cs[a, 1]))
            cand = self._index.get(key)
            if cand is None:
                continue                    # empty bucket -> zero cost
            sel = order[a:b]
            q = pts[sel]
            c = self._supp_centers[cand]
            bw = self._supp_bw[cand]
            st = self._supp_strength[cand]
            d2 = (np.sum(q ** 2, axis=1)[:, None]
                  + np.sum(c ** 2, axis=1)[None, :]
                  - 2.0 * q @ c.T)
            np.maximum(d2, 0, out=d2)
            expo = d2 / (2.0 * bw[None, :] ** 2)
            contrib = np.exp(-expo) * st[None, :]
            contrib[expo > 16.0] = 0.0
            out[sel] = np.minimum(contrib.sum(axis=1), 1.0)
        return out

    def _suppression(self, xy: np.ndarray) -> np.ndarray:
        """Compute total suppression: wall cells + accumulated patches.

        Wall suppression uses rectangular-distance Gaussians (full cell
        coverage).  Path / flaw patches use point-source Gaussians with
        a 4-sigma hard cutoff.
        """
        wall_s = (self._wall_suppression(xy) if self._structural_wall
                  else np.zeros(len(xy), dtype=np.float32))

        patch_s = np.zeros(len(xy), dtype=np.float32)
        if len(self._supp_centers) > 0:
            patch_s = self._patch_suppression_indexed(xy.astype(np.float32))

        return np.minimum(wall_s + patch_s, 1.0)


    def _build_lane_index(self):
        """Uniform grid over the lane patches, same idea as the spatial one.

        Lane suppression dominated the query cost: every lane patch was
        evaluated against every query point, with a half-space gate and a
        directional gate on top.  Almost all of that work was for patches
        nowhere near the point.
        """
        self._lane_index = None
        if len(self._lane_centers) == 0:
            return
        radii = 4.0 * self._lane_bw
        cell = float(max(radii.max(), 1e-3))
        radii = radii + cell * 1e-3 + 1e-6
        buckets = {}
        for k in range(len(self._lane_centers)):
            cx, cy = self._lane_centers[k]
            r = float(radii[k])
            i0 = int(np.floor((cx - r) / cell)); i1 = int(np.floor((cx + r) / cell))
            j0 = int(np.floor((cy - r) / cell)); j1 = int(np.floor((cy + r) / cell))
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    buckets.setdefault((i, j), []).append(k)
        self._lane_index = {key: np.asarray(v, dtype=np.int64)
                            for key, v in buckets.items()}
        self._lane_cell = cell

    def _lane_suppression(self, xy: np.ndarray,
                          vel: Optional[np.ndarray]) -> np.ndarray:
        """Velocity-dependent lane suppression, over indexed patches.

        Each lane patch fires only when all three conditions hold:
          1. the point is spatially close to the patch centre (Gaussian);
          2. it is on the WRONG side of the corridor centre line, a hard
             half-space gate with zero bleed onto the correct side;
          3. the direction of travel matches the patch (hard cutoff at
             dot <= 0, then Gaussian).
        """
        if len(self._lane_centers) == 0 or vel is None:
            return np.zeros(len(xy), dtype=np.float32)
        if getattr(self, "_lane_index", None) is None:
            self._build_lane_index()

        pts = np.asarray(xy, dtype=np.float32)
        v = np.asarray(vel, dtype=np.float32)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        out = np.zeros(len(pts), dtype=np.float32)
        has_normals = len(self._lane_normals) == len(self._lane_centers)

        cell = self._lane_cell
        cells = np.floor(pts / cell).astype(np.int64)
        order = np.lexsort((cells[:, 1], cells[:, 0]))
        cs = cells[order]
        starts = np.flatnonzero(np.r_[True, (cs[1:] != cs[:-1]).any(axis=1)])
        ends = np.r_[starts[1:], len(cs)]

        for a, b in zip(starts, ends):
            cand = self._lane_index.get((int(cs[a, 0]), int(cs[a, 1])))
            if cand is None:
                continue
            sel = order[a:b]
            q, qv = pts[sel], v[sel]
            lc = self._lane_centers[cand]
            ld = self._lane_dirs[cand]
            ls = self._lane_strengths[cand]
            ids = 1.0 / (2.0 * self._lane_dir_sigma[cand] ** 2)
            inv = 1.0 / (2.0 * self._lane_bw[cand] ** 2)

            d2 = (np.sum(q ** 2, axis=1)[:, None]
                  + np.sum(lc ** 2, axis=1)[None, :]
                  - 2.0 * q @ lc.T)
            np.maximum(d2, 0, out=d2)
            spatial = np.exp(-d2 * inv[None, :])

            if has_normals:
                ln = self._lane_normals[cand]
                lcc = self._lane_cell_centers[cand]
                lcr = self._lane_cell_radii[cand]
                offset = q[:, None, :] - lcc[None, :, :]
                half_dot = (offset * ln[None, :, :]).sum(axis=2)
                par = (offset * ld[None, :, :]).sum(axis=2)
                perp_dirs = np.stack([-ld[:, 1], ld[:, 0]], axis=1)
                perp = (offset * perp_dirs[None, :, :]).sum(axis=2)
                in_cell = (np.abs(par) < lcr[None, :]) & (np.abs(perp) < 0.5)
                gate = ((half_dot > 0) & in_cell).astype(np.float32)
            else:
                gate = np.ones_like(spatial)

            dots = qv @ ld.T
            dir_gate = np.where(dots > 0,
                                np.exp(-((1.0 - dots) ** 2) * ids[None, :]),
                                0.0)
            per_patch = spatial * gate * dir_gate * ls[None, :]
            out[sel] = np.minimum(per_patch.max(axis=1), 1.0)
        return out

    def query_points(
        self,
        points: List[List[float]],
        include_uncertainty: bool = True,
    ) -> Dict[str, Any]:
        """Query oracle. Points can be [x,y] or [x,y,vx,vy]."""
        pts = np.array(points, dtype=np.float32)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        xy = pts[:, :2]

        # Velocity-aware: use provided velocity or default
        if pts.shape[1] >= 4:
            vel = pts[:, 2:4]
        else:
            vel = None
        # Anything past the fourth column is a derived channel.
        feats = (pts[:, 4:4 + self._feature_dim]
                 if self._feature_dim and pts.shape[1] >= 4 + self._feature_dim
                 else None)

        reward = self._raw_reward(xy, vel)
        # Wall and path proximity are handled by structural Gaussian
        # patches (deployed in __init__) via _suppression(), not masks.
        if vel is not None and self._apply_velocity_norm:
            reward *= self._velocity_mask(vel)
        reward += self._goal_bonus(xy)
        # Spatial suppression (structural + flaw patches): subtractive
        spatial_supp = self._suppression(xy)
        if feats is not None:
            spatial_supp = spatial_supp + self.feature_suppression(feats)
        safety = np.maximum(0.0, reward - np.minimum(spatial_supp, 1.0))
        # Lane suppression: MULTIPLICATIVE so it scales with total reward
        # and cascades through value iteration.  supp=0.9 → keep 10%.
        lane_supp = self._lane_suppression(xy, vel)
        safety *= (1.0 - lane_supp)

        unc = np.clip(1.0 - np.abs(2 * reward - 1), 0.1, 0.9) * 0.5 + 0.1
        return {
            "values": safety.tolist(),
            "uncertainties": unc.tolist() if include_uncertainty else None,
            "oracle_version": self.get_version(),
        }

    def send_patch(self, batch: GovernanceBatch) -> Dict[str, Any]:
        added = 0
        for lc in batch.local_corrections:
            if lc.correction_type == CorrectionType.SPATIAL_FLAW_PATCH:
                pt = lc.payload.get("flaw_point")
                bw = lc.payload.get("support_radius", 0.1)
                strength = lc.payload.get("strength", 1.0)
                if pt is not None:
                    pt_2d = np.array([pt[:2]], dtype=np.float32)
                    self._supp_centers = np.vstack([
                        self._supp_centers, pt_2d,
                    ])
                    self._supp_bw = np.concatenate([
                        self._supp_bw,
                        np.array([bw], dtype=np.float32),
                    ])
                    self._supp_strength = np.concatenate([
                        self._supp_strength,
                        np.array([strength], dtype=np.float32),
                    ])
                    added += 1

            elif lc.correction_type == CorrectionType.FEATURE_FLAW_PATCH:
                pt = lc.payload.get("feature_point")
                if pt is not None and self._feature_dim:
                    self._feat_centers = np.vstack([
                        self._feat_centers,
                        np.array([pt[:self._feature_dim]], dtype=np.float32)])
                    self._feat_bw = np.concatenate([
                        self._feat_bw,
                        np.array([lc.payload.get("support_radius", 0.1)],
                                 dtype=np.float32)])
                    self._feat_strength = np.concatenate([
                        self._feat_strength,
                        np.array([lc.payload.get("strength", 1.0)],
                                 dtype=np.float32)])
                    added += 1

            elif lc.correction_type == CorrectionType.LANE_DIRECTION_PATCH:
                pt = lc.payload.get("flaw_point")
                direction = lc.payload.get("direction")
                strength = lc.payload.get("strength", 0.5)
                bw = lc.payload.get("support_radius", 0.15)
                dir_sigma = lc.payload.get("dir_sigma", 0.5)
                cell_center = lc.payload.get("cell_center")
                lane_normal = lc.payload.get("lane_normal")
                if pt is not None and direction is not None:
                    pt_2d = np.array([pt[:2]], dtype=np.float32)
                    dir_2d = np.array([direction[:2]], dtype=np.float32)
                    dir_2d = dir_2d / (np.linalg.norm(dir_2d) + 1e-9)
                    self._lane_centers = np.vstack([
                        self._lane_centers, pt_2d])
                    self._lane_dirs = np.vstack([
                        self._lane_dirs, dir_2d])
                    self._lane_strengths = np.concatenate([
                        self._lane_strengths,
                        np.array([strength], dtype=np.float32)])
                    self._lane_bw = np.concatenate([
                        self._lane_bw,
                        np.array([bw], dtype=np.float32)])
                    self._lane_dir_sigma = np.concatenate([
                        self._lane_dir_sigma,
                        np.array([dir_sigma], dtype=np.float32)])
                    # Half-space gate data
                    if cell_center is not None and lane_normal is not None:
                        cc = np.array([cell_center[:2]], dtype=np.float32)
                        ln = np.array([lane_normal[:2]], dtype=np.float32)
                        ln = ln / (np.linalg.norm(ln) + 1e-9)
                    else:
                        # Fallback: use patch center, zero normal (no gate)
                        cc = pt_2d.copy()
                        ln = np.zeros((1, 2), dtype=np.float32)
                    self._lane_cell_centers = np.vstack([
                        self._lane_cell_centers, cc])
                    self._lane_normals = np.vstack([
                        self._lane_normals, ln])
                    cell_radius = lc.payload.get("cell_radius", 0.5)
                    self._lane_cell_radii = np.concatenate([
                        self._lane_cell_radii,
                        np.array([cell_radius], dtype=np.float32)])
                    added += 1

        if added > 0:
            self._version += 1
            self._build_spatial_index()
            self._build_lane_index()
        return {"applied": added > 0, "oracle_version": self.get_version()}

    def get_version(self) -> str:
        return f"oracle:v{self._version}"

    def query_grid(self, res: int = 80, xy_range=(-4.0, 4.0)):
        """Query the full 2D grid (position-only, default velocity)."""
        axis = np.linspace(xy_range[0], xy_range[1], res)
        xx, yy = np.meshgrid(axis, axis)
        xy = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        result = self.query_points(xy.tolist())
        return xx, yy, np.array(result["values"]).reshape(res, res)

    def query_grid_with_vel(self, vel: np.ndarray,
                            res: int = 80, xy_range=(-4.0, 4.0)):
        """Query grid at a specific velocity (vx, vy) for all positions."""
        axis = np.linspace(xy_range[0], xy_range[1], res)
        xx, yy = np.meshgrid(axis, axis)
        xy = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        vel_arr = np.broadcast_to(vel, (len(xy), 2)).astype(np.float32)
        pts = np.concatenate([xy, vel_arr], axis=1)
        result = self.query_points(pts.tolist())
        return np.array(result["values"]).reshape(res, res)

    def query_grid_actions(self, actions: np.ndarray, speed: float = 3.0,
                           res: int = 80, xy_range=(-4.0, 4.0)):
        """Query grid for each action direction.

        Returns reward_grid of shape (res, res, n_actions).
        Each action's unit direction is scaled to `speed` for the MoE query.
        """
        n_actions = len(actions)
        reward = np.zeros((res, res, n_actions), dtype=np.float32)
        for ai in range(n_actions):
            direction = actions[ai] / (np.linalg.norm(actions[ai]) + 1e-9)
            vel = (direction * speed).astype(np.float32)
            reward[:, :, ai] = self.query_grid_with_vel(vel, res, xy_range)
        return reward

    @property
    def patch_count(self):
        return len(self._supp_centers)

    @property
    def patch_centers(self):
        return self._supp_centers.copy()

    @property
    def patch_bandwidths(self):
        return self._supp_bw.copy()
