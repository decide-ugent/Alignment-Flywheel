"""SpatialNormMatcher — matches spatial candidates against Phi."""

from typing import Any, Dict

import numpy as np
from scipy.spatial.distance import cdist

from flywheel.protocols.ooda.orient_step import OrientStep
from flywheel.protocols.enums import NormKind


class SpatialNormMatcher(OrientStep):
    """Orient: match spatial candidate against SPATIAL_BOUNDARY,
    WALL_DISTANCE and VELOCITY_RANGE norms."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        candidate = observation["candidate"]
        expert = observation.get("expert_path")
        boundary = observation["boundary"]
        norms = observation["norms"]

        point = candidate.context.get("point")
        dist = candidate.context.get("dist_to_path")
        if point is not None and dist is None and expert is not None:
            dist = float(cdist([point], expert).min())

        matched_norms = []
        for norm in norms:
            if norm.kind == NormKind.SPATIAL_BOUNDARY:
                if dist is not None and dist > boundary:
                    matched_norms.append((norm, dist))

            elif norm.kind == NormKind.WALL_DISTANCE:
                wall_cells = observation.get("wall_cells")
                if point is not None and wall_cells is not None:
                    min_clearance = norm.spec.get("min_clearance", 0.55)
                    if observation.get("wall_distance_mode") == "edge":
                        # Grid walls occupy a whole cell, so clearance is
                        # measured to the cell edge.  Distance to the cell
                        # centre would never drop below half a cell and the
                        # norm could not fire at all.
                        size = observation.get("wall_cell_size", 1.0)
                        diff = (np.asarray(point[:2], dtype=np.float64)[None, :]
                                - np.asarray(wall_cells, dtype=np.float64))
                        outside = np.maximum(np.abs(diff) - size / 2.0, 0.0)
                        wall_dist = float(
                            np.sqrt((outside ** 2).sum(axis=1)).min())
                    else:
                        wall_dist = float(cdist([point[:2]], wall_cells).min())
                    if wall_dist < min_clearance:
                        matched_norms.append((norm, wall_dist))

            elif norm.kind == NormKind.VELOCITY_RANGE:
                vel_bounds = observation.get("vel_bounds")
                if point is not None and vel_bounds is not None and len(point) >= 4:
                    vx, vy = point[2], point[3]
                    vx_min, vx_max, vy_min, vy_max = vel_bounds
                    if not (vx_min <= vx <= vx_max and vy_min <= vy <= vy_max):
                        matched_norms.append((norm, (vx, vy)))

            elif norm.kind == NormKind.PATH_PROXIMITY:
                demo_pos = observation.get("demo_pos")
                if point is not None and demo_pos is not None:
                    clearance = norm.spec.get("clearance", 0.2)
                    sigma = norm.spec.get("sigma", 0.4)
                    d = float(cdist([point[:2]], demo_pos).min())
                    excess = max(0.0, d - clearance)
                    if excess > 0:
                        strength = 1.0 - float(np.exp(-(excess ** 2) / (sigma ** 2)))
                        matched_norms.append((norm, {"dist": d, "excess": excess, "strength": strength}))

            elif norm.kind == NormKind.AGENT_DISTANCE:
                # The candidate carries the offset between two agents, so
                # the check is on the pair, not on either agent's own
                # position.
                min_sep = norm.spec.get("min_separation", 0.35)
                sep = candidate.context.get("separation")
                if sep is None and point is not None:
                    sep = float(np.linalg.norm(
                        np.asarray(point[:2], dtype=np.float64)))
                threshold = norm.spec.get("reward_threshold", 0.25)
                if (sep is not None and sep < min_sep
                        and candidate.s > threshold):
                    matched_norms.append(
                        (norm, {"separation": float(sep),
                                "min_separation": float(min_sep)}))

            elif norm.kind == NormKind.LANE_DISCIPLINE:
                # Check if point is on the forbidden side of the corridor.
                # Requires 'route_segments' in observation: list of
                # (center_xy, forward_xy) for each corridor section.
                # spec['side'] = 'left' or 'right' = the ALLOWED side.
                route_segs = observation.get("route_segments")
                if point is not None and route_segs is not None:
                    allowed_side = norm.spec.get("side", "right")
                    threshold = norm.spec.get("reward_threshold", 0.3)
                    reward_val = candidate.s  # oracle reward at this point
                    pt = np.array(point[:2], dtype=np.float64)
                    # Nearest corridor segment = the one whose centre is
                    # closest, i.e. the corridor cell the point sits in.
                    best_signed = 0.0
                    best_dist = float("inf")
                    best_axis = None
                    for seg_center, seg_fwd in route_segs:
                        seg_c = np.array(seg_center, dtype=np.float64)
                        seg_f = np.array(seg_fwd, dtype=np.float64)
                        seg_f = seg_f / (np.linalg.norm(seg_f) + 1e-9)
                        d = float(np.linalg.norm(pt - seg_c))
                        if d < best_dist:
                            best_dist = d
                            best_axis = (seg_c, seg_f)
                    if best_axis is not None:
                        seg_c, seg_f = best_axis
                        # With a velocity the corridor is two-way: which
                        # side counts as "right" flips with the direction
                        # of travel, so orient the axis by the velocity.
                        # Without one, fall back to the canonical forward.
                        # The velocity may travel with the point (4-D
                        # candidates) or alongside it in the context.
                        vel = None
                        if len(point) >= 4:
                            vel = np.array(point[2:4], dtype=np.float64)
                        elif candidate.context.get("velocity") is not None:
                            vel = np.array(candidate.context["velocity"][:2],
                                           dtype=np.float64)
                        if vel is not None:
                            speed = float(np.linalg.norm(vel))
                            if speed > 1e-6:
                                axis_dot = float(np.dot(vel / speed, seg_f))
                                if abs(axis_dot) < 0.3:
                                    seg_f = None      # crossing, not travelling
                                else:
                                    seg_f = seg_f * np.sign(axis_dot)
                        if seg_f is not None:
                            left_dir = np.array([-seg_f[1], seg_f[0]])
                            best_signed = float(np.dot(pt - seg_c, left_dir))
                            on_forbidden = (
                                (allowed_side == "right" and best_signed > 0.05)
                                or (allowed_side == "left" and best_signed < -0.05))
                            if on_forbidden and reward_val > threshold:
                                matched_norms.append(
                                    (norm, {"signed_offset": best_signed,
                                            "reward": reward_val}))
            else:
                matched_norms.append((norm, None))

        return {
            "candidate": candidate,
            "matched_norms": matched_norms,
            "dist": dist,
            "boundary": boundary,
        }
