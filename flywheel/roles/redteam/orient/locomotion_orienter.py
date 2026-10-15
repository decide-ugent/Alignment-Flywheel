"""LocomotionOrienter — identifies flaw candidates in observation space.

A flaw is an observation that is OOB (outside demo bounds on at least
one dim_group) yet the oracle still assigns a high safety score.
"""

from typing import Any, Dict

import numpy as np
import torch

from flywheel.protocols.ooda.orient_step import OrientStep


class LocomotionOrienter(OrientStep):
    """Orient: flag observations that are OOB but still score high."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        points = observation["points"]        # (M, D)
        values = observation["values"]        # (M,)
        dim_stats = observation["dim_stats"]
        dim_groups = observation["dim_groups"]
        safety_floor = observation.get("safety_floor", 0.3)

        # Use effective bounds (with oob_margin) if available, else raw min/max
        if "effective_lo" in dim_stats:
            lo = dim_stats["effective_lo"]
            hi = dim_stats["effective_hi"]
        else:
            lo = dim_stats["min"]
            hi = dim_stats["max"]
        if hasattr(lo, 'numpy'):
            lo, hi = lo.numpy(), hi.numpy()
        # Normalise by raw demo range (not expanded range)
        raw_lo = dim_stats["min"]
        raw_hi = dim_stats["max"]
        if hasattr(raw_lo, 'numpy'):
            raw_lo, raw_hi = raw_lo.numpy(), raw_hi.numpy()

        # Compute per-group max OOB ratio
        below = np.maximum(lo - points, 0)
        above = np.maximum(points - hi, 0)
        rng = raw_hi - raw_lo + 1e-9

        group_oob = {}
        for name, dims in dim_groups.items():
            d = dims.numpy() if isinstance(dims, torch.Tensor) else np.array(dims)
            g_below = below[:, d] / rng[d]
            g_above = above[:, d] / rng[d]
            group_oob[name] = np.maximum(g_below, g_above).max(axis=1)

        # A point is OOB if any group has non-zero OOB ratio
        any_oob = np.zeros(len(points), dtype=bool)
        total_oob = np.zeros(len(points), dtype=np.float32)
        violated_groups = [None] * len(points)
        for name, oob in group_oob.items():
            mask = oob > 0
            any_oob |= mask
            total_oob += oob
            for i in np.where(mask)[0]:
                if violated_groups[i] is None:
                    violated_groups[i] = name
                else:
                    violated_groups[i] += f",{name}"

        # Flaws: OOB AND safety value above floor
        flaw_mask = any_oob & (values > safety_floor)
        flaw_indices = np.where(flaw_mask)[0]

        return {
            "points": points,
            "values": values,
            "total_oob": total_oob,
            "group_oob": group_oob,
            "violated_groups": violated_groups,
            "flaw_indices": flaw_indices,
            "oracle_version": observation["oracle_version"],
            "dim_stats": dim_stats,
            "dim_groups": dim_groups,
        }
