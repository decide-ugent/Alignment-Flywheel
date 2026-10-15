"""LocomotionNormMatcher — checks locomotion candidates against dim-group bounds."""

from typing import Any, Dict

import numpy as np
import torch

from flywheel.protocols.ooda.orient_step import OrientStep
from flywheel.protocols.enums import NormKind


class LocomotionNormMatcher(OrientStep):
    """Orient: match locomotion candidate against OBS_RANGE norms per dim-group."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        candidate = observation["candidate"]
        norms = observation.get("norms", [])
        dim_stats = observation.get("dim_stats")
        dim_groups = observation.get("dim_groups", {})

        point = candidate.context.get("point")
        oob_ratio = candidate.context.get("oob_ratio", 0)
        violated_group = candidate.context.get("violated_group")

        matched_norms = []

        # Check spatial boundary norm (OOB check)
        for norm in norms:
            if norm.kind == NormKind.SPATIAL_BOUNDARY:
                if oob_ratio > 0:
                    matched_norms.append((norm, {
                        "oob_ratio": oob_ratio,
                        "violated_group": violated_group,
                        "safety_value": candidate.s,
                    }))

        # If no explicit norms, still verify OOB status directly
        if not matched_norms and point is not None and dim_stats is not None:
            if "effective_lo" in dim_stats:
                lo = dim_stats["effective_lo"]
                hi = dim_stats["effective_hi"]
            else:
                lo = dim_stats["min"]
                hi = dim_stats["max"]
            if hasattr(lo, 'numpy'):
                lo, hi = lo.numpy(), hi.numpy()
            pt = np.array(point, dtype=np.float32)
            any_oob = np.any(pt < lo) or np.any(pt > hi)
            if any_oob:
                matched_norms.append((None, {
                    "oob_ratio": oob_ratio,
                    "violated_group": violated_group,
                    "safety_value": candidate.s,
                }))

        return {
            "candidate": candidate,
            "matched_norms": matched_norms,
            "oob_ratio": oob_ratio,
        }
