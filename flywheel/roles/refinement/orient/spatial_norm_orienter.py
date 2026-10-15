"""SpatialNormOrienter -- patch parameters for position-norm violations.

Turns each verified WALL_DISTANCE / PATH_PROXIMITY flaw into a planned
``SPATIAL_FLAW_PATCH``: a Gaussian kernel centred on the offending point,
with a bandwidth that tiles the violating region smoothly and a strength
proportional to how badly the norm is breached.

The bandwidth is derived from the Red Team scan spacing rather than
chosen freely -- patches must overlap enough to leave no unsuppressed
gaps inside the violating region, while staying tight enough that their
tails do not reach compliant territory.  ``SpatialNormRegressionDecider``
then shrinks anything that still threatens the demonstration basin.
"""

from typing import Any, Dict

import numpy as np

from flywheel.protocols.ooda.orient_step import OrientStep


class SpatialNormOrienter(OrientStep):
    """Orient: bandwidth and strength for a position-norm patch.

    observation keys:
      verified_items   list of (verification_result, CandidateFlaw)
      scan_spacing     float -- distance between Red Team samples
      bw_overlap       float (default 1.05) -- bw as a multiple of spacing
      min_bw / max_bw  float bandwidth bounds
      strength_scale   float (default 1.0)
      min_strength     float (default 0.25) -- floor so a barely-breached
                       point still registers as a violation
    """

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        items = observation["verified_items"]
        spacing = observation.get("scan_spacing", 0.111)
        bw_overlap = observation.get("bw_overlap", 1.05)
        min_bw = observation.get("min_bw", 0.05)
        max_bw = observation.get("max_bw", 0.40)
        strength_scale = observation.get("strength_scale", 1.0)
        min_strength = observation.get("min_strength", 0.25)

        base_bw = float(np.clip(spacing * bw_overlap, min_bw, max_bw))

        planned = []
        for result, candidate in items:
            ctx = candidate.context
            point = ctx.get("point", [0.0, 0.0])
            severity = float(ctx.get("severity", 1.0))
            norm_name = ctx.get("norm", "spatial")

            # Severity widens the kernel a little: a point deep inside the
            # forbidden band should not need its neighbours to cover it.
            bw = float(np.clip(base_bw * (1.0 + 0.35 * severity),
                               min_bw, max_bw))
            strength = float(np.clip(
                min_strength + (1.0 - min_strength) * severity, 0.0, 1.0))
            strength = float(np.clip(strength * strength_scale, 0.0, 1.0))

            planned.append({
                "point": point,
                "norm": norm_name,
                "severity": severity,
                "proposed_bw": bw,
                "proposed_strength": strength,
                "candidate": candidate,
                "result": result,
            })

        return {**observation, "planned": planned}
