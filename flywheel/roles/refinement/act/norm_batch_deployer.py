"""NormBatchDeployer — assemble a GovernanceBatch for a compiled norm.

Differs from :class:`BatchDeployer` in two ways it needs to:

* it carries the patch **strength** Refinement computed, so a
  severity-proportional correction survives into the oracle rather than
  arriving as a flat one;
* the correction type is a parameter, so the same deployer can place a
  patch over the maze (``SPATIAL_FLAW_PATCH``) or over a derived input
  channel (``FEATURE_FLAW_PATCH``).

It still emits an AUDIT_COVERAGE_UPDATE per patch, so the flywheel
overlay can track what this iteration covered.
"""

from typing import Any, Dict

from flywheel.protocols.ooda.act_step import ActStep
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.enums import CorrectionType


class NormBatchDeployer(ActStep):
    """Act: build the GovernanceBatch for one refinement pass."""

    def __init__(self,
                 correction_type: CorrectionType = CorrectionType.SPATIAL_FLAW_PATCH,
                 point_key: str = "flaw_point",
                 norm_label: str = "norm"):
        self._correction_type = correction_type
        self._point_key = point_key
        self._norm_label = norm_label

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        accepted = decision.get("accepted", [])
        oracle_version = decision.get("oracle_version", "oracle:v0")
        v = int(oracle_version.split("v")[-1]) if "v" in oracle_version else 0

        corrections, patched_points = [], []
        for item in accepted:
            pt = [float(x) for x in item["point"][:2]]
            bw = float(item.get("final_bw", item.get("proposed_bw", 0.1)))
            strength = float(item.get("final_strength", 1.0))
            norm = item.get("norm", self._norm_label)
            corrections.append(LocalCorrection(
                correction_type=self._correction_type,
                payload={self._point_key: pt,
                         "support_radius": bw,
                         "strength": strength},
                description=(f"{norm} patch at "
                             f"({pt[0]:.2f},{pt[1]:.2f}) "
                             f"bw={bw:.3f} s={strength:.2f}"),
            ))
            corrections.append(LocalCorrection(
                correction_type=CorrectionType.AUDIT_COVERAGE_UPDATE,
                payload={"case_class": f"{norm}|bw={bw:.2f}"},
            ))
            patched_points.append(pt)

        batch = GovernanceBatch(
            from_oracle_version=oracle_version,
            to_oracle_version=f"oracle:v{v + 1}",
            local_corrections=corrections,
            regression_evidence={
                "patched": len(patched_points),
                "rejected": decision.get("rejected", 0),
                "shrinks": decision.get("shrinks", 0),
                "weakens": decision.get("weakens", 0),
                "max_basin_suppression":
                    decision.get("max_basin_suppression", 0.0),
            },
            signature="regression-verified",
        )
        return {
            "batch": batch,
            "patched_points": patched_points,
            "rejected": decision.get("rejected", 0),
            "shrinks": decision.get("shrinks", 0),
            "predicted_coverage": len(patched_points),
        }
