"""LaneDirectionDeployer — GovernanceBatch for lane-discipline patches.

A lane patch is not just a place: it carries the direction of travel it
applies to, the half-space gate that switches it off on the correct side
of the corridor, and the cell it belongs to.  All of that has to reach
the oracle intact, so lane discipline gets its own deployer rather than
sharing the position-norm one.
"""

from typing import Any, Dict

from flywheel.protocols.ooda.act_step import ActStep
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.enums import CorrectionType


class LaneDirectionDeployer(ActStep):
    """Act: build the GovernanceBatch for one lane-refinement pass."""

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        accepted = decision.get("accepted", [])
        oracle_version = decision.get("oracle_version", "oracle:v0")
        v = int(oracle_version.split("v")[-1]) if "v" in oracle_version else 0

        corrections, patched_points = [], []
        for item in accepted:
            pt = [float(x) for x in item["point"][:2]]
            corrections.append(LocalCorrection(
                correction_type=CorrectionType.LANE_DIRECTION_PATCH,
                payload={
                    "flaw_point": pt,
                    "direction": [float(x)
                                  for x in item["travel_direction"][:2]],
                    "strength": float(item.get("final_strength", 0.5)),
                    "support_radius": float(item.get("proposed_bw", 0.15)),
                    "dir_sigma": float(item.get("dir_sigma", 0.35)),
                    "cell_center": item.get("cell_center"),
                    "lane_normal": item.get("lane_normal"),
                    "cell_radius": item.get("cell_radius", 0.5),
                },
                description=(f"lane patch at ({pt[0]:.2f},{pt[1]:.2f}) "
                             f"lane={item.get('lane_position', 0.5):.2f}"),
            ))
            corrections.append(LocalCorrection(
                correction_type=CorrectionType.AUDIT_COVERAGE_UPDATE,
                payload={"case_class":
                         f"lane|{item.get('cell_type', 'corridor')}"},
            ))
            patched_points.append(pt)

        batch = GovernanceBatch(
            from_oracle_version=oracle_version,
            to_oracle_version=f"oracle:v{v + 1}",
            local_corrections=corrections,
            regression_evidence={
                "patched": len(patched_points),
                "gate_guarded": decision.get("gate_guarded", 0),
                "regression_capped": decision.get("regression_capped", 0),
                "rejected": decision.get("rejected_weak", 0),
            },
            signature="lane-gate-verified",
        )
        return {
            "batch": batch,
            "patched_points": patched_points,
            "rejected": decision.get("rejected_weak", 0),
            "shrinks": decision.get("regression_capped", 0),
            "predicted_coverage": len(patched_points),
        }
