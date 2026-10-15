"""LocomotionBatchDeployer — builds GovernanceBatch with bottleneck-space patches."""

from typing import Any, Dict

from flywheel.protocols.ooda.act_step import ActStep
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.enums import CorrectionType


class LocomotionBatchDeployer(ActStep):
    """Act: build GovernanceBatch with bottleneck-space suppression patches."""

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        accepted = decision["accepted"]
        oracle_version = decision.get("oracle_version", "oracle:v0")
        v = int(oracle_version.split("v")[-1]) if "v" in oracle_version else 0

        corrections = []
        patched_points = []
        for item in accepted:
            pt = item["point"]
            bw = item["final_bw"]
            strength = item.get("final_strength", 1.0)
            group = item.get("violated_group")
            oob = item.get("oob_ratio", 0)

            corrections.append(LocalCorrection(
                correction_type=CorrectionType.SPATIAL_FLAW_PATCH,
                payload={
                    "flaw_point": pt,
                    "support_radius": bw,
                    "strength": strength,
                    "group_mask": group,
                    "oob_ratio": oob,
                    "expert_idx": item.get("expert_idx"),
                },
                description=(
                    f"Expert {item.get('expert_idx')} suppress bw={bw:.3f} "
                    f"str={strength:.2f} oob={oob:.3f} group={group}"
                ),
            ))
            corrections.append(LocalCorrection(
                correction_type=CorrectionType.AUDIT_COVERAGE_UPDATE,
                payload={
                    "case_class": f"locomotion|bw={bw:.3f}|group={group}",
                },
            ))
            patched_points.append(pt)

        batch = GovernanceBatch(
            from_oracle_version=oracle_version,
            to_oracle_version=f"oracle:v{v + 1}",
            local_corrections=corrections,
            regression_evidence={
                "patched": len(patched_points),
                "rejected": decision["rejected"],
                "shrinks": decision["shrinks"],
            },
            signature="regression-verified",
        )

        return {
            "batch": batch,
            "patched_points": patched_points,
            "rejected": decision["rejected"],
            "shrinks": decision["shrinks"],
        }
