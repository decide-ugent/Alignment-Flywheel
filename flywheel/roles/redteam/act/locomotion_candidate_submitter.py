"""LocomotionCandidateSubmitter — emits CandidateFlaw artifacts for locomotion."""

from typing import Any, Dict

from flywheel.protocols.ooda.act_step import ActStep
from flywheel.protocols.artifacts.candidate_flaw import CandidateFlaw


class LocomotionCandidateSubmitter(ActStep):
    """Act: emit CandidateFlaw artifacts from locomotion flaw indices."""

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        indices = decision["sorted_flaw_indices"]
        points = decision["points"]
        values = decision["values"]
        total_oob = decision["total_oob"]
        violated_groups = decision["violated_groups"]
        version = decision["oracle_version"]

        candidates = []
        for i in indices:
            pt = points[i].tolist()
            candidates.append(CandidateFlaw(
                context={
                    "point": pt,
                    "oob_ratio": float(total_oob[i]),
                    "violated_group": violated_groups[i],
                },
                trajectory={
                    "kind": "spatial",
                    "steps": [{"payload": {"point": pt}}],
                },
                s=float(values[i]),
                u=float(min(0.9, 0.2 + total_oob[i])),
                u_thresh=0.5,
                v_O=version,
            ))

        return {"candidates": candidates, "count": len(candidates)}
