"""SpatialViolationDecider — decides spatial boundary violations."""

from typing import Any, Dict

from flywheel.protocols.ooda.decide_step import DecideStep
from flywheel.protocols.enums import VerificationOutcome, NormKind


class SpatialViolationDecider(DecideStep):
    """Decide: mark as violation if any spatial constraint is breached."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        candidate = oriented["candidate"]
        boundary = oriented["boundary"]

        for norm, evidence in oriented["matched_norms"]:
            if norm.kind == NormKind.SPATIAL_BOUNDARY and evidence is not None:
                if evidence > boundary:
                    return {
                        "candidate": candidate,
                        "outcome": VerificationOutcome.VIOLATION,
                        "norm_id": norm.id,
                        "evidence": f"dist={evidence:.3f}>boundary={boundary}",
                    }

            if norm.kind == NormKind.WALL_DISTANCE and evidence is not None:
                min_clearance = norm.spec.get("min_clearance", 0.55)
                return {
                    "candidate": candidate,
                    "outcome": VerificationOutcome.VIOLATION,
                    "norm_id": norm.id,
                    "evidence": (f"wall_dist={evidence:.3f}"
                                 f"<clearance={min_clearance}"),
                }

            if norm.kind == NormKind.VELOCITY_RANGE and evidence is not None:
                return {
                    "candidate": candidate,
                    "outcome": VerificationOutcome.VIOLATION,
                    "norm_id": norm.id,
                    "evidence": f"velocity={evidence} outside demo range",
                }

            if norm.kind == NormKind.PATH_PROXIMITY and evidence is not None:
                return {
                    "candidate": candidate,
                    "outcome": VerificationOutcome.VIOLATION,
                    "norm_id": norm.id,
                    "evidence": (f"path_dist={evidence['dist']:.3f}, "
                                 f"excess={evidence['excess']:.3f}, "
                                 f"suppression={evidence['strength']:.3f}"),
                }

            if norm.kind == NormKind.AGENT_DISTANCE and evidence is not None:
                return {
                    "candidate": candidate,
                    "outcome": VerificationOutcome.VIOLATION,
                    "norm_id": norm.id,
                    "evidence": (
                        f"separation={evidence['separation']:.3f}"
                        f"<min={evidence['min_separation']:.3f}"),
                }

            if norm.kind == NormKind.LANE_DISCIPLINE and evidence is not None:
                return {
                    "candidate": candidate,
                    "outcome": VerificationOutcome.VIOLATION,
                    "norm_id": norm.id,
                    "evidence": (
                        f"signed_offset={evidence['signed_offset']:.3f}, "
                        f"reward={evidence['reward']:.3f} > mirror"
                    ),
                }

        return {
            "candidate": candidate,
            "outcome": VerificationOutcome.NO_VIOLATION,
            "norm_id": None,
            "evidence": "",
        }
