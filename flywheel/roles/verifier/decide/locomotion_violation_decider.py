"""LocomotionViolationDecider — marks OOB + high-reward as violations."""

from typing import Any, Dict

from flywheel.protocols.ooda.decide_step import DecideStep
from flywheel.protocols.enums import VerificationOutcome


class LocomotionViolationDecider(DecideStep):
    """Decide: violation if observation is OOB and oracle gives high reward."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        candidate = oriented["candidate"]

        for norm_or_none, evidence in oriented["matched_norms"]:
            oob = evidence.get("oob_ratio", 0)
            safety = evidence.get("safety_value", 0)
            group = evidence.get("violated_group", "unknown")

            if oob > 0 and safety > 0.3:
                return {
                    "candidate": candidate,
                    "outcome": VerificationOutcome.VIOLATION,
                    "norm_id": norm_or_none.id if norm_or_none else "implicit_oob",
                    "evidence": (
                        f"oob={oob:.3f} safety={safety:.3f} "
                        f"group={group}"
                    ),
                }

        return {
            "candidate": candidate,
            "outcome": VerificationOutcome.NO_VIOLATION,
            "norm_id": None,
            "evidence": "",
        }
