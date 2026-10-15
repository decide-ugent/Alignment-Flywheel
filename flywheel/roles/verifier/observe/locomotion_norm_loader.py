"""LocomotionNormLoader — loads norms and passes locomotion-specific context."""

from typing import Any, Dict

from flywheel.protocols.ooda.observe_step import ObserveStep


class LocomotionNormLoader(ObserveStep):
    """Observe: load norms + dim_stats for locomotion verification."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "candidate": context["candidate"],
            "norms": context.get("norms", []),
            "dim_stats": context.get("dim_stats"),
            "dim_groups": context.get("dim_groups", {}),
        }
