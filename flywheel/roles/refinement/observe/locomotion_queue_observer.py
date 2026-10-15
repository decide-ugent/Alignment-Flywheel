"""LocomotionQueueObserver — reads verified flaws and passes oracle ref."""

from typing import Any, Dict

from flywheel.protocols.ooda.observe_step import ObserveStep


class LocomotionQueueObserver(ObserveStep):
    """Observe: read verified items + oracle ref for per-expert regression."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "verified_items": context.get("verified_items", []),
            "oracle_version": context.get("oracle_version", "oracle:v0"),
            "oracle_ref": context.get("oracle_ref"),
            "max_patches": context.get("max_patches", 200),
            "max_basin_loss": context.get("max_basin_loss", 0.05),
            "min_bw": context.get("min_bw", 0.3),
            "max_bw": context.get("max_bw", 3.0),
            "safety_floor": context.get("safety_floor", 0.3),
        }
