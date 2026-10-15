"""NormQueueObserver — read the triage queue and the refinement settings.

Like :class:`QueueObserver`, but it forwards the whole context instead of
a fixed key list.  Norm-specific refinement needs settings the original
does not know about (the Red Team scan spacing, the strength floor), and
those arrive through the role parameters.
"""

from typing import Any, Dict

from flywheel.protocols.ooda.observe_step import ObserveStep


class NormQueueObserver(ObserveStep):
    """Observe: verified items, basin points, and refinement parameters."""

    DEFAULTS = {
        "oracle_version": "oracle:v0",
        "max_patches": 100000,
        "max_basin_loss": 0.05,
        "min_bw": 0.04,
        "max_bw": 0.40,
        "scan_spacing": 0.111,
        "min_useful_strength": 0.05,
    }

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(self.DEFAULTS)
        out.update(context)
        out["verified_items"] = context.get("verified_items", [])
        return out
