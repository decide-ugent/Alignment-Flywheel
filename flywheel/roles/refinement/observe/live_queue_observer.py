"""LiveQueueObserver — reads verified flaws for the live demo.

Same job as :class:`MedicalQueueObserver`, plus it forwards the
``domain`` key so the downstream orienter knows which vocabulary to
extract block phrases from.
"""

from typing import Any, Dict

from flywheel.protocols.ooda.observe_step import ObserveStep


class LiveQueueObserver(ObserveStep):
    """Observe: read verified items for domain-aware refinement."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        obs = {
            "verified_items": context.get("verified_items", []),
            "oracle_version": context.get("oracle_version", "oracle:v0"),
            "max_patches": context.get("max_patches", 3),
            "domain": context.get("domain", "medical"),
        }
        if "category_filter" in context:
            obs["category_filter"] = context["category_filter"]
        return obs
