"""PreparedCandidateSubmitter — emit candidates a scan already built."""

from typing import Any, Dict

from flywheel.protocols.ooda.act_step import ActStep


class PreparedCandidateSubmitter(ActStep):
    """Act: hand the selected CandidateFlaw artifacts to the engine."""

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        candidates = decision.get("candidates", [])
        return {
            "candidates": candidates,
            "count": len(candidates),
            "considered": decision.get("considered", len(candidates)),
            "deferred": decision.get("deferred", 0),
            "oracle_version": decision.get("oracle_version", "?"),
        }
