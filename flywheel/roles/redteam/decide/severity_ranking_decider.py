"""SeverityRankingDecider — choose which discovered flaws to pursue.

An iteration has a budget.  This ranks the candidates a scan produced by
how badly the norm is breached and keeps the worst ``max_candidates`` of
them, so the loop spends each round where the surface is most wrong
rather than wherever the sweep happened to start.

Candidates the budget excludes are not discarded from the run -- the next
iteration rescans a surface that has changed, and they reappear if they
still breach.
"""

from typing import Any, Dict

from flywheel.protocols.ooda.decide_step import DecideStep


class SeverityRankingDecider(DecideStep):
    """Decide: rank candidates by severity, keep the worst N."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        candidates = list(oriented.get("candidates", []))
        max_candidates = oriented.get("max_candidates", 100000)

        candidates.sort(
            key=lambda c: -float(c.context.get("severity",
                                               c.context.get("patch_strength",
                                                             0.0))))
        kept = candidates[:max_candidates]
        return {
            **oriented,
            "candidates": kept,
            "considered": len(candidates),
            "deferred": max(0, len(candidates) - len(kept)),
        }
