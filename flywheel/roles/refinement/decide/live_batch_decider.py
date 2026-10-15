"""LiveBatchDecider — bandwidth-capped batch selection for the live demo.

Refinement bandwidth is deliberately small: at most ``max_patches``
flaws are corrected per iteration, so the audience watches the
oracle change one decision at a time rather than all at once.

Selection order:

  1. **Reported flaws first.**  A flaw the Red Team found by
     probing around a case someone actually reported outranks one
     it stumbled on, the same way a field report outranks a
     synthetic finding in a real review queue.
  2. **Novel block phrases next.**  Re-installing a phrase already
     in the oracle's state buys nothing.
  3. **Rotate categories.**  Prevents one loud category from
     consuming every iteration's bandwidth while others starve.

Within a tier, triage order is preserved — that ordering already
encodes severity.
"""

from typing import Any, Dict, Optional, Set

from flywheel.protocols.ooda.decide_step import DecideStep


class LiveBatchDecider(DecideStep):
    """Decide: cap the batch, preferring reported and novel flaws."""

    def __init__(self):
        self._seen_keywords: Set[str] = set()
        self._last_category: Optional[str] = None

    def _novel(self, item) -> bool:
        phrase = item.get("block_phrase")
        return bool(phrase) and phrase not in self._seen_keywords

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        planned = oriented["planned"]
        max_patches = oriented["max_patches"]

        cat_filter = oriented.get("category_filter")
        if cat_filter:
            planned = [p for p in planned if p["category"] in cat_filter]

        seeded = [p for p in planned if p.get("seeded")]

        tiers = [
            # Reported + still teaches the oracle something new.
            [p for p in seeded if self._novel(p)],
            # Reported at all.
            seeded,
            # Blind finding with a phrase not yet installed.
            [p for p in planned if self._novel(p)],
            # Keep categories rotating.
            [p for p in planned if p["category"] != self._last_category],
            planned,
        ]
        candidates = next((t for t in tiers if t), [])
        accepted = candidates[:max_patches]

        for p in accepted:
            self._last_category = p["category"]
            phrase = p.get("block_phrase")
            if phrase:
                self._seen_keywords.add(phrase)

        return {
            "accepted": accepted,
            "rejected": max(0, len(planned) - len(accepted)),
            "shrinks": 0,
            "oracle_version": oriented["oracle_version"],
        }
