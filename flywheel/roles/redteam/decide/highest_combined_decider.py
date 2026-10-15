"""HighestCombinedDecider — prioritises flaws by oracle safety score descending.

Worst offenders first: OOB observations with the highest safety value
are the most dangerous (the oracle should not trust them).
"""

from typing import Any, Dict

import numpy as np

from flywheel.protocols.ooda.decide_step import DecideStep


class HighestCombinedDecider(DecideStep):
    """Decide: sort flaws by safety value descending (worst first)."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        indices = oriented["flaw_indices"]
        values = oriented["values"]

        if len(indices) == 0:
            return {
                "sorted_flaw_indices": np.array([], dtype=int),
                "points": oriented["points"],
                "values": values,
                "total_oob": oriented["total_oob"],
                "violated_groups": oriented["violated_groups"],
                "oracle_version": oriented["oracle_version"],
            }

        order = np.argsort(-values[indices])
        sorted_indices = indices[order]

        return {
            "sorted_flaw_indices": sorted_indices,
            "points": oriented["points"],
            "values": values,
            "total_oob": oriented["total_oob"],
            "violated_groups": oriented["violated_groups"],
            "oracle_version": oriented["oracle_version"],
        }
