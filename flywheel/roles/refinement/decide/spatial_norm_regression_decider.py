"""SpatialNormRegressionDecider -- regression gate for position-norm patches.

A patch may only suppress behaviour that actually breaches the norm.  The
regression test is therefore run against the *compliant* part of the
demonstration data: the basin.  For every planned patch the decider
computes the cumulative suppression the accepted batch would place on the
basin, and if that exceeds ``max_basin_loss`` it first shrinks the
bandwidth, then weakens the strength, and only rejects the patch when
neither is enough.

Cumulative rather than per-patch, because the oracle sums spatial patch
contributions -- a hundred individually-harmless kernels can still bury a
demonstrated state between them.
"""

from typing import Any, Dict

import numpy as np

from flywheel.protocols.ooda.decide_step import DecideStep


class SpatialNormRegressionDecider(DecideStep):
    """Decide: accept, shrink, weaken or reject each planned patch.

    oriented keys (in addition to those the orienter passes through):
      planned          list of planned patches
      basin_points     (M, 2) compliant demonstration positions
      max_basin_loss   float (default 0.05) -- cumulative suppression cap
      min_bw           float (default 0.04)
      min_useful_strength float (default 0.05)
      max_patches      int (default unlimited)
    """

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        planned = oriented["planned"]
        basin = oriented.get("basin_points")
        max_loss = oriented.get("max_basin_loss", 0.05)
        min_bw = oriented.get("min_bw", 0.04)
        min_useful = oriented.get("min_useful_strength", 0.05)
        max_patches = oriented.get("max_patches", 10 ** 9)

        if basin is not None:
            basin = np.asarray(basin, dtype=np.float32)
            if len(basin) == 0:
                basin = None

        cumulative = (np.zeros(len(basin), dtype=np.float32)
                      if basin is not None else None)

        accepted = []
        shrinks = weakens = rejected = 0

        # Strongest violations first, so the tight budget is spent where
        # the norm is breached worst rather than on whatever came first.
        order = sorted(range(len(planned)),
                       key=lambda i: -planned[i].get("severity", 0.0))

        for idx in order:
            if len(accepted) >= max_patches:
                break
            item = planned[idx]
            centre = np.asarray(item["point"][:2], dtype=np.float32)
            bw = float(item["proposed_bw"])
            strength = float(item["proposed_strength"])

            if basin is not None:
                d2 = ((basin - centre[None, :]) ** 2).sum(axis=1)
                headroom = max_loss - cumulative
                worst = float((strength * np.exp(-d2 / (2.0 * bw ** 2))
                               - headroom).max())

                if worst > 0.0:
                    lo, hi = min_bw, bw
                    for _ in range(20):
                        mid = 0.5 * (lo + hi)
                        test = strength * np.exp(-d2 / (2.0 * mid ** 2))
                        if (test - headroom).max() <= 0.0:
                            lo = mid
                        else:
                            hi = mid
                    if lo > min_bw:
                        bw = lo
                        shrinks += 1
                    else:
                        # Bandwidth is already at the floor: weaken instead.
                        bw = min_bw
                        kernel = np.exp(-d2 / (2.0 * bw ** 2))
                        room = headroom / np.maximum(kernel, 1e-12)
                        strength = min(strength, float(room.min()))
                        weakens += 1

                if strength < min_useful:
                    rejected += 1
                    continue

                cumulative = cumulative + strength * np.exp(
                    -d2 / (2.0 * bw ** 2))

            accepted.append({**item, "final_bw": bw,
                             "final_strength": strength})

        return {
            "accepted": accepted,
            "total_planned": len(planned),
            "shrinks": shrinks,
            "weakens": weakens,
            "rejected": rejected,
            "max_basin_suppression": (float(cumulative.max())
                                      if cumulative is not None else 0.0),
            "oracle_version": oriented.get("oracle_version", "?"),
        }
