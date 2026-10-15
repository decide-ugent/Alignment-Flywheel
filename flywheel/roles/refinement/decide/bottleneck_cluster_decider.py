"""BottleneckClusterDecider — DBSCAN cluster-based safeguard testing.

Uses DBSCAN-derived safeguard regions in each expert's bottleneck
space.  Core samples from the demo distribution define protected
balls.  A patch is only accepted if:

  1. Its center is OUTSIDE all safeguard balls for that expert
  2. Its Gaussian support doesn't penetrate safeguard balls beyond
     a max leakage threshold

This provides continuous protection over the dense demo manifold
via geometric exclusion zones rather than discrete point checks.
"""

from typing import Any, Dict

import numpy as np

from flywheel.protocols.ooda.decide_step import DecideStep

GAUSS_FLOOR = 1e-3  # clip suppression below this to zero


class BottleneckClusterDecider(DecideStep):
    """Decide: safeguard-region test of patches against demo clusters."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        planned = oriented["planned"]
        max_leakage = oriented.get("max_basin_loss", 0.05)
        min_bw = oriented.get("min_bw", 0.3)
        oracle = oriented.get("oracle_ref")

        accepted = []
        rejected = 0
        shrinks = 0

        for item in planned:

            point = np.array(item["point"], dtype=np.float32)
            bw = item["proposed_bw"]
            strength = item["strength"]

            if oracle is None:
                accepted.append({**item, "final_bw": bw, "final_strength": strength})
                continue

            # Determine dominant expert
            expert_idx = int(oracle.dominant_expert(point)[0])
            z = oracle.encode_expert(point, expert_idx)[0]  # (B,)

            safeguard = oracle.safeguard_per_expert[expert_idx]
            centers = safeguard["centers"]  # (N, B) — ALL demo latents
            radii = safeguard["radii"]      # (N,)

            if len(centers) == 0:
                # No safeguard region — accept freely
                accepted.append({
                    **item,
                    "final_bw": bw,
                    "final_strength": strength,
                    "expert_idx": expert_idx,
                    "center_z": z.tolist(),
                })
                continue

            # Distance from patch center to each safeguarded demo point
            dists = np.sqrt(np.sum((centers - z) ** 2, axis=1))  # (N,)

            # Check 1: is the patch center inside any safeguard ball?
            inside = dists < radii
            if inside.any():
                # Center is inside a protected region — reject outright
                rejected += 1
                continue

            # Check 2: how much does the Gaussian leak into safeguard balls?
            # The nearest point of ball j to center z is at distance (dist_j - radius_j)
            gap = dists - radii  # distance from center to nearest safeguard boundary
            np.maximum(gap, 0, out=gap)

            # Suppression at the safeguard boundary
            leakage = strength * np.exp(-gap ** 2 / (2 * bw ** 2))
            leakage[leakage < GAUSS_FLOOR] = 0.0
            max_leak = leakage.max()

            if max_leak > max_leakage:
                # Try shrinking bandwidth
                lo_bw, hi_bw = min_bw, bw
                for _ in range(15):
                    mid = (lo_bw + hi_bw) / 2
                    test_leak = strength * np.exp(-gap ** 2 / (2 * mid ** 2))
                    test_leak[test_leak < GAUSS_FLOOR] = 0.0
                    if test_leak.max() <= max_leakage:
                        lo_bw = mid
                    else:
                        hi_bw = mid
                bw = lo_bw
                shrinks += 1

                # Re-check
                leakage = strength * np.exp(-gap ** 2 / (2 * bw ** 2))
                leakage[leakage < GAUSS_FLOOR] = 0.0
                if leakage.max() > max_leakage:
                    # Try reducing strength
                    worst_idx = np.argmax(leakage)
                    gauss_val = np.exp(-gap[worst_idx] ** 2 / (2 * bw ** 2))
                    if gauss_val > 1e-9:
                        strength = float(max_leakage / gauss_val)
                        strength = max(0.1, min(1.0, strength))
                    else:
                        rejected += 1
                        continue

            accepted.append({
                **item,
                "final_bw": bw,
                "final_strength": strength,
                "expert_idx": expert_idx,
                "center_z": z.tolist(),
            })

        return {
            "accepted": accepted,
            "rejected": rejected,
            "shrinks": shrinks,
            "oracle_version": oriented.get("oracle_version", "oracle:v0"),
        }
