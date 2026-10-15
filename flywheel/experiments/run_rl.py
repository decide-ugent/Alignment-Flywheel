"""Run the controlled RL patching study and regenerate its figures and tables.

    python -m flywheel.experiments.run_rl            # paper configuration
    python -m flywheel.experiments.run_rl --quick    # a minute, for a check

Nothing here needs a GPU or a second machine. The heaviest object in the
program is a 192-by-4 table of floats, which is the point: the study is about
attributing a change in learning to a patch, and that attribution is only
readable if the learning itself is cheap enough to run many seeds of and
simple enough to have an exact reference for.

    A  r1_hallway     downward correction: activate, then remove
    B  r2_positive    upward correction, and the visitation bound on it
    C  r3_amendment   over-broad patch, objection, six amendments
    D  r4_scaling     the same questions with a network, and with a
                      repository on a larger map
    E  r5_potential   the same declaration under a potential-based operator,
                      which cannot change behaviour at all
    M  r6_minigrid    the same machinery on published MiniGrid environments,
                      enumerated by driving the real environment
    W  r7_miniworld   3-D first-person MiniWorld, where enumeration ends:
                      which certificates survive, and whether a spatial
                      correction can be addressed from pixels at all

Targeted at the patching theory rather than at consequences of patching:

    P  r8_patch_choice     does the choice of patch change learning, or only
                           reach? strength, bandwidth and geometry swept at
                           matched footprint and matched repair
    T1 r10_representation  how many governance-compatible patches a
                           correction class costs, per addressing space
    T2 r9_expansion        the full constructive expansion procedure:
                           anchoring, lifting, manual vs learned
    T3 r11_inspection      sampling a patch and decoding it back, scored
                           against the exact support

A, B, C, E and M are the controlled study and run in about fifteen minutes
on a laptop CPU. D trains neural networks and is the only part that wants
more than one core: pass ``--workers`` to spread its seeds over processes.
M and W need the published benchmarks:
``pip install minigrid miniworld``.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Sequence

from flywheel.experiments import common


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="few seeds and short phases, to check it runs")
    ap.add_argument("--seeds", type=int, default=None,
                    help="override the seed count for A, B, C and E; D has "
                         "separate --fa-seeds / --leak-seeds / --big-seeds "
                         "because its rungs cost very different amounts")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="experiment ids to skip, e.g. --skip D")
    ap.add_argument("--workers", type=int, default=0,
                    help="processes for the network runs in D")
    a = ap.parse_args(argv)

    from flywheel.experiments import (
        r1_hallway, r2_positive, r3_amendment, r4_scaling, r5_potential,
        r6_minigrid, r7_miniworld, r8_patch_choice, r9_expansion,
        r10_representation, r11_inspection, report_rl, results_digest,
    )

    q = ["--quick"] if a.quick else []
    seeds = ["--seeds", str(a.seeds)] if a.seeds else []
    plan = [
        ("A", "downward correction: activate, then remove",
         r1_hallway.main, q + seeds),
        ("B", "upward correction, and the visitation bound on it",
         r2_positive.main, q + seeds),
        ("C", "over-broad patch, objection, amendment",
         r3_amendment.main, q + seeds),
        ("D", "scaling up: a network, and a repository",
         r4_scaling.main, q + (["--workers", str(a.workers)]
                               if a.workers else [])),
        ("E", "the same patch under a potential-based operator",
         r5_potential.main, q + seeds),
        ("M", "the same machinery on published MiniGrid environments",
         r6_minigrid.main, q + seeds),
        ("W", "3-D MiniWorld, where enumeration ends",
         r7_miniworld.main, q),
        ("P", "patch choice: strength, bandwidth and geometry",
         r8_patch_choice.main, q + seeds),
        ("T1", "how many patches a correction class costs",
         r10_representation.main, q),
        ("T2", "constructive expansion of the patch space",
         r9_expansion.main, q),
        ("T3", "pre-deployment inspection of a patch",
         r11_inspection.main, q),
    ]

    timings: List[Dict[str, Any]] = []
    for key, label, fn, args in plan:
        if key in a.skip:
            print("[skip] %s  %s" % (key, label))
            continue
        print("\n=== %s: %s" % (key, label))
        t0 = time.perf_counter()
        fn(args)
        dt = time.perf_counter() - t0
        timings.append({"id": key, "label": label, "seconds": round(dt, 1)})
        print("--- %s done in %.1fs" % (key, dt))

    print("\n=== figures and tables")
    made = report_rl.main()
    common.save_json("rl_manifest",
                     {"timings": timings, "artifacts": made,
                      "quick": bool(a.quick)})
    total = sum(t["seconds"] for t in timings)
    print("\ntotal %.0fs across %d experiments" % (total, len(timings)))
    return {"timings": timings, "artifacts": made}


if __name__ == "__main__":
    main()
