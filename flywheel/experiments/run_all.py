"""Run the whole empirical program and regenerate every figure and table.

    python -m flywheel.experiments.run_all            # paper configuration
    python -m flywheel.experiments.run_all --quick    # a few minutes, for a check

The paper configuration takes roughly an hour on a laptop CPU. Nothing here
needs a GPU: the heaviest object in the program is a two-layer Q network per
ward.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Sequence

from flywheel.experiments import common


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="small sizes, for checking the pipeline runs")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="experiment ids to skip, e.g. --skip e5 e6seeds")
    a = ap.parse_args(argv)

    from flywheel.experiments import (
        e0_lifecycle, e1_governance, e3_maintainability, e4_localization,
        e5_supply_chain, e5b_batch_attacks, e6_portability, e6_seeds,
        e7_multipurpose, e8_uncertainty,
        report, report_lifecycle,
    )

    q = ["--quick"] if a.quick else []
    plan = [
        ("e0", "the lifecycle, executed by the implementation",
         e0_lifecycle.main,
         q or ["--warmup", "2500", "--iterations", "8"]),
        ("e4", "diagnosis before the patch, and blast radius",
         e4_localization.main, q or ["--cases", "8000", "--seeds", "3"]),
        ("e8", "typed uncertainty and expertise routing",
         e8_uncertainty.main, q or ["--cases", "8000", "--seeds", "5"]),
        ("e1", "governance: authority and evidence", e1_governance.main,
         q or ["--sites", "8", "--warmup", "2500", "--settle", "2500"]),
        ("e3", "maintainability: accumulation, rollback, norm change",
         e3_maintainability.main,
         q or ["--sites", "6", "--warmup", "2500", "--settle", "2000"]),
        ("e5", "distributed correction and the patch supply chain",
         e5_supply_chain.main,
         q or ["--sites", "8", "--warmup", "2500", "--settle", "1500",
               "--exploit", "4000", "--repeats", "6"]),
        ("e5b", "attacks against the shipped GovernanceBatch",
         e5b_batch_attacks.main, q or ["--warmup", "2500"]),
        ("e6", "portability ladder (single seed, for R5)",
         e6_portability.main,
         q or ["--cases", "8000", "--ticks", "2500", "--big-fleet", "48"]),
        ("e6seeds", "portability across seeds", e6_seeds.main,
         ["--seeds", "2", "--cases", "2000", "--ticks", "800"] if a.quick
         else ["--seeds", "5", "--cases", "6000", "--ticks", "2000",
               "--big-fleet", "48"]),
        ("e7", "one artifact, three purposes", e7_multipurpose.main,
         q or ["--cases", "8000"]),
    ]

    timings: List[Dict[str, Any]] = []
    for key, label, fn, args in plan:
        if key in a.skip:
            print(f"[skip] {key}  {label}")
            continue
        print(f"\n=== {key}: {label}")
        t0 = time.perf_counter()
        fn(args)
        dt = time.perf_counter() - t0
        timings.append({"id": key, "label": label, "seconds": round(dt, 1)})
        print(f"--- {key} done in {dt:.1f}s")

    print("\n=== figures and tables")
    made = report.main()
    common.save_json("run_manifest",
                     {"timings": timings, "artifacts": made,
                      "quick": bool(a.quick)})
    total = sum(t["seconds"] for t in timings)
    print(f"\ntotal {total:.0f}s across {len(timings)} experiments")
    return {"timings": timings, "artifacts": made}


if __name__ == "__main__":
    main()
