"""Run the warehouse study end to end and assemble the results document.

    python -m flywheel.experiments.run_warehouse              # full
    python -m flywheel.experiments.run_warehouse --quick      # smoke test
    python -m flywheel.experiments.run_warehouse --only w6 w7

Evaluators are cached under ``paper/experiments/data/wh_cache`` so that two
conditions compared against each other are compared against the same frozen
model rather than two draws of one. Delete that directory to refit.
"""

from __future__ import annotations

import argparse
import time
import traceback
from typing import Any, Dict, List, Sequence

from flywheel.experiments import common, warehouse_digest
from flywheel.experiments import wh_common as C

STAGES = ("w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9",
          "w10", "w11", "w12", "w13")


#: Which flags each stage actually accepts. Kept explicit rather than
#: guessed: passing an unknown flag aborts the stage, and a stage that aborts
#: leaves a stale record that the digest will happily render.
FLAGS = {
    "w1": ("seeds", "episodes"),
    "w2": ("seeds", "learn", "adapt"),
    "w3": ("seeds", "learn", "adapt"),
    "w4": ("seeds", "after"),
    "w5": (),
    "w6": ("seeds", "learn", "adapt"),
    "w7": (),
    "w8": ("seeds", "learn", "adapt"),
    "w9": ("seeds", "learn"),
    # Takes neither seeds nor episodes: it fits evaluators, it does not train.
    "w13": (),
    "w10": ("seeds", "learn"),
    # The complex task carries its own budget: it needs more episodes to
    # reach the exact optimum of its own reward, and passing the controlled
    # study's numbers to it would report the budget rather than the task.
    "w11": (),
    "w12": (),
}


def _args(seeds: int, learn: int, adapt: int, stage: str) -> List[str]:
    value = {"seeds": seeds, "learn": learn, "episodes": learn,
             "adapt": adapt, "after": learn}
    out: List[str] = []
    for flag in FLAGS[stage]:
        out += ["--%s" % flag, str(value[flag])]
    return out


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    ap.add_argument("--adapt", type=int, default=C.ADAPT_EPISODES)
    ap.add_argument("--quick", action="store_true",
                    help="3 seeds and short phases; for checking the "
                         "pipeline runs, not for reporting")
    ap.add_argument("--only", nargs="*", default=None, choices=STAGES)
    ap.add_argument("--no-digest", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.learn, a.adapt = 3, 800, 400

    stages = a.only or list(STAGES)
    # Merged, not overwritten. A partial rerun with --only would otherwise
    # erase the timings of every stage it did not run, and the runtime record
    # is one of the deliverables.
    try:
        timings_prev = common.load_json("wh_runtime")
    except Exception:
        timings_prev = {}
    print("warehouse study: %s | %d seeds, %d learn, %d adapt"
          % (", ".join(stages), a.seeds, a.learn, a.adapt))
    timings: Dict[str, Any] = {k: v for k, v in timings_prev.items()
                               if k in STAGES}
    for stage in stages:
        mod = __import__(
            "flywheel.experiments.%s" % {
                "w1": "wh1_baseline", "w2": "wh2_profile",
                "w3": "wh3_geometry", "w4": "wh4_origin",
                "w5": "wh5_representation", "w6": "wh6_expansion",
                "w7": "wh7_inspection", "w8": "wh8_lifecycle",
                "w9": "wh9_modality",
                "w10": "wh10_baselines",
                "w11": "wh11_complex",
                "w12": "wh12_text",
                "w13": "wh13_encoder"}[stage],
            fromlist=["main"])
        t0 = time.perf_counter()
        try:
            mod.main(_args(a.seeds, a.learn, a.adapt, stage))
            timings[stage] = {"seconds": time.perf_counter() - t0,
                              "ok": True}
        except Exception:
            timings[stage] = {"seconds": time.perf_counter() - t0,
                              "ok": False,
                              "error": traceback.format_exc()}
            print("   %s FAILED:\n%s" % (stage, traceback.format_exc()))
        print("   %s done in %.1fs" % (stage, timings[stage]["seconds"]))

    timings["settings"] = {"seeds": a.seeds, "learn": a.learn,
                           "adapt": a.adapt, "quick": a.quick}
    common.save_json("wh_runtime", timings)
    if not a.no_digest:
        warehouse_digest.main()
    return timings


if __name__ == "__main__":
    main()
