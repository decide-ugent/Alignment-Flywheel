"""W14 -- how much of the governance cost is the shape of a patch.

Every addressing result in this study counts patches, because a patch is a
thing somebody reviews, approves, records and maintains. That count is a
property of two things, and the study has so far varied only one of them. It
has compared *spaces* -- the deployed record, the frozen evaluator basis, the
frame encoding, text -- while holding the patch shape fixed at a ball.

A ball is the most restrictive shape available. Its single radius has to stop
short of the nearest protected case in *any* direction, so one protected case
near a dense region of targets costs the whole neighbourhood, however
irrelevant the coordinate it differs on. Three shapes are compared here on
identical classes, identical spaces and the identical governance rule:

    ball        one radius, Euclidean. What every other experiment uses.
    box         one radius, sup norm. Reaches sqrt(d) further along a
                diagonal, and is the first alternative anyone reaches for.
    interval    an independent bound on each side of each axis, anchored on a
                real transition: "this correction is anchored here, and
                reaches this far below and this far above on each
                coordinate".

The comparison is not free and the experiment refuses to report it as though
it were. A ball is one number. An interval box is ``2d`` numbers, and a
reviewer has to read all of them to know what the patch touches. So the count
of patches is reported beside the count of *declared numbers*, which is the
quantity a review actually has to get through, and beside the footprint,
because a shape that covers a class in one object by reaching across half the
table has not saved anybody anything.

What the geometry cannot do is also worth stating in advance. No shape
escapes a collision: where a protected case sits at distance zero from a
target, every one of these is empty there, and that is the representation
failing rather than the geometry.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_patch as wp

#: Budget per class. Generous, so that a geometry which needs many patches
#: reports how many rather than hitting the cap.
MAX_PATCHES = 160


def declared_numbers(pset, dim: int) -> int:
    """How many numbers a reviewer has to read to know what a set touches.

    A ball declares a centre and a radius; an interval box declares a centre
    and two bounds per coordinate. Counting them is the only way to keep the
    comparison honest, because the patch count alone would make the most
    expressive shape look free.
    """
    n = 0
    for p in pset.patches:
        n += dim + 1                       # centre, magnitude
        if p.kernel == "interval":
            n += 2 * dim
        else:
            n += 1                         # the radius
    return n


def footprint(pset, env, space) -> float:
    Z = space.table(env)
    d = np.abs(pset.delta(Z))
    live = env.live
    return float((d[live] > 0).sum()) / max(1, int(live.sum()))


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, _meta, corr = C.standard(a.layout)
    base = ev.reward()
    spaces = {"full vector": wp.vector_space(env),
              "frozen evaluator": wp.evaluator_space(env, ev)}

    out: Dict[str, Any] = {"layout": a.layout, "max_patches": MAX_PATCHES,
                           "rows": []}
    print("W14  how much of the governance cost is the shape of a patch")
    print("   %-18s %-9s %-10s %8s %8s %10s %10s"
          % ("space", "class", "geometry", "patches", "coverage",
             "numbers", "footprint"))

    for sname, space in spaces.items():
        Z = space.table(env)
        for cname, c in corr.items():
            mag = C.minimal_magnitude(env, base, space, c,
                                      max_patches=MAX_PATCHES)["magnitude"]
            for gname in ("ball", "box", "interval"):
                if gname == "interval":
                    g = wp.interval_cover(space, env, c, mag, MAX_PATCHES,
                                          Z=Z)
                else:
                    g = wp.greedy_cover(space, env, c, mag, MAX_PATCHES,
                                        kernel=("hardball" if gname == "ball"
                                                else "box"), Z=Z)
                row = {"space": sname, "correction": cname,
                       "geometry": gname,
                       "patches": g["patches"], "coverage": g["coverage"],
                       "complete": g["complete"],
                       "blocked_by_collision": g["blocked_by_collision"],
                       "budget_exhausted": g["budget_exhausted"],
                       "declared_numbers": declared_numbers(g["pset"],
                                                            space.dim),
                       "footprint": footprint(g["pset"], env, space)}
                out["rows"].append(row)
                print("   %-18s %-9s %-10s %8d %8.2f %10d %10.3f%s"
                      % (sname, cname, gname, row["patches"],
                         row["coverage"], row["declared_numbers"],
                         row["footprint"],
                         "  blocked" if row["blocked_by_collision"] else
                         ("  capped" if row["budget_exhausted"] else "")))

    # -- what the shape bought, and what it cost --------------
    def pick(sname, cname, gname):
        for r in out["rows"]:
            if (r["space"], r["correction"], r["geometry"]) == (sname, cname,
                                                                gname):
                return r
        return None

    gains = []
    for sname in spaces:
        for cname in corr:
            b, i = pick(sname, cname, "ball"), pick(sname, cname, "interval")
            if not b or not i or b["patches"] == 0:
                continue
            gains.append({
                "space": sname, "correction": cname,
                "patches_ball": b["patches"], "patches_interval": i["patches"],
                "patch_ratio": i["patches"] / max(1, b["patches"]),
                "numbers_ball": b["declared_numbers"],
                "numbers_interval": i["declared_numbers"],
                "numbers_ratio": (i["declared_numbers"]
                                  / max(1, b["declared_numbers"])),
                "coverage_ball": b["coverage"],
                "coverage_interval": i["coverage"],
                "footprint_ball": b["footprint"],
                "footprint_interval": i["footprint"]})
    out["ball_against_interval"] = gains
    if gains:
        pr = float(np.median([g["patch_ratio"] for g in gains]))
        nr = float(np.median([g["numbers_ratio"] for g in gains]))
        cov = [g for g in gains
               if g["coverage_interval"] > g["coverage_ball"] + 1e-9]
        out["summary"] = {
            "median_patch_ratio": pr, "median_numbers_ratio": nr,
            "classes_covered_further": len(cov), "classes": len(gains),
            "verdict": (
                "the shape is a large part of the cost: the interval box "
                "needs %.0f%% of the patches a ball needs, and %.0f%% of the "
                "numbers to declare them" % (100 * pr, 100 * nr)
                if pr < 0.9 and nr < 1.0 else
                "the shape buys patches and costs description: %.0f%% of the "
                "patches, %.0f%% of the numbers, so whether it is worth it "
                "depends on whether a review is priced per patch or per "
                "number" % (100 * pr, 100 * nr)
                if pr < 0.9 else
                "the shape is not the binding constraint here: the interval "
                "box needs %.0f%% of the patches a ball needs" % (100 * pr))}
        print("   median patches, interval against ball: %.2f" % pr)
        print("   median declared numbers, interval against ball: %.2f" % nr)
        print("   classes the box covers further than the ball: %d of %d"
              % (len(cov), len(gains)))
        print("   %s" % out["summary"]["verdict"])
    common.save_json("wh14_geometry", out)
    return out


if __name__ == "__main__":
    main()
