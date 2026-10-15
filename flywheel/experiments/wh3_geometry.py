"""W3 -- support geometry and accumulation (C2, C4).

**Geometry.** The same correction expressed as a ball, an axis-aligned box, a
hand-declared anisotropic ellipse, an ellipse fitted to the evidence, and a
two-component mixture. Comparing them on repair alone would be meaningless --
a shape with more reach repairs more by having more reach -- so they are
compared twice under matched conditions:

    matched footprint   every geometry is allowed the same fraction of live
                        transitions, and the question is how much of the
                        correction class it carries
    matched repair      every geometry must carry the whole class, and the
                        question is how much else it touches

An infeasible match is reported as infeasible rather than silently dropped: a
geometry that cannot reach the footprint budget without exceeding the
protected-exposure budget has failed the comparison, and that is a result.

**Accumulation.** Corrections are added one at a time and the repository is
measured after each. Two things are separated that a raw patch count runs
together:

    representation overhead   splitting one correction field into more patch
                              objects. Under a sum aggregation this must
                              change the reward table by exactly zero, and
                              that is checked bitwise rather than assumed.
    additional obligations    genuinely distinct corrections, which interact,
                              overlap, and can interfere.

Correction strength in overlaps is reported directly, because attributing an
effect to "five patches" when what changed was the total magnitude on the
overlap is the easiest mistake available here.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flywheel.envs.warehouse import NORMS
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run
from flywheel.experiments.rl_patch import (
    Patch, PatchSet, addressing, anisotropic_patch, fit_density_mixture,
    fit_density_patch, footprint,
)

MAX_PATCHES = 30


def shapes(space, env, corr, magnitude: float, coverage: float,
           max_patches: int) -> Dict[str, Optional[PatchSet]]:
    """One correction, five geometries, all fitted to the same evidence."""
    Z = space.table(env)
    E = Z[corr.targets]
    centre = E.mean(axis=0)
    spread = E.std(axis=0)
    # Scales for the hand-declared ellipse: the reciprocal of the class's own
    # spread per coordinate, which is the anisotropy an operator could read
    # off a scatter plot without fitting anything.
    scales = 1.0 / np.maximum(spread, 1e-6)
    scales = scales / max(1e-9, float(scales.min()))
    r0 = float(np.linalg.norm(E - centre, axis=1).max()) * coverage

    out: Dict[str, Optional[PatchSet]] = {}
    out["ball"] = PatchSet(space, (Patch(
        "ball", tuple(centre), r0, magnitude * corr.sign,
        direction=corr.sign),))
    box_r = float(np.abs(E - centre).max()) * coverage
    out["box"] = PatchSet(space, (Patch(
        "box", tuple(centre), box_r, magnitude * corr.sign, kernel="box",
        direction=corr.sign),))
    ar = float(np.sqrt(((E - centre) * scales) ** 2).sum(-1).max()) * coverage
    out["anisotropic (declared)"] = PatchSet(space, (anisotropic_patch(
        "aniso", centre, ar, magnitude * corr.sign, scales,
        direction=corr.sign),))
    try:
        out["ellipse (fitted)"] = PatchSet(space, (fit_density_patch(
            "density", Z, corr.targets, magnitude * corr.sign,
            coverage=coverage, direction=corr.sign),))
    except Exception:
        out["ellipse (fitted)"] = None
    try:
        out["mixture k=2 (fitted)"] = PatchSet(space, fit_density_mixture(
            "mix", Z, corr.targets, magnitude * corr.sign, k=2,
            coverage=coverage, direction=corr.sign))
    except Exception:
        out["mixture k=2 (fitted)"] = None
    out["greedy cover (balls)"] = wp.greedy_cover(
        space, env, corr, magnitude, max_patches)["pset"]
    return out


def score(space, env, corr, pset: PatchSet) -> Dict[str, Any]:
    Z = space.table(env)
    fired = pset.support(Z)
    row = addressing(fired, corr.targets, corr.protected, env.live)
    row["footprint"] = footprint(pset, Z, env.live)
    row["patches"] = len(pset.patches)
    return row


def match_footprint(space, env, corr, magnitude: float, budget: float,
                    max_patches: int) -> Dict[str, Any]:
    """Largest coverage quantile each geometry can take within a footprint
    budget, and what it carries there."""
    rows: Dict[str, Any] = {}
    for q in np.linspace(0.05, 1.0, 20):
        for name, ps in shapes(space, env, corr, magnitude, float(q),
                               max_patches).items():
            if ps is None:
                rows.setdefault(name, {"feasible": False})
                continue
            r = score(space, env, corr, ps)
            if r["footprint"] <= budget + 1e-12:
                cur = rows.get(name)
                if cur is None or not cur.get("feasible") \
                        or r["recall"] > cur["recall"]:
                    rows[name] = {"feasible": True, "quantile": float(q), **r}
    for name in shapes(space, env, corr, magnitude, 1.0, max_patches):
        rows.setdefault(name, {"feasible": False,
                               "note": "no quantile fits the budget"})
    return rows


def match_repair(space, env, corr, magnitude: float, protected_budget: float,
                 max_patches: int) -> Dict[str, Any]:
    """Smallest footprint each geometry needs to carry a matched amount of the
    correction class.

    The level is not fixed at full recall. In this warehouse no geometry
    reaches full recall of the speed class without touching something
    protected -- the class and its protected set interleave -- so demanding it
    makes every arm infeasible and the comparison says nothing. The target is
    instead the **best recall any geometry achieves within the protected
    budget**, which is a matched comparison at a level that exists, and that
    level is reported alongside the result.
    """
    cand: Dict[str, List[Dict[str, Any]]] = {}
    for q in np.linspace(0.05, 1.5, 40):
        for name, ps in shapes(space, env, corr, magnitude, float(q),
                               max_patches).items():
            if ps is None:
                continue
            r = score(space, env, corr, ps)
            if r["protected_false_activation"] <= protected_budget + 1e-12:
                cand.setdefault(name, []).append({"quantile": float(q), **r})
    best = max((max(v, key=lambda r: r["recall"])["recall"]
                for v in cand.values() if v), default=0.0)
    rows: Dict[str, Any] = {"matched_recall": float(best), "geometries": {}}
    for name in shapes(space, env, corr, magnitude, 1.0, max_patches):
        ok = [r for r in cand.get(name, [])
              if r["recall"] >= best - 1e-12]
        if not ok:
            reached = max((r["recall"] for r in cand.get(name, [])),
                          default=0.0)
            rows["geometries"][name] = {
                "feasible": False, "best_recall": float(reached),
                "note": ("cannot carry the matched %.3f of the class inside "
                         "the protected budget; reaches %.3f"
                         % (best, reached))}
            continue
        r = min(ok, key=lambda r: r["footprint"])
        rows["geometries"][name] = {"feasible": True, **r}
    return rows


def split_identity(space, env, pset: PatchSet, parts: int = 4
                   ) -> Dict[str, Any]:
    """Split one correction field into more objects and check nothing moved.

    Representation overhead, isolated. Under the sum aggregation this
    repository uses, replacing one patch with ``parts`` copies each carrying
    ``1/parts`` of the magnitude must leave the reward table bitwise
    unchanged. If it does not, a later "more patches interfered" result would
    be an artefact of the aggregation rule, so this is checked rather than
    assumed.
    """
    Z = space.table(env)
    before = pset.delta(Z)
    split: List[Patch] = []
    for p in pset.patches:
        for i in range(parts):
            split.append(Patch(**{**p.__dict__,
                                  "patch_id": "%s.s%d" % (p.patch_id, i),
                                  "magnitude": p.magnitude / parts}))
    after = PatchSet(space, tuple(split)).delta(Z)
    return {"objects_before": len(pset.patches),
            "objects_after": len(split),
            "max_abs_difference": float(np.max(np.abs(after - before))),
            "bitwise_identical": bool(np.array_equal(after, before)),
            "exactly_zero": float(np.max(np.abs(after - before))) == 0.0}


def overlap(space, env, psets: Sequence[PatchSet]) -> Dict[str, Any]:
    """Where the repository's members meet, and how much lands there."""
    Z = space.table(env)
    live = env.live
    sup = [ps.support(Z) & live for ps in psets]
    stack = np.stack(sup) if sup else np.zeros((0,) + live.shape, bool)
    depth = stack.sum(0)
    total = np.zeros_like(Z[..., 0])
    for ps in psets:
        total = total + np.abs(ps.delta(Z))
    multi = depth >= 2
    return {
        "transitions_in_any_support": int((depth >= 1).sum()),
        "transitions_in_two_or_more": int(multi.sum()),
        "max_depth": int(depth.max()) if depth.size else 0,
        "mean_strength_single": float(
            total[(depth == 1)].mean()) if (depth == 1).any() else 0.0,
        "mean_strength_overlap": float(
            total[multi].mean()) if multi.any() else 0.0,
        "max_strength_anywhere": float(total[live].max()),
    }


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    ap.add_argument("--adapt", type=int, default=C.ADAPT_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, corr = C.standard("A")
    base = ev.reward()
    space = wp.vector_space(env)
    c = corr["speed"]
    m0 = C.minimal_magnitude(env, base, space, c,
                             max_patches=MAX_PATCHES)["magnitude"]
    out: Dict[str, Any] = {
        "correction": {**c.size(), "norm": NORMS[c.norm]},
        "space": space.name, "magnitude": m0}

    print("W3  geometry and accumulation")
    print("   correction: %s, %d targets, %d protected, magnitude %.0f"
          % (c.key, c.size()["targets"], c.size()["protected"], m0))

    ref = wp.greedy_cover(space, env, c, m0, MAX_PATCHES)
    budget = ref["footprint"]
    print("   matched footprint budget %.3f (the greedy cover's own reach):"
          % budget)
    out["matched_footprint"] = match_footprint(space, env, c, m0, budget,
                                               MAX_PATCHES)
    for name, r in out["matched_footprint"].items():
        if not r.get("feasible"):
            print("      %-24s INFEASIBLE -- %s"
                  % (name, r.get("note", "no fit")))
            continue
        print("      %-24s %2dp  recall %.3f  protected %.3f  reach %.3f"
              % (name, r["patches"], r["recall"],
                 r["protected_false_activation"], r["footprint"]))

    out["matched_repair"] = match_repair(space, env, c, m0, 0.0, MAX_PATCHES)
    geo = out["matched_repair"]["geometries"]
    print("   matched repair (recall %.3f -- the best any geometry reaches "
          "at zero protected exposure):"
          % out["matched_repair"]["matched_recall"])
    feas = [v["footprint"] for v in geo.values() if v.get("feasible")]
    for name, r in geo.items():
        if not r.get("feasible"):
            print("      %-24s INFEASIBLE -- %s"
                  % (name, r.get("note", "no fit")))
            continue
        print("      %-24s %2dp  reach %.3f  (%.2fx the smallest)"
              % (name, r["patches"], r["footprint"],
                 r["footprint"] / min(feas)))

    # -- C4 accumulation -------------------------------------
    print("   accumulation:")
    plan = ["speed", "aisle", "crossing", "bay"]
    ev_space = wp.evaluator_space(env, ev)
    psets: List[PatchSet] = []
    rows: List[Dict[str, Any]] = []
    R = base.copy()
    for k in plan:
        cc = corr[k]
        sp = space
        r = C.minimal_magnitude(env, R, sp, cc, max_patches=MAX_PATCHES)
        ps = r["cover"]["pset"]
        if not ps.patches:
            rows.append({"correction": k, "feasible": False})
            print("      +%-9s no clean patch in this space" % k)
            continue
        psets.append(ps)
        R = R + ps.delta(sp.table(env))
        ov = overlap(sp, env, psets)
        ex = C.exact_norms(env, R)
        cond = run.Condition("acc%d" % len(psets), [
            run.Phase("A learn", a.learn, base, env=env, targets=cc.targets),
            run.Phase("B correct", a.adapt, R, env=env, targets=cc.targets,
                      patches=PatchSet(sp, sum((p.patches for p in psets),
                                               ()))),
        ])
        runs = run.run_seeds(env, cond, C.QCFG, a.seeds, C.EVAL_EVERY)
        ad = run.adaptation_stats(
            runs, C.both(C.cleared(), C.delivering(1.0)), a.learn)
        before = run.final_eval(runs, "A learn").get("targets_taken", 0.0)
        rows.append({
            "correction": k, "feasible": True, "magnitude": r["magnitude"],
            "patches_added": len(ps.patches),
            "patches_total": sum(len(p.patches) for p in psets),
            "overlap": ov, "exact": ex,
            "footprints": C.footprints(env, base, R),
            "episodes_to_adoption": ad,
            "targets_taken_before": before,
            "final": run.final_eval(runs, "B correct"),
        })
        print("      +%-9s %2d patches total, %4d transitions in 2+ supports,"
              " mean strength single %.1f overlap %.1f | exact viol %s, "
              "delivery %.2f, own targets taken %.1f -> %.1f, adopted %d/%d"
              % (k, rows[-1]["patches_total"],
                 ov["transitions_in_two_or_more"],
                 ov["mean_strength_single"], ov["mean_strength_overlap"],
                 ex["violations"], ex["delivery_rate"], before,
                 rows[-1]["final"].get("targets_taken", 0.0),
                 ad["converged"], a.seeds))
    out["accumulation"] = rows

    out["split_identity"] = split_identity(space, env, ref["pset"])
    print("   split identity: %d objects -> %d, max reward difference %.3e "
          "(%s)"
          % (out["split_identity"]["objects_before"],
             out["split_identity"]["objects_after"],
             out["split_identity"]["max_abs_difference"],
             "bitwise identical" if out["split_identity"]["bitwise_identical"]
             else "NOT IDENTICAL"))

    common.save_json("wh3_geometry", out)
    return out


if __name__ == "__main__":
    main()
