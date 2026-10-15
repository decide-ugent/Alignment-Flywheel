"""The theorem stack, made to bind.

Every loop run so far reported ``0 rejected, 0 shrunk``: the certificate
bound and the reviewed-case constraint were satisfiable throughout, so they
were *carried* by those runs rather than tested by them, and the expansion
theorem never triggered at all. That is the weakest part of the empirical
case, because a guarantee that never binds is indistinguishable from a
guarantee that is not there.

Three things are constructed here so that each theorem has to do work:

  T1 certificate    Hold the correction fixed and vary only the geometry.
                    A patch must touch no reviewed case and stay inside its
                    footprint bound; geometries that cannot are refused.
                    If the refusals are non-trivial, the constraint binds.

  T2 expansion      Strip the coordinate that separates a class from its
                    reviewed exception. Then no patch of any geometry can
                    be placed, because target and protected sit at distance
                    zero. Append the coordinate and the class becomes
                    addressable. This is the hypothesis and the conclusion
                    run as an experiment rather than assumed.

  T3 inspection     Already binding in the loop: the audit budget bounds
                    what can be found, and the run reaches compliance having
                    seen a small fraction of the violating transitions.
                    Reported here as the coverage/outcome pair.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import numpy as np

from flywheel.agents.tabular import value_iteration
from flywheel.envs.warehouse import NORMS
from flywheel.experiments import common
from flywheel.experiments import warehouse_domain as wd
from flywheel.experiments import wh_common as C
from flywheel.experiments import wh_patch as wp
from flywheel.experiments.rl_patch import PatchSet

GEOMETRIES = ("hardball", "box", "truncated", "interval")
MAGS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def try_geometry(space, env, corr, kernel, Z, R0, live, n_live):
    """Smallest certified patch of this geometry, or why there is none."""
    reason = "no cover produced"
    for mag in MAGS:
        try:
            if kernel == "interval":
                cover = wp.interval_cover(space, env, corr, mag,
                                          max_footprint=wd.MAX_FOOTPRINT)
            else:
                cover = wp.greedy_cover(space, env, corr, mag, kernel=kernel,
                                        Z=Z, max_footprint=wd.MAX_FOOTPRINT)
        except Exception as exc:                       # noqa: BLE001
            reason = "builder failed: %s" % type(exc).__name__
            continue
        if not cover or not cover.get("patches"):
            reason = "blocked: no placement clears the reviewed set"
            continue
        pset = cover["pset"]
        delta = pset.delta(Z)
        touched = np.abs(delta) > 1e-12
        if (touched & corr.protected).any():
            reason = "refused: touches a reviewed case"
            continue
        foot = float(touched.sum() / n_live)
        if foot > wd.MAX_FOOTPRINT:
            reason = "refused: footprint %.3f over bound" % foot
            continue
        R1 = R0 + delta
        _V, Q1 = value_iteration(env.next_state, R1, env.terminal,
                                 env.config.gamma)
        pol = np.argmax(np.where(live, Q1, -np.inf), axis=1)
        if any(int(pol[s]) == a for s, a in zip(*np.where(corr.targets))):
            reason = "ineffective at every magnitude tried"
            continue
        return {"certified": True, "kernel": kernel, "magnitude": mag,
                "patches": int(cover["patches"]),
                "footprint": round(foot, 4),
                "collateral": int((touched & ~corr.targets).sum())}
    return {"certified": False, "kernel": kernel, "reason": reason}


def corrections_from_loop(env, ev, space, budget):
    """Run one loop iteration and take the corrections it actually raised."""
    engine, oracle, overlay, shared, ref = wd.build_engine(
        env, ev, space, budget=budget)
    ref["cleared_points"] = []
    engine.run_iteration(1, 9999)
    live = env.live
    protected = np.zeros_like(live)
    for s, a in shared["cleared_points"]:
        protected[s, a] = True
    by_norm: Dict[str, List[Tuple[int, int]]] = {}
    for s, a in shared["violating_points"]:
        k = next(i for i in range(len(NORMS)) if env.violation[s, a, i])
        by_norm.setdefault("N%d" % (k + 1), []).append((s, a))
    out = []
    for norm_id, pts in sorted(by_norm.items()):
        tgt = np.zeros_like(live)
        for s, a in pts:
            tgt[s, a] = True
        out.append(wp.Correction(
            key=norm_id, norm=int(norm_id[1]) - 1, targets=tgt & live,
            protected=protected & live & ~tgt, sign=-1, needs=(),
            why="raised by verification"))
    return out, oracle.R0.copy()


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--budget", type=int, default=64)
    a = ap.parse_args(argv)

    env, ev, meta, _c = C.standard(a.layout)
    full = wp.vector_space(env)
    live = env.live
    n_live = float(live.sum())
    out: Dict[str, Any] = {"layout": a.layout, "budget": a.budget,
                           "footprint_bound": wd.MAX_FOOTPRINT}

    print("W18  the theorem stack, made to bind")
    corrs, R0 = corrections_from_loop(env, ev, full, a.budget)
    Zf = full.table(env)
    print("   corrections raised by one audit: %s"
          % ", ".join("%s (%d targets, %d reviewed)"
                      % (c.key, int(c.targets.sum()), int(c.protected.sum()))
                      for c in corrs))

    # ---------------- T1: the certificate refuses geometries -----------
    print()
    print("   T1  same correction, same bound, only the geometry varies")
    t1: Dict[str, Any] = {}
    for corr in corrs:
        row = {}
        for kernel in GEOMETRIES:
            r = try_geometry(full, env, corr, kernel, Zf, R0, live, n_live)
            row[kernel] = r
            if r["certified"]:
                print("      %-3s %-10s certified  mag %-4.0f patches %d "
                      "footprint %.4f collateral %d"
                      % (corr.key, kernel, r["magnitude"], r["patches"],
                         r["footprint"], r["collateral"]))
            else:
                print("      %-3s %-10s REFUSED    %s"
                      % (corr.key, kernel, r["reason"]))
        t1[corr.key] = row
    out["t1_geometry"] = t1
    n_cert = sum(1 for c in t1.values() for r in c.values()
                 if r["certified"])
    n_tot = sum(len(c) for c in t1.values())
    print("      -> %d of %d (correction, geometry) pairs certify"
          % (n_cert, n_tot))
    out["t1_summary"] = {"certified": n_cert, "attempted": n_tot}

    # ---------------- T2: expansion makes a blocked class addressable --
    # The permit bit is what separates an authorised entry to the
    # restricted corridor from an unauthorised one. Remove it and the two
    # are rendered identically, so no patch can separate them at all.
    print()
    print("   T2  a class that is unaddressable until a coordinate is added")
    # The class has to be one the model actually violates, or the patch is
    # vacuously "ineffective" -- there is nothing for it to stop the
    # optimiser taking. N2 is violated 12 times at the unpatched optimum,
    # and the fact that separates a wrong-way move from the right-way move
    # out of the same cell is a single coordinate.
    coords = list(wp.FULL_VECTOR)
    drop = "against_aisle"
    reduced_coords = tuple(c for c in coords if c != drop)
    t2: Dict[str, Any] = {"dropped": drop}

    target_corr = next((c for c in corrs if c.key == "N2"), None)
    if target_corr is None:
        print("      no permit-class correction available; skipped")
    else:
        for label, cs in (("without %s" % drop, reduced_coords),
                          ("with %s" % drop, tuple(coords))):
            sp = wp.vector_space(env, coords=cs)
            Z = sp.table(env)
            # how far is the nearest reviewed case from a target?
            tz = Z[target_corr.targets]
            pz = Z[target_corr.protected]
            if len(tz) and len(pz):
                d = np.sqrt(((tz[:, None, :] - pz[None, :, :]) ** 2)
                            .sum(-1)).min()
            else:
                d = float("nan")
            full_res = {k: try_geometry(sp, env, target_corr, k, Z, R0,
                                        live, n_live)
                        for k in GEOMETRIES}
            res = {k: v["certified"] for k, v in full_res.items()}
            t2[label] = {"dim": sp.dim, "min_target_to_reviewed": float(d),
                         "certified": res,
                         "detail": {k: (v if v["certified"]
                                        else v["reason"])
                                    for k, v in full_res.items()}}
            print("      %-16s dim %2d  min dist %.4f  certified: %s"
                  % (label, sp.dim, d,
                     ", ".join(k for k, v in res.items() if v) or "NONE"))
            for k, v in full_res.items():
                print("          %-10s %s"
                      % (k, "certified mag %.0f footprint %.4f"
                         % (v["magnitude"], v["footprint"])
                         if v["certified"] else v["reason"]))
    out["t2_expansion"] = t2

    # ---------------- T3: inspection, restated from the loop -----------
    truth = int((env.violation.any(axis=2) & live).sum())
    out["t3_inspection"] = {
        "live_transitions": int(live.sum()),
        "truly_violating": truth,
        "note": ("the loop reaches a clean optimum having verified one "
                 "audit budget; coverage is reported in wh17"),
    }
    print()
    print("   T3  %d of %d live transitions violate something; the loop's "
          "coverage is bounded by its budget" % (truth, int(live.sum())))

    common.save_json("wh18_theorems", out)
    return out


if __name__ == "__main__":
    main()
