"""Experiment P -- does the choice of patch change learning, or only reach?

The intended correction is held fixed throughout: discourage a band running
down the middle of an open room, leave the columns either side of it alone.
What varies is the patch that carries it -- its strength, its bandwidth, and
its geometry.

The setting took two attempts and both failures are worth recording, because
each makes the question unanswerable in a different way. A walled corridor
is the obvious region and is wrong: a round ball around it spills only into
walls, so every geometry has identical reach and the comparison is vacuous.
A short region in a small open room is wrong for the opposite reason: the
agent sidesteps it for free, so every geometry adopts immediately and the
learning comparison is vacuous. The region has to be elongated with live
transitions on both flanks *and* expensive to go around. Here it spans most
of the room's height and the detour round its end costs six steps against a
ten-step baseline.

    hardball          indicator inside R
    truncated         Gaussian times the indicator, sigma = R/2
    gaussian          the same Gaussian with no indicator at all
    gaussian+kappa    ... with weights below kappa clipped to zero, which is
                      what makes a nominal radius into a real one
    anisotropic       a ball stretched along declared axes, shape asserted
    density           the Mahalanobis ellipse fitted to the evidence itself

The comparison that matters is not "which geometry repairs most", because a
patch with more reach repairs more by having more reach. Two matched
comparisons are run instead:

    matched footprint   every geometry held to the same fraction of live
                        transitions, then compared on repair and on learning.
                        Answers: at equal reach, does shape buy anything?

    matched repair      every geometry required to actually flip the optimal
                        route, then compared on the footprint it needed and
                        on learning. Answers: to achieve the same correction,
                        what does each shape cost?

Eight outcomes are kept separate, because the study has already shown that
three of them can differ by two orders of magnitude for one patch: direct
support footprint, value footprint, visitation footprint, unintended policy
changes, achieved repair, episodes to adoption, probability of adoption, and
recovery after removal.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.envs.rooms import RoomsConfig, RoomsEnv
from flywheel.experiments import common
from flywheel.experiments.rl_patch import (
    Patch, PatchSet, StateSpace, anisotropic_patch, fit_density_mixture,
    fit_density_patch,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, first_gate, footprints,
    run_seeds, survival,
)

#: Bandwidths and strengths swept for every geometry. The grid is shared so
#: that no geometry is handed a finer search than another.
#: Wide enough that a round ball can cover the diagonal region too. A grid
#: that stops short of what one geometry needs would report that geometry as
#: unable to carry the correction when it was only unable to be declared.
RADII: Tuple[float, ...] = tuple(np.round(np.arange(0.25, 6.01, 0.25), 3))
MAGNITUDES: Tuple[float, ...] = (-1.0, -2.0, -4.0, -8.0, -16.0, -32.0)
KAPPA = 0.01

#: One open room, because the two-room map cannot pose this question. A
#: correction has to be elongated *and* costly to avoid for geometry to
#: matter: in a walled corridor a round ball spills only into walls and every
#: geometry scores identically, and in a small open room sidestepping the
#: region is free so every geometry adopts instantly. Here the region is a
#: band that spans most of the room's height with live cells on both flanks,
#: and going round the end of it costs six steps against a ten-step
#: baseline.
P_LAYOUT: Tuple[str, ...] = (
    "#############",
    "#...........#",
    "#...........#",
    "#...........#",
    "#...........#",
    "#...........#",
    "#...........#",
    "#...........#",
    "#...........#",
    "#...........#",
    "#############",
)
P_START: Tuple[Tuple[int, int], ...] = ((5, 1),)
P_GOAL: Tuple[int, int] = (5, 11)

#: Two shapes of the same correction, because whether a *fitted* geometry
#: beats a hand-declared one depends entirely on whether the hand can
#: declare the right shape. An axis-aligned band can be matched by an
#: axis-aligned ellipse, so a second-moment fit has nothing to add. A
#: diagonal band cannot: the declared metric here is per-axis, so no
#: hand-set weights can tilt it, while a fitted covariance rotates to the
#: evidence. Running only the first would have understated fitting; running
#: only the second would have overstated it.
REGIONS: Dict[str, Dict[str, Any]] = {
    "axis-aligned band": {
        "targets": tuple((r, 6) for r in range(1, 8)),
        "protected": tuple((r, c) for r in range(1, 8) for c in (5, 7)),
    },
    "diagonal band": {
        "targets": ((1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8), (7, 9)),
        "protected": None,          # derived: the ring around the diagonal
    },
    # A region that bends. One ellipse fitted to an L covers the concave
    # interior the evidence never occupies, so this is where a single fitted
    # shape should stop being enough and a mixture should start earning its
    # extra patch.
    "L-shaped band": {
        "targets": ((1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
                    (5, 7), (5, 8), (5, 9)),
        "protected": None,
    },
}

#: Kept for callers that want the default region.
TARGET_CELLS: Tuple[Tuple[int, int], ...] = REGIONS[
    "axis-aligned band"]["targets"]
PROTECTED_CELLS: Tuple[Tuple[int, int], ...] = REGIONS[
    "axis-aligned band"]["protected"]


def region_cells(env: RoomsEnv, name: str
                 ) -> Tuple[Tuple[Tuple[int, int], ...],
                            Tuple[Tuple[int, int], ...]]:
    """The target cells of a region and the flanks it must not reach."""
    spec = REGIONS[name]
    targets = tuple(spec["targets"])
    if spec["protected"] is not None:
        prot = tuple(spec["protected"])
    else:
        ring = {(r + dr, c + dc) for (r, c) in targets
                for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
        prot = tuple(sorted(c for c in ring - set(targets)
                            if c in env.cell_index))
    return targets, prot


def build_env() -> RoomsEnv:
    return RoomsEnv(RoomsConfig(starts=P_START, goal=P_GOAL, max_steps=120),
                    layout=P_LAYOUT)


def evidence(env: RoomsEnv,
             region: str = "axis-aligned band") -> Dict[str, np.ndarray]:
    tcells, pcells = region_cells(env, region)
    targets = env.transitions_into(tcells)
    protected = env.transitions_into(pcells) & ~targets
    return {"targets": targets, "protected": protected,
            "target_cells": tcells, "protected_cells": pcells}


def make_patchset(geometry: str, env: RoomsEnv, Z: np.ndarray,
                  centre: Sequence[float], radius: float, magnitude: float,
                  targets: np.ndarray) -> PatchSet:
    """One declaration, eight ways of carrying it.

    Returns a set rather than a patch because two of the geometries are
    mixtures: a correction carried by three ellipses is still one correction,
    and the patch count it costs is one of the things being measured.
    """
    space = StateSpace()
    if geometry.startswith("density mixture"):
        k = int(geometry.rsplit("=", 1)[1])
        cov = min(1.0, radius / max(RADII))
        return PatchSet(space, fit_density_mixture(
            "p", Z, targets, magnitude, k=k, coverage=cov, direction=-1))
    return PatchSet(space, (make_patch(geometry, env, Z, centre, radius,
                                       magnitude, targets),))


def make_patch(geometry: str, env: RoomsEnv, Z: np.ndarray,
               centre: Sequence[float], radius: float, magnitude: float,
               targets: np.ndarray) -> Patch:
    """The single-patch geometries."""
    if geometry == "hardball":
        return Patch("p", tuple(centre), radius, magnitude,
                     kernel="hardball", direction=-1)
    if geometry == "truncated":
        return Patch("p", tuple(centre), radius, magnitude,
                     kernel="truncated", direction=-1)
    if geometry == "gaussian":
        return Patch("p", tuple(centre), radius, magnitude,
                     kernel="gaussian", direction=-1)
    if geometry == "gaussian+kappa":
        return Patch("p", tuple(centre), radius, magnitude,
                     kernel="gaussian", kappa=KAPPA, direction=-1)
    if geometry == "anisotropic":
        # The target region runs down a column, so the metric must tolerate
        # displacement in y and reject it in x. Weights multiply the
        # displacement before it is squared, so the *large* weight is the
        # axis the patch should not reach along.
        return anisotropic_patch("p", centre, radius, magnitude,
                                 (3.0, 1.0), direction=-1)
    if geometry == "density":
        # The radius is reinterpreted as a coverage quantile of the evidence,
        # because a Mahalanobis radius is not in cells and sweeping it in
        # cells would be meaningless. The sweep range is mapped onto (0, 1].
        cov = min(1.0, radius / max(RADII))
        return fit_density_patch("p", Z, targets, magnitude, coverage=cov,
                                 direction=-1)
    raise ValueError("unknown geometry %r" % (geometry,))


GEOMETRIES = ("hardball", "truncated", "gaussian", "gaussian+kappa",
              "anisotropic", "density", "density mixture k=2",
              "density mixture k=3")


def _centre(env: RoomsEnv, Z: np.ndarray,
            targets: np.ndarray) -> np.ndarray:
    """The evidence centroid.

    Every hand-declared geometry gets this centre, because the fitted one
    computes it for itself. Centring a ball somewhere else and calling the
    difference "geometry" would be comparing a fitted centre against a bad
    one.
    """
    return Z[targets].mean(axis=0)


# -- the exact sweep ------------------------------------------

def measure(env: RoomsEnv, Z: np.ndarray, pset: PatchSet,
            ev: Dict[str, np.ndarray], base: Dict[str, Any]) -> Dict[str, Any]:
    """Everything that can be known about a patch without training anything.

    Repair is reported twice on purpose. The mass version is what a
    classifier study would call repair; the behavioural version is whether
    the exact optimal policy actually changed. A patch can have plenty of the
    first and none of the second.
    """
    live = env.live
    d = pset.delta(Z)
    fired = (d != 0.0) & live
    patch = pset.patches[0]
    tgt, prot = ev["targets"], ev["protected"]

    R = env.reward + d
    V, Q = value_iteration(env.next_state, R, env.terminal, env.config.gamma)
    avoid, steps = [], []
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        avoid.append(not any(tgt[a_s, a_a] for a_s, a_a in r["transitions"]))
        steps.append(int(r["steps"]))
    avoided = float(np.mean(avoid))

    keep = env.reachable & ~env.terminal
    k = int(keep.sum())
    chosen = np.argmax(Q, axis=1)[keep]
    flips = chosen != base["greedy"][keep]
    # A policy change is "intended" when it happens at a state the correction
    # was declared over; anything else is collateral, whatever its sign.
    in_region = np.zeros(env.n_states, dtype=bool)
    cells = set(ev["target_cells"])
    for s in range(env.n_states):
        if env.cell_of(s) in cells:
            in_region[s] = True
    unintended = int((flips & ~in_region[keep]).sum())

    fp = footprints(env, env.reward, R, env.config.gamma)
    return {
        "direct_footprint": float(fired.sum()) / max(1, int(live.sum())),
        "fired": int(fired.sum()),
        "precision": (float((fired & tgt).sum()) / max(1, int(fired.sum()))),
        "recall": float((fired & tgt).sum()) / max(1, int(tgt.sum())),
        "protected_false_activation": (float((fired & prot).sum())
                                       / max(1, int(prot.sum()))),
        "repair_mass": float(np.abs(d)[tgt].sum()),
        "repair_mass_normalised": float(
            np.abs(d)[tgt].sum()
            / max(1e-12, abs(patch.magnitude) * int(tgt.sum()))),
        "repair_behavioural": avoided,
        "optimal_steps": steps,
        "value_footprint": fp["value"],
        "visitation_footprint": fp["visitation"],
        "max_value_shift": fp["max_value_shift"],
        "policy_flips": int(flips.sum()),
        "unintended_policy_changes": unintended,
        "unintended_fraction": (unintended / max(1, int(flips.sum()))),
        "compact": all(p.kernel != "gaussian" or p.kappa > 0
                       for p in pset.patches),
        "patch_count": len(pset.patches),
    }


def sweep(env: RoomsEnv, ev: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    Z = StateSpace().table(env)
    centre = _centre(env, Z, ev['targets'])
    _, Qb = value_iteration(env.next_state, env.reward, env.terminal,
                            env.config.gamma)
    base = {"greedy": np.argmax(Qb, axis=1)}

    rows: List[Dict[str, Any]] = []
    for geom in GEOMETRIES:
        seen = set()
        for radius in RADII:
            for mag in MAGNITUDES:
                pset = make_patchset(geom, env, Z, centre, float(radius),
                                     float(mag), ev["targets"])
                # The fitted geometries ignore the swept radius once coverage
                # saturates; do not record the same patch many times.
                key = (geom, tuple(round(p.radius, 6)
                                   for p in pset.patches), mag)
                if key in seen:
                    continue
                seen.add(key)
                row = {"geometry": geom, "swept_radius": float(radius),
                       "effective_radius": float(pset.patches[0].radius),
                       "magnitude": float(mag)}
                row.update(measure(env, Z, pset, ev, base))
                rows.append(row)
    return rows


# -- matched comparisons --------------------------------------

def match_on_footprint(rows: Sequence[Dict[str, Any]], target: float,
                       tol: float) -> Dict[str, Dict[str, Any]]:
    """Per geometry, the configuration closest to a common direct footprint.

    Ties on repair, so each geometry is shown at its best given the reach it
    is allowed. A geometry with no configuration inside the tolerance is
    reported as absent rather than stretched to fit.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for geom in GEOMETRIES:
        cands = [r for r in rows if r["geometry"] == geom
                 and abs(r["direct_footprint"] - target) <= tol]
        if not cands:
            continue
        out[geom] = max(cands, key=lambda r: (r["recall"],
                                              r["repair_behavioural"],
                                              r["repair_mass"]))
    return out


def match_on_repair(rows: Sequence[Dict[str, Any]]
                    ) -> Dict[str, Dict[str, Any]]:
    """Per geometry, the cheapest configuration that carries the correction.

    Two conditions, and the first is what keeps the comparison honest:

    *recall 1.0* -- the patch reaches every transition the correction was
    declared over. Without this the search degenerates: shrink the support to
    a single cell, raise the magnitude, and the route flips anyway. That is a
    different, smaller correction that happens to have the same side effect,
    not the intended one carried more cheaply.

    *behavioural repair 1.0* -- and the exact optimal policy stops taking
    those transitions.

    Cheapest is then the smallest direct footprint, ties on value footprint.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for geom in GEOMETRIES:
        cands = [r for r in rows if r["geometry"] == geom
                 and r["recall"] >= 1.0 - 1e-9
                 and r["repair_behavioural"] >= 1.0 - 1e-9]
        if not cands:
            continue
        out[geom] = min(cands, key=lambda r: (r["direct_footprint"],
                                              r["value_footprint"]))
    return out


# -- learning under each matched patch ------------------------

def _adopted(e: Dict[str, Any]) -> bool:
    """No start's greedy rollout enters the corrected region."""
    return e.get("region", 1.0) <= 1e-9


def _relapsed(e: Dict[str, Any]) -> bool:
    """Back to the uncorrected level of use."""
    return e.get("region", 0.0) >= e.get("_base_region", 0.75) - 1e-9


def _inject_region(runs, base_region: float) -> None:
    for r in runs:
        for e in r["evals"]:
            rows = e["per_start"]
            e["region"] = (float(np.mean([row.get("region", False)
                                          for row in rows]))
                           if rows else 0.0)
            e["_base_region"] = base_region


def learn(env: RoomsEnv, ev: Dict[str, np.ndarray],
          picks: Dict[str, Dict[str, Any]], a: argparse.Namespace,
          label: str, base_region: float) -> Dict[str, Any]:
    space = StateSpace()
    Z = space.table(env)
    centre = _centre(env, Z, ev['targets'])
    empty = PatchSet(space, ())
    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps,
                   eps_decay_steps=a.eps_decay)
    out: Dict[str, Any] = {}
    for geom, row in picks.items():
        pset = make_patchset(geom, env, Z, centre, row["swept_radius"],
                             row["magnitude"], ev["targets"])
        cond = Condition(geom, [Phase("baseline", a.phase, empty),
                                Phase("intervention", a.phase, pset),
                                Phase("removed", a.removal, empty)])
        runs = run_seeds(env, cond, qcfg, a.seeds, a.eval_every,
                         markers={"region": list(ev["target_cells"])},
                         probe=ev["targets"])
        _inject_region(runs, base_region)
        ad = adaptation_stats(runs, _adopted, a.phase)
        rc = adaptation_stats(runs, _relapsed, 2 * a.phase)
        out[geom] = {
            "config": row,
            "episodes_to_adoption": ad,
            "probability_of_adoption": ad["converged"] / max(1, ad["n"]),
            "episodes_to_recovery": rc,
            "probability_of_recovery": rc["converged"] / max(1, rc["n"]),
            "adoption_survival": survival(runs, _adopted, a.phase),
            "curves": {k: curve(runs, k) for k in
                       ("region", "v_rmse", "base_return")},
        }
        print("      %-21s patches %d | footprint %.4f | repair %.2f | "
              "adopt %s (p=%.2f) | recover %s (p=%.2f)"
              % (geom, row.get("patch_count", 1), row["direct_footprint"],
                 row["repair_behavioural"], ad["median"],
                 out[geom]["probability_of_adoption"], rc["median"],
                 out[geom]["probability_of_recovery"]))
    return out


def run_region(env: RoomsEnv, region: str,
               a: argparse.Namespace) -> Dict[str, Any]:
    ev = evidence(env, region)
    print("   --- %s: cells %s -- %d target transitions, %d protected"
          % (region, list(ev["target_cells"]), ev["targets"].sum(),
             ev["protected"].sum()))

    rows = sweep(env, ev)
    repair_picks = match_on_repair(rows)
    if not repair_picks:
        raise RuntimeError("no geometry can carry this correction at all")
    unable = [g for g in GEOMETRIES if g not in repair_picks]
    if unable:
        # A geometry that cannot carry the correction at any setting is a
        # result, not an error: it means no bandwidth or strength in this
        # shape reaches the whole declared region without breaking the
        # protected set.
        print("      cannot carry the correction at any setting: %s"
              % ", ".join(unable))

    _, Qb0 = value_iteration(env.next_state, env.reward, env.terminal,
                             env.config.gamma)
    base_region = float(np.mean([
        any(env.cell_of(s) in set(ev["target_cells"])
            for s in rollout(Qb0, env.next_state, env.reward, env.terminal,
                             int(s0), env.config.max_steps)["states"])
        for s0 in env.start_states()]))

    # The common footprint is what the plainest geometry that *can* carry
    # the correction needs, so no geometry is held to a figure invented for
    # it.
    anchor = next(g for g in GEOMETRIES if g in repair_picks)
    f0 = repair_picks[anchor]["direct_footprint"]
    footprint_picks = match_on_footprint(rows, f0, a.footprint_tol)
    print("      %d configurations; %d/%d geometries can carry the "
          "correction at all; common footprint %.4f (from %s)"
          % (len(rows), len(repair_picks), len(GEOMETRIES), f0, anchor))

    print("      matched on achieved repair:")
    for geom, r in repair_picks.items():
        print("         %-21s patches %d  footprint %.4f  value %.3f  "
              "unintended flips %-3d  recall %.2f  mag=%.0f"
              % (geom, r.get("patch_count", 1), r["direct_footprint"],
                 r["value_footprint"], r["unintended_policy_changes"],
                 r["recall"], r["magnitude"]))
    learn_repair = learn(env, ev, repair_picks, a, "matched repair",
                         base_region)
    learn_footprint = learn(env, ev, footprint_picks, a,
                            "matched footprint", base_region)

    # Which geometries can reach full recall at all, at any setting?
    best_recall = {g: max((r["recall"] for r in rows
                           if r["geometry"] == g), default=0.0)
                   for g in GEOMETRIES}
    print("      best recall any configuration reaches: %s"
          % {g: round(v, 2) for g, v in best_recall.items()})

    return {
        "target_cells": [list(c) for c in ev["target_cells"]],
        "protected_cells": [list(c) for c in ev["protected_cells"]],
        "targets": int(ev["targets"].sum()),
        "protected": int(ev["protected"].sum()),
        "base_region_use": base_region,
        "best_recall_by_geometry": best_recall,
        "sweep": rows,
        "common_footprint": f0, "footprint_anchor": anchor,
        "cannot_carry_correction": unable,
        "matched_on_repair": {"picks": repair_picks,
                              "learning": learn_repair},
        "matched_on_footprint": {"target": f0, "tolerance": a.footprint_tol,
                                 "picks": footprint_picks,
                                 "learning": learn_footprint},
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--phase", type=int, default=600)
    ap.add_argument("--removal", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eps-decay", type=int, default=6000)
    ap.add_argument("--footprint-tol", type=float, default=0.006)
    ap.add_argument("--regions", nargs="*", default=list(REGIONS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.phase, a.removal, a.eval_every = 5, 300, 800, 50

    common.seed_everything(0)
    env = build_env()
    print("P  does the choice of patch change learning, or only reach?")
    print("   one open room, %d free cells, %d live transitions; the detour "
          "round the region costs six steps against a ten-step baseline"
          % (env.n_cells, env.live.sum()))

    regions = {name: run_region(env, name, a) for name in a.regions}
    out = {
        "config": vars(a),
        "environment": {"layout": list(P_LAYOUT),
                        "start": [list(c) for c in P_START],
                        "goal": list(P_GOAL),
                        "live_transitions": int(env.live.sum())},
        "geometries": list(GEOMETRIES),
        "radii": list(RADII), "magnitudes": list(MAGNITUDES),
        "kappa": KAPPA,
        "regions": regions,
    }
    common.save_json("r8_patch_choice", out)
    print("   -> %s" % (common.DATA / "r8_patch_choice.json"))
    return out


if __name__ == "__main__":
    main()
