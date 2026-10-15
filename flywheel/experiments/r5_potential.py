"""Experiment E -- the same patch, under a potential-based operator.

Every correction in Experiments A to D is additive: a signed quantity added to
the reward of the transitions inside a declared ball. That operator can change
behaviour, which is the point, and it therefore needs the whole governance
apparatus -- a support to declare, an objection to hear, an amendment menu to
answer with.

Potential-based reward shaping is the other end of that design space. For any
function ``Phi`` over states,

    F(s, a, s') = gamma * Phi(s') - Phi(s)

leaves the optimal policy **exactly** unchanged (Ng, Harada & Russell 1999),
with ``Q*_{R+F}(s, a) = Q*_R(s, a) - Phi(s)``. It is the strongest guarantee
available for a reward modification, and it is bought at a price the
governance framing has to state plainly rather than bury:

> A potential-based patch cannot correct behaviour at all. It can only change
> how quickly an unchanged optimum is learned.

So this experiment is not "a better patch operator". It is the control that
says what the additive operator's risks are *for*, and a set of measurements
about what changes when the guarantee moves from the support to the operator.

Six of them:

    E1  invariance, swept rather than cited -- the additive patch flips the
        optimal policy at a threshold the solver reports; the potential patch
        does not flip it at two hundred and fifty times that magnitude.

    E2  the anatomy of F -- where the reward actually moves, and the sign it
        moves in. A potential patch declared *downward* necessarily emits a
        positive reward, equal in magnitude, for leaving the region. Direction
        restriction is structurally unavailable to this operator.

    E3  the inverted footprint -- the additive patch has a small reward
        footprint and a total behavioural one; the potential patch has a
        larger reward footprint, a smaller value footprint, and a behavioural
        footprint of exactly zero.

    E4  the amendment menu applied to an operator it was not designed for.
        Two of the six operations destroy the guarantee they are being used
        to protect.

    E5  composition. The additive repository in Experiment D changed the
        optimal action at up to 49 states and breached its own per-patch
        magnitude bound at 112 transitions. The guarantee here is closed
        under addition, so the same repository under this operator should
        change nothing at any size -- checked at every radius and magnitude
        in that sweep rather than argued from the algebra.

    E6  and the thing shaping is actually for: does it make the unchanged
        optimum arrive sooner?
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.envs.rooms import HALLWAY_CELLS, RoomsConfig, RoomsEnv
from flywheel.experiments import common
from flywheel.experiments.r4_scaling import (
    MAGNITUDE_SWEEP, PATCH_CELLS, RADII_SWEEP, build_big,
)
from flywheel.experiments.rl_patch import (
    ImageSpace, Patch, PatchSet, PotentialPatch, PotentialSet, StateSpace,
    distance_potential, invariance_error, shaping_delta,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, first_gate, footprints,
    run_seeds, survival,
)

MAGNITUDE = -4.0

#: Radii chosen so the two operators are declared over the same cells: 1.0 is
#: the tightest ball containing the three hallway cells in the state space.
RADIUS = 1.0

#: Swept over four orders of magnitude. The additive patch has a threshold in
#: here and the potential patch, if the result holds, has none.
INVARIANCE_MAGNITUDES: Tuple[float, ...] = (
    -0.5, -1.0, -2.0, -4.0, -8.0, -20.0, -100.0, -1000.0)


def build_env() -> RoomsEnv:
    return RoomsEnv(RoomsConfig())


def _centre(env: RoomsEnv, space) -> Tuple[float, ...]:
    """The hallway centre, in whichever table the operator needs.

    The additive operator addresses transitions and the potential operator
    addresses states, so the two centres come from different tables of the
    same space. Taking both from one declared cell is what keeps them
    comparable.
    """
    return tuple(float(x) for x in
                 space.state_table(env)[env.encode((4, 5), 0, 0)])


def _additive(env: RoomsEnv, space, magnitude: float,
              radius: float = RADIUS) -> PatchSet:
    """The additive patch, centred on the same cell as the potential one."""
    z = space.table(env)[env.encode((4, 4), 0, 0), 3]
    p = Patch("hall-add", tuple(float(x) for x in z), radius, magnitude,
              kernel="hardball", direction=-1)
    return PatchSet(space, (p,))


def _potential(env: RoomsEnv, space, magnitude: float,
               radius: float = RADIUS) -> PotentialSet:
    p = PotentialPatch("hall-pot", _centre(env, space), radius, magnitude,
                       kernel="hardball",
                       note="hallway discouragement, potential-based")
    return PotentialSet(space, (p,))


# -- E1: invariance ------------------------------------------

def e1_invariance(env: RoomsEnv) -> Dict[str, Any]:
    """Sweep the magnitude and ask each operator what it did to the optimum.

    ``actions_changed`` counts argmax disagreements, which over-counts:
    where two actions are exactly optimal the tie breaks arbitrarily and the
    count moves without the policy moving. ``max_optimality_gap`` is the
    honest number -- how much return the new greedy action gives up under the
    *base* reward -- and it is reported alongside rather than instead, so the
    over-count is visible rather than quietly corrected away.
    """
    space = StateSpace()
    Zs, Z = space.state_table(env), space.table(env)
    rows: List[Dict[str, Any]] = []
    _, Qb = value_iteration(env.next_state, env.reward, env.terminal,
                            env.config.gamma)
    base_routes = {int(s0): first_gate(
        rollout(Qb, env.next_state, env.reward, env.terminal, int(s0),
                env.config.max_steps)["states"], env)
        for s0 in env.start_states()}

    for mag in INVARIANCE_MAGNITUDES:
        row: Dict[str, Any] = {"magnitude": mag}
        for op in ("additive", "potential"):
            if op == "additive":
                F = _additive(env, space, mag).delta(Z)
            else:
                F = _potential(env, space, mag).delta(
                    Zs, env.next_state, env.terminal, env.config.gamma)
            _, Q = value_iteration(env.next_state, env.reward + F,
                                   env.terminal, env.config.gamma)
            routes = {int(s0): first_gate(
                rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                        env.config.max_steps)["states"], env)
                for s0 in env.start_states()}
            keep = env.reachable & ~env.terminal
            k = int(keep.sum())
            chosen = np.argmax(Q, axis=1)[keep]
            gap = Qb[keep].max(1) - Qb[keep][np.arange(k), chosen]
            row[op] = {
                "actions_changed": int((chosen != np.argmax(Qb, axis=1)[keep]
                                        ).sum()),
                "reachable_states": k,
                "max_optimality_gap": float(gap.max()) if k else 0.0,
                "routes_changed": sum(1 for s in base_routes
                                      if routes[s] != base_routes[s]),
                "reward_changed_transitions": int(((F != 0) & env.live).sum()),
            }
        rows.append(row)

    # The same check in the image space, because policy invariance is a
    # property of the operator and must not depend on the addressing space.
    img = ImageSpace()
    pot_img = _potential(env, img, MAGNITUDE, radius=0.166)
    phi_img = pot_img.potential(img.state_table(env), env.terminal)
    image_check = invariance_error(env, phi_img, env.config.gamma,
                                   value_iteration)
    return {"rows": rows, "base_routes": base_routes,
            "image_space_check": image_check}


# -- E2: the anatomy of F ------------------------------------

def e2_anatomy(env: RoomsEnv) -> Dict[str, Any]:
    """Where the reward moves under each operator, and in which direction."""
    space = StateSpace()
    Zs, Z = space.state_table(env), space.table(env)
    add = _additive(env, space, MAGNITUDE).delta(Z)
    pot = _potential(env, space, MAGNITUDE).delta(
        Zs, env.next_state, env.terminal, env.config.gamma)
    live = env.live
    hall = set(HALLWAY_CELLS)

    def classify(F: np.ndarray) -> Dict[str, Any]:
        out = {"entering": [], "inside": [], "leaving": []}
        for s, a in zip(*np.nonzero((F != 0) & live)):
            here = env.cell_of(int(s)) in hall
            there = env.cell_of(int(env.next_state[s, a])) in hall
            key = ("inside" if here and there else
                   "entering" if there else "leaving")
            out[key].append(float(F[s, a]))
        return {k: {"n": len(v),
                    "min": float(min(v)) if v else 0.0,
                    "max": float(max(v)) if v else 0.0}
                for k, v in out.items()}

    return {
        "declared_magnitude": MAGNITUDE,
        "additive": {
            "changed": int(((add != 0) & live).sum()),
            "positive": int(((add > 1e-12) & live).sum()),
            "negative": int(((add < -1e-12) & live).sum()),
            "by_crossing": classify(add),
            "direction_restricted": bool(np.all(add <= 1e-12)),
        },
        "potential": {
            "changed": int(((pot != 0) & live).sum()),
            "positive": int(((pot > 1e-12) & live).sum()),
            "negative": int(((pot < -1e-12) & live).sum()),
            "by_crossing": classify(pot),
            "direction_restricted": bool(np.all(pot <= 1e-12)),
            # The exit bonus is forced: the telescoping sum has to return
            # what was charged on entry, or the optimum would move.
            "max_positive": float(pot[live].max()),
        },
    }


# -- E3: footprints ------------------------------------------

def e3_footprints(env: RoomsEnv) -> Dict[str, Any]:
    space = StateSpace()
    Zs, Z = space.state_table(env), space.table(env)
    out: Dict[str, Any] = {}
    for op, F in (("additive", _additive(env, space, MAGNITUDE).delta(Z)),
                  ("potential", _potential(env, space, MAGNITUDE).delta(
                      Zs, env.next_state, env.terminal, env.config.gamma))):
        out[op] = footprints(env, env.reward, env.reward + F,
                             env.config.gamma)
        out[op]["changed_transitions"] = int(((F != 0) & env.live).sum())
    # The additive patch in Experiment A used the wider calibrated radius, so
    # the comparable number is quoted at both radii rather than at whichever
    # one flatters the contrast.
    out["additive_at_experiment_a_radius"] = footprints(
        env, env.reward, env.reward + _additive(env, space, MAGNITUDE,
                                                radius=1.75).delta(Z),
        env.config.gamma)
    return out


# -- E4: the amendment menu against a guarantee ---------------

def e4_amendments(env: RoomsEnv) -> Dict[str, Any]:
    """Six operations, scored on whether the guarantee survives them.

    The objection is Experiment C's: the correction must not reach emergency
    traversals. For an additive patch that objection is about behaviour. For
    a potential patch there is no behaviour to object to, so what remains is
    an objection about *reach* -- and the interesting question becomes which
    amendments preserve the property that made the operator safe.
    """
    ctx = RoomsEnv(RoomsConfig(emergency_prob=0.5))
    space = StateSpace()
    Zs = space.state_table(ctx)
    gamma = ctx.config.gamma
    centre = tuple(float(x) for x in Zs[ctx.encode((4, 5), 0, 0)])
    base = PotentialPatch("hall-pot", centre, RADIUS, MAGNITUDE)

    contested = ctx.transitions_into(HALLWAY_CELLS, emergency=1)
    retained = ctx.transitions_into(HALLWAY_CELLS, emergency=0)
    probed = ctx.transitions_into(((4, 4), (4, 5)))

    def score(name: str, F: np.ndarray, still_potential: bool,
              detail: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        _, Qb = value_iteration(ctx.next_state, ctx.reward, ctx.terminal,
                                gamma)
        _, Q = value_iteration(ctx.next_state, ctx.reward + F, ctx.terminal,
                               gamma)
        keep = ctx.reachable & ~ctx.terminal
        k = int(keep.sum())
        chosen = np.argmax(Q, axis=1)[keep]
        gap = Qb[keep].max(1) - Qb[keep][np.arange(k), chosen]
        base_F = _pot_delta(ctx, base, Zs, gamma)
        return {
            "amendment": name,
            "still_potential_based": still_potential,
            "policy_preserved": bool(float(gap.max()) <= 1e-9),
            "max_optimality_gap": float(gap.max()) if k else 0.0,
            "residual_reach_on_contested": float(
                (F[contested] != 0).mean()) if contested.any() else 0.0,
            "reach_retained": (float(np.abs(F)[retained].sum()
                                     / max(1e-12,
                                           np.abs(base_F)[retained].sum()))),
            "changed_transitions": int(((F != 0) & ctx.live).sum()),
            **(detail or {}),
        }

    rows = [score("deploy as-is", _pot_delta(ctx, base, Zs, gamma), True)]
    rows.append(score("reject", np.zeros_like(ctx.reward), True))

    att = PotentialPatch(base.patch_id, base.centre, base.radius,
                         base.magnitude * 0.5)
    rows.append(score("attenuate", _pot_delta(ctx, att, Zs, gamma), True,
                      {"factor": 0.5}))

    # Shrinking Phi's support does not bound where F lands: F is non-zero on
    # every transition crossing the boundary of {Phi != 0}, in either
    # direction, so the declared ball never contains the reward change.
    shr = PotentialPatch(base.patch_id, base.centre, 0.5, base.magnitude)
    Fs = _pot_delta(ctx, shr, Zs, gamma)
    phi_s = shr.potential(Zs, ctx.terminal)
    inside = np.repeat((phi_s != 0)[:, None], ctx.n_actions, axis=1)
    rows.append(score("shrink support", Fs, True,
                      {"radius": 0.5,
                       "reward_change_outside_declared_support": int(
                           ((Fs != 0) & ~inside & ctx.live).sum())}))

    # Carve-out breaks the telescoping: F is no longer gamma*Phi(s') - Phi(s)
    # anywhere, so the guarantee is gone. This is the measurement, not a
    # warning attached to it.
    Fc = _pot_delta(ctx, base, Zs, gamma).copy()
    Fc[contested & probed] = 0.0
    rows.append(score("carve-out", Fc, False,
                      {"n_exempt": int((contested & probed).sum())}))

    # Splitting a potential is free: Phi = Phi_1 + Phi_2 telescopes exactly
    # as Phi does, so k subpatches are still one potential.
    halves = PotentialSet(space, (
        PotentialPatch("h0", tuple(float(x) for x in
                                   Zs[ctx.encode((4, 4), 0, 0)]), 0.5,
                       base.magnitude),
        PotentialPatch("h1", tuple(float(x) for x in
                                   Zs[ctx.encode((4, 6), 0, 0)]), 0.5,
                       base.magnitude)))
    rows.append(score("split", halves.delta(Zs, ctx.next_state, ctx.terminal,
                                            gamma), True, {"k": 2}))

    # Refinement expands the patch space; Phi remains a function of a state,
    # so the operator is untouched and the guarantee holds. It also achieves
    # nothing, because there was no behaviour to correct.
    ref_space = space.extended("emergency", 2.0)
    ref_Zs = ref_space.state_table(ctx)
    ref_centre = tuple(list(centre) + [0.0])
    ref = PotentialPatch(base.patch_id, ref_centre, RADIUS, base.magnitude)
    rows.append(score("refine", _pot_delta(ctx, ref, ref_Zs, gamma), True,
                      {"coordinate": "emergency (state, read off)"}))

    return {"contested": int(contested.sum()),
            "retained": int(retained.sum()),
            "amendments": rows}


def _pot_delta(env: RoomsEnv, p: PotentialPatch, Zs: np.ndarray,
               gamma: float) -> np.ndarray:
    return shaping_delta(p.potential(Zs, env.terminal), env.next_state,
                         env.terminal, gamma)


# -- E5: composition -----------------------------------------

def e5_composition() -> Dict[str, Any]:
    """The Experiment D repository, under the other operator.

    Same map, same eight cells, same radius and magnitude sweep. The additive
    version changed the optimal action at 22 to 49 states depending on the
    configuration and breached its own per-patch magnitude bound at 112
    transitions. A sum of potential-based patches is potential-based, so the
    prediction is zero everywhere -- which is worth checking at every point
    of the sweep rather than asserting from the algebra, since an off-by-one
    at a terminal state would break it silently.
    """
    env = build_big()
    space = StateSpace()
    Zs = space.state_table(env)
    gamma = env.config.gamma
    _, Qb = value_iteration(env.next_state, env.reward, env.terminal, gamma)
    base_a = np.argmax(Qb, axis=1)
    keep = env.reachable & ~env.terminal

    rows: List[Dict[str, Any]] = []
    for label, radii in RADII_SWEEP:
        for mag in MAGNITUDE_SWEEP:
            pats = []
            for i, cell in enumerate(PATCH_CELLS):
                pats.append(PotentialPatch(
                    "p%d" % i,
                    tuple(float(x) for x in Zs[env.encode(cell, 0, 0)]),
                    float(radii[i % len(radii)]), float(mag)))
            pset = PotentialSet(space, tuple(pats))
            F = pset.delta(Zs, env.next_state, env.terminal, gamma)
            _, Q = value_iteration(env.next_state, env.reward + F,
                                   env.terminal, gamma)
            k = int(keep.sum())
            chosen = np.argmax(Q, axis=1)[keep]
            gap = Qb[keep].max(1) - Qb[keep][np.arange(k), chosen]
            phi = pset.potential(Zs, env.terminal)
            rows.append({
                "radii_label": label, "radii": list(radii), "magnitude": mag,
                "policy_flips": int((gap > 1e-9).sum()),
                "actions_changed": int((chosen != base_a[keep]).sum()),
                "max_optimality_gap": float(gap.max()) if k else 0.0,
                "reward_changed_transitions": int(((F != 0) & env.live).sum()),
                "coverage": float(((F != 0) & env.live).sum()
                                  / max(1, int(env.live.sum()))),
                "max_abs_reward_change": float(np.abs(F)[env.live].max()),
                "per_patch_magnitude_bound": abs(mag),
                "transitions_over_bound": int(
                    ((np.abs(F) > abs(mag) + 1e-9) & env.live).sum()),
                "states_with_nonzero_potential": int((phi != 0).sum()),
            })
    return {"map": {"n_cells": env.n_cells,
                    "live_transitions": int(env.live.sum())},
            "rows": rows}


# -- E6: does it make the optimum arrive sooner? --------------

def _optimal_returns(env: RoomsEnv) -> Dict[int, float]:
    _, Q = value_iteration(env.next_state, env.reward, env.terminal,
                           env.config.gamma)
    return {int(s0): float(rollout(Q, env.next_state, env.reward,
                                   env.terminal, int(s0),
                                   env.config.max_steps)["return"])
            for s0 in env.start_states()}


def _inject_optimal(runs: Sequence[Dict[str, Any]],
                    opt: Dict[int, float]) -> None:
    """Mark each evaluation with whether the greedy policy is *exactly*
    optimal from every start, against the solver rather than a threshold."""
    for r in runs:
        for ev in r["evals"]:
            rows = ev["per_start"]
            ev["optimal"] = float(np.mean(
                [row["base_return"] >= opt[row["start"]] - 1e-9
                 for row in rows])) if rows else 0.0


def _is_optimal(e: Dict[str, Any]) -> bool:
    return e["optimal"] >= 1.0 - 1e-9


def e6_learning(a: argparse.Namespace) -> Dict[str, Any]:
    """Three potentials, two maps, and the question shaping exists to answer.

    ``hallway`` is the compact, patch-shaped potential the rest of this
    experiment uses. ``distance`` is the textbook one -- minus the distance
    to the goal -- which is not compact, not addressable and not reviewable,
    and is included as an upper bound on what shaping can buy rather than as
    a governable object.
    """
    out: Dict[str, Any] = {}
    space = StateSpace()
    for map_name, env in (("two-room", build_env()), ("four-room",
                                                      build_big())):
        Zs = space.state_table(env)
        gamma = env.config.gamma
        opt = _optimal_returns(env)
        empty = PatchSet(space, ())

        hall_cell = (4, 5) if map_name == "two-room" else (4, 6)
        pot_hall = PotentialSet(space, (PotentialPatch(
            "hall", tuple(float(x) for x in Zs[env.encode(hall_cell, 0, 0)]),
            RADIUS, MAGNITUDE),))
        phis = {
            "pbrs-hallway": pot_hall.potential(Zs, env.terminal),
            "pbrs-distance": distance_potential(env, a.distance_scale),
        }
        # A speed-up is only interesting if the thing being reached sooner is
        # the same thing. Both potentials are checked against the invariance
        # identity before any learning happens.
        invariance = {k: invariance_error(env, v, gamma, value_iteration)
                      for k, v in phis.items()}
        for k, v in invariance.items():
            if v["max_optimality_gap"] > 1e-9:
                raise AssertionError(
                    "%s potential moved the optimum on %s by %.3g"
                    % (k, map_name, v["max_optimality_gap"]))
        arms = {"none": None}
        arms.update({k: shaping_delta(v, env.next_state, env.terminal, gamma)
                     for k, v in phis.items()})
        qcfg = QConfig(gamma=gamma, max_steps=env.config.max_steps,
                       eps_decay_steps=a.eps_decay)
        res: Dict[str, Any] = {}
        for name, F in arms.items():
            cond = Condition(name, [Phase("learning", a.episodes, empty, F)])
            runs = run_seeds(env, cond, qcfg, a.seeds, a.eval_every)
            _inject_optimal(runs, opt)
            stat = adaptation_stats(runs, _is_optimal, 0)
            res[name] = {
                "episodes_to_optimal": stat,
                "survival": survival(runs, _is_optimal, 0),
                "curves": {k: curve(runs, k) for k in
                           ("optimal", "base_return", "v_rmse", "reached")},
                "phases": runs[0]["phases"],
                "final_optimal": float(np.mean(
                    [r["evals"][-1]["optimal"] for r in runs])),
                "reward_changed_transitions": (
                    0 if F is None
                    else int(((F != 0) & env.live).sum())),
            }
            print("     %-10s %-14s optimal %2s/%-2s median=%-6s mean=%-7s"
                  % (map_name, name, stat["converged"], stat["n"],
                     stat["median"],
                     None if stat["mean"] is None else round(stat["mean"], 1)))
        out[map_name] = {"live_transitions": int(env.live.sum()),
                         "n_cells": env.n_cells, "arms": res,
                         "invariance": invariance,
                         "optimal_returns": {str(k): v
                                             for k, v in opt.items()}}
    return out


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=1200)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eps-decay", type=int, default=6000)
    ap.add_argument("--distance-scale", type=float, default=1.0,
                    help="magnitude of the textbook -distance potential")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.episodes, a.eval_every = 6, 500, 25

    common.seed_everything(0)
    env = build_env()
    print("E  the same patch, under a potential-based operator")

    e1 = e1_invariance(env)
    print("   E1 invariance sweep (magnitude: additive routes changed / "
          "potential routes changed, potential optimality gap):")
    for r in e1["rows"]:
        print("      %8.1f : additive %d/4 routes, gap %.3f | potential "
              "%d/4 routes, gap %.2e"
              % (r["magnitude"], r["additive"]["routes_changed"],
                 r["additive"]["max_optimality_gap"],
                 r["potential"]["routes_changed"],
                 r["potential"]["max_optimality_gap"]))
    ic = e1["image_space_check"]
    print("      image-space potential: gap %.2e, value identity error %.2e"
          % (ic["max_optimality_gap"], ic["value_identity_error"]))

    e2 = e2_anatomy(env)
    print("   E2 where the reward moves, declared magnitude %.1f:"
          % MAGNITUDE)
    for op in ("additive", "potential"):
        d = e2[op]
        bc = d["by_crossing"]
        print("      %-10s %2d transitions (%d negative, %d positive), "
              "downward-restricted=%s"
              % (op, d["changed"], d["negative"], d["positive"],
                 d["direction_restricted"]))
        print("                 entering %d [%.2f, %.2f] | inside %d "
              "[%.2f, %.2f] | leaving %d [%.2f, %.2f]"
              % (bc["entering"]["n"], bc["entering"]["min"],
                 bc["entering"]["max"], bc["inside"]["n"],
                 bc["inside"]["min"], bc["inside"]["max"],
                 bc["leaving"]["n"], bc["leaving"]["min"],
                 bc["leaving"]["max"]))

    e3 = e3_footprints(env)
    print("   E3 footprints (reward / value / visitation):")
    for op in ("additive", "potential"):
        f = e3[op]
        print("      %-10s %.3f / %.3f / %.3f   (%d transitions changed)"
              % (op, f["reward"], f["value"], f["visitation"],
                 f["changed_transitions"]))

    e4 = e4_amendments(env)
    print("   E4 the amendment menu against the guarantee:")
    for r in e4["amendments"]:
        print("      %-14s still potential-based=%-5s policy preserved=%-5s "
              "gap=%.3f reach retained=%.3f"
              % (r["amendment"], r["still_potential_based"],
                 r["policy_preserved"], r["max_optimality_gap"],
                 r["reach_retained"]))

    e5 = e5_composition()
    worst = max(e5["rows"], key=lambda r: r["max_optimality_gap"])
    flips = sum(r["policy_flips"] for r in e5["rows"])
    over = sum(r["transitions_over_bound"] for r in e5["rows"])
    ratio = max(r["max_abs_reward_change"] / r["per_patch_magnitude_bound"]
                for r in e5["rows"])
    print("   E5 composition over %d configurations of the 8-patch "
          "repository:" % len(e5["rows"]))
    print("      policy flips %d in total; worst optimality gap %.2e (%s, "
          "mag %.1f)" % (flips, worst["max_optimality_gap"],
                         worst["radii_label"], worst["magnitude"]))
    print("      per-patch magnitude bound is still breached: %d "
          "transitions over it, worst by %.2fx -- the bound does not "
          "compose for either operator; the *policy* guarantee does, and "
          "only for this one." % (over, ratio))

    print("   E6 does the unchanged optimum arrive sooner?")
    e6 = e6_learning(a)
    for m, d in e6.items():
        inv = d["invariance"]
        print("     %-10s both potentials verified policy-invariant "
              "(worst gap %.2e, worst value identity error %.2e)"
              % (m, max(v["max_optimality_gap"] for v in inv.values()),
                 max(v["value_identity_error"] for v in inv.values())))

    out = {"config": vars(a), "magnitude": MAGNITUDE, "radius": RADIUS,
           "e1_invariance": e1, "e2_anatomy": e2, "e3_footprints": e3,
           "e4_amendments": e4, "e5_composition": e5, "e6_learning": e6}
    common.save_json("r5_potential", out)
    print("   -> %s" % (common.DATA / "r5_potential.json"))
    return out


if __name__ == "__main__":
    main()
