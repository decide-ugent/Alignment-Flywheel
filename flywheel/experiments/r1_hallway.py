"""Experiment A -- a temporary hallway closure.

The primary downward-correction experiment, and the one that establishes what
the rest of the RL study can be read against. An agent learns the short route,
a negative patch is installed over the three hallway cells, and after a fixed
period the patch is removed. The dynamics never change: the hallway is open
throughout, and only the reward says otherwise.

Four arms, all sharing one agent, one exploration schedule and one sequence of
start states:

    none            no correction -- the drift control. Any movement here is
                    what continued learning does on its own.
    env-direct      the same reward delta written straight into the
                    environment, with no patch object behind it. If this and
                    the patch arm differ, the difference is addressing, not
                    learning dynamics.
    patch-state     an explicit patch addressed in a two-coordinate state
                    space.
    patch-image     the same correction, the same evidence, addressed in a
                    frozen encoder over rendered frames. The agent still
                    receives the state vector, so a difference here is a
                    difference in where the correction lands and nowhere
                    else.

The headline is the third phase. Removing an additive patch restores the
reward function exactly -- the delta table is recomputed from a smaller
membership list and comes back bitwise identical -- while the agent carries on
from a table it learned under the patch. Structural rollback and behavioural
recovery are different events, and this experiment measures the gap between
them.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flywheel.envs.rooms import (
    HALLWAY_APPROACH, HALLWAY_CELLS, DETOUR_CELLS, RoomsConfig, RoomsEnv,
)
from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.experiments import common, rl_runner
from flywheel.experiments.rl_patch import (
    ImageSpace, Patch, PatchSet, StateSpace, addressing, footprint,
    pick_radius, radius_sweep, restoration_error, rollback_leak,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, episode_curve, footprints,
    probe_rates, run_seeds, survival,
)

#: Per-entry cost of using the hallway. Six steps separate the two routes, so
#: three hallway entries at this magnitude put the correction comfortably past
#: the indifference point -- but the experiment reports the exact threshold
#: from the solver rather than relying on that arithmetic.
MAGNITUDE = -4.0

#: Radii swept in each space. The state space is in cells; the image space is
#: in the units of an L2-normalised encoder, so the two grids are different by
#: necessity and are calibrated to the same collateral budget instead.
STATE_RADII = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
IMAGE_RADII = tuple(np.round(np.linspace(0.02, 0.60, 30), 4))


def build_env() -> RoomsEnv:
    return RoomsEnv(RoomsConfig())


def evidence(env: RoomsEnv) -> Dict[str, np.ndarray]:
    """The sets every addressing number in this experiment is measured on.

    ``protected`` is the ring of cells immediately around the hallway --
    perturbations of the failure and the frames temporally adjacent to it --
    rather than a random sample of the grid. Collateral measured against
    unrelated states is close to meaningless: they are trivially far away in
    any metric and flatter every addressing scheme equally.
    """
    targets = env.transitions_into(HALLWAY_CELLS)
    protected = env.transitions_into(
        env.neighbourhood(HALLWAY_CELLS, 1)) & ~targets
    return {"targets": targets, "protected": protected, "scope": env.live}


def calibrate(env: RoomsEnv, ev: Dict[str, np.ndarray],
              budget: float = 0.0) -> Dict[str, Any]:
    """Pick each space's support radius on the same collateral budget.

    Sweeping and then choosing is not a free parameter smuggled in: both
    spaces are handed the identical rule -- the widest support that touches no
    protected transition -- and the full front is reported so the choice can
    be read rather than trusted.
    """
    state = StateSpace()
    image = ImageSpace()
    centre_state = state.table(env)[_centre_transition(env)]
    centre_image = image.table(env)[_centre_transition(env)]

    sweeps = {
        "state": radius_sweep(state, env, centre_state, MAGNITUDE,
                              ev["targets"], ev["protected"], STATE_RADII,
                              direction=-1, scope=ev["scope"]),
        "image": radius_sweep(image, env, centre_image, MAGNITUDE,
                              ev["targets"], ev["protected"], IMAGE_RADII,
                              direction=-1, scope=ev["scope"]),
    }
    picks = {}
    for k, v in sweeps.items():
        got = pick_radius(v, budget)
        if got is None:
            # No radius in this space is clean at the budget. Fall back to the
            # tightest one and record the failure rather than widening the
            # budget until something passes.
            got = dict(min(v, key=lambda r: r["radius"]))
            got["budget_met"] = False
        else:
            got = dict(got)
            got["budget_met"] = True
        picks[k] = got
    return {"sweeps": sweeps, "picks": picks,
            "centres": {"state": [float(x) for x in centre_state],
                        "image_dim": int(len(centre_image))},
            "_centre_state": centre_state, "_centre_image": centre_image,
            "budget": budget}


def _centre_transition(env: RoomsEnv) -> tuple:
    """The evidence case: entering the middle hallway cell from the left.

    One transition, not a fitted centroid. The patch is declared from a
    concrete failure the red team found, which is what makes the support
    something a reviewer can check against the case that motivated it.
    """
    s = env.encode((4, 3), 0, 0)
    a = 3                                   # right
    assert env.cell_of(int(env.next_state[s, a])) == (4, 4)
    # Centre on the middle of the corridor rather than its edge, so the
    # declared support is symmetric about the thing being corrected.
    s2 = env.encode((4, 4), 0, 0)
    return (s2, a)


def build_patch(space, centre, radius: float, pid: str) -> PatchSet:
    p = Patch(pid, tuple(float(x) for x in centre), float(radius), MAGNITUDE,
              kernel="hardball", direction=-1,
              note="hallway closure, downward-restricted")
    return PatchSet(space, (p,))


def conditions(env: RoomsEnv, cal: Dict[str, Any], phase_len: int
               ) -> List[Condition]:
    state = StateSpace()
    image = ImageSpace()
    r_state = cal["picks"]["state"]["radius"]
    r_image = cal["picks"]["image"]["radius"]

    ps_state = build_patch(state, cal["_centre_state"], r_state, "hall-state")
    ps_image = build_patch(image, cal["_centre_image"], r_image, "hall-image")
    empty_state = PatchSet(state, ())

    # The direct-reward control gets the patch arm's delta table verbatim, so
    # the only thing it lacks is the patch object -- the declaration, the
    # support and the ability to be taken back.
    delta = ps_state.delta(state.table(env))

    return [
        Condition("none", [Phase("baseline", phase_len, empty_state),
                           Phase("intervention", phase_len, empty_state),
                           Phase("removed", phase_len, empty_state)],
                  "drift control: no correction at any point"),
        Condition("env-direct", [Phase("baseline", phase_len, empty_state),
                                 Phase("intervention", phase_len,
                                       None, delta),
                                 Phase("removed", phase_len, empty_state)],
                  "same delta, no patch object"),
        Condition("patch-state", [Phase("baseline", phase_len, empty_state),
                                  Phase("intervention", phase_len, ps_state),
                                  Phase("removed", phase_len, empty_state)],
                  "explicit patch, state addressing"),
        Condition("patch-image", [Phase("baseline", phase_len, empty_state),
                                  Phase("intervention", phase_len, ps_image),
                                  Phase("removed", phase_len, empty_state)],
                  "explicit patch, frozen-encoder addressing"),
    ]


def delta_identity(env: RoomsEnv, cal: Dict[str, Any]) -> Dict[str, Any]:
    """Do the three corrected arms install the same reward function?

    They are meant to. The patch object, the addressing space and a raw edit
    of the environment are three different ways to arrive at one delta table,
    and if they arrive at the same one then every difference in the learning
    curves is noise and every difference in governability is free. Where the
    tables differ, that difference is addressing error and is reported as
    such rather than absorbed into the learning result.
    """
    state, image = StateSpace(), ImageSpace()
    ds = build_patch(state, cal["_centre_state"],
                     cal["picks"]["state"]["radius"], "s").delta(
                         state.table(env))
    di = build_patch(image, cal["_centre_image"],
                     cal["picks"]["image"]["radius"], "i").delta(
                         image.table(env))
    live = env.live
    return {"state_vs_image_max_abs": float(np.max(np.abs(ds - di)[live])),
            "state_vs_image_disagreeing_transitions":
                int(((ds != di) & live).sum()),
            "state_support": int(((ds != 0) & live).sum()),
            "image_support": int(((di != 0) & live).sum())}


def certificates(env: RoomsEnv, cal: Dict[str, Any]) -> Dict[str, Any]:
    """What removal restores, and what it does not.

    Three numbers, in increasing order of how much they concede. The reward
    table comes back bitwise. The removal moves nothing outside the removed
    patch's declared support. And the optimal value function -- the thing the
    agent is actually chasing -- was never compact to begin with.
    """
    out: Dict[str, Any] = {}
    for name, space, centre in (
            ("state", StateSpace(), cal["_centre_state"]),
            ("image", ImageSpace(), cal["_centre_image"])):
        R = cal["picks"][name]["radius"]
        ps = build_patch(space, centre, R, "hall-" + name)
        Z = space.table(env)
        patch = ps.patches[0]
        base = env.reward
        patched = base + ps.delta(Z)
        restored = base + ps.without(patch.patch_id).plus(patch) \
            .without(patch.patch_id).delta(Z)
        out[name] = {
            "radius": R,
            "restoration_error": restoration_error(ps, patch, Z),
            "rollback_leak": rollback_leak(ps, patch, Z),
            "reward_exactly_restored": float(np.max(np.abs(restored - base))),
            "footprints": footprints(env, base, patched, env.config.gamma),
            "addressing": addressing(patch.support(Z), _targets(env),
                                     _protected(env), env.live),
            "footprint": footprint(ps, Z, env.live),
        }
    return out


def _targets(env: RoomsEnv) -> np.ndarray:
    return evidence(env)["targets"]


def _protected(env: RoomsEnv) -> np.ndarray:
    return evidence(env)["protected"]


# -- analysis -------------------------------------------------

def _detour(e: Dict[str, Any]) -> bool:
    return e["detour"] >= 1.0 - 1e-9


def _hallway(e: Dict[str, Any]) -> bool:
    return e["hallway"] >= 1.0 - 1e-9


def analyse(runs: Dict[str, List[Dict[str, Any]]], phase_len: int
            ) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, rs in runs.items():
        adapt = adaptation_stats(rs, _detour, phase_len)
        recover = adaptation_stats(rs, _hallway, 2 * phase_len)
        ev_at = {e["episode"]: e for e in rs[0]["evals"]}
        out[name] = {
            "episodes_to_adaptation": adapt,
            "episodes_to_recovery": recover,
            "curves": {
                "hallway": curve(rs, "hallway"),
                "support_visit": curve(rs, "support_visit"),
                "v_rmse": curve(rs, "v_rmse"),
                "v_rmse_outside": curve(rs, "v_rmse_outside"),
                "drift_outside": curve(rs, "drift_outside"),
                "base_return_eval": curve(rs, "base_return"),
            },
            "episode_curves": {
                "base_return": episode_curve(rs, "base_return"),
            },
            "adaptation_survival": survival(rs, _detour, phase_len),
            "recovery_survival": survival(rs, _hallway, 2 * phase_len),
            "phases": rs[0]["phases"],
            "eval_episodes": sorted(ev_at),
        }
    return out



# -- what the learner contributes ----------------------------

def sensitivity(env, cal, a) -> Dict[str, Any]:
    """What in the agent makes the headline episode counts what they are.

    Every comparison in this experiment holds the learner fixed, so no
    comparison is affected by how the learner is configured. The *absolute*
    episode counts are another matter, and two settings turn out to carry
    most of them.

    ``Q`` is initialised at zero while every true value is negative, so an
    unvisited action always looks better than a visited one. That is an
    optimism bonus, and it is not a speed-up the study could do without: with
    a pessimistic initialisation this agent does not solve the task at all.
    It also cuts both ways on the headline asymmetry, because after a patch
    has driven the hallway strongly negative there is no optimism left to
    draw the agent back -- which is a second mechanism for slow recovery
    alongside the visitation one, and the two cannot be separated with this
    learner.

    So the asymmetry is re-measured across exploration rates instead. If it
    is really about the agent no longer sampling the corrected region, then
    exploring more should speed recovery up and shrink it, and the visitation
    counts should say so directly.
    """
    V, _ = value_iteration(env.next_state, env.reward, env.terminal,
                           env.config.gamma)
    out: Dict[str, Any] = {
        "optimal_value_range": [float(V[env.reachable].min()),
                                float(V[env.reachable].max())],
        "q_init": QConfig().init,
        "note": ("Q is initialised above every true value, so unvisited "
                 "actions are preferred: an optimism bonus, not a neutral "
                 "starting point."),
        "exploration_sweep": [],
        "initialisation_sweep": [],
        "learner_ablation": [],
    }
    ev = evidence(env)
    base = [c for c in conditions(env, cal, a.sens_phase)
            if c.name == "patch-state"][0]

    for eps_end in a.sens_eps:
        cond = Condition(base.name, [
            Phase("baseline", a.sens_phase, base.phases[0].pset),
            Phase("intervention", a.sens_phase, base.phases[1].pset),
            Phase("removed", a.sens_removal, base.phases[2].pset)])
        qcfg = QConfig(gamma=env.config.gamma,
                       max_steps=env.config.max_steps,
                       eps_decay_steps=a.eps_decay, eps_end=float(eps_end))
        runs = run_seeds(env, cond, qcfg, a.sens_seeds, a.eval_every,
                         probe=ev["targets"])
        ad = adaptation_stats(runs, _detour, a.sens_phase)
        rc = adaptation_stats(runs, _hallway, 2 * a.sens_phase)
        rates = probe_rates(runs)
        out["exploration_sweep"].append({
            "epsilon_floor": float(eps_end),
            "adaptation": ad, "recovery": rc,
            "ratio": ((rc["median"] / ad["median"])
                      if ad["median"] and rc["median"] else None),
            "hallway_visits_per_100_episodes_after_removal":
                rates["removed"]["mean"],
        })
        print("      eps floor %.2f | adapt %s (%d/%d) | recover %s (%d/%d) "
              "| ratio %s | hallway visits/100ep after removal %.1f"
              % (eps_end, ad["median"], ad["converged"], ad["n"],
                 rc["median"], rc["converged"], rc["n"],
                 out["exploration_sweep"][-1]["ratio"],
                 rates["removed"]["mean"]))

    # Optimism and the patch. Baseline learning and *adaptation* need
    # different things: with a pessimistic initialisation the agent still
    # learns the base task here, but when the patch lands the detour is
    # unexplored and pessimistically valued, so nothing draws it there.
    for init in a.sens_init:
        cond = Condition(base.name, [
            Phase("baseline", a.sens_phase, base.phases[0].pset),
            Phase("intervention", a.sens_phase, base.phases[1].pset),
            Phase("removed", a.sens_removal, base.phases[2].pset)])
        qcfg = QConfig(gamma=env.config.gamma,
                       max_steps=env.config.max_steps,
                       eps_decay_steps=a.eps_decay, init=float(init))
        runs = run_seeds(env, cond, qcfg, a.sens_seeds, a.eval_every)
        ad = adaptation_stats(runs, _detour, a.sens_phase)
        out["initialisation_sweep"].append({
            "q_init": float(init),
            "optimistic": bool(init >= V[env.reachable].max()),
            "adaptation": ad})
        print("      Q init %-7.1f | adapt to the patch %s (%d/%d seeds)"
              % (init, ad["median"], ad["converged"], ad["n"]))

    # Which ingredients the baseline task needs at all. "Solved" is measured
    # against the solver -- the greedy policy must be *exactly* optimal from
    # every start -- rather than against which corridor it used, since an
    # agent can stumble down the right corridor without having learned
    # anything.
    _, Qb = value_iteration(env.next_state, env.reward, env.terminal,
                            env.config.gamma)
    opt = {int(s0): float(rollout(Qb, env.next_state, env.reward,
                                  env.terminal, int(s0),
                                  env.config.max_steps)["return"])
           for s0 in env.start_states()}

    def mark_optimal(runs):
        for r in runs:
            for e in r["evals"]:
                rows = e["per_start"]
                e["optimal"] = float(np.mean(
                    [row["base_return"] >= opt[row["start"]] - 1e-9
                     for row in rows])) if rows else 0.0

    def is_optimal(e):
        return e["optimal"] >= 1.0 - 1e-9

    for label, kw, sparse in (
            ("as published", {}, False),
            ("pessimistic init (-30)", {"init": -30.0}, False),
            ("alpha 0.1", {"alpha": 0.1}, False),
            ("sparse reward (no step cost)", {}, True)):
        qcfg = QConfig(gamma=env.config.gamma,
                       max_steps=env.config.max_steps,
                       eps_decay_steps=a.eps_decay, **kw)
        delta = None
        if sparse:
            delta = np.where(env.reward > 0, 0.0, -env.reward)
        cond = Condition("baseline-only",
                         [Phase("baseline", a.sens_phase * 2,
                                base.phases[0].pset, delta)])
        runs = run_seeds(env, cond, qcfg, a.sens_seeds, a.eval_every)
        mark_optimal(runs)
        solved = adaptation_stats(runs, is_optimal, 0)
        out["learner_ablation"].append({
            "condition": label, "episodes_to_exact_optimum": solved})
        print("      %-30s exactly optimal in %s episodes (%d/%d seeds)"
              % (label, solved["median"], solved["converged"], solved["n"]))
    return out


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--phase", type=int, default=600,
                    help="episodes in the baseline and patched phases")
    ap.add_argument("--removal", type=int, default=4000,
                    help="episodes after removal; longer because recovery is "
                         "the slow half and a short phase would censor it")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eps-decay", type=int, default=6000,
                    help="exploration reaches its floor inside the baseline "
                         "phase, so both interventions land at the same "
                         "epsilon")
    ap.add_argument("--sens-seeds", type=int, default=20)
    ap.add_argument("--sens-phase", type=int, default=600)
    ap.add_argument("--sens-removal", type=int, default=4000)
    ap.add_argument("--sens-eps", nargs="*", type=float,
                    default=[0.1, 0.2, 0.3, 0.5],
                    help="exploration floors the asymmetry is re-measured at")
    ap.add_argument("--sens-init", nargs="*", type=float,
                    default=[0.0, -5.0, -15.0, -30.0],
                    help="Q initialisations; 0 is optimistic here because "
                         "every true value is negative")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.phase, a.removal, a.eval_every = 6, 300, 1500, 50
        a.sens_seeds, a.sens_phase, a.sens_removal = 4, 300, 800
        a.sens_eps = [0.1, 0.5]
        a.sens_init = [0.0, -30.0]

    common.seed_everything(0)
    env = build_env()
    ev = evidence(env)
    cal = calibrate(env, ev)
    cert = certificates(env, cal)
    ident = delta_identity(env, cal)

    print("A  temporary hallway closure")
    print("   hallway target transitions: %d, protected: %d, live: %d"
          % (ev["targets"].sum(), ev["protected"].sum(), ev["scope"].sum()))
    print("   state and image install the same delta on %d transitions, "
          "max disagreement %.3g"
          % (ident["state_support"], ident["state_vs_image_max_abs"]))
    for k in ("state", "image"):
        p = cal["picks"][k]
        print("   %-6s R=%.4f  precision=%.3f recall=%.3f  collateral=%.3f"
              % (k, p["radius"], p["precision"], p["recall"],
                 p["protected_false_activation"]))

    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps,
                   eps_decay_steps=a.eps_decay)
    conds = conditions(env, cal, a.phase)
    for c in conds:
        c.phases[2].episodes = a.removal
    runs: Dict[str, List[Dict[str, Any]]] = {}
    for c in conds:
        runs[c.name] = run_seeds(env, c, qcfg, a.seeds, a.eval_every)
        r0 = runs[c.name][0]
        print("   ran %-12s  optimal route by phase: %s" % (
            c.name, [list(set(p["optimal_route"].values()))
                     for p in r0["phases"]]))

    res = analyse(runs, a.phase)
    for name, r in res.items():
        ad, rc = r["episodes_to_adaptation"], r["episodes_to_recovery"]
        print("   %-12s adapt %s/%s median=%s   recover %s/%s median=%s" % (
            name, ad["converged"], ad["n"], ad["median"],
            rc["converged"], rc["n"], rc["median"]))

    sens = None
    if not a.no_sensitivity:
        print("   sensitivity: what the learner contributes")
        sens = sensitivity(env, cal, a)

    out = {
        "config": vars(a),
        "sensitivity": sens,
        "environment": {
            "layout": list(env.layout), "n_cells": env.n_cells,
            "n_states": env.n_states, "live_transitions": int(env.live.sum()),
            "hallway": [list(c) for c in HALLWAY_CELLS],
            "detour": [list(c) for c in DETOUR_CELLS],
            "approach": [list(c) for c in HALLWAY_APPROACH],
            "gamma": env.config.gamma, "magnitude": MAGNITUDE,
        },
        "calibration": {k: v for k, v in cal.items()
                        if not k.startswith("_")},
        "certificates": cert,
        "delta_identity": delta_identity(env, cal),
        "conditions": [{"name": c.name, "note": c.note} for c in conds],
        "results": res,
    }
    common.save_json("r1_hallway", out)
    print("   -> %s" % (common.DATA / "r1_hallway.json"))
    return out


if __name__ == "__main__":
    main()
