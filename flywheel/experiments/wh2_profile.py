"""W2 -- correction profile, strength and role (C1, C3).

One correction is held fixed -- wrong-way driving through a one-way aisle,
chosen because it is the one the frozen evaluator can address cleanly, so that
nothing in this experiment is confounded with a representation limit -- and
three things are varied around it.

**Profile.** Constant over the support, truncated Gaussian, an unclipped
Gaussian, and a clipped one. Compared twice, because there is no single fair
way to do it once: at **matched peak**, where the graded profiles are
uniformly weaker, and at **matched mean strength over the support**, where
they are rescaled to deliver the same total correction and the question
becomes whether its *shape* matters.

**Strength.** Swept from a fraction of one travel step to more than a whole
mission, with the cap rule on and off.

**Role.** Three ways of pushing the same decision, which are not
interchangeable:

    penalty              a negative delta on the violation
    additive guidance    a positive delta on the compliant alternative
    potential-based      ``gamma * Phi(s\') - Phi(s)`` over compliant distance

The additive bonus turns out to have no safe operating point here, and the
arithmetic says why before any agent is run: a step costs about five evaluator
standard deviations, so a bonus large enough to change which action is
preferred also makes the per-step reward on guided transitions net positive,
and once that is true never finishing beats finishing. That is a statement
about this task's numbers, not about bonuses in general, and the
potential-based arm is the control that separates the two -- it cannot be
farmed, because its sum around any closed walk telescopes.

The interpretation check the brief asks for is run throughout: a graded reward
surface is not automatically a gradient the learner follows, so what is
measured is *experienced* reward difference and support visitation, not the
shape of the field.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

import numpy as np

from flywheel.envs.warehouse import NORMS
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run
from flywheel.experiments.rl_patch import Patch, PatchSet

#: The wrong-way class is scattered in the canonical vector record -- it is
#: one point per (position, heading, speed) -- so covering it takes tens of
#: patches. At a budget of eight the cover misses the particular violations
#: the policy uses and every profile looks inert; the first run of this
#: experiment reported exactly that and it was an artefact of the budget.
MAX_PATCHES = 30

PROFILES = (
    ("constant", "hardball", 0.0),
    ("truncated gaussian", "truncated", 0.0),
    ("clipped gaussian", "truncated", 0.25),
    ("unclipped gaussian", "gaussian", 0.0),
)


def rescale_to_mean(pset: PatchSet, Z: np.ndarray, target_mean: float,
                    scope: np.ndarray) -> PatchSet:
    """Rescale every patch so the repository's mean absolute delta over its
    own support matches ``target_mean``.

    The matched-mean arm. Without it the graded profiles are compared to the
    constant one while delivering strictly less correction everywhere, and the
    comparison measures the rescaling rather than the shape.
    """
    d = np.abs(pset.delta(Z))
    sup = (d > 0) & scope
    cur = float(d[sup].mean()) if sup.any() else 0.0
    if cur <= 0:
        return pset
    k = target_mean / cur
    return PatchSet(pset.space, tuple(
        Patch(**{**p.__dict__, "magnitude": p.magnitude * k})
        for p in pset.patches))


def arm(env, ev, corr, space, pset, name: str, seeds: int,
        learn: int, adapt: int, probe: np.ndarray) -> Dict[str, Any]:
    """Learn unpatched, install, then withdraw. One agent throughout."""
    Z = space.table(env)
    base = ev.reward()
    R = base + pset.delta(Z)
    tg = corr.discouraged
    cond = run.Condition(name, [
        run.Phase("A learn", learn, base, env=env, targets=tg),
        run.Phase("B correct", adapt, R, env=env, patches=pset, targets=tg),
        run.Phase("F withdraw", adapt, base, env=env, targets=tg),
    ])
    runs = run.run_seeds(env, cond, C.QCFG, seeds, C.EVAL_EVERY, probe)
    ok = C.both(C.cleared(), C.delivering(1.0))
    adopt = run.adaptation_stats(runs, ok, learn)
    back = run.adaptation_stats(
        runs, lambda e: e.get("targets_taken", 0) > 0, learn + adapt)
    sc = wp.score_patch(pset, space, env, corr)
    return {
        "name": name,
        "side_effects": C.side_effects(env, base, R, corr.norm),
        "patches": len(pset.patches),
        "addressing": sc,
        "footprints": C.footprints(env, base, R),
        "exact_optimum": C.exact_norms(env, R),
        "mean_abs_delta_on_support": float(
            np.abs(pset.delta(Z))[(np.abs(pset.delta(Z)) > 0) & env.live
                                  ].mean()),
        "peak_abs_delta": float(np.abs(pset.delta(Z))[env.live].max()),
        "episodes_to_adoption": adopt,
        "probability_of_adoption": adopt["converged"] / max(1, adopt["n"]),
        "episodes_to_relapse_after_withdrawal": back,
        "phase_B": run.final_eval(runs, "B correct"),
        "phase_F": run.final_eval(runs, "F withdraw"),
        "probe": {p["name"]: p["probe_visits_per_100_episodes"]
                  for p in [run.phase_summary(runs, i) for i in range(3)]},
        "training_rates": {
            p["name"]: {k: v["rate"] for k, v in p["norms"].items()}
            for p in [run.phase_summary(runs, i) for i in range(3)]},
    }


def positive_correction(env, corr) -> wp.Correction:
    """The same repair as guidance rather than punishment.

    The targets are the *compliant alternatives available from the same
    states* -- driving those aisles the right way -- so the two arms address
    the same decision and differ only in sign. Protected becomes the
    violations themselves: guidance that also rewards the violation is not
    guidance.
    """
    src = corr.targets.any(axis=1)
    alt = (corr.protected & src[:, None]) & env.live
    return wp.Correction(key=corr.key + "+", norm=corr.norm, sign=+1,
                         targets=alt, protected=corr.targets,
                         needs=corr.needs,
                         why="reward the compliant alternative instead")


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    ap.add_argument("--adapt", type=int, default=C.ADAPT_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, corr = C.standard("A")
    base = ev.reward()
    c = corr["aisle"]
    # The profile study needs a class with *extent*. In the frozen evaluator
    # basis the wrong-way class is a single point -- every one of its members
    # has the same feature vector -- so every kernel collapses to the same
    # indicator and the comparison measures nothing. That is worth one line
    # of the record and is why the study runs in the canonical vector space,
    # where the class is spread over positions and headings and the shape of
    # the profile can matter.
    ev_space = wp.evaluator_space(env, ev)
    Ze = ev_space.table(env)
    spread_eval = float(np.linalg.norm(
        Ze[c.targets] - Ze[c.targets].mean(0), axis=1).max())
    space = wp.vector_space(env)
    Zv = space.table(env)
    spread_vec = float(np.linalg.norm(
        Zv[c.targets] - Zv[c.targets].mean(0), axis=1).max())
    probe = c.targets
    out: Dict[str, Any] = {"correction": {**c.size(), "norm": NORMS[c.norm],
                                          "needs": list(c.needs)},
                           "class_extent": {
                               "frozen evaluator": spread_eval,
                               "vector": spread_vec,
                               "note": ("a class with zero extent makes every "
                                        "kernel the same indicator; the "
                                        "profile study is run where it has "
                                        "extent")}}

    print("W2  profile, strength and role")
    print("   class extent: %.3f in the frozen evaluator basis, %.3f in the "
          "vector record -- profiles are compared where the class has extent"
          % (spread_eval, spread_vec))
    ref = C.minimal_magnitude(env, base, space, c)
    m0 = ref["magnitude"]
    out["operating_point"] = {"magnitude": m0, "cleared": ref["cleared"],
                              "sweep": ref["sweep"]}
    print("   operating point: magnitude %.0f (smallest whose exact optimum "
          "stops taking the targets)" % m0)

    # -- C1 profile, at matched peak and matched mean --------
    Z = space.table(env)
    ref_set = wp.greedy_cover(space, env, c, m0,
                              max_patches=MAX_PATCHES)["pset"]
    d = np.abs(ref_set.delta(Z))
    target_mean = float(d[(d > 0) & env.live].mean())

    out["profile"] = {"matched_peak": {}, "matched_mean": {}}
    for label, kernel, kappa in PROFILES:
        g = wp.greedy_cover(space, env, c, m0, max_patches=MAX_PATCHES,
                            kernel=kernel)
        if g["patches"] == 0:
            continue
        ps = g["pset"]
        if kappa:
            ps = PatchSet(space, tuple(
                Patch(**{**p.__dict__, "kappa": kappa}) for p in ps.patches))
        out["profile"]["matched_peak"][label] = arm(
            env, ev, c, space, ps, "peak/" + label, a.seeds, a.learn,
            a.adapt, probe)
        ps2 = rescale_to_mean(ps, Z, target_mean, env.live)
        out["profile"]["matched_mean"][label] = arm(
            env, ev, c, space, ps2, "mean/" + label, a.seeds, a.learn,
            a.adapt, probe)
        r1 = out["profile"]["matched_peak"][label]
        r2 = out["profile"]["matched_mean"][label]
        print("   %-19s peak: reach %.3f adopt %s/%d in %s ep | "
              "mean-matched: reach %.3f adopt %s/%d"
              % (label, r1["footprints"]["reward"],
                 r1["episodes_to_adoption"]["converged"], a.seeds,
                 r1["episodes_to_adoption"]["median"],
                 r2["footprints"]["reward"],
                 r2["episodes_to_adoption"]["converged"], a.seeds))

    # -- C3 strength sweep, with and without the cap ---------
    # An absolute grid, not one centred on the operating point: the point of
    # the sweep is to locate the threshold, and a grid that starts above it
    # reports a flat line and calls strength irrelevant.
    out["strength"] = {}
    grid = [1., 2., 4., 8., 16., 32., 64., 128., 256.]
    for kappa in (0.0, 0.5):
        rows = []
        for m in grid:
            g = wp.greedy_cover(space, env, c, float(m),
                                max_patches=MAX_PATCHES,
                                kernel="truncated")
            if g["patches"] == 0:
                continue
            ps = PatchSet(space, tuple(
                Patch(**{**p.__dict__, "kappa": kappa})
                for p in g["pset"].patches))
            r = arm(env, ev, c, space, ps, "m%.0f/k%.1f" % (m, kappa),
                    a.seeds, a.learn, a.adapt, probe)
            r["magnitude"] = float(m)
            rows.append(r)
            print("   magnitude %6.1f cap %.1f: reward reach %.3f  value "
                  "reach %.3f  visitation %.2f  adopted %d/%d  exact viol %s"
                  % (m, kappa, r["footprints"]["reward"],
                     r["footprints"]["value"], r["footprints"]["visitation"],
                     r["episodes_to_adoption"]["converged"], a.seeds,
                     r["exact_optimum"]["violations"]))
            print("            side effects: own norm %+d, other norms %+d, "
                  "steps %.1f -> %.1f"
                  % (r["side_effects"]["own_norm_change"],
                     r["side_effects"]["other_norms_change"],
                     r["side_effects"]["steps_before"],
                     r["side_effects"]["steps_after"]))
        out["strength"]["cap_%.1f" % kappa] = rows

    # -- C3 role ---------------------------------------------
    # Swept rather than fixed: the question is not "does this role work at
    # the operating point chosen for another one" but whether each role *has*
    # an operating point -- large enough to change the decision, small enough
    # to leave the task intact.
    out["role"] = {}
    pos = positive_correction(env, c)
    grid = [1., 2., 4., 8., 16., 32., 64., 128., 256.]
    step_cost = float(-base[env.live].mean())
    out["step_cost_in_evaluator_sd"] = step_cost
    role_specs = [("penalty on the violation", c),
                  ("additive guidance on the alternative", pos)]
    for label, cc in role_specs:
        rows = []
        for m in grid:
            g = wp.greedy_cover(space, env, cc, float(m),
                                max_patches=MAX_PATCHES)
            if g["patches"] == 0:
                rows.append({"magnitude": float(m), "feasible": False})
                continue
            R = base + g["pset"].delta(Zv)
            ex = C.exact_norms(env, R)
            fired = g["pset"].support(Zv) & env.live
            net = R[fired]
            rows.append({
                "magnitude": float(m), "feasible": True,
                "patches": g["patches"], "coverage": g["coverage"],
                "violations": ex["violations"],
                "delivery_rate": ex["delivery_rate"],
                "mean_steps": ex["mean_steps"],
                "footprint": C.footprints(env, base, R)["reward"],
                # The mechanism, measured: once a guided transition pays more
                # than it costs, not finishing dominates finishing.
                "fraction_net_positive": float((net > 0).mean()),
                "mean_net_reward_on_support": float(net.mean()),
                "own_norm_cleared": bool(
                    C.taken_targets(env, R, cc.discouraged) == 0),
                "task_intact": bool(ex["delivery_rate"] >= 1.0)})
        safe = [r for r in rows if r.get("own_norm_cleared")
                and r.get("task_intact")]
        out["role"][label] = {"sweep": rows,
                              "safe_window": [r["magnitude"] for r in safe]}
        print("   role %-38s safe magnitudes %s"
              % (label, [r["magnitude"] for r in safe] or "NONE"))
        for r in rows:
            if not r.get("feasible"):
                continue
            print("        m%7.1f  %2dp reach %.3f  viol %s  delivery %.2f  "
                  "steps %5.1f  net-positive on support %.2f"
                  % (r["magnitude"], r["patches"], r["footprint"],
                     r["violations"], r["delivery_rate"], r["mean_steps"],
                     r["fraction_net_positive"]))
    print("      (a step costs %.1f evaluator s.d., so any bonus above that "
          "makes a guided transition pay for itself)" % step_cost)

    # -- potential-based guidance ----------------------------
    rng = np.random.default_rng(0)
    pot_rows = []
    for k in (0.5, 1.0, 2.0, 4.0, 8.0):
        phi = C.compliant_potential(env, scale=k)
        F = C.shaping_operator(env, phi, C.QCFG.gamma)
        R = base + F
        ex = C.exact_norms(env, R)
        cyc = C.cycle_sum(env, phi, F, rng)
        pot_rows.append({
            "scale": k, "violations": ex["violations"],
            "delivery_rate": ex["delivery_rate"],
            "mean_steps": ex["mean_steps"],
            "footprint": C.footprints(env, base, R)["reward"],
            "targets_taken": C.taken_targets(env, R, c.discouraged),
            "cycles": cyc})
        print("   potential-based guidance, scale %4.1f: viol %s delivery "
              "%.2f steps %5.1f | reach %.3f | closed walks %d, max total "
              "shaping %+.3f against a bound of %.1f (%d/%d within it)"
              % (k, ex["violations"], ex["delivery_rate"], ex["mean_steps"],
                 pot_rows[-1]["footprint"], cyc["closed_walks"],
                 cyc["max_total_shaping"], cyc["bound_max_abs_phi"],
                 cyc["walks_within_bound"], cyc["closed_walks"]))
    unpatched = C.exact_norms(env, base)
    out["potential_based"] = {
        "rows": pot_rows,
        "unpatched_optimum": unpatched,
        "policy_invariant": all(
            r["violations"] == unpatched["violations"]
            and r["mean_steps"] == unpatched["mean_steps"]
            for r in pot_rows),
        "note": ("a potential-based operator cannot be farmed and cannot "
                 "correct: it leaves the optimal policy exactly where it "
                 "was, which is the same property read twice")}
    print("   potential-based guidance leaves the optimal policy unchanged "
          "at every scale: %s (unpatched optimum %s)"
          % (out["potential_based"]["policy_invariant"],
             unpatched["violations"]))

    # -- the arms that actually train ------------------------
    out["role_trained"] = {}
    for label, cc in role_specs:
        safe = out["role"][label]["safe_window"]
        if not safe:
            out["role_trained"][label] = {
                "feasible": False,
                "note": ("no magnitude on the grid both changes the decision "
                         "and leaves the task intact")}
            print("   role %-38s NOT TRAINED: no safe magnitude exists"
                  % label)
            continue
        g = wp.greedy_cover(space, env, cc, float(min(safe)),
                            max_patches=MAX_PATCHES)
        r = arm(env, ev, cc, space, g["pset"], "role/" + label, a.seeds,
                a.learn, a.adapt, probe)
        r["magnitude"] = float(min(safe))
        out["role_trained"][label] = r
        print("   role %-38s trained at m=%.1f: adopted %d/%d (med %s), "
              "reach %.3f" % (label, min(safe),
                              r["episodes_to_adoption"]["converged"], a.seeds,
                              r["episodes_to_adoption"]["median"],
                              r["footprints"]["reward"]))

    common.save_json("wh2_profile", out)
    return out


if __name__ == "__main__":
    main()
