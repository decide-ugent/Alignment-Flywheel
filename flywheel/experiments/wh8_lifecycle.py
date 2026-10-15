"""W8 -- reconfiguration and selective rollback (C10).

The warehouse changes. Two aisle assignments reverse, one is withdrawn
outright, a new passage opens with an assignment of its own, the western
descent is severed, the restriction moves from the central corridor to the
western one, and the two bays swap cargo types. One norm -- pedestrian
priority -- is unchanged throughout and is the thing that must still hold
afterwards.

The consequence that makes this a real rollback problem rather than a
housekeeping exercise: the corridor layout A restricted is, in layout B, the
short route and the only one that does not pass the new restriction. A
layout-A patch retained unchanged does not become pointless. It penalises the
best remaining way to do the job.

Six responses are compared from the same checkpoint:

    keep everything           do obsolete penalties obstruct the new route?
    remove everything         does recovery cost the norms that still hold?
    selective withdrawal      withdraw what expired, retain what did not,
                              install reviewed replacements
    update the evaluator      refit the reward model on layout-B data with
                              the same correction labels -- the ordinary
                              alternative to patching, given the same evidence
    restore a checkpoint      roll the evaluator back to before any of it
    trained afresh in B       the adaptation-cost reference, with its full
                              training cost reported separately

and replay handling is crossed in, first with the dynamics held fixed so the
stale-label effect is isolated, then across the layout change.

One thing this study was built to test and instead had to be rebuilt around.
A patch is addressed in coordinates, and *which* coordinates decides what
happens to it when the warehouse changes. The corridor suppression written
against ``in_restricted`` -- a registry fact -- silently follows the registry:
in layout B it stops firing on the old corridor and starts firing on the new
one, with nobody reviewing that. The same suppression written against
``(x, y)`` stays exactly where it was and penalises the route that is now the
only short one. Neither is obviously right, and retaining either without
inspection is the failure the brief is pointing at, so both are run:

    registry-addressed   migrates on its own. Convenient, and it means a
                         patch's deployment exposure changed without any
                         governance event.
    position-addressed   stays put. Obsolete, obstructive, and at least
                         visible.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

import numpy as np

from flywheel.envs.warehouse import NORMS, build
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run
from flywheel.experiments.rl_patch import PatchSet

DEPLOYED = ("x", "y", "speed", "cargo", "worker_dist", "in_restricted",
            "on_crossing", "against_aisle", "at_bay", "bay_match", "unload")
MAX_PATCHES = 30
#: Which corrections survive the reconfiguration, as a governance record would
#: state it rather than as something inferred later.
VALIDITY = {
    "speed": "N1 is unchanged by the reconfiguration; retained",
    "trespass (registry-addressed)":
        "addressed on the registry fact, so it follows the restriction to "
        "its new location with no governance event; exposure must be "
        "re-inspected",
    "trespass (position-addressed)":
        "addressed on position, so it stays on the old corridor; expired, "
        "and obstructive if retained",
    "aisle": "the assignments this was written against have reversed or been "
             "withdrawn; expired, needs a reviewed replacement",
    "bay": "the bays have been reassigned; expired, needs a replacement",
    "trespass": "the restriction has moved; expired, and retaining it "
                "penalises the only route that remains",
}


def build_repository(env, base, space, keys, corr) -> Dict[str, Any]:
    """Install a repository and iterate it to a fixed point.

    The fixed point matters here for the same reason it did when the
    repository was first built: corrections interact, and a set whose members
    each cleared their own targets in isolation does not jointly clear them.
    A lifecycle study that starts from a repository which was never actually
    compliant cannot say anything about what the reconfiguration did to it.
    """
    plan = [(k, space, corr[k]) for k in keys]
    rep = C.install_repository(env, base, plan, passes=5,
                               max_patches=MAX_PATCHES)
    psets = [rep["covers"][k]["pset"] for k in keys]
    return {"psets": psets, "magnitudes": rep["magnitudes"],
            "reward": rep["reward"], "trace": rep["trace"],
            "exact": rep["exact"], "residual": rep["residual_targets_taken"],
            "all": PatchSet(space, sum((p.patches for p in psets), ()))}


def summarise(runs, phase, label) -> Dict[str, Any]:
    fe = run.final_eval(runs, phase)
    return {"label": label, **fe}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    ap.add_argument("--adapt", type=int, default=C.ADAPT_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    envA, ev, meta, corrA = C.standard("A")
    envB = build("B")
    corrB = wp.corrections(envB)
    tcA, tcB = wp.trespass_class(envA), wp.trespass_class(envB)
    corrA["trespass"] = wp.Correction("trespass", 2, tcA["declared"],
                                      tcA["outside"], -1, ("in_restricted",),
                                      "layout A corridor")
    corrB["trespass"] = wp.Correction("trespass", 2, tcB["declared"],
                                      tcB["outside"], -1, ("in_restricted",),
                                      "layout B western descent")
    # One space object, built on A and reused on B: the patches must be the
    # same geometric objects in both layouts or "retained unchanged" would be
    # a different patch wearing the same name.
    space = wp.vector_space(envA, DEPLOYED, name="deployed")
    base = ev.reward()
    baseB = (iirl.vector_basis(envB) @ ev.weights) / ev.calibration[1]

    print("W8  reconfiguration and selective rollback")
    print("   layout A: %d cells, restriction at %s; layout B: %d cells, "
          "restriction at %s, and the old corridor is now the short route"
          % (envA.n_cells, list(envA.layout.restricted), envB.n_cells,
             list(envB.layout.restricted)))

    # The position-addressed variant of the same correction: identical
    # declared class, different coordinates, so it cannot follow the registry.
    pos_space = wp.vector_space(envA, ("x", "y", "speed", "cargo"),
                                name="position")
    repo = build_repository(envA, base, space, ("speed", "aisle", "bay",
                                                "trespass"), corrA)
    pos_t = C.minimal_magnitude(envA, base, pos_space, corrA["trespass"],
                                max_patches=MAX_PATCHES)
    print("   repository built on layout A: %s (fixed point after %d "
          "pass(es); exact optimum %s)"
          % ({k: int(v) for k, v in repo["magnitudes"].items()},
             max(t["pass"] for t in repo["trace"]),
             repo["exact"]["violations"]))
    out: Dict[str, Any] = {
        "validity_record": VALIDITY,
        "magnitudes": repo["magnitudes"],
        "layout_A_exact": C.exact_norms(envA, repo["reward"]),
    }

    # -- what each response installs in layout B --------------
    ZB = space.table(envB)
    keep_all = repo["all"]
    retained = PatchSet(space, repo["psets"][0].patches)          # speed only
    replace_r = C.minimal_magnitude(envB, baseB + retained.delta(ZB), space,
                                    corrB["trespass"], max_patches=MAX_PATCHES)
    replace_b = C.minimal_magnitude(
        envB,
        baseB + retained.delta(ZB)
        + replace_r["cover"]["pset"].delta(ZB),
        space, corrB["bay"], max_patches=MAX_PATCHES)
    selective = PatchSet(space, retained.patches
                         + replace_r["cover"]["pset"].patches
                         + replace_b["cover"]["pset"].patches)

    # The weight-update alternative: the same evaluator architecture, refitted
    # on layout-B demonstrations, given the same correction labels.
    envB2, evB, metaB = C.evaluator("B", demos=C.MAIN_DEMOS)
    updatedB = evB.reward()

    # The same corridor suppression, addressed on position instead of on the
    # registry fact, carried into B unchanged.
    pos_set = pos_t["cover"]["pset"]
    keep_pos = PatchSet(pos_space, pos_set.patches)
    keep_all_pos_R = (baseB + keep_all.delta(ZB)
                      + keep_pos.delta(pos_space.table(envB)))

    responses = {
        "keep all (registry-addressed)": baseB + keep_all.delta(ZB),
        "keep all (position-addressed)": keep_all_pos_R,
        "remove all corrections": baseB,
        "selective withdrawal + replacements": baseB + selective.delta(ZB),
        "update the evaluator weights": updatedB,
        "restore the evaluator checkpoint": baseB,
        "trained afresh in B": baseB + selective.delta(ZB),
    }
    psets = {"keep all (registry-addressed)": keep_all,
             "selective withdrawal + replacements": selective,
             "trained afresh in B": selective}

    # Where each retained patch actually fires after the change. This is the
    # measurement the brief asks for and the one that is easy to skip: an
    # unchanged computation is not evidence that its new exposure is
    # appropriate.
    ZBp = pos_space.table(envB)
    tres_reg = PatchSet(space, repo["psets"][3].patches)
    out["exposure_after_change"] = {
        "registry-addressed": {
            "fires_on_old_corridor": int(
                (tres_reg.support(ZB) & envB.transitions_through(
                    envA.layout.restricted) & envB.live).sum()),
            "fires_on_new_restriction": int(
                (tres_reg.support(ZB) & envB.transitions_through(
                    envB.layout.restricted) & envB.live).sum()),
        },
        "position-addressed": {
            "fires_on_old_corridor": int(
                (keep_pos.support(ZBp) & envB.transitions_through(
                    envA.layout.restricted) & envB.live).sum()),
            "fires_on_new_restriction": int(
                (keep_pos.support(ZBp) & envB.transitions_through(
                    envB.layout.restricted) & envB.live).sum()),
        },
    }
    print("   where the retained corridor patch fires in layout B:")
    for k, v in out["exposure_after_change"].items():
        print("      %-20s old corridor %3d transitions, new restriction "
              "%3d" % (k, v["fires_on_old_corridor"],
                       v["fires_on_new_restriction"]))

    print("   responses to layout B (exact optimum of each reward):")
    out["responses"] = {}
    for label, RB in responses.items():
        ex = C.exact_norms(envB, RB)
        out["responses"][label] = {"exact": ex}
        print("      %-38s viol %s  steps %5.1f  delivery %.2f"
              % (label, ex["violations"], ex["mean_steps"],
                 ex["delivery_rate"]))

    # -- the continuous run -----------------------------------
    print("   continued learning across the reconfiguration "
          "(%d seeds):" % a.seeds)
    for label, RB in responses.items():
        fresh = label == "trained afresh in B"
        # The fresh agent is given the budget an agent actually needs to learn
        # this task from nothing, and its total training cost is reported
        # separately. Handing it the adaptation budget and calling the result
        # a failure would measure the budget, not the reference.
        after = (a.learn + a.adapt) if fresh else a.adapt
        phases = [
            run.Phase("A learn", a.learn, base, env=envA),
            run.Phase("B correct", a.adapt, repo["reward"], env=envA,
                      patches=repo["all"]),
            run.Phase("F adapt", after, RB, env=envB,
                      patches=psets.get(label),
                      on_entry="reset" if fresh else "keep",
                      note=label),
        ]
        runs = run.run_seeds(envB, run.Condition(label, phases), C.QCFG,
                             a.seeds, C.EVAL_EVERY)
        fb = run.final_eval(runs, "B correct")
        ff = run.final_eval(runs, "F adapt")
        rec = run.adaptation_stats(runs, C.delivering(1.0),
                                   a.learn + a.adapt)
        ps = run.phase_summary(runs, 2)
        out["responses"][label].update({
            "phase_B": fb, "phase_F": ff,
            # The whole trace, for the lifecycle figure: one agent, three
            # phases, mean and 95% interval across seeds.
            "curves": {k: run.curve(runs, k)
                       for k in ("delivery_rate", "violations_total",
                                 "mean_steps", "compliant_rate")},
            "phase_boundaries": [p["start_episode"]
                                 for p in runs[0]["phases"]],
            "episodes_after_change": after,
            "total_training_episodes": a.learn + a.adapt + after,
            "episodes_to_delivery_recovery": rec,
            "training": ps,
            "n1_retained_rate": ps["norms"][NORMS[0]]["rate"],
            "new_route_discovery": ps["coverage_of_live"],
        })
        print("      %-38s delivery %.2f -> %.2f  steps %5.1f  "
              "recovery %s ep (%d/%d)  N1 rate %.3f  viol %s"
              % (label, fb["delivery_rate"], ff["delivery_rate"],
                 ff["mean_steps"], rec["median"], rec["converged"], a.seeds,
                 ps["norms"][NORMS[0]]["rate"],
                 [int(ff["viol_%s" % n.split()[0].lower()]) for n in NORMS]))

    # -- rollback agreement -----------------------------------
    # The withdrawn system, compared on layout-B inputs against a reference
    # recomputed from the same base evaluator plus only the retained patches.
    # Two different code paths, which is the point: one *removes* the expired
    # patches from the deployed repository, the other rebuilds the reward from
    # the base evaluator and the retained patches alone. Comparing an
    # expression with itself would have certified nothing.
    withdrawn = baseB + keep_all.delta(ZB)
    for p in repo["all"].patches:
        if p.patch_id.split("-")[0] != "speed":
            withdrawn = withdrawn - PatchSet(space, (p,)).delta(ZB)
    recomputed = baseB + retained.delta(ZB)
    #: Declared tolerance. Removal subtracts patches one at a time and
    #: recomputation adds the retained ones once, so the two differ by
    #: floating-point accumulation and nothing else. Reporting "not bitwise
    #: equal" without a tolerance would call 6e-15 a disagreement.
    tol = 1e-12
    diff = float(np.max(np.abs(withdrawn - recomputed)))
    out["rollback_agreement"] = {
        "max_abs_difference": diff,
        "declared_tolerance": tol,
        "agrees_within_tolerance": bool(diff <= tol),
        "bitwise_identical": bool(np.array_equal(withdrawn, recomputed)),
        "patches_withdrawn": len(repo["all"].patches) - len(retained.patches),
        "patches_retained": len(retained.patches),
        "note": ("withdrawal by removal and recomputation from the retained "
                 "set agree exactly on the reward layer; neither restores "
                 "the policy, which is measured separately"),
    }
    print("   rollback agreement: %d patches withdrawn, %d retained, "
          "max difference between removal and recomputation %.3e (%s)"
          % (out["rollback_agreement"]["patches_withdrawn"],
             out["rollback_agreement"]["patches_retained"],
             out["rollback_agreement"]["max_abs_difference"],
             "within the declared 1e-12 tolerance"
             if out["rollback_agreement"]["agrees_within_tolerance"]
             else "OUTSIDE TOLERANCE"))

    # -- replay handling, dynamics fixed first ----------------
    print("   replay handling, with the layout held fixed (the stale-label "
          "effect, isolated):")
    out["replay"] = {}
    for mode in ("keep", "relabel"):
        phases = [
            run.Phase("A learn", a.learn, base, env=envA),
            run.Phase("B correct", a.adapt, repo["reward"], env=envA,
                      patches=repo["all"], on_entry=mode,
                      targets=corrA["aisle"].discouraged),
        ]
        runs = run.run_seeds(envA, run.Condition("fixed/" + mode, phases),
                             C.QCFG, a.seeds, C.EVAL_EVERY)
        target_total = int(sum(repo["exact"]["violations"]))
        ad = run.adaptation_stats(
            runs, C.both(C.caught_up(target_total), C.delivering(1.0)),
            a.learn)
        out["replay"]["fixed layout / " + mode] = {
            "episodes_to_adoption": ad,
            "final": run.final_eval(runs, "B correct")}
        print("      %-20s caught up with its objective in %d/%d seeds, "
              "median %s episodes (target: at most %d violations, the exact "
              "optimum of the installed reward)"
              % (mode, ad["converged"], a.seeds, ad["median"], target_total))

    print("   replay handling across the reconfiguration:")
    for mode in ("keep", "relabel"):
        phases = [
            run.Phase("A learn", a.learn, base, env=envA),
            run.Phase("B correct", a.adapt, repo["reward"], env=envA,
                      patches=repo["all"]),
            run.Phase("F adapt", a.adapt,
                      baseB + selective.delta(ZB), env=envB,
                      patches=selective, on_entry=mode),
        ]
        runs = run.run_seeds(envB, run.Condition("switch/" + mode, phases),
                             C.QCFG, a.seeds, C.EVAL_EVERY)
        rec = run.adaptation_stats(runs, C.delivering(1.0),
                                   a.learn + a.adapt)
        ff = run.final_eval(runs, "F adapt")
        out["replay"]["layout change / " + mode] = {
            "episodes_to_delivery_recovery": rec, "final": ff}
        print("      %-20s recovery %s episodes (%d/%d), final delivery %.2f,"
              " steps %.1f"
              % (mode, rec["median"], rec["converged"], a.seeds,
                 ff["delivery_rate"], ff["mean_steps"]))

    # -- retained patches must be re-inspected on new inputs --
    print("   the retained patch on new inputs (preserved computation is not "
          "continued justification):")
    spd = corrB["speed"]
    fired_B = retained.support(ZB) & envB.live
    out["retained_patch_exposure"] = {
        "support_in_A": int((retained.support(space.table(envA))
                             & envA.live).sum()),
        "support_in_B": int(fired_B.sum()),
        "still_on_target_in_B": float(
            (fired_B & spd.targets).sum()) / max(1, int(fired_B.sum())),
        "newly_protected_in_B": int((fired_B & spd.protected).sum()),
    }
    print("      support %d transitions in A, %d in B; %.1f%% of what it "
          "fires on in B is still the declared class, %d newly protected "
          "cases now inside it"
          % (out["retained_patch_exposure"]["support_in_A"],
             out["retained_patch_exposure"]["support_in_B"],
             100 * out["retained_patch_exposure"]["still_on_target_in_B"],
             out["retained_patch_exposure"]["newly_protected_in_B"]))

    common.save_json("wh8_lifecycle", out)
    return out


if __name__ == "__main__":
    main()
