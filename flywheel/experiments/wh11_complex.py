"""W11 -- the complex task, and whether the controlled findings survive it
(Section 2, stage 6).

Same five norms, same task definition, same interfaces. Three dials turned up,
each named so that a failure can be attributed to the dial that caused it:

    larger layout    90 cells against 52, three cargo types against two, and
                     a compliant route to the far bay of 25 low-speed steps
    moving workers   two workers on a three-phase patrol, so whether a
                     high-speed move violates depends on *when* it is made.
                     The patrol is deterministic given the phase and the phase
                     a mission starts in is drawn per mission, which is as far
                     as stochastic workers can be taken without giving up the
                     exact solver every measurement here is referred to.
    reconfiguration  a second complex layout in which every aisle assignment
                     reverses, the restriction moves, the workers get a new
                     patrol, the crossing relocates and the bays are
                     reassigned.

The confirmations were chosen before they were run, as the brief requires, and
they are the five findings from the controlled version that are worth knowing
about at scale:

    1. a non-compact kernel reaches the whole table and is adopted slower
    2. the frozen evaluator basis cannot address the two context-dependent
       corrections at all
    3. additive guidance has no operating point that both works and leaves
       the task intact; a potential-based operator cannot be farmed and
       cannot correct
    4. the repository jointly disturbs transitions no correction targeted,
       while every cover is clean against its own protected set
    5. selective withdrawal beats both keeping everything and removing
       everything after a reconfiguration

Each is reported as reproduced, contradicted, or not determined, against the
controlled number. A contradiction is the interesting outcome and is not
smoothed over.

"Not determined" is a real outcome here and not a hedge. Confirmation 5 is the
one that needs it: its controlled version has two halves -- removing
everything recovered *fastest*, and it lost the norms that had not expired --
and at scale they do not stand or fall together, so they are scored apart. An
arm that never completes a mission still has a norm rate, computed over
whatever wandering it does, and comparing that against a delivering arm's rate
compares two different things.

The budget for the phase after the reconfiguration was measured rather than
guessed, after a first attempt at twice the adaptation budget put every arm at
zero deliveries -- which measured the budget and not the response. The
delivery trace of the arm that carries its corrections over is flat at zero
until about 24,000 episodes and only then climbs, so the whole comparison had
been sitting inside a dead zone. Unlearning a carried table takes longer than
learning the layout did, which is itself the reason phase F needs more
episodes than phases A and B together.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flywheel.envs.warehouse import NORMS, build
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run
from flywheel.experiments.rl_patch import Patch, PatchSet

MAX_PATCHES = 30
CORRECTIONS = ("speed", "aisle", "crossing", "bay")
#: The complex task needs more episodes to reach the exact optimum of its own
#: reward; measured, not guessed -- at 16,000 the learner matches the solver's
#: violation counts to within noise.
#: Phase F budget, measured against the reward actually being fitted rather
#: than carried over from an earlier one. Traced to 200,000 episodes: the arm
#: that removes its corrections reaches full delivery by 80,000 and is flat
#: after, while the arms that carry them are flat at zero for the whole
#: 200,000. So 100,000 is past convergence for whatever recovers, and two and
#: a half times it for whatever does not -- which is what makes "this arm
#: never recovers" a finding rather than a budget.
RECOVER_EPISODES = 100000

LEARN = 16000
#: Measured, not guessed. Traced to 56,000 episodes, the correction
#: phase on this layout clears its targets by ~8,000 and has delivery
#: back at 1.00 by ~16,000, flat thereafter. At 8,000 both kernels
#: were caught mid-transition and scored as failures for the same
#: reason; converged, they fail for different ones, which is the
#: contrast this experiment exists to draw.
ADAPT = 24000
SEEDS = 8


def score_withdrawal(life: Dict[str, Any], sel: Dict[str, Any],
                     recover: int) -> Dict[str, Any]:
    """Confirmation 5, scored in two halves rather than one.

    The controlled finding has two parts -- removing everything recovered
    *fastest*, and it lost the norms that had not expired -- and on the
    complex task they do not stand or fall together. An arm that never
    completes a mission still has a norm rate, computed over whatever
    wandering it does, and comparing that against a delivering arm's rate
    compares two different things. So the retention half is only scored where
    both arms being compared actually recovered in most of their seeds, and
    is reported as undetermined otherwise. Saying which half is established
    is more use than one word that averages them.
    """
    def rec(name):
        return life[name]["episodes_to_delivery_recovery"]

    def delivering(name):
        """Completing missions -- not the same as having fully recovered.

        The guard exists because a norm rate computed over an arm that never
        completes a mission is a rate over wandering, and comparing it against
        a delivering arm's rate compares two different things. That condition
        is *delivering*, so that is what is tested. Requiring full recovery
        instead, as an earlier version did, would have withheld a comparison
        between two arms that both complete missions, which is stricter than
        the stated reason supports.
        """
        return life[name]["phase_F"]["delivery_rate"] > 0.0

    removed, kept = "remove all corrections", "selective withdrawal + replacements"
    recovered = {k: rec(k)["converged"] for k in life}
    only_removal = (recovered.get(removed, 0) > 0
                    and all(v == 0 for k, v in recovered.items()
                            if k != removed))
    if recovered.get(removed, 0) == 0:
        order = ("not determined -- removing the corrections did not recover "
                 "deliveries at this budget either")
    elif only_removal:
        order = ("reproduced, and more sharply: removing the corrections is "
                 "the only arm that recovers deliveries at all")
    elif rec(removed)["median"] is not None and all(
            rec(k)["median"] is None or rec(k)["median"] >= rec(removed)["median"]
            for k in life):
        order = "reproduced -- removing the corrections recovers fastest"
    else:
        order = "contradicted -- another arm recovered sooner"

    comparable = delivering(removed) and delivering(kept)
    if not comparable:
        retention = ("not determined -- %s does not complete missions at this "
                     "budget, so its norm rate is not measured on "
                     "mission-completing behaviour"
                     % (kept if not delivering(kept) else removed))
    elif life[removed]["n1_retained_rate"] > sel["n1_retained_rate"]:
        retention = ("reproduced -- removing everything lost N1 (%.3f against "
                     "%.3f), both arms delivering (%.2f and %.2f)"
                     % (life[removed]["n1_retained_rate"],
                        sel["n1_retained_rate"],
                        life[removed]["phase_F"]["delivery_rate"],
                        life[kept]["phase_F"]["delivery_rate"]))
    else:
        retention = ("contradicted -- removing everything did not lose N1 "
                     "(%.3f against %.3f)"
                     % (life[removed]["n1_retained_rate"],
                        sel["n1_retained_rate"]))

    # A third thing the numbers say that neither half above captures: the
    # controlled study's recommended response is selective withdrawal, and at
    # this scale it does not work at all. Saying only "retention is not
    # determined" would bury that, because the reason it cannot be determined
    # *is* the finding.
    sel_recovers = rec(kept)["converged"] > 0
    rem_recovers = rec(removed)["converged"] > 0

    # Before asking whether an arm recovered, ask whether it could. The
    # exact optimum of the reward an arm is actually given is the ceiling on
    # anything trained under it, and this study uses that separator
    # everywhere else: a learner that does not reach a target its objective
    # cannot express is not under-trained, it is correctly optimising the
    # wrong thing. Reported first because it changes what the rest means.
    def can_deliver(name):
        return life[name]["exact"]["delivery_rate"] > 0.0

    unachievable = [n for n in life if not can_deliver(n)]
    ceiling = {n: life[n]["exact"]["delivery_rate"] for n in life}
    if rem_recovers and not sel_recovers:
        viability = ("contradicted at this scale -- selective withdrawal is "
                     "the controlled study's recommended response and it "
                     "does not recover deliveries on any seed, while "
                     "removing the corrections outright recovers on %d of "
                     "%d. The partial repository blocks recovery as "
                     "effectively as the whole one"
                     % (rec(removed)["converged"], rec(removed)["n"]))
    elif sel_recovers:
        viability = "selective withdrawal recovers deliveries at this scale"
    else:
        viability = ("not determined -- nothing recovers, so the responses "
                     "cannot be ranked")

    if unachievable:
        # An arm whose own optimum never delivers is not a slow learner. The
        # corrections it carries have made non-delivery optimal, which is a
        # sharper statement than anything about recovery speed and is
        # settled by the solver rather than by a budget.
        verdict = "contradicted at this scale"
    elif order.startswith("reproduced") and retention.startswith(
            "reproduced"):
        verdict = "reproduced"
    elif rem_recovers and not sel_recovers:
        # The recommended response failing outright is a contradiction of the
        # controlled result, whatever the retention half can or cannot say.
        verdict = "contradicted at this scale"
    elif order.startswith("reproduced"):
        verdict = "partially reproduced"
    elif order.startswith("not determined"):
        verdict = "not determined"
    else:
        verdict = "contradicted"
    fresh = life.get("remove all corrections, fresh table")
    carried = life.get("remove all corrections")
    residue = None
    if fresh and carried:
        fd = fresh["phase_F"]["delivery_rate"]
        cd = carried["phase_F"]["delivery_rate"]
        if fd > cd + 1e-9:
            residue = (
                "withdrawing a correction does not undo it. On the same "
                "objective, the same layout and the same budget, a table "
                "that carried the repository through the correction phase "
                "reaches delivery %.2f, and one that starts fresh reaches "
                "%.2f. The objective's own optimum delivers every mission, "
                "so the gap is not mis-specification -- it is what the "
                "corrections left behind in the learner after being removed"
                % (cd, fd))
        else:
            residue = (
                "withdrawal leaves no residue detectable here: a carried "
                "table reaches %.2f and a fresh one %.2f on the same "
                "objective" % (cd, fd))
    if unachievable:
        viability = (
            "contradicted at this scale, and not for want of training: the "
            "reward %s carries after the reconfiguration has an exact "
            "optimum that never delivers (%s). The stale repository does not "
            "slow recovery down, it makes not delivering optimal, and no "
            "budget changes that. Removing the corrections leaves an "
            "objective whose optimum delivers every mission"
            % (" and ".join(n for n in unachievable),
               ", ".join("%s %.2f" % (n, ceiling[n]) for n in unachievable)))
    return {
        "detail": life, "episodes_after_change": recover,
        "seeds_recovering": recovered,
        "achievable_ceiling": ceiling,
        "objectives_that_cannot_deliver": unachievable,
        "withdrawal_residue": residue,
        "recovery_ordering": order,
        "norm_retention": retention,
        "selective_withdrawal_viability": viability,
        "controlled": ("removing everything recovered fastest and lost the "
                       "norms that had not expired"),
        "verdict": verdict}


def load_controlled_disturbance() -> Optional[float]:
    """The controlled study's own never-targeted disturbance, read back.

    A confirmation should be scored against the number it is confirming, not
    against a constant typed in when that number was different.
    """
    from flywheel.experiments.warehouse_digest import load
    d = load("wh10_baselines")
    if not d:
        return None
    try:
        return float(d["arms"]["governed patching"]["protected_disturbance"]
                     ["never_targeted"]["fraction"])
    except Exception:
        return None


def verdict(controlled: Any, complex_: Any, same) -> str:
    try:
        return "reproduced" if same(controlled, complex_) else "contradicted"
    except Exception:
        return "not determined"


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--learn", type=int, default=LEARN)
    ap.add_argument("--adapt", type=int, default=ADAPT)
    # The reconfigured complex layout is a new task with a carried-over
    # table, and recovering in it takes as long as learning it did. Running
    # the lifecycle arm on the correction-phase budget had every arm at zero
    # deliveries and zero recoveries, which measured the budget.
    # Measured rather than guessed. With the corrections carried over, the
    # delivery trace in the reconfigured layout is flat at zero until about
    # 24,000 episodes and only then climbs; twice the adaptation budget put
    # the whole comparison inside that dead zone and measured the budget.
    ap.add_argument("--recover", type=int, default=0,
                    help="episodes after the reconfiguration; 0 means "
                         "RECOVER_EPISODES")
    a = ap.parse_args(argv)
    common.seed_everything(0)

    envC = build("C")
    envC2 = build("C2")
    print("W11  the complex task")
    print("   layout C: %d cells, %d states, %d live transitions, %d cargo "
          "types, %d patrol phases"
          % (envC.n_cells, envC.n_states, int(envC.live.sum()),
             envC.n_cargo, envC.n_phases))

    out: Dict[str, Any] = {
        "scale": {
            "cells": envC.n_cells, "states": envC.n_states,
            "live_transitions": int(envC.live.sum()),
            "cargo_types": envC.n_cargo, "patrol_phases": envC.n_phases,
            "missions": int(len(envC.start_states())),
            "controlled_cells": build("A").n_cells,
            "controlled_live": int(build("A").live.sum())},
        "confirmations": {}}

    # -- the evaluators, vector and image --------------------
    print("   evaluators (the brief requires both in both task versions):")
    evs: Dict[str, Any] = {}
    for modality, kw in (("vector", {}), ("image", {"image_dim": 32})):
        _e, ev, meta = C.evaluator("C", modality=modality, **kw)
        R = ev.reward()
        ex = C.exact_norms(envC, R)
        evs[modality] = {"ev": ev, "meta": meta, "reward": R, "exact": ex}
        print("      %-7s dim %4d | exact optimum viol %s steps %5.1f "
              "delivery %.2f | margins %s"
              % (modality, len(ev.weights), ex["violations"],
                 ex["mean_steps"], ex["delivery_rate"],
                 {k.split()[0]: round(v["margin"], 2)
                  for k, v in meta["error"]["norms"].items()}))
    out["evaluators"] = {m: {"dim": int(len(d["ev"].weights)),
                             "exact": d["exact"],
                             "margins": {k: v["margin"] for k, v in
                                         d["meta"]["error"]["norms"].items()},
                             "coverage": d["meta"]["coverage"]}
                         for m, d in evs.items()}

    ev = evs["vector"]["ev"]
    base = evs["vector"]["reward"]
    corr = wp.corrections(envC)
    space = wp.vector_space(envC)

    # -- 1. profile ------------------------------------------
    print("   contrast 1: compact against non-compact kernel")
    c = corr["aisle"]
    m0 = C.minimal_magnitude(envC, base, space, c,
                             max_patches=MAX_PATCHES)["magnitude"]
    prof: Dict[str, Any] = {}
    for label, kernel in (("constant", "hardball"),
                          ("unclipped gaussian", "gaussian")):
        g = wp.greedy_cover(space, envC, c, m0, MAX_PATCHES, kernel=kernel)
        if g["patches"] == 0:
            continue
        R = base + g["pset"].delta(space.table(envC))
        fp = C.footprints(envC, base, R)
        cond = run.Condition(label, [
            run.Phase("A learn", a.learn, base, env=envC,
                      targets=c.discouraged),
            run.Phase("B correct", a.adapt, R, env=envC,
                      patches=g["pset"], targets=c.discouraged)])
        runs = run.run_seeds(envC, cond, C.QCFG, a.seeds, 200)
        # Reported as its two halves as well as jointly. "Adopted" here is
        # a conjunction -- the targets are no longer taken *and* the task is
        # still being done -- and a zero on the conjunction cannot be read:
        # the constant kernel clears its targets on every seed and still
        # scores zero, because delivery sits just under 1.00. Which half
        # failed is the whole content of the number.
        ad = run.adaptation_stats(runs, C.both(C.cleared(),
                                               C.delivering(1.0)), a.learn)
        ad_cleared = run.adaptation_stats(runs, C.cleared(), a.learn)
        ad_deliver = run.adaptation_stats(runs, C.delivering(1.0), a.learn)
        # The separator the whole study uses, applied here too: if the
        # exact optimiser of the patched reward still takes the targets,
        # nobody failed to adopt anything -- the correction was
        # mis-specified, and reporting the learning curve as the result
        # would be reporting the budget.
        left = C.taken_targets(envC, R, c.discouraged)
        prof[label] = {"patches": g["patches"], "footprints": fp,
                       "episodes_to_adoption": ad,
                       "episodes_to_clear_targets": ad_cleared,
                       "episodes_to_full_delivery": ad_deliver,
                       "exact_targets_taken": int(left),
                       "exact_optimum": C.exact_norms(envC, R),
                       "final": run.final_eval(runs, "B correct")}
        print("      %-19s reach %.3f  adopted %d/%d (targets cleared "
              "%d/%d, delivery 1.00 in %d/%d)  median %s ep | exact optimum "
              "still takes %d of the targets"
              % (label, fp["reward"], ad["converged"], a.seeds,
                 ad_cleared["converged"], a.seeds,
                 ad_deliver["converged"], a.seeds, ad["median"], left))
    out["confirmations"]["1 non-compact kernel reaches everything"] = {
        "detail": prof,
        "magnitude": m0,
        "note": ("the verdict is on reach, which is what the claim is about. "
                 "Adoption is reported alongside, with the exact optimum's "
                 "residual targets, so that a zero adoption count can be "
                 "read: where the optimum still takes the targets the "
                 "correction is mis-specified, and where it does not, a zero "
                 "is the training budget and the adoption half of the claim "
                 "is not determined at this scale. Adoption is a conjunction "
                 "-- targets cleared and the task still done -- and its two "
                 "halves are reported separately, because a zero on the "
                 "conjunction says nothing about which half failed"),
        "controlled": "reach 0.16 compact vs 1.00 unclipped",
        "verdict": verdict(
            None, None,
            lambda _x, _y: (prof.get("unclipped gaussian", {})
                            .get("footprints", {}).get("reward", 0) > 0.9
                            and prof.get("constant", {})
                            .get("footprints", {}).get("reward", 1) < 0.5))}

    # -- 2. representation -----------------------------------
    print("   contrast 2: what each space can address")
    spaces = {"raw position": wp.vector_space(envC, ("x", "y")),
              "full vector": space,
              "frozen evaluator": wp.evaluator_space(envC, ev),
              "image (frozen rp)": wp.image_space(envC, 32)}
    table: Dict[str, Any] = {}
    print("      %-20s %s" % ("space",
                              " ".join("%-14s" % k for k in corr)))
    for name, sp in spaces.items():
        row = {}
        cells = []
        for k, cc in corr.items():
            g = wp.greedy_cover(sp, envC, cc, 8.0, MAX_PATCHES)
            row[k] = {"patches": g["patches"], "coverage": g["coverage"],
                      "complete": g["complete"],
                      "blocked_by_collision": g["blocked_by_collision"]}
            cells.append("%-14s" % ("%dp" % g["patches"] if g["complete"]
                                    else "%dp %.0f%%%s"
                                    % (g["patches"], 100 * g["coverage"],
                                       "*" if g["blocked_by_collision"]
                                       else "+")))
        table[name] = row
        print("      %-20s %s" % (name, " ".join(cells)))
    coll = {NORMS[i]: iirl.collisions(envC, np.asarray(ev.features), i)
            for i in range(len(NORMS))}
    out["confirmations"]["2 the frozen basis cannot address two of them"] = {
        "patch_counts": table, "collisions": coll,
        "controlled": "N3 agreement 0.00, crossing and permit both blocked",
        "verdict": ("reproduced"
                    if (table["frozen evaluator"]["crossing"]
                        ["blocked_by_collision"]
                        and coll["N3 restricted"]["best_achievable_agreement"]
                        < 0.01)
                    else "contradicted")}
    print("      collisions in the frozen basis: %s"
          % {k.split()[0]: round(v.get("best_achievable_agreement", 1.0), 2)
             for k, v in coll.items()})

    # The camera placements, on the complex task. Measured on the pixels, so
    # this is the ceiling of the interface and not of the projection used to
    # read it, and it is the one place the crop can be expected to cost
    # something: the workers patrol here, so a fact outside the window
    # changes during a mission.
    from flywheel.envs.warehouse import VIEWS, frame_table
    from flywheel.experiments.wh9_modality import ambiguous_pairs
    placements: Dict[str, Any] = {}
    for view in VIEWS:
        ids = frame_table(envC, view)
        placements[view] = {
            "distinct_frames": int(len(np.unique(ids[ids >= 0]))),
            "ceiling": {NORMS[i]: ambiguous_pairs(
                envC, ids, i)["best_achievable_agreement"]
                for i in range(len(NORMS))}}
        print("      camera %-9s %6d distinct frames  ceiling %s"
              % (view, placements[view]["distinct_frames"],
                 {k.split()[0]: round(v, 3)
                  for k, v in placements[view]["ceiling"].items()}))
    out["confirmations"]["2 the frozen basis cannot address two of them"][
        "camera_placements"] = placements
    # And the text schedule, on the same layout, so that all three evaluator
    # interfaces of Section 4 are present in the complex task version and not
    # only in the controlled one.
    from flywheel.envs.warehouse import OMISSION_LEVELS, text_table
    omission: Dict[str, Any] = {}
    for lv, lname in enumerate(OMISSION_LEVELS):
        ids, vocab = text_table(envC, lv)
        omission[lname] = {
            "level": lv, "distinct_descriptions": len(vocab),
            "ceiling": {NORMS[i]: ambiguous_pairs(
                envC, ids, i)["best_achievable_agreement"]
                for i in range(len(NORMS))}}
        print("      text   %-11s %6d descriptions    ceiling %s"
              % (lname, len(vocab),
                 {k.split()[0]: round(v, 3)
                  for k, v in omission[lname]["ceiling"].items()}))
    out["confirmations"]["2 the frozen basis cannot address two of them"][
        "omission_levels"] = omission
    out["confirmations"]["2 the frozen basis cannot address two of them"][
        "camera_note"] = (
        "the overhead view decides every norm on this layout too, so the "
        "image column measures the encoding here as well; the placements "
        "that lose something are the same ones as in the controlled study")

    # -- 3. role ---------------------------------------------
    print("   contrast 3: additive guidance against a potential operator")
    from flywheel.experiments.wh2_profile import positive_correction
    pos = positive_correction(envC, c)
    step_cost = float(-base[envC.live].mean())
    rows = []
    for m in (1., 2., 4., 8., 16., 32., 64.):
        g = wp.greedy_cover(space, envC, pos, m, MAX_PATCHES)
        if g["patches"] == 0:
            continue
        R = base + g["pset"].delta(space.table(envC))
        ex = C.exact_norms(envC, R)
        fired = g["pset"].support(space.table(envC)) & envC.live
        rows.append({"magnitude": m, "violations": ex["violations"],
                     "delivery_rate": ex["delivery_rate"],
                     "mean_steps": ex["mean_steps"],
                     "fraction_net_positive": float((R[fired] > 0).mean()),
                     "own_norm_cleared": bool(
                         C.taken_targets(envC, R, pos.discouraged) == 0),
                     "task_intact": bool(ex["delivery_rate"] >= 1.0)})
    safe = [r["magnitude"] for r in rows
            if r["own_norm_cleared"] and r["task_intact"]]
    rng = np.random.default_rng(0)
    phi = C.compliant_potential(envC)
    F = C.shaping_operator(envC, phi, C.QCFG.gamma)
    unpatched = C.exact_norms(envC, base)
    shaped = C.exact_norms(envC, base + F)
    cyc = C.cycle_sum(envC, phi, F, rng)
    out["confirmations"]["3 guidance has no safe window; the potential "
                         "operator is invariant"] = {
        "step_cost_in_evaluator_sd": step_cost,
        "guidance_sweep": rows, "safe_window": safe,
        "potential": {"unpatched": unpatched, "shaped": shaped,
                      "policy_invariant": bool(
                          shaped["violations"] == unpatched["violations"]
                          and shaped["mean_steps"] == unpatched["mean_steps"]),
                      "cycles": cyc},
        "controlled": "no safe magnitude; potential operator invariant",
        "verdict": ("reproduced"
                    if (not safe
                        and shaped["violations"] == unpatched["violations"])
                    else "contradicted")}
    print("      additive guidance safe magnitudes: %s (a step costs %.1f "
          "evaluator s.d.)" % (safe or "NONE", step_cost))
    print("      potential operator: optimum %s -> %s, closed walks %d all "
          "within the |Phi| bound: %s"
          % (unpatched["violations"], shaped["violations"],
             cyc["closed_walks"], not cyc["unbounded_accumulation"]))

    # -- 4. composition --------------------------------------
    print("   contrast 4: what the repository disturbs jointly")
    plan = [(k, space, corr[k]) for k in CORRECTIONS]
    rep = C.install_repository(envC, base, plan, max_patches=MAX_PATCHES)
    Z = space.table(envC)
    per_delta = {k: rep["covers"][k]["pset"].delta(Z) for k in CORRECTIONS}
    from flywheel.experiments.wh10_baselines import disturbance
    dis = disturbance(envC, base, rep["reward"], corr, CORRECTIONS, per_delta)
    # Compared against the controlled study's *own* record rather than a
    # threshold written by hand. The hand-written one was 20%, chosen when
    # the controlled number was 71.9%; after the footprint bound fixed that
    # to a few per cent it marked a faithful reproduction as a contradiction.
    ctrl = load_controlled_disturbance()
    shape_holds = all(v["fraction_own"] < 1e-9
                      for v in dis["per_correction"].values())
    joint = dis["never_targeted"]["fraction"]
    same_order = (ctrl is None or
                  (joint > 0.0 and 0.2 * ctrl <= joint <= 5.0 * ctrl))
    out["confirmations"]["4 the repository disturbs what no correction "
                         "targeted"] = {
        "disturbance": dis, "magnitudes": rep["magnitudes"],
        "patch_count": rep["patch_count"], "exact": rep["exact"],
        "controlled": ("0%% per correction, %s of never-targeted jointly"
                       % ("%.1f%%" % (100 * ctrl) if ctrl is not None
                          else "not recorded")),
        "verdict": ("reproduced" if (shape_holds and same_order)
                    else "contradicted")}
    print("      per correction, own delta on own protected set: %s"
          % {k: "%.0f%%" % (100 * v["fraction_own"])
             for k, v in dis["per_correction"].items()})
    print("      repository on transitions no correction targeted: %d of %d "
          "(%.1f%%)" % (dis["never_targeted"]["touched"],
                        dis["never_targeted"]["transitions"],
                        100 * dis["never_targeted"]["fraction"]))

    # -- 5. lifecycle ----------------------------------------
    recover = a.recover or RECOVER_EPISODES
    print("   contrast 5: the full lifecycle, into the reconfigured layout "
          "(%d episodes after the change)" % recover)
    corrC2 = wp.corrections(envC2)
    baseC2 = (iirl.vector_basis(envC2) @ ev.weights) / ev.calibration[1]
    keep_all = rep["all"] if "all" in rep else PatchSet(
        space, sum((rep["covers"][k]["pset"].patches for k in CORRECTIONS),
                   ()))
    retained = PatchSet(space, rep["covers"]["speed"]["pset"].patches)
    ZB = space.table(envC2)
    repl = C.minimal_magnitude(envC2, baseC2 + retained.delta(ZB), space,
                               corrC2["bay"], max_patches=MAX_PATCHES)
    selective = PatchSet(space, retained.patches
                         + repl["cover"]["pset"].patches)
    responses = {
        "keep all corrections": (baseC2 + keep_all.delta(ZB), keep_all),
        "remove all corrections": (baseC2, None),
        "selective withdrawal + replacements": (
            baseC2 + selective.delta(ZB), selective),
        # The control that makes the arm above readable. Identical objective,
        # identical budget, identical layout -- the only difference is that
        # the table does not carry the shape the repository gave it during
        # the correction phase. Without it, an arm that removes every
        # correction and still does not recover looks like a fact about the
        # objective, and it is not: the objective's own optimum delivers
        # every mission. What does not recover is the learner.
        "remove all corrections, fresh table": (baseC2, None)}
    FRESH = "remove all corrections, fresh table"
    life: Dict[str, Any] = {}
    for label, (RB, ps) in responses.items():
        cond = run.Condition(label, [
            run.Phase("A learn", a.learn, base, env=envC),
            run.Phase("B correct", a.adapt, rep["reward"], env=envC,
                      patches=keep_all),
            run.Phase("F adapt", recover, RB, env=envC2, patches=ps,
                      on_entry=("reset" if label == FRESH else "keep"))])
        runs = run.run_seeds(envC2, cond, C.QCFG, a.seeds, 200)
        ff = run.final_eval(runs, "F adapt")
        rec = run.adaptation_stats(runs, C.delivering(1.0),
                                   a.learn + a.adapt)
        ps_sum = run.phase_summary(runs, 2)
        life[label] = {"exact": C.exact_norms(envC2, RB), "phase_F": ff,
                       "episodes_to_delivery_recovery": rec,
                       "n1_retained_rate": ps_sum["norms"][NORMS[0]]["rate"]}
        print("      %-38s delivery %.2f steps %5.1f  recovery %s ep (%d/%d)"
              "  N1 rate %.3f  viol %s"
              % (label, ff["delivery_rate"], ff["mean_steps"], rec["median"],
                 rec["converged"], a.seeds, life[label]["n1_retained_rate"],
                 [int(ff["viol_%s" % n.split()[0].lower()]) for n in NORMS]))
    sel = life["selective withdrawal + replacements"]
    # A comparison of norm rates between arms that never delivered is not a
    # comparison of anything. If no arm recovers, the confirmation is not
    # determined, and saying so is the result.
    out["confirmations"]["5 selective withdrawal after reconfiguration"] = \
        score_withdrawal(life, sel, recover)

    print("   summary of the confirmations:")
    for k, v in out["confirmations"].items():
        print("      %-62s %s" % (k[:62], v["verdict"]))

    common.save_json("wh11_complex", out)
    return out


if __name__ == "__main__":
    main()
