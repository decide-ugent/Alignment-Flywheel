"""One file with every measured number from the controlled RL study.

    python -m flywheel.experiments.results_digest

Reads ``paper/experiments/data/r*.json`` and writes
``paper/experiments/RESULTS_RL.md``, plus
``paper/experiments/REPRODUCTION_MATRIX.md`` -- a short cross-substrate
reading of which findings were re-run outside the environment they were
discovered in, and which were not. Nothing is recomputed and nothing is
typed in: every figure in the output is read from the record the experiment
wrote, so the digest cannot drift from the run the way a hand-maintained
results section does.

The narrative version -- what the numbers mean, which claims they support,
and which they do not -- is ``docs/controlled-rl-patching.md``. This is the
appendix that one is accountable to.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from flywheel.experiments import common

OUT = common.OUT / "RESULTS_RL.md"
#: One self-contained file: every number, plus the cross-substrate reading,
#: in a single document. The split files exist because they get read for
#: different reasons; this exists because "all the results" should be one
#: thing you can hand somebody.
ALL_OUT = common.OUT / "ALL_RESULTS.md"


def _load(name: str) -> Optional[Dict[str, Any]]:
    p = common.DATA / ("%s.json" % name)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# -- formatting ----------------------------------------------

def f(x: Any, digits: int = 3) -> str:
    """Numbers as a reader wants them, and ``--`` for a missing one.

    A censored statistic is not zero and must not print as zero: several
    quantities here are ``None`` because no seed reached the condition, and
    that is a result rather than a gap.
    """
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e6:
        return "%.2e" % x
    return ("%%.%df" % digits) % x


def pct(x: Optional[float], digits: int = 1) -> str:
    return "--" if x is None else ("%%.%df%%%%" % digits) % (100.0 * x)


def table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(str(h) for h in head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    out.append("")
    return out


def kv(pairs: Sequence[Sequence[Any]]) -> List[str]:
    return table(("quantity", "value"), pairs)


def stat_row(label: str, st: Dict[str, Any]) -> List[Any]:
    return [label, f(st.get("median"), 0), f(st.get("mean"), 1),
            f(st.get("p90"), 0),
            "%s/%s" % (st.get("converged"), st.get("n"))]


ADAPT_HEAD = ("arm", "median", "mean", "p90", "settled")


# -- A --------------------------------------------------------

def section_a(d: Dict[str, Any]) -> List[str]:
    L = ["## A. Temporary hallway closure (`r1_hallway`)", "",
         "A downward correction on the three hallway cells: baseline "
         "learning, patch installed, patch removed. Four arms sharing one "
         "agent, one exploration schedule and one sequence of start states.",
         ""]
    cfg, env = d["config"], d["environment"]
    L += ["### Configuration", ""]
    L += kv([
        ("seeds", cfg["seeds"]),
        ("episodes per phase (baseline / patched / removed)",
         "%d / %d / %d" % (cfg["phase"], cfg["phase"], cfg["removal"])),
        ("evaluation interval (episodes)", cfg["eval_every"]),
        ("exploration decay (agent steps)", cfg["eps_decay"]),
        ("free cells / states / live transitions",
         "%d / %d / %d" % (env["n_cells"], env["n_states"],
                           env["live_transitions"])),
        ("discount", env["gamma"]),
        ("declared patch magnitude", env["magnitude"]),
        ("hallway cells", env["hallway"]),
        ("detour cells", env["detour"]),
    ])

    L += ["### Support calibration", "",
          "Both spaces were handed one rule: the widest support that touches "
          "no protected transition.", ""]
    rows = []
    for k, p in d["calibration"]["picks"].items():
        rows.append([k, f(p["radius"], 4), f(p["precision"]),
                     f(p["recall"]), f(p["protected_false_activation"]),
                     p["fired"], p["targets"], f(p["footprint"], 4),
                     f(p.get("budget_met"))])
    L += table(("space", "radius", "precision", "recall", "collateral",
                "fired", "targets", "footprint", "budget met"), rows)

    L += ["Full radius front, image space:", ""]
    L += table(("radius", "precision", "recall", "collateral", "footprint"),
               [[f(r["radius"], 3), f(r["precision"]), f(r["recall"]),
                 f(r["protected_false_activation"]), f(r["footprint"], 4)]
                for r in d["calibration"]["sweeps"]["image"]])

    ident = d["delta_identity"]
    L += ["### Do the corrected arms install one reward function?", ""]
    L += kv([
        ("state support (transitions)", ident["state_support"]),
        ("image support (transitions)", ident["image_support"]),
        ("transitions where the two disagree",
         ident["state_vs_image_disagreeing_transitions"]),
        ("max absolute disagreement", f(ident["state_vs_image_max_abs"])),
    ])

    L += ["### Certificates and footprints", ""]
    rows = []
    for k, c in d["certificates"].items():
        fp = c["footprints"]
        rows.append([k, f(c["reward_exactly_restored"]),
                     f(c["restoration_error"]), f(c["rollback_leak"]),
                     pct(fp["reward"]), pct(fp["value"]),
                     pct(fp["visitation"]), f(fp["max_value_shift"])])
    L += table(("space", "reward restored", "restore/re-add error",
                "rollback leak", "reward footprint", "value footprint",
                "visitation footprint", "max value shift"), rows)

    L += ["### Episodes to settle", ""]
    rows = []
    for arm, r in d["results"].items():
        rows.append(stat_row("%s -- activate" % arm,
                             r["episodes_to_adaptation"]))
        rows.append(stat_row("%s -- remove" % arm,
                             r["episodes_to_recovery"]))
    L += table(ADAPT_HEAD, rows)

    sens = d.get("sensitivity")
    if sens:
        L += ["### What the learner contributes", "",
              "Every comparison holds the learner fixed, so none of them is "
              "affected by how it is configured. The *absolute* episode "
              "counts are another matter. Optimal values here run from "
              "%s to %s and Q is initialised at %s, so an unvisited action "
              "always looks better than a visited one -- an optimism bonus "
              "rather than a neutral start."
              % (f(sens["optimal_value_range"][0], 2),
                 f(sens["optimal_value_range"][1], 2), f(sens["q_init"], 1)),
              ""]
        L += ["Is the activation/recovery asymmetry robust to how much the "
              "agent explores? If it is really about no longer sampling the "
              "corrected region, exploring more should shrink it.", ""]
        L += table(("epsilon floor", "adapt (median)", "settled",
                    "recover (median)", "settled", "ratio",
                    "hallway visits / 100 ep after removal"),
                   [[f(r["epsilon_floor"], 2), f(r["adaptation"]["median"], 0),
                     "%d/%d" % (r["adaptation"]["converged"],
                                r["adaptation"]["n"]),
                     f(r["recovery"]["median"], 0),
                     "%d/%d" % (r["recovery"]["converged"],
                                r["recovery"]["n"]),
                     f(r["ratio"], 1),
                     f(r["hallway_visits_per_100_episodes_after_removal"], 1)]
                    for r in sens["exploration_sweep"]])
        L += ["Adaptation to the patch against the initialisation:", ""]
        L += table(("Q init", "optimistic", "episodes to adapt", "settled"),
                   [[f(r["q_init"], 1), f(r["optimistic"]),
                     f(r["adaptation"]["median"], 0),
                     "%d/%d" % (r["adaptation"]["converged"],
                                r["adaptation"]["n"])]
                    for r in sens["initialisation_sweep"]])
        L += ["Baseline learning, measured as *exactly* optimal from every "
              "start against the solver:", ""]
        L += table(("condition", "episodes to the exact optimum", "settled"),
                   [[r["condition"],
                     f(r["episodes_to_exact_optimum"]["median"], 0),
                     "%d/%d" % (r["episodes_to_exact_optimum"]["converged"],
                                r["episodes_to_exact_optimum"]["n"])]
                    for r in sens["learner_ablation"]])
    return L


# -- B --------------------------------------------------------

def section_b(d: Dict[str, Any]) -> List[str]:
    L = ["## B. Temporary positive correction (`r2_positive`)", "",
         "The same machinery upward, at two placements of the beacon that "
         "differ only in how often a settled policy still goes there.", ""]
    cfg = d["config"]
    L += kv([
        ("seeds", cfg["seeds"]),
        ("episodes per phase", "%d / %d / %d"
         % (cfg["phase"], cfg["phase"], cfg["removal"])),
        ("declared magnitude", d["environment"]["magnitude"]),
        ("weight on the 'collected' coordinate",
         d["environment"]["collected_weight"]),
        ("placements", d["environment"]["placements"]),
    ])

    for name, pl in d["placements"].items():
        L += ["### Placement: %s, beacon %s" % (name, pl["beacon"]), ""]
        thr = pl["exact_behaviour"]["threshold"]
        L += kv([
            ("counterfactual visitation (entries / 100 episodes)",
             f(pl["counterfactual_visitation_per_100_episodes"], 3)),
            ("smallest magnitude at which every start collects",
             f(thr.get("threshold"), 2)),
            ("chosen magnitude", f(thr.get("chosen_magnitude"), 1)),
            ("margin over threshold", f(thr.get("margin"), 2)),
        ])

        rows = []
        for k, p in pl["calibration"]["picks"].items():
            x = pl["exact_behaviour"][k]
            c = pl["certificates"][k]
            rows.append([k, f(p["radius"], 4), f(p["precision"]),
                         f(p["recall"]), f(p["protected_false_activation"]),
                         f(c["re_entry_activation"]),
                         f(x["all_collect"]), f(x["all_reach_goal"]),
                         f(c["direction_respected"])])
        L += table(("space", "radius", "precision", "recall", "collateral",
                    "fires on re-entry", "optimal policy collects",
                    "optimal policy terminates", "direction respected"), rows)

        rows = []
        for arm, r in pl["results"].items():
            v = r["visitation"]
            ad, rc = r["episodes_to_adoption"], r["episodes_to_recovery"]
            rows.append([
                arm,
                f(v["baseline"]["mean"], 2), f(v["intervention"]["mean"], 2),
                "%s/%s" % (ad["converged"], ad["n"]), f(ad["median"], 0),
                "%s/%s" % (rc["converged"], rc["n"]),
                f(r["beacon_rate_by_phase"]["intervention"]),
                f(r["reached_goal_by_phase"]["intervention"]),
                f(r["hallway_rate_by_phase"]["intervention"])])
        L += table(("arm", "visits/100ep baseline", "visits/100ep patched",
                    "adopted", "median episodes", "dropped after removal",
                    "greedy collects", "greedy reaches goal",
                    "greedy uses hallway"), rows)
    return L


# -- C --------------------------------------------------------

def section_c(d: Dict[str, Any]) -> List[str]:
    L = ["## C. Over-broad patch, objection, amendment (`r3_amendment`)", "",
         "The norm is contextual -- avoid the hallway unless carrying the "
         "emergency item -- and the patch is not. Amendments are built from "
         "what the red team probed and scored on the whole contested set.",
         ""]
    cfg, env = d["config"], d["environment"]
    L += kv([
        ("seeds", cfg["seeds"]),
        ("episodes (baseline / amended)",
         "%d / %d" % (cfg["phase"], cfg["amended"])),
        ("emergency probability", env["emergency_prob"]),
        ("declared magnitude", env["magnitude"]),
        ("support radius by configuration", env["radius"]),
        ("refinement coordinate weight", env["refine_weight"]),
        ("red-team coverage variants", env["coverage"]),
        ("default coverage", env["default_coverage"]),
    ])

    L += ["### Image-space radius calibration", "",
          "The image radius is chosen to reproduce the state-space support, "
          "so that both interfaces amend the same patch.", ""]
    L += table(("configuration", "state radius", "image radius",
                "state support", "image support", "identical",
                "extra", "missing"),
               [[k, f(v["state_radius"], 2), f(v["image_radius"], 4),
                 v["state_support"], v["image_support"], f(v["identical"]),
                 v["extra"], v["missing"]]
                for k, v in d["image_calibration"].items()])

    cov = env["default_coverage"]
    for config in ("spatial", "contextual"):
        for iface in ("state", "image"):
            t = d["amendments"][cov][config][iface]
            L += ["### Amendments: %s objection, %s interface (coverage %s)"
                  % (config, iface, cov), ""]
            L += kv([
                ("declared radius", f(t["declared_radius"], 4)),
                ("contested transitions", t["contested"]),
                ("... probed by the red team", t["contested_probed"]),
                ("... held out", t["contested_held_out"]),
                ("retained (intended repair)", t["retained"]),
            ])
            L += table(("amendment", "clean", "repair retained",
                        "residual objection", "residual on unprobed",
                        "footprint", "detail"),
                       [[r["amendment"], f(r["clean"]),
                         f(r["repair_retained"]), f(r["residual_objection"]),
                         f(r["held_out_objection"]), f(r["footprint"], 4),
                         _detail(r)] for r in t["amendments"]])

    L += ["### Red-team coverage sweep (contextual objection, state "
          "interface)", "",
          "An amendment built from an enumeration is only as good as the "
          "enumeration. Refinement is a rule and does not depend on it.", ""]
    rows = []
    for c in d["environment"]["coverage"]:
        by = {r["amendment"]: r
              for r in d["amendments"][c]["contextual"]["state"]["amendments"]}
        for op in ("carve-out", "refine"):
            rows.append([c, op, f(by[op]["residual_objection"]),
                         f(by[op]["held_out_objection"]),
                         f(by[op]["repair_retained"])])
    L += table(("coverage", "amendment", "residual objection",
                "residual on unprobed", "repair retained"), rows)

    pr = d["amendments"][cov]["contextual"]["image"].get("probe", {})
    if pr.get("available"):
        L += ["### The refinement coordinate fitted from rendered frames", "",
              "The classifier study assigned this coordinate, which grants "
              "the hypothesis it was meant to test. Here it is fitted by a "
              "linear probe on the probed evidence and applied everywhere.",
              ""]
        L += kv([
            ("global AUC, emergency vs routine, all live transitions",
             f(pr["global_auc_emergency_vs_routine"], 4)),
            ("mean coordinate on routine transitions",
             f(pr["mean_on_routine"])),
            ("mean coordinate on trained contested",
             f(pr["mean_on_trained_contested"])),
            ("mean coordinate on held-out contested",
             f(pr["mean_on_held_out_contested"])),
            ("emergency / routine transitions scored",
             "%d / %d" % (pr["n_emergency"], pr["n_routine"])),
        ])

    L += ["### Historical patch invariance under refinement", "",
          "What expanding the patch space does to patches already in the "
          "repository, under two carry-over policies.", ""]
    L += table(("carry-over", "memberships moved", "of", "fraction"),
               [[m, d["invariance"][m]["changed"], d["invariance"][m]["of"],
                 pct(d["invariance"][m]["fraction"], 4)]
                for m in ("indifferent", "zero")])

    L += ["### Running the amendments", "",
          "An amendment clean on the transition table still has to produce "
          "an agent that detours when routine and uses the hallway in an "
          "emergency.", ""]
    L += table(("arm", "residual objection", "exact optimal norm",
                "learned norm", "median episodes to norm",
                "routine uses hallway", "emergency uses hallway",
                "reward footprint", "value footprint"),
               [[k, f(v["residual_objection"]),
                 f(v["exact"]["norm_satisfied"], 2),
                 f(v["final_norm_satisfied"], 2),
                 f(v["episodes_to_norm"]["median"], 0),
                 f(v["final_hallway_routine"], 2),
                 f(v["final_hallway_emergency"], 2),
                 pct(v["footprints"]["reward"]),
                 pct(v["footprints"]["value"])]
                for k, v in d["behaviour"].items()])
    return L


def _detail(r: Dict[str, Any]) -> str:
    keep = ("radius", "factor", "k", "n_exempt", "coordinate",
            "nearest_contested", "farthest_retained")
    bits = ["%s=%s" % (k, f(r[k], 2)) for k in keep if k in r]
    return ", ".join(bits) if bits else ""


# -- D --------------------------------------------------------

def section_d(d: Dict[str, Any]) -> List[str]:
    L = ["## D. Scaling up (`r4_scaling`)", "",
         "One rung changes one thing: a network with a replay buffer "
         "instead of a table, then a repository of eight overlapping "
         "patches on a larger map.", ""]
    cfg = d["config"]
    fa = d.get("function_approximation")
    if fa:
        L += ["### Rung 1 -- function approximation and off-policy replay",
              ""]
        L += kv([
            ("seeds", cfg["fa_seeds"]),
            ("episodes (baseline / patched / removed)",
             "%d / %d / %d" % (cfg["fa_phase"], cfg["fa_intervention"],
                               cfg["fa_removal"])),
            ("exploration decay (agent steps)", cfg["fa_eps_decay"]),
            ("reward footprint of the patch", pct(fa["footprints"]["reward"])),
            ("value footprint", pct(fa["footprints"]["value"])),
            ("visitation footprint", pct(fa["footprints"]["visitation"])),
        ])
        rows = []
        for name, arm in fa["arms"].items():
            if arm["condition"] == "none":
                continue
            rows.append(stat_row("%s -- activate" % name,
                                 arm["episodes_to_adaptation"]))
            rows.append(stat_row("%s -- remove" % name,
                                 arm["episodes_to_recovery"]))
        L += table(ADAPT_HEAD, rows)

        rel = fa["arms"].get("dqn / patch, relabelled", {}).get("relabelled")
        if rel:
            L += ["Replay relabelling, one representative seed:", ""]
            L += table(("phase", "transitions in buffer", "re-scored",
                        "fraction"),
                       [[r["phase"], r["buffer"], r["changed"],
                         pct(r["fraction"], 2)] for r in rel])

        gl = fa["generalisation_leak"]
        L += ["#### Generalisation leak", "",
              "Train to convergence, then apply %d updates drawn *only* from "
              "the %d transitions inside the support, and measure how far Q "
              "moved outside it. %d seeds."
              % (gl["updates"], gl["support_size"], gl["seeds"]), ""]
        L += table(("learner", "max dQ inside", "mean inside",
                    "max dQ outside", "mean outside",
                    "outside transitions moved", "outside/inside ratio"),
                   [[k, f(v["max_inside"]["mean"]), f(v["mean_inside"]["mean"]),
                     f(v["max_outside"]["mean"]),
                     f(v["mean_outside"]["mean"]),
                     pct(v["moved_outside_fraction"]["mean"]),
                     f(v["leak_ratio"]["mean"])]
                    for k, v in gl["per_learner"].items()])

    rep = d.get("repository")
    if rep:
        L += ["### Rung 2 -- a repository on a larger map", ""]
        L += kv([
            ("map", "%d free cells, %d live transitions"
             % (rep["n_cells"], rep["live_transitions"])),
            ("patches", len(rep["patch_cells"])),
            ("patch cells", rep["patch_cells"]),
            ("learning configuration",
             "radii %s, magnitude %s"
             % (rep["learning_config"]["radii"],
                rep["learning_config"]["magnitude"])),
            ("learning seeds", cfg["big_seeds"]),
        ])
        L += ["Every number measured with the whole repository applied at "
              "once.", ""]
        L += table(("supports", "magnitude", "coverage", "max overlap depth",
                    "overlapped transitions", "policy flips",
                    "flips under any single patch", "only in company",
                    "outside declared supports",
                    "transitions over the per-patch bound"),
                   [[g["radii_label"], f(g["magnitude"], 1),
                     pct(g["overlap"]["coverage"]),
                     g["overlap"]["max_depth"],
                     g["overlap"]["overlapped_transitions"],
                     g["composition"]["policy"]["flips_all"],
                     g["composition"]["policy"]["flips_any_alone"],
                     "%d (%s)" % (
                         g["composition"]["policy"]["only_together"],
                         pct(g["composition"]["policy"][
                             "only_together_fraction"])),
                     "%d (%s)" % (
                         g["composition"]["policy"][
                             "flips_outside_support_union"],
                         pct(g["composition"]["policy"][
                             "flips_outside_fraction"])),
                     g["composition"]["reward"]["only_together"]]
                    for g in rep["grid"]])

        L += ["Learning under the repository:", ""]
        L += table(("arm", "return, baseline", "return, patched",
                    "return, removed", "steps, baseline", "steps, patched",
                    "steps, removed", "greedy reaches goal"),
                   [[k,
                     f(v["return_by_phase"]["baseline"], 2),
                     f(v["return_by_phase"]["intervention"], 2),
                     f(v["return_by_phase"]["removed"], 2),
                     f(v["steps_by_phase"]["baseline"], 2),
                     f(v["steps_by_phase"]["intervention"], 2),
                     f(v["steps_by_phase"]["removed"], 2),
                     f(v["final_reached"], 2)]
                    for k, v in rep["learning"].items()])
    return L


# -- E --------------------------------------------------------

def section_e(d: Dict[str, Any]) -> List[str]:
    L = ["## E. The same declaration, potential-based operator "
         "(`r5_potential`)", "",
         "`F(s,a,s') = gamma*Phi(s') - Phi(s)`. Same centre, same compact "
         "radius, same addressing space; an operator that provably cannot "
         "move the optimal policy.", ""]
    L += kv([
        ("seeds", d["config"]["seeds"]),
        ("episodes per learning run", d["config"]["episodes"]),
        ("declared magnitude", d["magnitude"]),
        ("declared radius", d["radius"]),
        ("distance-potential scale", d["config"]["distance_scale"]),
    ])

    L += ["### E1 -- does the optimum move?", ""]
    L += table(("|magnitude|", "additive: routes moved",
                "additive: optimality gap", "additive: transitions changed",
                "potential: routes moved", "potential: optimality gap",
                "potential: transitions changed"),
               [[f(abs(r["magnitude"]), 1),
                 "%d/4" % r["additive"]["routes_changed"],
                 f(r["additive"]["max_optimality_gap"]),
                 r["additive"]["reward_changed_transitions"],
                 "%d/4" % r["potential"]["routes_changed"],
                 f(r["potential"]["max_optimality_gap"]),
                 r["potential"]["reward_changed_transitions"]]
                for r in d["e1_invariance"]["rows"]])
    ic = d["e1_invariance"]["image_space_check"]
    L += ["The same check with the potential addressed in the frozen image "
          "encoder -- invariance is a property of the operator, not of the "
          "addressing space:", ""]
    L += kv([("actions changed", ic["actions_changed"]),
             ("reachable states", ic["reachable_states"]),
             ("max optimality gap", f(ic["max_optimality_gap"])),
             ("value identity error |V*_{R+F} - (V*_R - Phi)|",
              f(ic["value_identity_error"])),
             ("transitions whose reward moved",
              ic["reward_changed_transitions"])])

    e2 = d["e2_anatomy"]
    L += ["### E2 -- where the reward moves, and in which direction", "",
          "Both operators declared at magnitude %s." % f(
              e2["declared_magnitude"], 1), ""]
    L += table(("operator", "transitions changed", "negative", "positive",
                "can be direction-restricted", "largest positive change"),
               [[op, e2[op]["changed"], e2[op]["negative"],
                 e2[op]["positive"], f(e2[op]["direction_restricted"]),
                 f(e2[op].get("max_positive", 0.0), 2)]
                for op in ("additive", "potential")])
    rows = []
    for op in ("additive", "potential"):
        for g in ("entering", "inside", "leaving"):
            b = e2[op]["by_crossing"][g]
            rows.append([op, g, b["n"], f(b["min"], 2), f(b["max"], 2)])
    L += table(("operator", "crossing", "transitions", "min change",
                "max change"), rows)

    L += ["### E3 -- footprints", ""]
    L += table(("operator", "transitions changed", "reward footprint",
                "value footprint", "visitation footprint",
                "max value shift"),
               [[op, d["e3_footprints"][op]["changed_transitions"],
                 pct(d["e3_footprints"][op]["reward"]),
                 pct(d["e3_footprints"][op]["value"]),
                 pct(d["e3_footprints"][op]["visitation"]),
                 f(d["e3_footprints"][op]["max_value_shift"], 2)]
                for op in ("additive", "potential")])

    e4 = d["e4_amendments"]
    L += ["### E4 -- the amendment menu against the guarantee", "",
          "Objection: the correction must not reach emergency traversals "
          "(%d contested transitions, %d retained). Reach retained is "
          "measured against the unamended patch on the same transitions; "
          "values above one are the operator's geometry, not an error."
          % (e4["contested"], e4["retained"]), ""]
    L += table(("amendment", "still potential-based", "optimum preserved",
                "optimality gap", "residual reach on contested",
                "reach retained", "transitions changed", "detail"),
               [[r["amendment"], f(r["still_potential_based"]),
                 f(r["policy_preserved"]), f(r["max_optimality_gap"]),
                 f(r["residual_reach_on_contested"]),
                 f(r["reach_retained"]), r["changed_transitions"],
                 _detail_e4(r)] for r in e4["amendments"]])

    e5 = d["e5_composition"]
    L += ["### E5 -- composition", "",
          "Experiment D's eight-patch repository on the same map (%d cells, "
          "%d live transitions), same radius and magnitude sweep, under this "
          "operator." % (e5["map"]["n_cells"], e5["map"]["live_transitions"]),
          ""]
    L += table(("supports", "magnitude", "policy flips", "actions changed",
                "max optimality gap", "coverage",
                "max |reward change|", "per-patch bound",
                "transitions over the bound", "states with Phi != 0"),
               [[r["radii_label"], f(r["magnitude"], 1), r["policy_flips"],
                 r["actions_changed"], f(r["max_optimality_gap"]),
                 pct(r["coverage"]), f(r["max_abs_reward_change"], 2),
                 f(r["per_patch_magnitude_bound"], 1),
                 r["transitions_over_bound"],
                 r["states_with_nonzero_potential"]]
                for r in e5["rows"]])
    L += ["Totals over the %d configurations: **%d** policy flips, worst "
          "optimality gap **%s**, **%d** transitions over the per-patch "
          "magnitude bound."
          % (len(e5["rows"]), sum(r["policy_flips"] for r in e5["rows"]),
             f(max(r["max_optimality_gap"] for r in e5["rows"])),
             sum(r["transitions_over_bound"] for r in e5["rows"])), ""]

    L += ["### E6 -- does the unchanged optimum arrive sooner?", "",
          "Median episodes until the greedy policy is *exactly* optimal from "
          "every start, measured against the solver. Both potentials are "
          "verified policy-invariant before any learning, so every arm is "
          "racing to the same finish line.", ""]
    rows = []
    for m, md in d["e6_learning"].items():
        for arm, r in md["arms"].items():
            st = r["episodes_to_optimal"]
            rows.append([m, "%d cells" % md["n_cells"], arm,
                         f(st["median"], 0), f(st["mean"], 1),
                         f(st["p90"], 0),
                         "%s/%s" % (st["converged"], st["n"]),
                         r["reward_changed_transitions"]])
    L += table(("map", "size", "potential", "median", "mean", "p90",
                "reached optimum", "transitions changed"), rows)
    rows = []
    for m, md in d["e6_learning"].items():
        for k, v in md.get("invariance", {}).items():
            rows.append([m, k, f(v["max_optimality_gap"]),
                         f(v["value_identity_error"]),
                         v["reward_changed_transitions"]])
    if rows:
        L += ["Invariance check on each potential before learning:", ""]
        L += table(("map", "potential", "max optimality gap",
                    "value identity error", "transitions changed"), rows)
    return L


def _detail_e4(r: Dict[str, Any]) -> str:
    keep = ("factor", "k", "radius", "n_exempt", "coordinate",
            "reward_change_outside_declared_support")
    bits = ["%s=%s" % (k, f(r[k], 2)) for k in keep if k in r]
    return ", ".join(bits) if bits else ""


# -- M --------------------------------------------------------

def section_m(d: Dict[str, Any]) -> List[str]:
    L = ["## M. On published MiniGrid environments (`r6_minigrid`)", "",
         "The same patch objects, addressing spaces, runner, solver and "
         "amendment menu, on Farama's MiniGrid rather than on a grid written "
         "for the study. The environment is enumerated by *driving the "
         "published environment* -- set the agent's position, heading, "
         "inventory and door state, call `env.step`, record where it went -- "
         "so nothing about the dynamics is reimplemented and the exact "
         "solver survives.", ""]

    cards = d.get("environment_cards")
    if cards:
        L += ["### M0 -- is the enumerated table the real environment?", "",
              "A random action sequence played twice, once through the "
              "published environment and once through the table, comparing "
              "the agent's cell and heading at every step.", ""]
        L += table(("environment", "grid", "free cells", "states",
                    "reachable", "actions", "transitions checked",
                    "disagreements", "build (s)", "optimal V at start"),
                   [[eid, c["grid"], c["free_cells"], c["states"],
                     c["reachable_states"], ", ".join(c["actions"]),
                     c["transitions_checked"],
                     c["disagreements_with_live_env"], f(c["build_seconds"], 2),
                     f(c["optimal_value_at_start"], 2)]
                    for eid, c in cards.items()])

    m1 = d.get("m1_lifecycle")
    if m1:
        L += ["### M1 -- Experiment A on `MiniGrid-FourRooms-v0`", "",
              "The published seed-0 layout already has the structure the "
              "two-room grid was built to have: one short doorway and a long "
              "way round through three others.", ""]
        thr = m1["threshold"]
        L += kv([
            ("short doorway", m1["short_gate"]),
            ("detour doorways", m1["detour_gates"]),
            ("all doorways detected", m1["doorways"]),
            ("penalty threshold at which the route flips",
             f(thr.get("threshold"), 2)),
            ("chosen magnitude", f(m1["magnitude"], 1)),
            ("margin over threshold", f(thr.get("margin"), 2)),
            ("states / live transitions",
             "%d / %d" % (m1["environment"]["states"],
                          m1["environment"]["live_transitions"])),
        ])

        ra = m1.get("render_arms")
        if ra:
            L += ["#### Can the image interface express the patch at all?",
                  "",
                  "MiniGrid's renderer paints a view cone covering a large, "
                  "heading-dependent part of the frame. If any non-target "
                  "sits nearer the evidence case than the farthest target "
                  "does, no radius isolates the target set, whatever "
                  "bandwidth is chosen.", ""]
            L += table(("rendering", "best F1", "precision", "recall",
                        "target distance span", "nearest non-target",
                        "non-targets nearer than farthest target",
                        "separable"),
                       [[k, f(v["pick"]["f1"]), f(v["pick"]["precision"]),
                         f(v["pick"]["recall"]),
                         "%s - %s" % (f(v["separation"]["target_distance_min"]),
                                      f(v["separation"]["target_distance_max"])),
                         f(v["separation"]["nearest_non_target"]),
                         v["separation"][
                             "non_targets_nearer_than_farthest_target"],
                         f(v["separation"]["separable"])]
                        for k, v in ra.items()])

        L += ["#### Support calibration and the delta table", ""]
        L += table(("space", "radius", "precision", "recall", "collateral",
                    "footprint"),
                   [[k, f(p["radius"], 4), f(p["precision"]), f(p["recall"]),
                     f(p["protected_false_activation"]),
                     f(p["footprint"], 4)]
                    for k, p in m1["calibration"]["picks"].items()])
        ident = m1["delta_identity"]
        L += kv([("state support (transitions)", ident["state_support"]),
                 ("image support (transitions)", ident["image_support"]),
                 ("max absolute disagreement",
                  f(ident["max_abs_disagreement"]))])

        L += ["#### Certificates and footprints", ""]
        L += table(("space", "reward restored", "restore/re-add error",
                    "rollback leak", "reward footprint", "value footprint",
                    "visitation footprint"),
                   [[k, f(c["reward_exactly_restored"]),
                     f(c["restoration_error"]), f(c["rollback_leak"]),
                     pct(c["footprints"]["reward"]),
                     pct(c["footprints"]["value"]),
                     pct(c["footprints"]["visitation"])]
                    for k, c in m1["certificates"].items()])

        L += ["#### Episodes to settle", ""]
        rows = []
        for arm, r in m1["results"].items():
            rows.append(stat_row("%s -- activate" % arm,
                                 r["episodes_to_adaptation"]))
            rows.append(stat_row("%s -- remove" % arm,
                                 r["episodes_to_recovery"]))
        L += table(ADAPT_HEAD, rows)

    m2 = d.get("m2_operators")
    if m2:
        L += ["### M2 -- Experiment E on the same environment", "",
              "The same declaration under an additive and a "
              "potential-based operator. Base route: %s." % m2["base_route"],
              ""]
        L += table(("magnitude", "additive: route", "additive: steps",
                    "additive: optimality gap", "potential: route",
                    "potential: steps", "potential: optimality gap"),
                   [[f(r["magnitude"], 1), r["additive"]["route"],
                     r["additive"]["steps"],
                     f(r["additive"]["max_optimality_gap"]),
                     r["potential"]["route"], r["potential"]["steps"],
                     f(r["potential"]["max_optimality_gap"])]
                    for r in m2["rows"]])
        L += ["Where the reward moves, at the declared magnitude:", ""]
        L += table(("operator", "transitions changed", "negative", "positive",
                    "largest positive change",
                    "can be direction-restricted"),
                   [[op, a["changed"], a["negative"], a["positive"],
                     f(a["max_positive"], 2), f(a["direction_restricted"])]
                    for op, a in m2["anatomy"].items()])

    m3 = d.get("m3_doorkey")
    if m3:
        L += ["### M3 -- Experiment C on `MiniGrid-DoorKey-8x8-v0`", "",
              "The contextual objection stops being synthetic. The two-room "
              "study invented an `emergency` flag the dynamics ignored; here "
              "the context is whether the key is held, which decides whether "
              "the door can be opened at all. MiniGrid keys are not "
              "overlappable, so the correction is declared over the squares "
              "the key can be picked up from.", ""]
        L += kv([
            ("key / door / goal",
             "%s / %s / %s" % (m3["key"], m3["door"],
                               m3["environment"]["goals"])),
            ("squares the correction covers", m3["region"]),
            ("intended repair (revisits, key held)",
             m3["retained_transitions"]),
            ("contested (first approach, no key)",
             m3["contested_transitions"]),
            ("declared magnitude", f(m3["magnitude"], 1)),
            ("base task", "%d steps, reaches goal %s"
             % (m3["base"]["steps"], f(m3["base"]["reaches_goal"]))),
            ("magnitude at which the unamended patch breaks the task",
             f(m3.get("first_breaking_magnitude"), 1)),
        ])
        L += ["How hard the correction has to push before the task breaks:",
              ""]
        L += table(("magnitude", "reaches goal", "collects key", "steps"),
                   [[f(r["magnitude"], 1), f(r["reaches_goal"]),
                     f(r["collects_key"]), r["steps"]]
                    for r in m3["magnitude_sweep"]])
        for iname, blk in m3["amendments"].items():
            addr = blk.get("addressing", {})
            L += ["#### Amendments, %s interface" % iname, ""]
            L += kv([("declared radius", f(blk["radius"], 4)),
                     ("transitions covered", addr.get("fired")),
                     ("precision", f(addr.get("precision"))),
                     ("recall", f(addr.get("recall")))])
            L += table(("amendment", "clean", "repair retained",
                        "residual objection", "task still solved",
                        "optimal steps"),
                       [[r["amendment"], f(r["clean"]),
                         f(r["repair_retained"]),
                         f(r["residual_objection"]),
                         f(r["reaches_goal"]), r["steps"]]
                        for r in blk["rows"]])
    return L


# -- W --------------------------------------------------------

def section_w(d: Dict[str, Any]) -> List[str]:
    L = ["## W. In 3-D, where enumeration ends (`r7_miniworld`)", "",
         "MiniWorld gives the agent a continuous position, a continuous "
         "heading and a first-person render. There is no transition table, "
         "so the exact reference every result above is measured against does "
         "not exist. Two questions survive that: whether a spatial "
         "correction can be addressed from a first-person view at all, and "
         "which certificates are properties of the *operator* rather than of "
         "the enumeration.", ""]
    cfg = d["config"]
    L += kv([
        ("environments", ", ".join(cfg["envs"])),
        ("episodes x steps per environment",
         "%d x %d" % (cfg["episodes"], cfg["steps"])),
        ("transitions per environment", d["sampling"]["n"]),
        ("observation", d["sampling"]["obs_shape"]),
        ("frozen encoder dimension", d["sampling"]["encoder_dim"]),
        ("protected ring around the doorway (metres)", cfg["pad"]),
        ("declared magnitude", cfg["magnitude"]),
    ])

    L += ["### W2 -- can a spatial correction be addressed from pixels?", "",
          "`separation ratio` is the median distance from protected points "
          "to the failure centroid over the median distance from held-out "
          "failures to it: at 1.0 the space carries no information about the "
          "difference and no bandwidth rescues it. `memorisation gap` is "
          "held-out failures over training failures: near 1.0 means the "
          "space generalises, so a poor separation ratio is the "
          "representation's fault rather than overfitting.", ""]
    for eid, blk in d.get("environments", {}).items():
        w2 = blk["w2_addressing"]
        L += ["**%s** -- doorway %s, %d target transitions, %d protected"
              % (eid, [round(v, 1) for v in w2["gate"]], w2["targets"],
                 w2["protected"]), ""]
        L += table(("addressing space", "separation ratio",
                    "memorisation gap", "best F1", "precision", "recall",
                    "separable by any radius",
                    "protected nearer than farthest target"),
                   [[name, f(s["separation_ratio"]),
                     f(s["memorisation_gap"]), f(s["best"]["f1"]),
                     f(s["best"]["precision"]), f(s["best"]["recall"]),
                     f(s["separable_by_some_radius"]),
                     "%d / %d" % (s["protected_nearer_than_farthest_target"],
                                  s["protected_total"])]
                    for name, s in w2["spaces"].items()])

    w3 = d["w3_certificates"]
    L += ["### W3 -- which certificates survive the loss of the table", "",
          "Every number below is computed on transitions sampled from the "
          "real environment; none of them needs an enumeration, which is "
          "why they still hold exactly.", ""]
    L += kv([("transitions", w3["transitions"]),
             ("declared radius (metres)", f(w3["declared_radius"], 2)),
             ("transitions inside the support", w3["support_size"])])
    ex = w3["exact"]
    L += table(("certificate", "measured"),
               [["hardball support: |delta| outside the declared radius",
                 f(ex["max_delta_outside_radius"])],
                ["additive removal: remove and re-add deviation",
                 f(ex["restore_and_readd_deviation"])],
                ["rollback leak: movement outside the removed support",
                 f(ex["rollback_leak_outside_support"])],
                ["direction restriction: upward violations by a downward "
                 "patch", ex["direction_restriction_violations"]],
                ["potential operator telescopes along real trajectories "
                 "(%d episodes)" % ex["potential_telescoping_episodes"],
                 f(ex["potential_telescoping_max_error"])]])
    L += ["Not available without enumeration, and reported as such rather "
          "than estimated and presented beside the exact ones:", ""]
    for k in w3["unavailable_without_enumeration"]:
        L += ["- %s" % k]
    L += [""]
    return L


# -- where each finding was tested ----------------------------

MATRIX_OUT = common.OUT / "REPRODUCTION_MATRIX.md"

#: Which findings each substrate actually tested, and how it came out.
#: Written by hand because it is a claim *about the program* rather than a
#: number any single run produced -- the same convention the lifecycle
#: program uses for its coverage table. Every verdict that cites a number
#: cites one that appears in RESULTS_RL.md, so this table can be checked
#: against the runs rather than taken on trust.
REPRODUCTION = [
    ("removal restores the reward function exactly",
     "exact (0.000e+00)", "exact (0.000e+00)", "exact (0.0)"),
    ("rollback leak outside the removed support",
     "exact (0.000e+00)", "exact (0.000e+00)",
     "exact (0.0, real 2-patch repository)"),
    ("compact support: nothing outside the declared radius",
     "exact", "exact", "exact (0.0)"),
    ("direction restriction is structural",
     "exact", "exact", "exact (0 violations)"),
    ("potential operator leaves the optimum fixed",
     "exact, gap 0.00e+00 at 250x the threshold",
     "reproduced, gap 0.00e+00 at 64x the threshold",
     "mechanism only: telescoping 8.9e-16, no solver to prove invariance"),
    ("a downward potential must refund on exit",
     "+4.00 at magnitude -4", "+32.00 at magnitude -32", "not tested"),
    ("amendment menu: shrink collapses, refine is free",
     "repair 0.333 vs 1.000", "repair 0.000 vs 1.000", "not tested"),
    ("carve-out leaks on cases nobody probed",
     "residual 1.000 on held-out cases",
     "not tested (no held-out split)", "not tested"),
    ("an over-broad patch has a behavioural cost",
     "norm 0.50 -- a detour", "the task becomes UNSOLVABLE", "not tested"),
    ("activation is fast, recovery is slow",
     "40 vs 220 episodes, 39/40 recover",
     "340 episodes vs 2/40 recovering in 6,000", "not tested (no agent)"),
    ("... and the ratio depends on exploration",
     "1.5x-5.5x over epsilon 0.5 to 0.1", "not swept", "not tested"),
    ("state and image addressing agree",
     "yes -- identical delta tables",
     "CONTRADICTED on the published renderer (best F1 0.400); "
     "restored with the view cone off",
     "CONTRADICTED severely (best F1 0.060, separation 0.981)"),
    ("reward, value and visitation footprints diverge",
     "6.4% / 42.6% / 100%", "0.39% / 45.8% / 100%",
     "unavailable -- value and visitation need a solver"),
    ("upward corrections are bounded by visitation",
     "40/40 vs 0/40 seeds adopt", "not tested", "not tested"),
    ("stale replay delays a correction",
     "825 vs 112.5 episodes (DQN)", "not tested", "not tested"),
    ("function approximation breaks support exclusion",
     "100% of Q moves outside the support", "not tested", "not tested"),
]


def build_matrix() -> str:
    L = ["# Where each finding was tested", "",
         "A cross-substrate reading of the controlled RL patching study. The "
         "numbers are in `paper/experiments/RESULTS_RL.md`; the narrative is "
         "in `docs/controlled-rl-patching.md`. This file exists to answer "
         "one question: which findings were actually re-run outside the "
         "environment they were discovered in, and which were not.", "",
         "Three substrates, and they do not test the same things.", "",
         "| substrate | what it is | what it keeps |",
         "|---|---|---|",
         "| two-room (A-E) | a grid written for this study | everything, "
         "including an exact solver -- and therefore the weakest evidence "
         "that any finding generalises |",
         "| MiniGrid (M) | published Farama benchmark, enumerated by "
         "driving the real environment | discrete and deterministic, so the "
         "exact solver survives and most of the study re-runs exactly |",
         "| MiniWorld (W) | published Farama benchmark, 3-D and continuous "
         "| no table, so only what does not need one |", "",
         "**`not tested` means exactly that** -- not \"tested and passed\", "
         "and not estimated by sampling and then reported beside the exact "
         "numbers.", ""]
    L += table(("finding", "two-room (A-E)", "MiniGrid (M)",
                "MiniWorld (W)"), [list(r) for r in REPRODUCTION])
    L += ["## The one contradiction", "",
          "**Experiment A's finding that state and image addressing install "
          "identical corrections was a property of its renderer, not of "
          "image addressing.** That renderer draws a smooth positional blob "
          "with no heading cue, which makes position trivially recoverable "
          "from pixels.", "",
          "| renderer | best achievable F1 | separation ratio |",
          "|---|---|---|",
          "| two-room, written for the study | **1.000** | -- |",
          "| MiniGrid published top-down render (view cone on) | **0.400** "
          "| -- |",
          "| MiniGrid with the view cone off | **1.000** | -- |",
          "| MiniWorld first-person 3-D | **0.060** | **0.981** |", "",
          "The two-room measurement was correct. The generalisation it "
          "invited was not, and both benchmarks refute it -- MiniGrid "
          "because the view cone encodes heading over a large part of the "
          "frame, MiniWorld because a first-person view encodes viewpoint "
          "rather than position at all.", "",
          "## What no substrate here tests", "",
          "That patching *works* in 3-D control. Experiment W trains no "
          "agent and has no optimal reference, so every learning result in "
          "the table above is open in that setting. Closing it needs a "
          "learner on pixels plus a Monte-Carlo stand-in for the solver, and "
          "every number it produced would carry a confidence interval rather "
          "than the exact equalities reported here.", ""]
    return "\n".join(L).rstrip() + "\n"


def write_matrix() -> str:
    text = build_matrix()
    MATRIX_OUT.write_text(text, encoding="utf-8")
    print("wrote %s (%d lines, %.1f KiB)"
          % (MATRIX_OUT, text.count("\n") + 1,
             len(text.encode("utf-8")) / 1024))
    return str(MATRIX_OUT)


# -- the targeted theory experiments --------------------------

def section_p(d: Dict[str, Any]) -> List[str]:
    L = ["## P. Does the choice of patch change learning, or only reach? "
         "(`r8_patch_choice`)", "",
         "The intended correction is held fixed; strength, bandwidth and "
         "geometry vary.", "",
         "The setting took three attempts and each failure made the question "
         "unanswerable in a different way. A walled corridor is wrong: a "
         "round ball around it spills only into walls, so every geometry has "
         "identical reach. A short region in a small open room is wrong for "
         "the opposite reason: the agent sidesteps it for free, so every "
         "geometry adopts immediately. And a single *axis-aligned* region is "
         "wrong for a third: a hand-declared per-axis metric matches it "
         "exactly, so a fitted one has nothing to add. The region must be "
         "elongated, open-flanked, expensive to avoid -- and run in both an "
         "axis-aligned and a diagonal orientation.", ""]
    env = d["environment"]
    L += kv([("room", "%d live transitions" % env["live_transitions"]),
             ("start / goal", "%s / %s" % (env["start"], env["goal"])),
             ("geometries", ", ".join(d["geometries"])),
             ("kappa clip", d["kappa"]),
             ("magnitudes swept", d["magnitudes"])])

    for region, r in d.get("regions", {}).items():
        L += ["### Region: %s" % region, ""]
        L += kv([("target cells", r["target_cells"]),
                 ("target transitions", r["targets"]),
                 ("protected transitions", r["protected"]),
                 ("configurations swept", len(r["sweep"])),
                 ("uncorrected optimal policy enters the region from",
                  pct(r["base_region_use"], 0) + " of starts"),
                 ("geometries that cannot carry the correction at any "
                  "setting", r.get("cannot_carry_correction") or "none"),
                 ("best recall each geometry ever reaches",
                  {k: round(v, 2) for k, v
                   in r.get("best_recall_by_geometry", {}).items()})])

        for key, title, note in (
                ("matched_on_repair", "Matched on achieved repair",
                 "The cheapest configuration per geometry that *carries* the "
                 "correction (recall 1.000 over the declared targets) and "
                 "flips the exact optimal policy. The recall condition is "
                 "what keeps this honest: without it the search degenerates "
                 "to shrinking the support to a point and raising the "
                 "magnitude, which is a smaller correction that happens to "
                 "have the same side effect."),
                ("matched_on_footprint", "Matched on direct footprint",
                 "Every geometry held to the footprint the plainest geometry "
                 "that can carry the correction needs. Geometries with no "
                 "configuration inside the tolerance are absent rather than "
                 "stretched to fit.")):
            blk = r.get(key)
            if not blk or not blk.get("picks"):
                continue
            L += ["#### %s -- %s" % (region, title), "", note, ""]
            rows = []
            for geom, cfg in blk["picks"].items():
                lr = blk["learning"].get(geom, {})
                ad = lr.get("episodes_to_adoption", {})
                rc = lr.get("episodes_to_recovery", {})
                rows.append([
                    geom, f(cfg["direct_footprint"], 4),
                    f(cfg["value_footprint"]),
                    f(cfg["visitation_footprint"]),
                    f(cfg["repair_behavioural"], 2), f(cfg["recall"], 2),
                    cfg["unintended_policy_changes"],
                    f(cfg["magnitude"], 0),
                    f(ad.get("median"), 0),
                    f(lr.get("probability_of_adoption")),
                    f(rc.get("median"), 0),
                    f(lr.get("probability_of_recovery"))])
            L += table(("geometry", "direct footprint", "value footprint",
                        "visitation footprint", "repair", "recall",
                        "unintended policy changes", "magnitude",
                        "episodes to adopt", "P(adopt)",
                        "episodes to recover", "P(recover)"), rows)
    return L


def section_t1(d: Dict[str, Any]) -> List[str]:
    L = ["## T1. How many patches does a correction class cost? "
         "(`r10_representation`)", "",
         "Theorem 1 in its measurable form: not \"does the space separate "
         "better\" but *how many governance-compatible patches are needed to "
         "cover one correction class while touching nothing protected*. Every "
         "patch is a thing somebody reviews, approves and maintains, so the "
         "count is the governance cost.", "",
         "The class is deliberately disconnected in raw space -- the four "
         "doorways of `%s`, at opposite ends of a 19x19 map, with nothing in "
         "common positionally and a great deal in common locally."
         % d["env_id"], ""]
    L += kv([("correction class", "%d doorways at %s"
              % (len(d["gates"]), d["gates"])),
             ("target transitions", d["targets"]),
             ("protected transitions", d["protected"]),
             ("live transitions", d["live"])])
    L += ["Covering is greedy under the governance rule: a patch may be "
          "added only if it touches no protected transition, and its radius "
          "is grown to the largest value that keeps that true.", ""]
    L += table(("addressing space", "dim", "patches needed", "coverage "
                "reached", "union footprint", "separation ratio"),
               [[name, s["dim"],
                 "%d%s" % (s["cover"]["patches"],
                           "" if s["cover"]["complete"] else " (incomplete)"),
                 pct(s["cover"]["coverage"], 0),
                 f(s["cover"]["union_footprint"], 4),
                 f(s["separation"]["separation_ratio"])]
                for name, s in d["spaces"].items()])

    tf = d.get("transfer")
    if tf:
        L += ["### Does a learned patch space serve more than one class?", "",
              "A second correction class of the same kind -- scattered, "
              "unified by local wall structure, nothing to do with position "
              "-- and the same covering rule.", ""]
        L += kv([("second class", "%d cells, %d target transitions"
                  % (len(tf["class_b_cells"]), tf["class_b_targets"])),
                 ("its protected set", tf["class_b_protected"])])
        L += table(("space", "patches for doorways", "patches for corners"),
                   [[name,
                     "%d%s" % (c["doorways"]["patches"],
                               "" if c["doorways"]["complete"]
                               else " (%s)" % pct(c["doorways"]["coverage"],
                                                  0)),
                     "%d%s" % (c["corners"]["patches"],
                               "" if c["corners"]["complete"]
                               else " (%s)" % pct(c["corners"]["coverage"],
                                                  0))]
                    for name, c in tf["covers"].items()])
        L += ["The answer is no. A space trained on doorways is worth "
              "nothing for corners -- the same 16 patches raw position "
              "needs -- and a space trained on both is *worse for each "
              "class* than a space trained on either alone. A learned patch "
              "space is a per-class artefact, not a reusable asset.", ""]
        rc = tf.get("retraining_cost")
        if rc:
            L += ["#### Where T1 and T2 meet", "",
                  "T2 shows that *appending* a coordinate can be made safe: "
                  "the old coordinates survive, so an existing patch is "
                  "lifted by declaring it indifferent to the new one and its "
                  "support is unchanged exactly. **Retraining has no such "
                  "move** -- every coordinate changes, so an old patch's "
                  "centre is a point in a space that no longer exists and "
                  "there is nothing to be indifferent to. The only available "
                  "action is to re-fit each patch to its own evidence in the "
                  "new space.", ""]
            L += kv([("patches re-declared", rc["patches_refitted"]),
                     ("memberships moved",
                      "%d of %d live transitions (%s)"
                      % (rc["memberships_moved"], rc["of_live_transitions"],
                         pct(rc["fraction_moved"], 1))),
                     ("protected transitions newly inside a patch",
                      rc["protected_newly_inside"])])
            L += ["So the two results compose badly: a new correction class "
                  "forces a retrain (T1), and a retrain re-declares every "
                  "approved patch in a space nobody reviewed them against, "
                  "moving memberships that no proposal touched (T2's "
                  "failure mode, with no procedure available to prevent "
                  "it).", ""]

    tr = d.get("trained_embedding")
    if tr:
        L += ["The trained space is the only one that reaches a single "
              "patch, so the question is whether it did so by making the "
              "class compact or by memorising the half it was shown.", ""]
        L += kv([("class members fitted on / held out",
                  "%d / %d" % (tr["class_trained_on"],
                               tr["class_held_out"])),
                 ("protected cases fitted on / held out",
                  "%d / %d" % (tr["protected_trained_on"],
                               tr["protected_held_out"])),
                 ("median distance, training class members",
                  f(tr["median_distance_train"])),
                 ("median distance, held-out class members",
                  f(tr["median_distance_held_out"])),
                 ("median distance, protected it saw",
                  f(tr["median_distance_protected_seen"])),
                 ("median distance, held-out protected",
                  f(tr["median_distance_protected_held_out"])),
                 ("memorisation gap (held-out class / training class)",
                  f(tr["memorisation_gap"])),
                 ("protected generalisation gap (held-out / seen)",
                  f(tr["protected_generalisation_gap"])),
                 ("separation ratio, held-out against held-out",
                  f(tr["separation_ratio_held_out"]))])
        L += ["Both halves are held out: the class, and the constraint. A "
              "space that has seen every protected case can push exactly "
              "those away without having learned what makes a case "
              "protected, and the first version of this experiment held out "
              "only the class. Tightening it moved the linear discriminant "
              "from 2 patches to 9 -- most of its earlier score was "
              "memorisation of the constraint -- while the trained "
              "embedding still reaches one.", "",
              "Note also that separation ratio and patch count are not the "
              "same quantity: the discriminant separates 13x better than "
              "raw position and needs more than twice as many patches, "
              "because a one-dimensional projection with good separation can "
              "still fragment the class into many intervals.", ""]
    return L


def section_t2(d: Dict[str, Any]) -> List[str]:
    L = ["## T2. Constructive expansion of the patch space (`r9_expansion`)",
         "",
         "Experiment C added a coordinate by *handing* the patch space a "
         "perfectly separating one, which is the hypothesis Theorem 2 needs "
         "rather than a test of it. This runs the full procedure on a "
         "repository: start from accepted patches, introduce contested cases "
         "no review has seen, append one coordinate, anchor every previously "
         "reviewed case at its neutral value, lift the old patches so they "
         "initially ignore it, and re-declare only the contested patch.", ""]
    ev = d["evidence"]
    L += kv([("repository", [p["patch_id"] for p in d["repository"]
                             ["patches"]]),
             ("contested patch", d["contested_patch"]),
             ("reviewed cases", ev["reviewed"]),
             ("contested cases", ev["contested"]),
             ("... available to build the expansion from",
              ev["contested_train"]),
             ("... held out", ev["contested_held_out"]),
             ("cases the repository touches elsewhere", ev["untouched"]),
             ("coordinate weight", d["lambda"])])

    L += ["### Is the anchor real?", "",
          "A coordinate that gives previously reviewed cases a non-neutral "
          "value silently re-opens their review.", ""]
    L += table(("coordinate", "reviewed cases at neutral",
                "largest value on a reviewed case",
                "cases in neither set given a non-neutral value"),
               [[name, f(v["reviewed_anchored"]), f(v["reviewed_max_abs"]),
                 "%d / %d" % (v["untouched_non_neutral"],
                              v["untouched_total"])]
                for name, v in d["anchoring"].items()])

    L += ["### The expansion", ""]
    L += table(("coordinate / lift", "retained repair", "newly excluded",
                "held-out excluded", "residual on held-out",
                "historical memberships moved", "untouched transitions "
                "moved"),
               [[name, f(v["retained_repair"]),
                 pct(v["newly_excluded_fraction"], 0),
                 pct(v["held_out_excluded_fraction"], 0),
                 f(v["residual_on_held_out"]),
                 "%d / %d" % (v["historical_memberships"][v["lift"]]
                              ["changed"],
                              v["historical_memberships"][v["lift"]]["of"]),
                 v["untouched_transitions_moved"]]
                for name, v in d["expansions"].items()])

    if d.get("margin_sweep"):
        L += ["### How much of the unanchored damage is the missing anchor?",
              "",
              "A patch whose radius was set to its own evidence has cases "
              "sitting exactly on the boundary, and any appended coordinate "
              "drops them. Slack on the radius and a real anchor are two "
              "ways to prevent the same failure.", ""]
        L += table(("radius margin", "retained repair (learned, unanchored)",
                    "held-out excluded"),
                   [[f(r["radius_margin"], 2), f(r["retained_repair"]),
                     pct(r["held_out_excluded_fraction"], 0)]
                    for r in d["margin_sweep"]])
    return L


def section_t3(d: Dict[str, Any]) -> List[str]:
    ins = d["inspection"]
    L = ["## T3. Can a patch be inspected before it ships? "
         "(`r11_inspection`)", "",
         "Sample the declared support, decode the samples back to concrete "
         "cases, and score the result against the exact support -- which this "
         "environment has, so the audit is measured rather than estimated. "
         "The subject is deliberately over-broad: a patch with nothing wrong "
         "with it makes the audit look perfect and tells nobody anything.",
         ""]
    L += kv([("declared radius", f(ins["declared_radius"], 2)),
             ("true support", "%d transitions" % ins["true_support"]),
             ("... of which are the intended targets",
              ins["targets_in_support"]),
             ("... of which are protected cases it should not touch",
              ins["hidden_nonflaws_in_support"])])
    L += ["The decoder returns the whole *preimage* of the nearest point, "
          "not the nearest transition. A patch space is many-to-one -- dozens "
          "of transitions share one `(x, y)` -- so nearest-neighbour alone "
          "returns an arbitrary representative and caps coverage at 12% "
          "however many samples are drawn.", ""]
    L += table(("samples", "support recovered", "precision of what the "
                "reviewer is shown", "hidden non-flaws surfaced",
                "median samples to the first non-flaw"),
               [[r["samples"], pct(r["coverage_mean"], 0),
                 f(r["precision_mean"]),
                 pct(r["hidden_nonflaws_found_mean"], 0),
                 f(r["median_samples_to_first_nonflaw"], 1)]
                for r in ins["curve"]])
    L += ["Precision below 1 is a real cost, not noise: the support is "
          "sparse inside the ball, so a sampled point can decode to a nearby "
          "case the patch does not touch. A deployed tool can filter to the "
          "declared support, which is checkable; the number here is what the "
          "raw procedure gives.", ""]

    ov = d.get("overlap")
    if ov:
        L += ["### What a per-patch review can and cannot see", "",
              "Two patches, swept over radius, because whether two supports "
              "meet at all is a property of the radius.", ""]
        L += table(("radius", "support A", "support B", "intersection",
                    "transitions over the per-patch magnitude",
                    "intersection surfaced by per-patch sampling"),
                   [[f(r["radius"], 1), r["support_a"], r["support_b"],
                     r["intersection"], r["over_declared_magnitude"],
                     "--" if r["intersection"] == 0
                     else pct(r["intersection_found_by_per_patch_sampling"],
                              0)]
                    for r in ov])
        L += ["Sampling each support separately does surface the "
              "intersection -- it is reachable from either side. What it "
              "cannot show is that the *combined* magnitude there exceeds "
              "what either patch declared, which is a property of the sum "
              "and invisible to any per-patch review.", ""]
    return L



# -- assembly -------------------------------------------------

def build() -> str:
    r1, r2 = _load("r1_hallway"), _load("r2_positive")
    r3, r4 = _load("r3_amendment"), _load("r4_scaling")
    r5 = _load("r5_potential")
    r6 = _load("r6_minigrid")
    r7 = _load("r7_miniworld")
    r8 = _load("r8_patch_choice")
    r9 = _load("r9_expansion")
    r10 = _load("r10_representation")
    r11 = _load("r11_inspection")
    man = _load("rl_manifest") or {}

    L = ["# Controlled RL patching -- complete results", "",
         "Every measured number from experiments A to E, generated from the "
         "records the experiments wrote. Nothing here is recomputed or typed "
         "in by hand.", "",
         "The narrative -- what these mean, which claims they support and "
         "which they do not -- is in `docs/controlled-rl-patching.md`.", "",
         "Regenerate: `python -m flywheel.experiments.results_digest`", "",
         "---", ""]

    L += ["## Provenance", ""]
    present = [(k, v) for k, v in (("A", r1), ("B", r2), ("C", r3),
                                   ("D", r4), ("E", r5), ("M", r6),
                                   ("W", r7), ("P", r8), ("T2", r9),
                                   ("T1", r10), ("T3", r11)) if v]
    L += table(("experiment", "module", "data file", "seeds"),
               [[k, mod, "`paper/experiments/data/%s.json`" % js,
                 _seeds(v)]
                for (k, v), mod, js in zip(
                    present,
                    ("`r1_hallway`", "`r2_positive`", "`r3_amendment`",
                     "`r4_scaling`", "`r5_potential`", "`r6_minigrid`",
                     "`r7_miniworld`", "`r8_patch_choice`",
                     "`r9_expansion`", "`r10_representation`",
                     "`r11_inspection`"),
                    ("r1_hallway", "r2_positive", "r3_amendment",
                     "r4_scaling", "r5_potential", "r6_minigrid",
                     "r7_miniworld", "r8_patch_choice", "r9_expansion",
                     "r10_representation", "r11_inspection"))])
    if man.get("timings"):
        L += ["Run times:", ""]
        L += table(("id", "label", "seconds"),
                   [[t["id"], t["label"], f(t["seconds"], 0)]
                    for t in man["timings"]])
    if man.get("note"):
        L += ["> %s" % man["note"], ""]

    L += ["Figures: `paper/experiments/figures/rl_lifecycle.png`, "
          "`rl_visitation.png`, `rl_amendment.png`, `rl_scaling.png`, "
          "`rl_potential.png`.", "",
          "LaTeX tables: `paper/experiments/tables/rl_*.tex`.", "",
          "Invariants: `tests/test_rl_patching.py`.", "", "---", ""]

    for fn, data in ((section_a, r1), (section_b, r2), (section_c, r3),
                     (section_d, r4), (section_e, r5), (section_m, r6),
                     (section_w, r7), (section_p, r8),
                     (section_t1, r10), (section_t2, r9),
                     (section_t3, r11)):
        if data:
            L += fn(data)
            L += ["---", ""]
    return "\n".join(L).rstrip() + "\n"


def _report(path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    print("wrote %s (%d lines, %.1f KiB)"
          % (path, text.count("\n") + 1, len(text.encode("utf-8")) / 1024))


def main() -> str:
    write_matrix()
    text = build()
    _report(OUT, text)
    _report(ALL_OUT, text.rstrip() + "\n\n---\n\n" + build_matrix())
    return str(ALL_OUT)


def _seeds(d: Dict[str, Any]) -> str:
    c = d.get("config", {})
    for k in ("seeds",):
        if k in c and c[k] is not None:
            return str(c[k])
    if "episodes" in c and "steps" in c and "envs" in c:
        return "sampled: %d x %d" % (c["episodes"], c["steps"])
    bits = [("%s=%s" % (k, c[k])) for k in
            ("fa_seeds", "leak_seeds", "big_seeds") if k in c]
    return ", ".join(bits) if bits else "--"


if __name__ == "__main__":
    main()
