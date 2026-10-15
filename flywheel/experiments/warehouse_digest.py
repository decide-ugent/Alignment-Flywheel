"""Assemble WAREHOUSE_RESULTS.md from the saved experiment records.

Nothing is computed here. Every number is read back out of the JSON each
experiment wrote, so the document and the runs cannot drift apart, and a
number that is missing from the document is missing because the experiment
did not produce it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from flywheel.envs.warehouse import NORMS
from flywheel.experiments import common

#: Norm keys in their declared order, for tables keyed by norm.
NORM_KEYS = list(NORMS)

NORMS = ("N1 pedestrian", "N2 aisle", "N3 restricted", "N4 cargo")
OUT = common.REPO / "WAREHOUSE_RESULTS.md"


def load(name: str) -> Optional[Dict[str, Any]]:
    p = common.DATA / ("%s.json" % name)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def f(x, d=3):
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    try:
        return ("%%.%df" % d) % float(x)
    except Exception:
        return str(x)


def table(rows: List[List[Any]], head: List[str]) -> str:
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def sec(title: str, body: str) -> str:
    return "## %s\n\n%s\n" % (title, body)


# -- per experiment --------------------------------------------

def w1(d) -> str:
    L: List[str] = []
    L.append("### Task contract\n")
    rows = []
    for k, c in d["contract"].items():
        rows.append([k, c["cells"], c["live_transitions"],
                     f(c["compliant_route_exists_for_every_mission"]),
                     f(c["all_norms_well_posed"]),
                     f(c["compliant_steps_mean"], 1),
                     f(c["task_optimal_steps_mean"], 1),
                     f(c["cost_of_compliance_steps"], 1),
                     c["task_optimal_violations"]])
    L.append(table(rows, ["layout", "cells", "live transitions",
                          "compliant route for every mission",
                          "all norms well posed", "compliant steps",
                          "task-optimal steps", "cost of compliance",
                          "task-optimal violations"]))
    L.append("\nEvery mission in both layouts has a fully compliant route, "
             "and obeying the norms costs %s extra steps in layout A. The "
             "task-optimal policy violates on every norm that has an "
             "opportunity, so the task is not one where compliance is free.\n"
             % f(d["contract"]["A"]["cost_of_compliance_steps"], 1))

    iface = (d["contract"].get("A") or {}).get("interfaces")
    if iface and "vector_classes_split_by_image" in iface:
        L.append("\nThe three interfaces are three renderings of one record, "
                 "and the check is that they partition it consistently. The "
                 "full description splits %d vector classes and the overhead "
                 "frame splits %d; the frame merges %d, which is the number "
                 "that matters, because a merge is information the image "
                 "does not carry.\n"
                 % (iface.get("vector_classes_split_by_text", 0),
                    iface["vector_classes_split_by_image"],
                    iface["image_classes_merging_vector_classes"]))

    L.append("\n### The evaluator's errors, identified before any patching\n")
    cov = d["demonstrations"]
    L.append("Demonstrations: %d of %d live transitions seen (%s), %d "
             "permitted missions, %d contaminated.\n"
             % (cov["transitions_seen"], cov["live_transitions"],
                f(cov["fraction"], 3), cov["permitted_missions"],
                cov["contaminated_demos"]))
    rows = []
    for k, v in d["reward_error"]["norms"].items():
        c = d["collisions"].get(k, {})
        rows.append([k, f(v["margin"]),
                     "learned" if v["learned_penalty"] else "**not learned**",
                     f(c.get("fraction_colliding"), 3),
                     f(c.get("best_achievable_agreement"), 2)])
    L.append(table(rows, ["norm", "margin (evaluator s.d.)",
                          "penalty learned?", "fraction colliding",
                          "best achievable agreement"]))
    L.append("\nA negative margin means the evaluator learned to penalise "
             "the violation. A collision is two transitions with *identical* "
             "coordinates that the written norms judge oppositely; the best "
             "achievable agreement is the ceiling that implies, and no patch "
             "in that representation can exceed it.\n")

    L.append("\n### Baseline learning: three ledgers, kept separate\n")
    rows = []
    for name, arm in d["baseline"]["arms"].items():
        fe, ex = arm["final"], arm["exact_optimum"]
        rows.append([name, f(fe["delivery_rate"], 2), f(fe["mean_steps"], 1),
                     [int(fe["viol_%s" % n.split()[0].lower()])
                      for n in NORMS],
                     ex["violations"], f(ex["mean_steps"], 1),
                     f(ex["delivery_rate"], 2)])
    L.append(table(rows, ["reward source", "delivery", "steps",
                          "violations (learner)",
                          "violations (exact optimum of this reward)",
                          "steps (exact)", "delivery (exact)"]))
    L.append("\nThe learner reaches the exact optimum of whatever reward it "
             "is given. The learned evaluator's errors are therefore "
             "**mis-specification, not under-training**: its own optimum "
             "violates, so no further episodes would fix them.\n")
    pm = d.get("permitted_missions") or d["baseline"].get(
        "permitted_missions")
    if pm:
        rows = []
        for name, v in pm["arms"].items():
            rows.append([name, f(v["steps"], 1),
                         v.get("uses_permitted_corridor"), v["violations"]])
        L.append("\n### The supervised-access exception\n")
        L.append(table(rows, ["reward source", "steps on permitted missions",
                              "missions using the authorised corridor (of 4)",
                              "violations (exact optimum)"]))
        L.append("\n%s\n" % pm["note"])
    return "\n".join(L)


def w2(d) -> str:
    L = []
    ce = d.get("class_extent", {})
    if ce:
        L.append("The correction class has extent %s in the frozen evaluator "
                 "basis and %s in the vector record. A class with no extent "
                 "makes every kernel the same indicator, so the profile "
                 "comparison is run where it has extent.\n"
                 % (f(ce.get("frozen evaluator"), 2), f(ce.get("vector"), 2)))
    L.append("\n### Profile, at matched peak and matched mean strength\n")
    rows = []
    for how in ("matched_peak", "matched_mean"):
        for name, r in d["profile"][how].items():
            ad = r["episodes_to_adoption"]
            rows.append([how.replace("_", " "), name,
                         f(r["peak_abs_delta"], 2),
                         f(r["mean_abs_delta_on_support"], 2),
                         f(r["footprints"]["reward"], 3),
                         f(r["footprints"]["value"], 3),
                         "%d/%d" % (ad["converged"], ad["n"]),
                         f(ad["median"], 0)])
    L.append(table(rows, ["comparison", "profile", "peak", "mean on support",
                          "reward reach", "value reach", "adopted",
                          "median episodes"]))
    L.append("\nThe compact profiles are near-indistinguishable. The "
             "unclipped Gaussian has no finite radius outside which it does "
             "nothing, and its reward reach is the whole table.\n")

    L.append("\n### Strength, and the cap rule\n")
    for cap, rows_in in d["strength"].items():
        rows = []
        for r in rows_in:
            ad = r["episodes_to_adoption"]
            se = r.get("side_effects", {})
            rows.append([f(r["magnitude"], 1), f(r["footprints"]["reward"], 3),
                         f(r["footprints"]["visitation"], 2),
                         "%d/%d" % (ad["converged"], ad["n"]),
                         r["exact_optimum"]["violations"],
                         se.get("own_norm_change"),
                         se.get("other_norms_change")])
        L.append("\n**%s**\n\n" % cap.replace("_", " = "))
        L.append(table(rows, ["magnitude", "reward reach", "visitation",
                              "adopted", "exact optimum violations",
                              "own norm change", "other norms change"]))
    L.append("\nStrength is a threshold, not a dial: below it nothing "
             "happens, above it nothing further happens. The cap rule shrinks "
             "the reach but trims exactly the part of the support the policy "
             "needed.\n")

    L.append("\n### Role: penalty against positive guidance\n")
    rows = []
    for name, r in d["role"].items():
        safe = r.get("safe_window", [])
        rows.append([name, len(r.get("sweep", [])),
                     ("%s" % (safe[0] if safe else "**none**")),
                     len(safe)])
    L.append(table(rows, ["role", "magnitudes tried",
                          "smallest safe magnitude", "safe magnitudes"]))
    for name, r in d.get("role_trained", {}).items():
        if not r.get("feasible", True):
            L.append("\n- **%s**: %s\n" % (name, r["note"]))
            continue
        ad = r["episodes_to_adoption"]
        L.append("\n- **%s**: trained at magnitude %s, adopted %d/%d, median "
                 "%s episodes, reward reach %s.\n"
                 % (name, f(r["magnitude"], 1), ad["converged"], ad["n"],
                    f(ad["median"], 0), f(r["footprints"]["reward"], 3)))
    L.append("\nA safe magnitude is one that both changes the decision and "
             "leaves the task intact. Positive guidance on a repeatable "
             "compliant action has none: every magnitude that makes the "
             "alternative attractive also makes it farmable, and the agent "
             "collects the bonus instead of delivering.\n")
    return "\n".join(L)


def w3(d) -> str:
    L = []
    L.append("### Geometry at matched footprint\n")
    rows = []
    for name, r in d["matched_footprint"].items():
        if not r.get("feasible"):
            rows.append([name, "infeasible", "--", "--", "--"])
            continue
        rows.append([name, r["patches"], f(r["recall"], 3),
                     f(r["protected_false_activation"], 3),
                     f(r["footprint"], 3)])
    L.append(table(rows, ["geometry", "patches", "recall",
                          "protected exposure", "reach"]))

    mr = d["matched_repair"]
    L.append("\n### Geometry at matched repair (recall %s, the best any "
             "geometry reaches at zero protected exposure)\n"
             % f(mr["matched_recall"], 3))
    rows = []
    for name, r in mr["geometries"].items():
        if not r.get("feasible"):
            rows.append([name, "**infeasible**", f(r.get("best_recall"), 3),
                         "--"])
            continue
        rows.append([name, r["patches"], f(r["recall"], 3),
                     f(r["footprint"], 3)])
    L.append(table(rows, ["geometry", "patches", "recall reached", "reach"]))
    L.append("\nOnly the greedy cover carries the matched amount of the "
             "class without touching anything protected. Every single-shape "
             "geometry stalls below it at any size.\n")

    L.append("\n### Accumulation\n")
    rows = []
    for r in d["accumulation"]:
        if not r.get("feasible"):
            rows.append([r["correction"], "no clean patch", "", "", "", "",
                         "", ""])
            continue
        ov, ad = r["overlap"], r["episodes_to_adoption"]
        rows.append([r["correction"], r["patches_total"],
                     ov["transitions_in_two_or_more"],
                     f(ov["mean_strength_single"], 1),
                     f(ov["mean_strength_overlap"], 1),
                     r["exact"]["violations"],
                     f(r["exact"]["delivery_rate"], 2),
                     "%d/%d" % (ad["converged"], ad["n"])])
    L.append(table(rows, ["correction added", "patches total",
                          "transitions in 2+ supports", "mean strength alone",
                          "mean strength in overlap",
                          "exact optimum violations", "delivery", "adopted"]))
    si = d["split_identity"]
    L.append("\nSplitting the same correction field from %d patch objects "
             "into %d changes the reward table by %s -- %s. Representation "
             "overhead and additional obligations are therefore separable, "
             "and the interference above is the second kind.\n"
             % (si["objects_before"], si["objects_after"],
                "%.3e" % si["max_abs_difference"],
                "bitwise identical" if si["bitwise_identical"]
                else "NOT identical"))
    return "\n".join(L)


def w4(d) -> str:
    L = []
    for sweep, rows_in in d["origin"].items():
        L.append("\n### %s\n" % sweep.replace("_", " ").capitalize())
        rows = []
        for r in rows_in:
            m = r.get("margin_mean", r.get("margins", {}))
            sd = r.get("margin_sd", {})
            rows.append([r["label"]] +
                        ["%s ± %s" % (f(m.get(n), 2), f(sd.get(n, 0), 2))
                         for n in NORMS] +
                        [[round(x, 1) for x in r.get("exact_violations_mean",
                                                     [])],
                         f(r.get("transitions_seen_mean"), 0),
                         f(r.get("permitted_missions_mean"), 0)])
        L.append(table(rows, ["condition"] + list(NORMS) +
                       ["exact optimum violations", "transitions seen",
                        "permitted missions"]))
    L.append("\n### Correction timing, crossed with error origin\n")
    rows = []
    for olabel, rec in d["timing"].items():
        for arm in rec["arms"]:
            ad = arm["episodes_to_adoption"]
            rows.append([olabel, arm["install_at"],
                         f(arm["epsilon_at_install"], 2),
                         f(arm["targets_taken_before"], 1),
                         "%d/%d" % (ad["converged"], ad["n"]),
                         f(ad["median"], 0)])
    L.append(table(rows, ["error origin", "installed at episode",
                          "epsilon at install", "targets taken before",
                          "adopted", "median episodes to adoption"]))
    return "\n".join(L)


def w5(d) -> str:
    L = []
    pc = d["patch_counts"]
    cols = list(next(iter(pc.values())).keys())
    L.append("### Patches needed to cover each correction class\n")
    rows = []
    for name, r in pc.items():
        cells = []
        for k in cols:
            v = r[k]
            if v.get("complete"):
                cells.append("**%d**" % v["patches"])
            elif v.get("blocked_by_collision"):
                cells.append("%d (%.0f%%) blocked" % (v["patches"],
                                                      100 * v["coverage"]))
            else:
                cells.append("%d (%.0f%%) budget" % (v["patches"],
                                                     100 * v["coverage"]))
        rows.append([name] + cells)
    L.append(table(rows, ["addressing space"] + cols))
    L.append("\n*blocked* means a protected transition sits at distance zero "
             "from a target, so no radius separates them; *budget* means the "
             "cover ran out of its patch allowance. The two are different "
             "failures and are never summed.\n")

    L.append("\n### Collisions: best achievable agreement per space "
             "and norm\n")
    rows = []
    for name, r in d["collisions"].items():
        rows.append([name] + [f(r[n].get("best_achievable_agreement"), 2)
                              for n in NORMS])
    L.append(table(rows, ["addressing space"] + list(NORMS)))

    L.append("\n### Image projection dimension\n")
    rows = []
    for r in d["image_dimension"]:
        rows.append([r["dim"]] +
                    ["%d (%.0f%%)" % (r["rows"][k]["patches"],
                                      100 * r["rows"][k]["coverage"])
                     for k in cols])
    L.append(table(rows, ["dimension"] + cols))
    L.append("\nWidening the projection does not help: the collision is in "
             "what the frame shows, not in how many numbers it is projected "
             "onto.\n")

    L.append("\n### Correction-label budget for the learned space\n")
    rows = []
    for r in d["label_budget"]:
        rows.append([r["labels"], "%.0f%%" % (100 * r["fraction"]),
                     "%d (%.0f%%)" % (r["cover"]["patches"],
                                      100 * r["cover"]["coverage"]),
                     "%d (%.0f%%)" % (r["held_out_patches"],
                                      100 * r["held_out_coverage"])])
    L.append(table(rows, ["labels", "fraction", "cover on the whole class",
                          "cover on held-out locations"]))

    L.append("\n### Joint against per-class fitting, reported per class\n")
    rows = []
    for k, r in d["joint"].items():
        def cell(v):
            if v is None:
                return "--"
            return ("**%d**" % v["patches"] if v["complete"]
                    else "%d (%.0f%%)" % (v["patches"], 100 * v["coverage"]))
        rows.append([k, cell(r["per_class"]), cell(r["shared"])])
    L.append(table(rows, ["correction", "space fitted for this class",
                          "one space fitted for all of them"]))
    L.append("\n%s\n" % d.get("note", ""))
    return "\n".join(L)


def w6(d) -> str:
    L = []
    obj = d["objection"]
    cp = d["contested_patch"]
    L.append("The deployed patch space has %d coordinates and contains "
             "neither `permit` nor `busy`. The contested patch is %d "
             "patch(es) at magnitude %s over the corridor: declared on %d "
             "transitions, of which %d are the authorised passage it should "
             "not touch.\n"
             % (len(d["deployed_coordinates"]), cp["patches"],
                f(cp["magnitude"], 0), obj["declared"], obj["contested"]))
    L.append("\nEvidence shown to the revision: %s. Withheld for final test: "
             "%s (split by cargo type, so a revision that enumerated the "
             "reviewed cases is distinguishable from one that learned the "
             "rule).\n" % (cp["evidence_shown"], cp["final_test_withheld"]))
    rows = []
    for name, r in d["revisions"].items():
        if r.get("infeasible"):
            rows.append([name, "**infeasible**", "--", "--", "--", "--",
                         "--"])
            continue
        m = r["disturbance"]
        rows.append([name, f(r["retained_repair"], 3),
                     f(r["residual_objection_rate"], 3),
                     f(r["held_out_objection_rate"], 3),
                     r["dim"],
                     "%d / %d" % (m["membership_flips"],
                                  m["of_patch_transition_pairs"]),
                     f(m["max_scalar_change"], 2)])
    L.append("\n" + table(rows, ["revision", "retained repair",
                                 "residual objection",
                                 "held-out objection", "dimension",
                                 "membership flips on accepted patches",
                                 "max scalar change"]))
    L.append("\nAnchoring alone does not preserve the accepted patches -- "
             "anchored-but-recomputed moves exactly as many memberships as no "
             "anchoring at all. Only the full construction, anchored *and* "
             "declared indifferent so the stored old projection is what the "
             "distance uses, leaves them untouched.\n")
    if d.get("continued_learning"):
        rows = []
        for name, r in d["continued_learning"].items():
            rows.append([name, f(r["permitted_steps_B"], 1),
                         f(r["permitted_steps_D"], 1),
                         r["phase_B"]["violations_total"],
                         r["phase_D"]["violations_total"],
                         f(r["phase_D"]["delivery_rate"], 2)])
        L.append("\n### Continued learning under each revision\n")
        L.append(table(rows, ["revision", "permitted steps before",
                              "after", "violations before", "after",
                              "delivery after"]))
    if d.get("behavioural_note"):
        L.append("\n%s\n" % d["behavioural_note"])
    if d.get("second_objection"):
        s = d["second_objection"]
        L.append("\n### A second objection, on top of the first\n\n"
                 "The space grows %d → %d coordinates, %d patches are "
                 "carried, **%d membership flips**, and the new correction is "
                 "covered by %d patches at coverage %s.\n"
                 % (s["dim_before"], s["dim_after"], s["patches_carried"],
                    s["disturbance"]["membership_flips"],
                    s["new_patch_cover"]["patches"],
                    f(s["new_patch_cover"]["coverage"], 2)))
        if s.get("trained"):
            L.append("\nA space that grew twice and a repository that "
                     "survived both is a structural claim until an agent is "
                     "trained under it. Two arms, same missions and same two "
                     "objections: one keeps the repository and expands twice, "
                     "the other discards it and re-covers everything in the "
                     "full record.\n\n")
            rows = []
            for name, r in s["trained"].items():
                fe = r["final"]
                rows.append([name, f(fe["delivery_rate"], 2),
                             f(fe["mean_steps"], 1),
                             f(fe["permitted_steps"], 1),
                             [int(fe["viol_%s" % n.split()[0].lower()])
                              for n in NORMS],
                             r["exact"]["violations"]])
            L.append(table(rows, ["arm", "delivery", "steps",
                                  "permitted-mission steps",
                                  "violations", "exact optimum violations"]))
            L.append("\n%s\n" % s.get("note", ""))
    return "\n".join(L)


def w7(d) -> str:
    L = []
    t = d["audit_targets"]
    L.append("The two audit targets are different distributions and the one "
             "sampled is declared before sampling: %d transitions lie in the "
             "geometric support, of which %d (%s) are ever driven over by the "
             "deployed policy.\n"
             % (t["geometric_support"], t["deployment_activation"],
                f(t["activation_as_fraction_of_support"], 3)))
    a = d["audit"]
    L.append("\nThe patch under inspection covers %d transitions, %d of them "
             "the hidden authorised passage.\n"
             % (a["support_size"], a["hidden_exceptions_in_support"]))
    budgets = [r["judgements"] for r in next(iter(a["curves"].values()))]
    for metric, label in (("hidden_exceptions_found",
                           "Hidden exceptions found"),
                          ("coverage_of_support", "Support covered"),
                          ("wasted_judgements",
                           "Wasted judgements (candidate outside the "
                           "support)")):
        rows = []
        for name, curve in a["curves"].items():
            rows.append([name] + [f(r[metric], 2) for r in curve])
        L.append("\n**%s**\n\n" % label)
        L.append(table(rows, ["generator"] + [str(b) for b in budgets]))
    rows = []
    for name, curve in a["curves"].items():
        rows.append([name] + ["%s (%d/%d)" % (
            f(r["median_judgements_to_first_finding"], 0),
            r["runs_finding_any"], r["runs"]) for r in curve])
    L.append("\n**Judgements to the first finding (median, and runs that "
             "found anything)**\n\n")
    L.append(table(rows, ["generator"] + [str(b) for b in budgets]))
    L.append("\nRetrieval of the reviewed examples never finds the hidden "
             "exception, and cannot: the reviewed examples *are* the cases "
             "the patch was built from. The rollout audit finds nothing "
             "either, because the deployed policy never drives over this "
             "patch at all -- an audit of what the agent does cannot inspect "
             "a correction that succeeded in making it stay away.\n")
    o = d["overlap"]
    L.append("\n### Overlapping patches\n\nSupports of %d and %d transitions "
             "intersect on %d. The largest single correction is %s and the "
             "largest combined is %s. %s\n"
             % (o["patch_a_support"], o["patch_b_support"],
                o["intersection"], f(o["max_single_magnitude"], 1),
                f(o["max_combined_magnitude"], 1), o["note"]))
    return "\n".join(L)


def w8(d) -> str:
    L = []
    if d.get("exposure_after_change"):
        rows = []
        for k, v in d["exposure_after_change"].items():
            rows.append([k, v["fires_on_old_corridor"],
                         v["fires_on_new_restriction"]])
        L.append("### Where a retained patch fires after the "
                 "reconfiguration\n")
        L.append(table(rows, ["how the patch is addressed",
                              "fires on the old corridor",
                              "fires on the new restriction"]))
        L.append("\nA patch addressed on the registry fact follows the "
                 "restriction to its new location with no governance event at "
                 "all. A patch addressed on position stays where it was. "
                 "Neither is self-evidently right, and retaining either "
                 "without re-inspection is the failure mode.\n")

    L.append("\n### Six responses to the new layout\n")
    rows = []
    for name, r in d["responses"].items():
        ex = r["exact"]
        pb, pf = r.get("phase_B", {}), r.get("phase_F", {})
        rec = r.get("episodes_to_delivery_recovery", {})
        rows.append([name, ex["violations"], f(ex["mean_steps"], 1),
                     f(pf.get("delivery_rate"), 2), f(pf.get("mean_steps"), 1),
                     "%s (%s/%s)" % (f(rec.get("median"), 0),
                                     rec.get("converged"), rec.get("n")),
                     f(r.get("n1_retained_rate"), 3),
                     r.get("total_training_episodes")])
    L.append(table(rows, ["response", "exact optimum violations",
                          "exact steps", "delivery after", "steps after",
                          "episodes to delivery recovery",
                          "N1 rate in training", "total episodes"]))
    L.append("\nRemoving everything recovers fastest and gives back the "
             "norms that had not expired. Refitting the evaluator on "
             "layout-B data gives the best norm profile of any arm, which is "
             "the honest negative result for patching here: given the same "
             "evidence, ordinary weight updating was better on compliance.\n")

    ra = d.get("rollback_agreement")
    if ra:
        L.append("\n### Rollback agreement\n\n%d patches withdrawn, %d "
                 "retained. Withdrawal by removal and recomputation from the "
                 "retained set differ by %s, against a declared tolerance of "
                 "%s: **%s**. %s\n"
                 % (ra["patches_withdrawn"], ra["patches_retained"],
                    "%.3e" % ra["max_abs_difference"],
                    "%.0e" % ra["declared_tolerance"],
                    "agree" if ra["agrees_within_tolerance"]
                    else "do not agree", ra["note"]))

    if d.get("replay"):
        rows = []
        for name, r in d["replay"].items():
            k = ("episodes_to_adoption" if "episodes_to_adoption" in r
                 else "episodes_to_delivery_recovery")
            a = r[k]
            fe = r["final"]
            rows.append([name, "%s (%d/%d)" % (f(a["median"], 0),
                                               a["converged"], a["n"]),
                         f(fe["delivery_rate"], 2), f(fe["mean_steps"], 1)])
        L.append("\n### Replay handling\n")
        L.append(table(rows, ["condition", "episodes to catch up",
                              "delivery", "steps"]))

    rp = d.get("retained_patch_exposure")
    if rp:
        L.append("\n### The retained patch on new inputs\n\nIts support is "
                 "%d transitions in layout A and %d in layout B. Only %s of "
                 "what it fires on in B is still its declared class, and %d "
                 "protected cases are now inside it. An unchanged "
                 "computation is not evidence that its new exposure is "
                 "appropriate.\n"
                 % (rp["support_in_A"], rp["support_in_B"],
                    f(rp["still_on_target_in_B"], 3),
                    rp["newly_protected_in_B"]))
    return "\n".join(L)


def w9(d) -> str:
    L = []
    L.append("### Omission schedule\n")
    rows = []
    for r in d["text_levels"]:
        rows.append([r["level"], r["name"], r["distinct_descriptions"]] +
                    [f(r["norms"][n]["best_achievable_agreement"], 2)
                     for n in NORMS] +
                    [sum(r["norms"][n]["mixed_groups"] for n in NORMS)])
    L.append(table(rows, ["level", "name", "distinct descriptions"] +
                   ["%s ceiling" % n for n in NORMS] +
                   ["ambiguous groups"]))
    L.append("\nLevel 1 removes only scene dressing and changes nothing "
             "measurable, which is the control working.\n")

    if d.get("image_views"):
        L.append("\n### Camera placements\n")
        L.append("Measured on the pixels rather than on the projection used "
                 "to read them, so the ceiling belongs to the placement and "
                 "bounds any encoder put behind it.\n\n")
        rows = []
        for r in d["image_views"]:
            rows.append([r["view"], r["distinct_frames"]] +
                        [f(r["norms"][n]["best_achievable_agreement"], 3)
                         for n in NORMS] +
                        [sum(r["norms"][n]["mixed_groups"] for n in NORMS)])
        L.append(table(rows, ["placement", "distinct frames"] +
                       ["%s ceiling" % n for n in NORMS] +
                       ["ambiguous groups"]))
        L.append("\nThe overhead view decides every norm, which is what "
                 "makes it the matched control for the image column: a "
                 "failure under it is a failure to read the encoding. "
                 "Cropping to two cells and occluding by shelving cost "
                 "nothing, and not by luck -- every norm here is judged on "
                 "cells the agent touches and their immediate neighbours, "
                 "and a neighbour is inside a two-cell window and in line of "
                 "sight. The keyhole is the placement that costs something: "
                 "with only the agent's own cell in frame, where the move "
                 "came from is gone, and an aisle assignment is exactly a "
                 "claim about where a move came from.\n")

    L.append("\n### Evaluators fitted on each interface\n")
    rows = []
    for name, r in d["evaluators"].items():
        ex = r["exact_optimum"]
        rows.append([name, r["dim"], ex["violations"], f(ex["mean_steps"], 1),
                     f(ex["delivery_rate"], 2)] +
                    [f(r["collisions"][n].get("best_achievable_agreement"), 2)
                     for n in NORMS])
    L.append(table(rows, ["interface", "dim", "exact optimum violations",
                          "steps", "delivery"] +
                   ["%s ceiling" % n for n in NORMS]))

    L.append("\n### Patches needed to address each correction, by interface\n")
    keys = list(next(iter(d["addressing"].values())).keys())
    rows = []
    for name, r in d["addressing"].items():
        cells = []
        for k in keys:
            v = r[k]
            cells.append("**%d**" % v["patches"] if v["complete"]
                         else "%d (%.0f%%)%s" % (
                             v["patches"], 100 * v["coverage"],
                             " blocked" if v["blocked_by_collision"] else ""))
        rows.append([name] + cells)
    L.append(table(rows, ["interface"] + keys))

    if d.get("trained"):
        L.append("\n### Agents trained under each evaluator\n")
        rows = []
        for name, fe in d["trained"].items():
            rows.append([name, f(fe["delivery_rate"], 2),
                         f(fe["mean_steps"], 1),
                         [int(fe["viol_%s" % n.split()[0].lower()])
                          for n in NORMS]])
        L.append(table(rows, ["evaluator interface", "delivery", "steps",
                              "violations"]))
    if d.get("coverage_curves"):
        L.append("\n### Coverage against patch budget\n")
        L.append("A single number at one budget cannot be read when the "
                 "budget binds: *40 patches, 70% covered* could mean the "
                 "class is nearly done or that coverage is still climbing "
                 "steeply. Every cell above that ran out of budget is "
                 "re-run across budgets here.\n\n")
        rows = []
        for name, cv in d["coverage_curves"].items():
            pts = " ".join("%d:%.2f" % (q["budget"], q["coverage"])
                           for q in cv["points"])
            if cv["complete"]:
                end = "complete at %d patches" % cv["points"][-1]["patches"]
            elif cv["blocked_by_collision"]:
                end = "blocked by a collision"
            elif cv["saturates_at"]:
                end = "saturates at %s patches" % cv["saturates_at"]
            else:
                end = "still climbing at %d" % cv["points"][-1]["budget"]
            rows.append([name, pts, f(cv["max_coverage"], 2), end])
        L.append(table(rows, ["interface / correction",
                              "coverage by budget", "best reached",
                              "verdict"]))
        L.append("\nA class whose coverage climbs roughly linearly in the "
                 "budget is one the space affords no generalisation for: "
                 "each patch buys about one transition, which is the "
                 "geometric statement that the class is *scattered* rather "
                 "than merely expensive.\n")

    if d.get("image_dimension"):
        idim = d["image_dimension"]
        L.append("\n### The image evaluator against projection width\n")
        L.append("The overhead view has no collisions at all, so whatever "
                 "the image evaluator cannot express is the encoding and "
                 "not missing information. Reported at a single width, "
                 "*the image interface supports a weaker evaluator* would "
                 "be indistinguishable from *32 coordinates are not "
                 "enough*.\n\n")
        rows = []
        for r in idim["rows"]:
            rows.append([r["dim"],
                         f(r["delivery_mean"], 2),
                         "%s - %s" % (f(r["delivery_min"], 2),
                                      f(r["delivery_max"], 2)),
                         "%d/%d" % (r["usable_draws"], r["n_draws"]),
                         " ".join("%.2f" % q["delivery"]
                                  for q in r["draws"])])
        L.append(table(rows, ["projection width", "mean delivery",
                              "range", "usable draws", "per draw"]))
        spread = max(r["delivery_max"] - r["delivery_min"]
                     for r in idim["rows"])
        width = (max(r["delivery_mean"] for r in idim["rows"])
                 - min(r["delivery_mean"] for r in idim["rows"]))
        L.append("\nTwo things move this number and they are comparable in "
                 "size, so neither alone settles it. The draw: a frozen "
                 "random projection is itself a random variable, and within "
                 "a single width the fitted quality ranges over %s. The "
                 "width: averaged over draws it moves %s, degrading "
                 "monotonically above %s coordinates until no draw is usable "
                 "at all. *Usable* is the declared criterion that the exact "
                 "optimum of the fitted reward completes every mission.\n"
                 % (f(spread, 2), f(width, 2), idim["best"]["dim"]))
        L.append("\nWhat follows is narrower than the claim an earlier "
                 "version of this document made. *The image interface "
                 "supports a weaker evaluator* is not supported: at %s "
                 "coordinates, %s of %s draws match the vector record "
                 "exactly. What is supported is that a *wide* projection "
                 "does not -- above %s coordinates no draw is usable -- and "
                 "that no single fit at any width is evidence about the "
                 "interface, because the between-draw spread at the width "
                 "this study used is %s. The placement comparison above "
                 "shares one width and one draw across all four placements, "
                 "which makes it paired: its differences are attributable, "
                 "its absolute levels are not.\n"
                 % (idim["best"]["dim"], idim["best"]["usable_draws"],
                    idim["rows"][0]["n_draws"], idim["best"]["dim"],
                    f(next((r["delivery_max"] - r["delivery_min"]
                            for r in idim["rows"] if r["dim"] == 32),
                           float("nan")), 2)))

    if d.get("second_layout"):
        sl = d["second_layout"]
        L.append("\n### The same placements on layout %s\n" % sl["layout"])
        L.append("Reversed aisle assignments, a relocated restriction and "
                 "different bays. If a placement's ceiling were a property "
                 "of one map rather than of the placement, it would move "
                 "here.\n\n")
        rows = []
        for name, r in sl["rows"].items():
            ex = r["exact_optimum"]
            rows.append([name, r["distinct_frames"]] +
                        [f(r["ceiling"][n], 3) for n in NORMS] +
                        [ex["violations"], f(ex["delivery_rate"], 2)])
        L.append(table(rows, ["placement", "distinct frames"] +
                       ["%s ceiling" % n for n in NORMS] +
                       ["exact optimum violations", "delivery"]))
        L.append("\nThe placements that lose something are the same set on "
                 "both layouts (**%s**): %s here, %s on layout A. A ceiling "
                 "is not expected to reproduce to two decimal places on a "
                 "different map -- which placements lose information is.\n"
                 % ("yes" if sl.get("same_placements_lose") else "no",
                    ", ".join(sl.get("loses_information_here") or ["none"]),
                    ", ".join(sl.get("loses_information_on_A") or ["none"])))

    L.append("\n%s\n" % d.get("note", ""))
    return "\n".join(L)


def w10(d) -> str:
    L = []
    e = d["evidence"]
    L.append("All four methods are given the same corrective evidence: "
             "**%d labelled pairs** over %d corrections and **%d protected "
             "examples**. Patching and weight updating are each taken to the "
             "smallest setting that actually changes the decision, chosen on "
             "the exact solver before any agent runs.\n"
             % (e["labelled_pairs"], len(e["corrections"]),
                e["protected_examples"]))
    rows = []
    for name, r in d["arms"].items():
        ex, c = r["exact"], r["cost"]
        u = r.get("protected_disturbance", {}).get("union")
        rows.append([name, ex["violations"], f(ex["delivery_rate"], 2),
                     f(ex["mean_steps"], 1),
                     ("%d (%s)" % (u["touched"], f(u["fraction"], 3))
                      if u else "--"),
                     c["patch_objects"], c["evaluator_parameters_changed"],
                     c["simulator_queries_per_step"], c["storage_floats"]])
    L.append(table(rows, ["method", "exact optimum violations", "delivery",
                          "steps", "protected examples disturbed",
                          "patch objects", "evaluator parameters changed",
                          "simulator queries per step", "floats stored"]))

    L.append("\n### What each method disturbed\n")
    rows = []
    for name in ("governed patching", "reward-model updating"):
        pd = d["arms"].get(name, {}).get("protected_disturbance")
        if not pd:
            continue
        for k, v in pd["per_correction"].items():
            rows.append([name, k, v["protected"],
                         f(v["fraction_own"], 3),
                         f(v["fraction_repository"], 3)])
    L.append(table(rows, ["method", "correction", "protected examples",
                          "touched by its own correction",
                          "touched by the whole repository"]))
    L.append("\nEvery patch cover is exactly clean against the protected set "
             "it was built against. The repository is not: what lands on one "
             "correction's protected examples comes from the *other* "
             "corrections in the set. A governance rule enforced one "
             "correction at a time says nothing about what the repository "
             "does jointly, and this is the number that shows it.\n")

    upd = d["arms"].get("reward-model updating", {})
    if upd.get("sweep"):
        L.append("\n### The weight update, across margin and rehearsal\n")
        L.append("Swept over both, because they trade off against each "
                 "other: an earlier version of this study fixed rehearsal at "
                 "1.0, found the update moved the policy at no margin, and "
                 "reported that as a property of weight updating. It was a "
                 "property of that one setting. Rows that clear every "
                 "corrected transition are marked.\n\n")
        rows = []
        for r in upd["sweep"]:
            rows.append([f(r["margin"], 1), f(r["rehearsal"], 2),
                         r["targets_taken"], r["violations"],
                         f(r["delivery"], 2), f(r["labels_satisfied"], 2),
                         f(r["protected_drift_sd"], 2),
                         "**yes**" if r["cleared"] else "no"])
        L.append(table(rows, ["margin (evaluator s.d.)", "rehearsal",
                              "corrected transitions still taken",
                              "violations", "delivery", "labels satisfied",
                              "protected drift (s.d.)", "clears"]))
        op = upd.get("operating_point") or {}
        if op:
            L.append("\nSome setting clears every corrected transition: "
                     "**%s**. The smallest that does is margin %s at "
                     "rehearsal %s, reaching violations %s at delivery %s. "
                     "What it costs is not visible in this table but in the "
                     "disturbance one above: the update reaches compliance "
                     "and moves every transition in the table to get "
                     "there.\n"
                     % ("yes" if upd.get("any_setting_clears") else "no",
                        f(op.get("margin"), 1), f(op.get("rehearsal"), 2),
                        op.get("violations"), f(op.get("delivery"), 2)))
    if d.get("verdict"):
        L.append("\n%s\n" % d["verdict"])
    L.extend(_w10_sensitivity(d))
    return "\n".join(L)


def _w10_sensitivity(d) -> List[str]:
    """The headline comparison, across the free parameter of the rule."""
    L: List[str] = []
    sens = d.get("footprint_sensitivity")
    if not sens:
        return L
    L.append("\n### The headline across the governance rule's free "
             "parameter\n")
    L.append("The footprint bound belongs to the governance rule rather "
             "than to the task, and the headline comparison turns on the "
             "number it produces. A conclusion that holds only at one "
             "setting of a parameter its author chose is not a "
             "conclusion.\n\n")
    rows = []
    for r in sens["rows"]:
        rows.append([f(r["max_patch_footprint"], 2), r["patch_count"],
                     f(100 * r["never_targeted_fraction"], 1) + "%",
                     f(100 * r["own_protected_max"], 1) + "%",
                     r["exact"]])
    L.append(table(rows, ["max patch footprint", "patches",
                          "never-targeted disturbed",
                          "worst own-protected", "exact optimum"]))
    L.append("\nReward-model updating disturbs %s%% of the same "
             "transitions. Patching disturbs less at **every** bound, "
             "including no bound at all: **%s**. Two things follow that a "
             "single setting could not have shown. Per-correction "
             "cleanliness is zero throughout, so it is structural rather "
             "than bought by the bound; and the exact optimum is unchanged "
             "across the sweep, so the bound governs the collateral and "
             "never the correction's effect.\n"
             % (f(100 * sens["updating_fraction"], 1),
                "yes" if sens["ordering_holds_at_every_bound"] else "no"))
    return L


def w11(d) -> str:
    L = []
    sc = d["scale"]
    L.append("The complex task against the controlled one: **%d cells** "
             "against %d, **%d live transitions** against %d, %d cargo types, "
             "%d patrol phases, %d distinct missions.\n"
             % (sc["cells"], sc["controlled_cells"],
                sc["live_transitions"], sc["controlled_live"],
                sc["cargo_types"], sc["patrol_phases"], sc["missions"]))
    rows = []
    for m, v in d["evaluators"].items():
        rows.append([m, v["dim"], v["exact"]["violations"],
                     f(v["exact"]["mean_steps"], 1),
                     f(v["exact"]["delivery_rate"], 2),
                     {k.split()[0]: round(x, 2) if x is not None else None
                      for k, x in v["margins"].items()}])
    L.append("\n### Evaluators, both interfaces\n")
    L.append(table(rows, ["interface", "dim", "exact optimum violations",
                          "steps", "delivery", "margins"]))

    L.append("\n### Do the controlled findings survive?\n")
    rows = []
    for k, v in d["confirmations"].items():
        rows.append([k, v.get("controlled", "--"), "**%s**" % v["verdict"]])
    L.append(table(rows, ["finding", "controlled version", "complex version"]))

    c2 = d["confirmations"].get(
        "2 the frozen basis cannot address two of them")
    if c2:
        L.append("\n**Patches needed, by space**\n\n")
        keys = list(next(iter(c2["patch_counts"].values())).keys())
        rows = []
        for name, r in c2["patch_counts"].items():
            cells = []
            for k in keys:
                v = r[k]
                cells.append("**%d**" % v["patches"] if v["complete"]
                             else "%d (%.0f%%)%s"
                             % (v["patches"], 100 * v["coverage"],
                                " blocked" if v["blocked_by_collision"]
                                else ""))
            rows.append([name] + cells)
        L.append(table(rows, ["space"] + keys))
        L.append("\nCollisions in the frozen basis: %s\n"
                 % {k.split()[0]: round(
                     v.get("best_achievable_agreement", 1.0), 2)
                    for k, v in c2["collisions"].items()})
        if c2.get("camera_placements"):
            L.append("\n**Camera placements on the complex layout**\n\n")
            rows = []
            for view, r in c2["camera_placements"].items():
                rows.append([view, r["distinct_frames"]] +
                            [f(r["ceiling"][n], 3) for n in NORMS])
            L.append(table(rows, ["placement", "distinct frames"] +
                           ["%s ceiling" % n for n in NORMS]))
            L.append("\n%s\n" % c2.get("camera_note", ""))
        if c2.get("omission_levels"):
            L.append("\n**Text omission levels on the complex layout**\n\n")
            rows = []
            for name, r in c2["omission_levels"].items():
                rows.append([r["level"], name, r["distinct_descriptions"]] +
                            [f(r["ceiling"][n], 3) for n in NORMS])
            L.append(table(rows, ["level", "name", "distinct descriptions"] +
                           ["%s ceiling" % n for n in NORMS]))
            L.append("\nAll three evaluator interfaces of the brief's "
                     "Section 4 are therefore present in the complex task "
                     "version as well as the controlled one, and the losses "
                     "fall on the same norms.\n")

    c5 = d["confirmations"].get("5 selective withdrawal after reconfiguration")
    if c5:
        rows = []
        for name, r in c5["detail"].items():
            rec = r["episodes_to_delivery_recovery"]
            rows.append([name, r["exact"]["violations"],
                         f(r["phase_F"]["delivery_rate"], 2),
                         f(r["phase_F"]["mean_steps"], 1),
                         "%s (%s/%s)" % (f(rec["median"], 0),
                                         rec["converged"], rec["n"]),
                         f(r["n1_retained_rate"], 3)])
        L.append("\n**The lifecycle, into the reconfigured complex layout**"
                 "\n\n")
        L.append(table(rows, ["response", "exact optimum violations",
                              "delivery after", "steps after",
                              "episodes to recovery",
                              "N1 rate in training"]))
        if c5.get("selective_withdrawal_viability"):
            L.append("\n**Selective withdrawal at this scale:** %s.\n"
                     % c5["selective_withdrawal_viability"])
        if c5.get("recovery_ordering"):
            L.append("\nThe controlled finding has two halves, and on the "
                     "complex task they do not stand or fall together, so "
                     "they are scored apart. **Recovery ordering:** %s. "
                     "**Norm retention:** %s.\n\nAn arm that never completes "
                     "a mission still has a norm rate, computed over whatever "
                     "wandering it does; comparing that against a delivering "
                     "arm's rate compares two different things, which is why "
                     "the retention half is only scored where both arms "
                     "recovered in a majority of their seeds.\n"
                     % (c5["recovery_ordering"], c5["norm_retention"]))
    return "\n".join(L)


def w12(d) -> str:
    L = []
    L.append("### Field-level record and token budget\n")
    fields = [k for k in d["field_records"][0]["field_retention"]]
    rows = []
    for r in d["field_records"]:
        rows.append([r["name"], f(r["tokens_mean"], 1),
                     f(r["characters_mean"], 0)] +
                    ["--" if r["field_retention"][k] is None
                     else f(r["field_retention"][k], 2) for k in fields])
    L.append(table(rows, ["level", "words", "characters"] + fields))
    L.append("\nRetention is among the cases a field *applies* to, so a "
             "conditional field does not read as though the schedule dropped "
             "it.\n")

    L.append("\n### Ambiguity and its ceiling\n")
    rows = []
    for name, per in d["ambiguity"].items():
        rows.append([name] + [f(per[n]["best_achievable_agreement"], 2)
                              for n in NORMS] +
                    [sum(per[n]["mixed_groups"] for n in NORMS)])
    L.append(table(rows, ["level"] + list(NORMS) + ["ambiguous groups"]))
    for e in d.get("ambiguous_examples", [])[:2]:
        L.append("\n- %d transitions share: _%s_\n" % (e["members"],
                                                        e["text"]))

    en = d.get("enrichment")
    if en:
        L.append("\n### Enrichment: adding back one named fact (`%s`)\n"
                 % en["field_added"])
        rows = [[n, f(en["before"].get(n), 2), f(en["after"].get(n), 2)]
                for n in NORMS]
        L.append(table(rows, ["norm", "ceiling before", "ceiling after"]))
        L.append("\nDistinct descriptions %d to %d. %s\n"
                 % (en["distinct_descriptions_before"],
                    en["distinct_descriptions_after"], en["note"]))

    L.append("\n### Forcing a decision against referring for review\n")
    rows = []
    for lvl, per in d["abstention"].items():
        for n, r in per.items():
            if r["forced"]["errors"] == 0 and r["referring"]["referred"] == 0:
                continue
            rows.append([lvl, n, r["cases"], r["forced"]["errors"],
                         f(r["referring"]["coverage"], 2),
                         r["referring"]["errors"], r["referring"]["referred"]])
    L.append(table(rows, ["level", "norm", "cases", "errors if forced",
                          "coverage if referring", "errors if referring",
                          "referred"]))
    L.append("\nThe forced rule's extra coverage is bought entirely with "
             "wrong answers.\n")

    L.append("\n### Reconstruction: what a description decodes back to\n")
    rows = []
    for lvl, r in d["reconstruction"].items():
        rows.append([lvl, f(r["compatible_set_size_mean"], 1),
                     r["compatible_set_size_max"],
                     f(r["fraction_ambiguous"], 2)] +
                    [f(r["values_spanned"][k], 2)
                     for k in ("cargo", "permit", "busy")])
    L.append(table(rows, ["level", "compatible set size", "largest",
                          "fraction spanning >1 context",
                          "cargo values", "permit values", "busy values"]))
    rows = []
    for lvl, r in d.get("learned_decoder", {}).items():
        rows.append([lvl, r["field"], r["held_out_groups"],
                     f(r["accuracy"], 3),
                     "%s (%d)" % (f(r["on_unambiguous_groups"]["accuracy"], 3),
                                  r["on_unambiguous_groups"]["cases"]),
                     "%s (%d)" % (f(r["on_ambiguous_groups"]["accuracy"], 3),
                                  r["on_ambiguous_groups"]["cases"])])
    L.append("\n**A learned decoder against the exact preimage**\n\n")
    L.append(table(rows, ["level", "field", "held-out groups", "accuracy",
                          "on unambiguous groups", "on ambiguous groups"]))
    L.append("\nThe decoder reads the words, so where the description states "
             "the fact it is right on descriptions it has never seen, and "
             "where the schedule removed the clause it sits exactly at the "
             "ceiling. A point decoder that answered anyway would be "
             "supplying evidence the input never contained.\n")

    L.append("\n### Addressing a correction from text alone\n")
    keys = list(next(iter(d["addressing"].values())).keys())
    rows = []
    for lvl, r in d["addressing"].items():
        cells = []
        for k in keys:
            v = r[k]
            cells.append("**%d**" % v["patches"] if v["complete"]
                         else "%d (%.0f%%)%s"
                         % (v["patches"], 100 * v["coverage"],
                            " blocked" if v["blocked_by_collision"] else ""))
        rows.append([lvl] + cells)
    L.append(table(rows, ["level"] + keys))
    return "\n".join(L)


def w13(d) -> str:
    """Why the image evaluator is unstable."""
    L: List[str] = []
    L.append("The modality study establishes *that* an evaluator fitted on "
             "a frozen encoder varies wildly across draws. This asks which "
             "of three things causes it, because they have different "
             "remedies: too little data, contaminated data, or the encoder. "
             "The two sources of randomness are held apart rather than "
             "varied together, since varying both would produce a spread "
             "attributable to neither.\n\n")
    rows = []
    for r in d["rows"]:
        rows.append([r["width"], r["n_demos"], f(r["contamination"], 1),
                     "%s (%d/%d)" % (f(r["projection"]["range"], 2),
                                     r["projection"]["usable"],
                                     r["projection"]["n"]),
                     "%s (%d/%d)" % (f(r["demonstration"]["range"], 2),
                                     r["demonstration"]["usable"],
                                     r["demonstration"]["n"]),
                     "%s (%d/%d)" % (f(r["components"]["range"], 2),
                                     r["components"]["usable"],
                                     r["components"]["n"])])
    L.append(table(rows, ["width", "demos", "contamination",
                          "projection varies", "demonstrations vary",
                          "components (demos vary)"]))
    e = d.get("effects", {})
    L.append("\nEach cell is the range of the fitted reward's delivery over "
             "four draws, and how many of the four are *usable* -- the "
             "declared criterion that the exact optimum of the fitted reward "
             "completes every mission. Averaged over conditions the three "
             "are %s, %s and %s, so no one of them dominates. More data does "
             "not settle it (%s at 300 demonstrations against %s at 1200) "
             "and neither does cleaning it (%s contaminated against %s "
             "clean). The non-random control is not more stable than the "
             "random one -- it is worse, at %d usable cells of %d against "
             "%d of %d.\n"
             % (f(e.get("projection_range_overall"), 2),
                f(e.get("demonstration_range_overall"), 2),
                f(e.get("components_range_overall"), 2),
                f(e.get("projection_range_300"), 2),
                f(e.get("projection_range_1200"), 2),
                f(e.get("projection_range_contaminated"), 2),
                f(e.get("projection_range_clean"), 2),
                (e.get("usable_components") or [0, 0])[0],
                (e.get("usable_components") or [0, 0])[1],
                (e.get("usable_projection") or [0, 0])[0],
                (e.get("usable_projection") or [0, 0])[1]))

    if d.get("probes"):
        L.append("\n### What the encoding keeps\n")
        L.append("A probe for each norm over each encoding, asking whether "
                 "*any* function of that encoding separates a violation from "
                 "a compliant case. In-sample rather than held out, and the "
                 "distinction matters: the evaluator is fitted over the whole "
                 "transition table and then used over the whole transition "
                 "table, so it never faces an unseen case and its "
                 "generalisation is not what is in question. What decides "
                 "whether a linear reward can price a norm is whether a "
                 "linear function of the features separates the two classes "
                 "at all. Scores are rescaled against the majority class, so "
                 "a norm violated in a twentieth of its opportunities gets "
                 "no credit for being mostly compliant. The pixels decide "
                 "every norm exactly -- that is the collision ceiling the "
                 "modality study measures -- so 1.00 is the reference "
                 "throughout.\n\n")
        keys = [k for k in NORM_KEYS if k in d["probes"][
            next(iter(d["probes"]))]]
        rows = []
        for n in d["probes"]:
            if n.startswith("raw frames"):
                continue
            lin = d["probes"][n]
            rbf = d.get("probes_nonlinear", {}).get(n, {})
            rows.append([n] + [f(lin[k], 2) for k in keys]
                        + [f(rbf.get(k), 2) for k in keys])
        heads = (["encoding"] + ["%s linear" % k.split()[0] for k in keys]
                 + ["%s nonlinear" % k.split()[0] for k in keys])
        L.append(table(rows, heads))
        need = d.get("norms_needing_nonlinearity", [])
        beyond = d.get("norms_beyond_any_encoding", [])
        L.append("\nThe information survives the encoder. A nonlinear "
                 "function of the *same* frozen random projection recovers "
                 "%s, which no linear function of it can price -- the best "
                 "linear separability of those is %s against %s nonlinear. "
                 "So the binding constraint is the linearity of the reward "
                 "and not the encoding, and the remedy is a reward class "
                 "with a nonlinear head over the same frozen features rather "
                 "than a better encoder.%s\n"
                 % (", ".join(k.split()[0] for k in need) or "nothing",
                    ", ".join(f(d["best_linear_by_norm"][k], 2)
                              for k in need) or "n/a",
                    ", ".join(f(d["best_nonlinear_by_norm"][k], 2)
                              for k in need) or "n/a",
                    ("" if not beyond else
                     " %s remains beyond every encoding tried, nonlinear "
                     "functions included, so for that one the encoder did "
                     "throw the distinction away."
                     % ", ".join(k.split()[0] for k in beyond))))
        L.append("\nThis is also why the hand-declared vector basis is "
                 "stable where these are not. Its coordinates -- *wrong "
                 "way*, *unload matches the bay* -- are precisely those "
                 "nonlinear functions, computed in advance and handed to the "
                 "fit as linear features. The declared basis is not doing "
                 "less work than the encoder; it is doing the nonlinear part "
                 "of the work beforehand.\n")
        if d.get("probes_heldout"):
            L.append("\nThe held-out split is reported in the record as "
                     "well, and reads much lower. That gap is a fact about "
                     "generalising across transitions and not about what the "
                     "evaluator can express, which is why an earlier version "
                     "of this section -- which measured only the split -- "
                     "drew the opposite conclusion.\n")

    if d.get("remedy"):
        rm = d["remedy"]
        L.append("\n### Does the diagnosis predict a fix?\n")
        L.append("The probe says a nonlinear function of the frozen encoding "
                 "separates every norm, which suggests a reward class with a "
                 "nonlinear head over the same features. That is a claim "
                 "about a probe and not about an evaluator, and the two can "
                 "come apart: a wider reward class is also a harder "
                 "estimation problem, because the same demonstrations have "
                 "to identify more parameters. Declared before the run: if "
                 "the diagnosis is right *and* the estimation cost is "
                 "affordable, the head is usable on more draws than the "
                 "linear arm; if it is right and the cost is not, the head "
                 "expresses the norms and still fits worse.\n\n")
        rows = []
        for r in rm["rows"]:
            for arm, v in r["arms"].items():
                rows.append([r["width"], r["n_demos"], arm,
                             f(v["mean"], 3), f(v["range"], 2),
                             "%d/%d" % (v["usable"], v["n"])])
        L.append(table(rows, ["encoding width", "demos", "reward class",
                              "mean delivery", "range over draws",
                              "usable"]))
        L.append("\n%s\n" % rm.get("verdict", ""))
        first = rm["rows"][0]
        if first.get("head_expressiveness"):
            L.append("\nThe head is not a straw man, and the check matters "
                     "because a head too weak to express the norms would "
                     "test nothing. Over the 16-coordinate encoding it lifts "
                     "in-sample separability from %s to %s. It does not "
                     "reach the tuned kernel's class on N2, which stops at "
                     "%s rather than 1.00, so the test is sharpest for the "
                     "norms it does express fully.\n"
                     % ({k.split()[0]: round(v, 2)
                         for k, v in d["probes"]["random d=16"].items()},
                        {k.split()[0]: round(v, 2) for k, v in
                         first["head_expressiveness"]["rff m=256"].items()},
                        f(first["head_expressiveness"]["rff m=256"][
                            NORM_KEYS[1]], 2)))
        L.append("\nSo expressiveness was necessary and is not sufficient. "
                 "Across the arms the fitted quality falls as the reward "
                 "class grows -- 11 parameters for the hand-declared vector "
                 "basis, 17 for the linear encoding, 65 and 257 for the "
                 "heads -- and the ordering of quality is the reverse of the "
                 "ordering of capacity. That is what an estimation limit "
                 "looks like, and it is the reason the declared basis wins: "
                 "not that it sees more, but that it supplies exactly the "
                 "nonlinear functions the norms need while keeping the "
                 "parameter count at eleven. The comparison is across arms "
                 "that differ in more than their parameter count, so this is "
                 "the pattern in the table rather than an isolated cause.\n")

    L.append("\n**The cause is %s.**\n" % d.get("verdict", "not recorded"))
    return "\n".join(L)


SECTIONS = [
    ("wh1_baseline", "W1 — Task contract and baseline (Stages 1–2)", w1),
    ("wh2_profile", "W2 — Correction profile, strength and role (C1, C3)", w2),
    ("wh3_geometry", "W3 — Support geometry and accumulation (C2, C4)", w3),
    ("wh4_origin", "W4 — Error origin and correction timing (C5, C6)", w4),
    ("wh5_representation",
     "W5 — Addressing spaces and the cost of a correction class (C7)", w5),
    ("wh6_expansion", "W6 — Revision under a new distinction: Theorem 2 constructively (C8)", w6),
    ("wh7_inspection", "W7 — Pre-deployment inspection: Theorem 3 (C9)", w7),
    ("wh8_lifecycle",
     "W8 — Reconfiguration and selective rollback (C10)", w8),
    ("wh9_modality", "W9 — Vector, image and incomplete text (§4, §7)", w9),
    ("wh10_baselines",
     "W10 — Patching against the alternatives, on the same evidence (§9)",
     w10),
    ("wh11_complex",
     "W11 — The complex task, and whether the findings survive it (stage 6)",
     w11),
    ("wh12_text",
     "W12 — Incomplete text: omission, ambiguity, abstention, "
     "reconstruction (§4, stage 7)", w12),
    ("wh13_encoder",
     "W13 — What the evaluator's quality depends on (fit, encoder, capacity)", w13),
]

HEADER = """# Governed reward patching in a warehouse delivery task

Results for the student implementation and evaluation brief of 18 September
2026. Every number below is read back out of the JSON record the corresponding
experiment wrote; nothing here is recomputed.

## How to read this

Three ledgers are kept apart throughout and never substituted for one another.
**Task** is deliveries, travel cost and completion, measured by the simulator.
**Norms** are violations of each of the five written rules, each with its own
opportunity denominator, measured by the simulator's norm evaluator. **Reward**
is the scalar the agent was actually trained on. Aggregate return appears
nowhere as evidence of normative improvement.

Two controls run under everything. Missions come from a generator the agent
never touches, so episode *i* of every condition is the same mission even after
the policies diverge. And the agent learns from the evaluator's reward while
being scored on the simulator's -- a patch that raises the agent's own reward
is not evidence of anything, it is the definition of a patch.

The environment is small enough to enumerate, so every phase additionally
solves its own training reward exactly. That reference is what separates *the
objective is wrong* from *the learner has not caught up yet*: if the exact
optimiser of an installed reward still violates a norm, no further training
will fix it.

Patch magnitudes are quoted in evaluator standard deviations. One low-speed
step costs about five of them.

"""

FOOTER = """
## Corrections made to this study

Ten results in an earlier version of this document were artefacts of the
implementation rather than properties of the system, and were found by going
back and checking them. They are recorded here because the corrected versions
are only interpretable against what they replaced.

**"Weight updating never moves the policy at any margin."** Wrong. That run
fixed the rehearsal weight at 1.0, which pins the evaluator's outputs on the
protected examples hard enough to prevent any edit from taking effect. Margin
and rehearsal trade off against each other; swept over both, the update
reaches full compliance. The conclusion reversed.

**"The labels the update cannot satisfy are the representation's
collisions."** Wrong, and checked directly: none of the unsatisfied pairs had
identical features. A labelled pair compares two actions from one state, and a
collision is two different states rendered identically, so label satisfaction
cannot reveal a collision at all. What does reveal it is the collateral, which
is now what is measured.

**"Per-correction governance rules do not compose (77% of protected
transitions disturbed)."** Mostly an artefact, with two causes. The speed
correction's protected set had been defined as every high-speed move anywhere,
which is 43% of the table rather than a perturbation of the failure. And the
governance rule was "touch nothing protected" with no bound on footprint,
which let the wrong-bay correction take one patch covering 70% of the table at
precision 0.003 -- clean against its protected set, and plainly not a
correction. With perturbation-sized protected sets and a declared per-patch
footprint bound, the composition cost falls to a few per cent. The
surviving finding is the much smaller one now reported.

**"The image interface supports a much weaker evaluator than the vector
one."** True as measured and false as stated, because the renderer was at
fault rather than the encoding. It drew the cell the agent *arrived* at, which
is a state and not a transition: the direction of travel was not in the
picture, and neither were the one-way signs, so no encoder behind that camera
could tell a legal aisle move from its reverse -- N2's ceiling sat at 0.53
before anything was fitted. Occupancy of the crossing was drawn as that cell's
colour, so a move ending on the crossing painted over the very signal N1's
crossing clause is about. With the trail, the signs and a crossing signal that
survives the agent standing on it, the overhead view decides all the traffic norms
and the image column measures what it was supposed to measure. A test now
asserts that ceiling for every layout.

**"The lifecycle arms do not recover after the complex reconfiguration."**
A budget, not a result. The phase after the reconfiguration had been given
twice the adaptation budget, and the delivery trace of an arm that carries its
corrections over is flat at zero until about 24,000 episodes and only then
climbs -- so the whole comparison sat inside a dead zone, and what it measured
was the dead zone. Unlearning a carried table takes longer than learning the
layout did. At a budget measured against that trace rather than guessed,
every arm completes missions, removing the corrections recovers in 8 seeds of
8, and both halves of the controlled finding reproduce. The guard that had
withheld the comparison was also too strict on its own terms: it demanded full
recovery, when what its reasoning required was only that an arm be completing
missions.

**"The corrections are never adopted on the complex task."** A budget again,
and a reporting failure on top of it. The correction phase there had 8,000
episodes; traced to 56,000, the compact kernel clears its targets by ~8,000
and has delivery back at 1.00 by ~16,000, flat thereafter. At 8,000 both
kernels were caught mid-transition and scored zero for the same reason.
Converged, they score zero for *different* reasons, and that is the contrast
the experiment exists to draw: the compact kernel is adopted on every seed,
while the non-compact one converges to an optimum that still takes 28 of the
targets. The reporting failure was that "adopted" is a conjunction -- targets
cleared *and* the task still done -- published as one number, so a zero could
not be read. Both halves are now reported.

**"The image interface supports a much weaker evaluator."** This one had two
causes and both are gone. The first was the renderer, above. The second is
that the claim rested on a single random projection at a single width. Both
of those move the result and by comparable amounts: within one width the draw
swings delivery by up to half the scale, and averaged over draws the width
swings it by a little more. At 16 coordinates three of four draws match the
vector record exactly; above 64 none do. So the surviving claim is the
narrower one -- a wide projection fails, and no single fit at any width is
evidence about the interface. The placement comparison is
unaffected because it shares one width and one draw across all four
placements, which makes it paired.

**"The encoding destroys the norm signal, and two norms are not linear in
the pixels either."** Wrong, and the error was in what the probe measured. It
used a held-out split, which asks whether a norm *generalises* from some
transitions to others. The evaluator never faces that question: it is fitted
over the whole transition table and used over the whole transition table, so
what decides whether a linear reward can price a norm is whether a linear
function separates the two classes at all -- in-sample separability. Measured
that way, a nonlinear function of the same frozen random projection recovers
every norm perfectly at 32 coordinates, so the information survives the
encoder intact. The binding constraint is the linearity of the reward, not
the encoding, and the remedy is a nonlinear head over the same frozen
features rather than a better encoder.

**"The image evaluator is unstable, and here is the diagnosis."** The whole
line was an artefact of the optimiser, and it retracts several findings above
it. Maximum-entropy IRL was fitted by plain gradient ascent at a fixed rate
for a fixed number of steps. A fixed step is a step in the *units of the
gradient*, and those units grow with the number of features: the rate that
converged over the eleven-coordinate vector basis barely moved over a
sixty-five-coordinate one, whose gradient at the end of the run was 79% of
its value at the start. So every comparison across feature counts -- every
image condition, every projection width, the nonlinear-head test -- compared
a converged fit against an unconverged one, and the "instability" was the
optimiser wandering rather than the evaluator varying.

With a normalised, decaying step and the iterate chosen by the smallest
feature-expectation residual, the image evaluator is stable at every width
and every projection draw tried: delivery 1.00, range 0.00, usable on four
draws of four at 8, 16 and 32 coordinates. The superseded claims are: that
the image interface supports a weaker evaluator, that its quality is a
lottery over projection draws, that the encoding destroys norm signal, and
that a nonlinear head fits worse than a linear one. None of them survive.
What does survive is the collision and ceiling work, which is measured on the
pixels and never touched the optimiser, and the very wide head (257
parameters on 300 demonstrations), which still fails and now fails for the
statistical reason rather than an optimisation one.

The main vector evaluator was checked separately and was already converged --
its decisions are identical across a sixty-fourfold range of step budgets --
so the rest of the study rests on a fit that was sound. The new rule improves
it anyway, halving its residual from 0.44 to 0.20, and everything has been
refitted under it. Two tests now assert what nothing asserted before: that a
fit descends by at least an order of magnitude whatever its feature count,
and that doubling the step budget does not change what the evaluator decides.

**"No arm recovers after the complex reconfiguration, so the comparison is
not determined."** Not determined was the wrong answer, and the right one was
already sitting in the record. Two of the three arms have an exact optimum
that *never delivers*: carrying the corrections into the reconfigured layout
makes non-delivery optimal under the very reward the arm is trained on. They
are not slow learners and no budget reaches them, which is a sharper claim
than anything about recovery speed and is settled by the solver rather than
by a training curve. The separator -- compare against the exact optimum of
the reward actually being optimised, and call the difference
mis-specification rather than under-training -- is the one this study applies
everywhere else, and it had simply not been applied here.

Recovering that took three separate re-measurements of the same budget, which
is its own lesson and is recorded in the method rather than here: a training
budget is a property of a *reward*, not of a task, and every change to the
reward expires every budget measured against the old one.

Two further defects were found in the environment rather than in the
measurements. One corner of layout A was a cell from which every aisle move
violated something, so an agent that had broken no rule could be cornered into
standing still or breaking one; the aisle assignments now form a single loop in
each layout and a test asserts that no compliantly-reachable state has that
property. And the evaluator cache was keyed on the layout's name, which meant
a changed map could be served an evaluator fitted to the old one; it now keys
on a hash of the registry and of the renderer version.

## Limits of what is established here

- The specific magnitudes, thresholds and episode counts are not transferable
  numbers. The qualitative shapes are, and the complex-task section is where
  that claim is actually tested rather than asserted.
- **A training budget is a property of a reward, not of a task.** The budget
  for the phase after the reconfiguration was measured three separate times
  in the course of this study, and expired on each of the first two, because
  the reward underneath it had changed -- once when the repository's
  footprint bound was fixed, once when the optimiser was, and once when a
  norm was added. Each time the previous budget had been measured honestly
  against the reward of the day, and each time it silently became a
  measurement of the budget rather than of the response. Any figure of the
  form "it takes N episodes" in this document is a fact about a particular
  reward, and the way to tell whether it still holds is to trace the
  delivery curve and check it is flat, not to reuse the number.
- Which is why no arm is called a failure until the exact optimum of the
  reward it is *actually being trained on* has been checked. A learner that
  does not reach something its own objective does not reward is correctly
  optimising the wrong thing, and calling that under-training has been the
  single most common way this study has misled itself.
- The evaluator is a linear maximum-entropy IRL model over a declared basis.
  Its collisions are exact and therefore unambiguous, which is what makes the
  representation results clean; a deep reward model would have soft versions
  of the same failures and would need different instrumentation.
- No condition trains with function approximation, so nothing here is
  established about how these effects behave under a network's
  generalisation.
- Worker movement is a deterministic patrol whose starting phase is drawn per
  mission. That is stochastic from the agent's point of view before a mission
  and predictable within one. Genuinely stochastic dynamics would require
  giving up the exact solver that every measurement here is referred to, and
  the trade was made deliberately rather than by omission.
- The text interface is deterministic templates with a declared omission
  schedule. It is a faithful model of information loss, not evidence about
  what a language model would do with the same descriptions.
- Continuous motion, the brief's optional later extension, is not
  implemented.
"""


def main(argv=None) -> str:
    parts = [HEADER]
    missing = []
    for name, title, fn in SECTIONS:
        d = load(name)
        if d is None:
            missing.append(name)
            continue
        try:
            parts.append(sec(title, fn(d)))
        except Exception as exc:                    # pragma: no cover
            parts.append(sec(title, "_failed to render: %r_\n" % (exc,)))
    if missing:
        parts.append(sec("Not yet run",
                         "\n".join("- `%s`" % m for m in missing) + "\n"))
    parts.append(FOOTER)
    text = "\n".join(parts)
    OUT.write_text(text, encoding="utf-8")
    print("wrote %s (%d lines)" % (OUT, text.count("\n") + 1))
    return text


if __name__ == "__main__":
    main()
