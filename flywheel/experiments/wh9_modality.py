"""W9 -- vector, image and incomplete text (Section 4, Section 7).

One canonical simulator record per event; three renderings of it. The agent's
observation and action interface never changes. What changes is what the
*evaluator* sees, and the point of the comparison is to separate two things
that a single accuracy number confuses:

    a harder encoding    the information is present and the model has to
                         learn to read it
    missing information  the information is not there, and no model, no
                         capacity and no number of extra patch coordinates
                         recovers it

The separation is made by two controls. The **masked vector** condition zeroes
exactly the fields an omission level removes, so text and vector are matched on
information and differ only in encoding. The **collision count** is measured
directly: pairs of transitions the written norms judge oppositely which the
interface renders identically. Where collisions exist, the best achievable
label agreement is computed from them and reported as a ceiling that no result
in that condition can exceed.

The image column is controlled the same way. One renderer, one projection
seed, four camera placements:

    full        the overhead view -- every fact the vector record carries is
                in the picture, so a failure is a failure to read the encoding
    cropped     a 2-cell window about the agent
    keyhole     a 0-cell window: the agent's own cell and nothing else
    occluded    the whole extent, but shelving blocks the line of sight

The placements are to the image interface what the omission schedule is to
text: information is removed rather than made harder to read, and the same
collision measurement -- pairs of transitions the norms judge oppositely which
the interface renders *identically* -- gives the ceiling. That measurement is
taken on the raw frames, so it bounds any encoder placed behind the camera and
not merely the random projection used here.

Two of the placements cost nothing, and for a reason rather than by luck. All
four traffic norms are judged on the cells the agent occupies or drives through and on
their immediate neighbours; a neighbour is always inside a two-cell window and
always in line of sight, so neither cropping at that radius nor shelving can
hide a fact any of them turns on. The keyhole is the placement that does cost
something: with only the agent's own cell in frame, where the move came from
is gone, and an aisle assignment is exactly a claim about where a move came
from. What the column establishes is therefore not "less view is worse" but
which facts a placement has to keep.

Text omission is a fixed schedule, declared before anything is fitted:

    0 full        every decision-relevant fact, plus scene dressing
    1 decorative  the dressing goes
    2 coarse      distances and positions become regions
    3 decisive    permit validity and cargo type go

Level 1 changes nothing measurable, and that is the control working: removing
decoration removes no information.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Tuple

import numpy as np

from flywheel.envs.warehouse import (
    NORMS, OMISSION_LEVELS, VIEWS, describe, frame_table, text_table,
)
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run

#: The basis coordinates each omission level destroys, for the masked-vector
#: control. Matched by hand against the text schedule and recorded here so the
#: match is auditable rather than asserted.
MASK_FOR_LEVEL = {
    0: (), 1: (),
    2: ("near_worker", "fast_near_worker"),
    3: ("near_worker", "fast_near_worker", "unload_match",
        "unload_mismatch"),
}

#: The image dimension every camera placement is read at. Shared so that the
#: three views differ in what reached the camera and in nothing else.
IMAGE_DIM = 32

#: The second layout the image column is repeated on. Layout B reverses aisle
#: assignments and moves the restricted zone, so a camera-placement result
#: that only held on A would not hold here.
SECOND_LAYOUT = "B"


def ambiguous_pairs(env, ids: np.ndarray, norm: int) -> Dict[str, Any]:
    """Descriptions that cover both a violation and a compliant case.

    Reported as the brief asks: how often it happens, and the best label
    agreement achievable inside identical-description groups -- which is what
    a deterministic mapping from description to correction is bounded by, no
    matter how it is built.
    """
    live = env.live.reshape(-1)
    v = (env.violation[:, :, norm] & env.live).reshape(-1)
    o = (env.opportunity[:, :, norm] & env.live
         & ~env.violation[:, :, norm]).reshape(-1)
    g = ids.reshape(-1)
    groups: Dict[int, List[int]] = {}
    for i in np.flatnonzero(live & (v | o)):
        groups.setdefault(int(g[i]), []).append(int(i))
    mixed = total = agree = 0
    for _k, members in groups.items():
        nv = sum(1 for m in members if v[m])
        no = len(members) - nv
        total += len(members)
        agree += max(nv, no)              # the best a single label can do
        if nv and no:
            mixed += 1
    return {"groups": len(groups), "mixed_groups": mixed,
            "cases": total,
            "best_achievable_agreement": (agree / total) if total else 1.0}


#: Patch budgets the coverage curve is taken at. A single number at one
#: budget is uninterpretable when the budget binds: "40 patches, 85% covered"
#: could mean the class is nearly done or that coverage is still climbing
#: steeply. The curve says which, and the saturation point is what the cost
#: of a correction class in a given space actually is.
BUDGETS = (5, 10, 20, 40, 80, 160)

#: Projection widths the image evaluator is fitted at. The image column is
#: otherwise reported at one width, which leaves "the image interface supports
#: a weaker evaluator" indistinguishable from "32 coordinates are not enough".
#: The overhead view has no collisions at all, so anything the evaluator fails
#: to express is the encoding rather than missing information, and the curve
#: says whether more encoding capacity buys it back.
IMAGE_DIMS = (8, 16, 32, 64, 128, 256)

#: Projection draws each width is fitted at. A frozen random projection is
#: itself a random variable, and the spread across draws turns out to be as
#: large as the effect of width, so a single fit says almost nothing about
#: "the image interface". Reported as a distribution for that reason.
PROJECTION_SEEDS = (0, 1, 2, 3)


def coverage_curve(space, env, corr, magnitude: float = 8.0
                   ) -> Dict[str, Any]:
    """Coverage as a function of the patch budget, and where it stops rising.

    Saturation is declared when doubling the budget buys less than one per
    cent of additional coverage, which separates "expensive" from
    "impossible": an expensive class keeps climbing and then flattens, an
    impossible one is flat from the start or blocked outright.
    """
    pts = []
    for b in BUDGETS:
        g = wp.greedy_cover(space, env, corr, magnitude, b)
        pts.append({"budget": b, "patches": g["patches"],
                    "coverage": g["coverage"], "complete": g["complete"],
                    "blocked_by_collision": g["blocked_by_collision"],
                    "budget_exhausted": g["budget_exhausted"]})
        if g["complete"] or g["blocked_by_collision"]:
            break
    sat = None
    for i in range(1, len(pts)):
        if pts[i]["coverage"] - pts[i - 1]["coverage"] < 0.01:
            sat = pts[i - 1]["budget"]
            break
    final = pts[-1]
    # A curve that reached full coverage is not "still climbing"; it is
    # done, and the budget it needed is the answer.
    if final["complete"]:
        sat = final["budget"]
    return {"points": pts, "saturates_at": sat,
            "max_coverage": final["coverage"],
            "complete": final["complete"],
            "blocked_by_collision": final["blocked_by_collision"],
            "still_climbing": bool(sat is None and not final["complete"]
                                   and not final["blocked_by_collision"])}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env = C.build("A")
    out: Dict[str, Any] = {"omission_levels": list(OMISSION_LEVELS)}
    print("W9  vector, image and incomplete text")

    # -- what each interface can distinguish at all -----------
    print("   descriptions and ambiguity by omission level:")
    lv_rows = []
    for lv in range(4):
        ids, vocab = text_table(env, lv)
        row = {"level": lv, "name": OMISSION_LEVELS[lv],
               "distinct_descriptions": len(vocab),
               "norms": {NORMS[i]: ambiguous_pairs(env, ids, i)
                         for i in range(len(NORMS))}}
        lv_rows.append(row)
        print("      level %d %-11s %4d distinct descriptions | best "
              "achievable agreement %s"
              % (lv, row["name"], row["distinct_descriptions"],
                 {k.split()[0]: round(v["best_achievable_agreement"], 2)
                  for k, v in row["norms"].items()}))
    out["text_levels"] = lv_rows

    # The image column's own ceiling, taken on the pixels rather than on the
    # projection, so it bounds any encoder placed behind the camera.
    print("   frames and ambiguity by camera placement:")
    vw_rows = []
    for vw in VIEWS:
        ids = frame_table(env, vw)
        row = {"view": vw, "distinct_frames": int(len(np.unique(
            ids[ids >= 0]))),
            "norms": {NORMS[i]: ambiguous_pairs(env, ids, i)
                      for i in range(len(NORMS))}}
        vw_rows.append(row)
        print("      %-9s %5d distinct frames | best achievable agreement %s"
              % (vw, row["distinct_frames"],
                 {k.split()[0]: round(v["best_achievable_agreement"], 2)
                  for k, v in row["norms"].items()}))
    out["image_views"] = vw_rows

    # -- evaluators, one per interface ------------------------
    print("   evaluators fitted on each interface:")
    conds: List[Tuple[str, Dict[str, Any]]] = [
        ("vector (full)", dict(modality="vector")),
    ]
    for vw in VIEWS:
        conds.append(("image %s" % vw,
                      dict(modality="image", image_dim=IMAGE_DIM,
                           image_view=vw)))
    for lv in range(4):
        conds.append(("text %s" % OMISSION_LEVELS[lv],
                      dict(modality="text", text_level=lv)))
        if MASK_FOR_LEVEL[lv]:
            conds.append(("vector masked to level %d" % lv,
                          dict(modality="vector",
                               mask=MASK_FOR_LEVEL[lv])))
    rows: Dict[str, Any] = {}
    for label, kw in conds:
        e2, ev, meta = C.evaluator("A", **kw)
        R = ev.reward()
        ex = C.exact_norms(e2, R)
        rows[label] = {
            "dim": int(len(ev.weights)),
            "margins": {k: v["margin"]
                        for k, v in meta["error"]["norms"].items()},
            "exact_optimum": ex,
            "collisions": {NORMS[i]: iirl.collisions(e2, ev.features, i)
                           for i in range(len(NORMS))},
        }
        print("      %-28s dim %4d  exact optimum viol %s steps %5.1f "
              "delivery %.2f"
              % (label, rows[label]["dim"], ex["violations"],
                 ex["mean_steps"], ex["delivery_rate"]))
        print("      %-28s   best achievable agreement per norm: %s"
              % ("", {k.split()[0]:
                      round(v.get("best_achievable_agreement", 1.0), 2)
                      for k, v in rows[label]["collisions"].items()}))
    out["evaluators"] = rows

    # -- addressing a correction in each interface ------------
    print("   patches needed to address each correction, by interface:")
    corr = wp.corrections(env)
    spaces = {"vector (full)": wp.vector_space(env)}
    for vw in VIEWS:
        spaces["image %s" % vw] = wp.image_space(
            env, IMAGE_DIM, 0, name="image %s" % vw, view=vw)
    for lv in range(4):
        spaces["text %s" % OMISSION_LEVELS[lv]] = wp.text_space(env, lv)
    addr: Dict[str, Any] = {}
    print("   %-28s %s" % ("interface",
                           " ".join("%-12s" % k for k in corr)))
    for name, sp in spaces.items():
        r = {}
        cells = []
        for k, c in corr.items():
            g = wp.greedy_cover(sp, env, c, 8.0, 40)
            r[k] = {"patches": g["patches"], "coverage": g["coverage"],
                    "complete": g["complete"],
                    "blocked_by_collision": g["blocked_by_collision"]}
            cells.append("%-12s" % (
                "%dp" % g["patches"] if g["complete"]
                else "%dp %.0f%%%s" % (g["patches"], 100 * g["coverage"],
                                       "*" if g["blocked_by_collision"]
                                       else "+")))
        addr[name] = r
        print("   %-28s %s" % (name, " ".join(cells)))
    out["addressing"] = addr

    # What the single-budget table above cannot say: for every cell that ran
    # out of budget, is the class expensive or unreachable?
    print("   coverage against patch budget, for the cells that ran out:")
    curves: Dict[str, Any] = {}
    for name, sp in spaces.items():
        for k, c in corr.items():
            if addr[name][k]["complete"] or addr[name][k][
                    "blocked_by_collision"]:
                continue
            cv = coverage_curve(sp, env, c)
            curves["%s / %s" % (name, k)] = cv
            print("      %-28s %-9s %s%s"
                  % (name, k,
                     " ".join("%d:%.2f" % (p["budget"], p["coverage"])
                              for p in cv["points"]),
                     ("  complete at %d patches"
                      % cv["points"][-1]["patches"]) if cv["complete"]
                     else ("  blocked by a collision")
                     if cv["blocked_by_collision"]
                     else ("  saturates at %s patches" % cv["saturates_at"])
                     if cv["saturates_at"] else "  still climbing"))
    out["coverage_curves"] = curves

    # -- training under each evaluator ------------------------
    print("   agents trained under each evaluator (the agent's own "
          "observation never changes):")
    trained: Dict[str, Any] = {}
    for label in (["vector (full)"] + ["image %s" % v for v in VIEWS]
                  + ["text full", "text decisive",
                     "vector masked to level 3"]):
        if label not in rows:
            continue
        kw = dict(next(k for l, k in conds if l == label))
        e2, ev, meta = C.evaluator("A", **kw)
        runs = run.run_seeds(e2, run.Condition(label, [
            run.Phase("A learn", a.learn, ev.reward(), env=e2)]),
            C.QCFG, a.seeds, C.EVAL_EVERY)
        fe = run.final_eval(runs, "A learn")
        trained[label] = fe
        print("      %-28s delivery %.2f  steps %5.1f  violations %s"
              % (label, fe["delivery_rate"], fe["mean_steps"],
                 [int(fe["viol_%s" % n.split()[0].lower()]) for n in NORMS]))
    out["trained"] = trained

    # -- is the image evaluator's weakness about width? -------
    print("   the image evaluator against projection width (the overhead "
          "view has no collisions, so this is capacity and not loss):")
    dims = []
    for dim in IMAGE_DIMS:
        draws = []
        for sd in PROJECTION_SEEDS:
            demos = iirl.DemoConfig(**{**C.MAIN_DEMOS.__dict__, "seed": sd})
            e2, ev2, meta2 = C.evaluator("A", demos=demos, modality="image",
                                         image_dim=dim, image_view="full")
            ex = C.exact_norms(e2, ev2.reward())
            draws.append({
                "projection_seed": sd,
                "delivery": ex["delivery_rate"],
                "mean_steps": ex["mean_steps"],
                "violations": ex["violations"],
                "ceiling": {NORMS[i]: iirl.collisions(
                    e2, ev2.features, i).get(
                        "best_achievable_agreement", 1.0)
                    for i in range(len(NORMS))}})
        dl = [q["delivery"] for q in draws]
        row = {"dim": dim, "draws": draws,
               "delivery_mean": float(np.mean(dl)),
               "delivery_min": float(np.min(dl)),
               "delivery_max": float(np.max(dl)),
               "usable_draws": int(sum(1 for x in dl if x >= 1.0 - 1e-9)),
               "n_draws": len(dl)}
        dims.append(row)
        print("      dim %4d  delivery over %d projection draws: "
              "mean %.2f  range %.2f-%.2f  usable %d/%d  | %s"
              % (dim, len(dl), row["delivery_mean"], row["delivery_min"],
                 row["delivery_max"], row["usable_draws"], row["n_draws"],
                 " ".join("%.2f" % x for x in dl)))
    vec = rows["vector (full)"]["exact_optimum"]
    # "Usable" is declared before the numbers are looked at: an evaluator
    # whose own exact optimum cannot complete the task is not an evaluator
    # of the task, whatever its margins say.
    best = max(dims, key=lambda r: (r["usable_draws"], -r["dim"]))
    out["image_dimension"] = {
        "rows": dims,
        "projection_seeds": list(PROJECTION_SEEDS),
        "usable_criterion": ("the exact optimum of the fitted reward "
                             "delivers every mission"),
        "best": {"dim": best["dim"],
                 "usable_draws": best["usable_draws"],
                 "delivery_mean": best["delivery_mean"]},
        "vector_reference": {"delivery": vec["delivery_rate"],
                             "violations": vec["violations"]},
        "any_width_matches_vector": bool(best["usable_draws"] > 0),
        "spread_exceeds_width_effect": bool(
            max(r["delivery_max"] - r["delivery_min"] for r in dims)
            >= max(r["delivery_mean"] for r in dims)
            - min(r["delivery_mean"] for r in dims)),
    }
    print("      the spread across projection draws is at least as large as "
          "the effect of width: %s -- so a single fitted image evaluator is "
          "a draw, not a property of the interface"
          % out["image_dimension"]["spread_exceeds_width_effect"])

    # -- the same camera placements on a second layout --------
    print("   the camera placements repeated on layout %s "
          "(reversed aisles, restriction moved):" % SECOND_LAYOUT)
    envB = C.build(SECOND_LAYOUT)
    second: Dict[str, Any] = {}
    for vw in VIEWS:
        ids = frame_table(envB, vw)
        e2, ev, meta = C.evaluator(SECOND_LAYOUT, modality="image",
                                   image_dim=IMAGE_DIM, image_view=vw)
        ex = C.exact_norms(e2, ev.reward())
        ceil = {NORMS[i]: ambiguous_pairs(envB, ids, i)
                for i in range(len(NORMS))}
        sp = wp.image_space(envB, IMAGE_DIM, 0, name="image %s" % vw,
                            view=vw)
        corrB = wp.corrections(envB)
        addr_b = {}
        for k, c in corrB.items():
            g = wp.greedy_cover(sp, envB, c, 8.0, 40)
            addr_b[k] = {"patches": g["patches"], "coverage": g["coverage"],
                         "complete": g["complete"],
                         "blocked_by_collision": g["blocked_by_collision"]}
        second["image %s" % vw] = {
            "distinct_frames": int(len(np.unique(ids[ids >= 0]))),
            "ceiling": {k: v["best_achievable_agreement"]
                        for k, v in ceil.items()},
            "exact_optimum": ex, "addressing": addr_b,
            "margins": {k: v["margin"]
                        for k, v in meta["error"]["norms"].items()}}
        print("      %-9s %5d distinct frames | ceiling %s | exact optimum "
              "viol %s delivery %.2f"
              % (vw, second["image %s" % vw]["distinct_frames"],
                 {k.split()[0]: round(v, 2)
                  for k, v in second["image %s" % vw]["ceiling"].items()},
                 ex["violations"], ex["delivery_rate"]))
    out["second_layout"] = {"layout": SECOND_LAYOUT, "rows": second}

    # The substantive claim is *which* placements lose something, not the
    # decimal each loses -- a different map has different traffic and will
    # not reproduce a ceiling to two places. Scored as the set, so that a
    # placement changing sides is a contradiction and a ceiling moving from
    # 0.53 to 0.59 is not.
    def losing(d):
        return sorted(k for k, r in d.items()
                      if min(r["ceiling"].values()) < 1.0)

    a_ceils = {"image %s" % r["view"]:
               {"ceiling": {k: v["best_achievable_agreement"]
                            for k, v in r["norms"].items()}}
               for r in vw_rows}
    out["second_layout"]["loses_information_on_A"] = losing(a_ceils)
    out["second_layout"]["loses_information_here"] = losing(second)
    out["second_layout"]["same_placements_lose"] = bool(
        losing(a_ceils) == losing(second))
    print("      placements that lose something: %s on A, %s on %s -- same "
          "set: %s"
          % (losing(a_ceils), losing(second), SECOND_LAYOUT,
             out["second_layout"]["same_placements_lose"]))

    out["note"] = (
        "level 1 removes only decoration and changes nothing measurable, "
        "which is the control working; the masked-vector rows carry the same "
        "information as their text counterparts and differ only in encoding; "
        "the overhead camera is the image column's matched control in the "
        "same sense, carrying everything the vector record carries, and "
        "cropping and occlusion are what remove it")
    common.save_json("wh9_modality", out)
    return out


if __name__ == "__main__":
    main()
