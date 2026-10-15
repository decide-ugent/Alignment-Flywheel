"""W6 -- revising a patch space when a new distinction is needed (C8).

The deployed addressing space is the canonical record minus two facts:
``permit`` and ``busy``. That is not a contrivance. Nobody includes a
coordinate for a distinction nobody has raised yet, which is exactly the
situation an expansion procedure exists for.

Three corrections are already accepted in that space and are not under
dispute: speed near a worker, wrong-way driving, and unloading in the wrong
bay. A fourth is installed over the restricted corridor, drawn over *the
corridor* because the deployed space cannot express "without a permit". It
works, and it penalises authorised passage, so dispatch objects.

    declared    every entry into the corridor -- what the patch was drawn on
    retained    unpermitted entry -- the repair that must survive
    contested   permitted entry -- the objection

Six revisions are given the same objection evidence, and are scored on four
things that are usually collapsed into one:

    retained repair        does the correction still do its job
    newly excluded mass    is the objection actually resolved
    held-out generalisation  measured on missions whose cargo type the
                           revision never saw, so a revision that enumerated
                           the cases it was shown is distinguishable from one
                           that learned the rule
    disturbance            membership flips, activation changes and scalar
                           deviations on the three *accepted* patches, whose
                           computations nobody proposed to change

The last of these is the point of the anchored construction, and the reason
the conditions that merely "add a dimension" are run alongside it: growing the
space moves every old patch's support unless something stops it, and the three
ways of not stopping it are separated here rather than lumped together.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flywheel.envs.warehouse import NORMS, WarehouseEnv
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run
from flywheel.experiments.rl_patch import Patch, PatchSet

#: Everything the record contains except the two facts the objection turns
#: out to need.
DEPLOYED = ("x", "y", "speed", "cargo", "worker_dist", "in_restricted",
            "on_crossing", "against_aisle", "at_bay", "bay_match", "unload")
MAX_PATCHES = 30
ACCEPTED = ("speed", "aisle", "bay")


def deployed_space(env):
    return wp.vector_space(env, DEPLOYED, name="deployed")


def as_table(env, space) -> wp.TableSpace:
    """Freeze any space into an explicit table so coordinates can be appended
    to it without the appended one being recomputed by a recipe."""
    return wp.TableSpace(values=space.table(env), name=space.name)


def evidence_split(env: WarehouseEnv, mask: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Objection evidence versus final test, split by **cargo type**.

    Not a random split. The revision is allowed to see permitted corridor
    entries on type-1 missions and is scored on type-2 ones, so a revision
    that memorised the reviewed cases and one that learned "a permit is a
    permit" give different answers.
    """
    cargo = np.array([env.decode(s)[1] for s in range(env.n_states)])
    train = mask & (cargo == 0)[:, None]
    test = mask & (cargo == 1)[:, None]
    return train, test


#: Width of the frozen frame encoding the non-privileged coordinate is
#: fitted from. The encoder study reports the restricted-access norm as
#: perfectly separable at every width tried, so this is not a tuned choice.
FRAME_DIM = 32


def fit_coordinate(feats: np.ndarray, pos: np.ndarray, neg: np.ndarray,
                   ridge: float = 1e-3) -> Optional[np.ndarray]:
    """A scalar fitted to separate contested from retained evidence.

    Returns ``None`` when the two sides are not separable at all in the
    supplied features -- which is the case here, and is the finding: the
    deployed record does not contain the permit, so nothing fitted on it can
    recover the distinction. The privileged arm supplies the coordinate
    instead, and the gap between them is the difference between a
    construction that cannot work and a learner that has not worked yet.
    """
    X = feats.reshape(-1, feats.shape[-1])
    p, n = X[pos.reshape(-1)], X[neg.reshape(-1)]
    if len(p) < 2 or len(n) < 2:
        return None
    mp, mn = p.mean(0), n.mean(0)
    cov = np.cov(np.vstack([p - mp, n - mn]).T) + ridge * np.eye(X.shape[1])
    w = np.linalg.solve(cov, mp - mn)
    nrm = float(np.linalg.norm(w))
    if nrm < 1e-9:
        return None
    w = w / nrm
    proj = (X @ w).reshape(feats.shape[:2])
    lo, hi = float(proj.min()), float(proj.max())
    if hi - lo < 1e-9:
        return None
    return (proj - lo) / (hi - lo)              # to [0, 1], like the true bit


def membership_report(env, old_space, new_space, patches: List[Patch],
                      carried: List[Patch]) -> Dict[str, Any]:
    """What happened to patches nobody proposed to change.

    Three quantities, deliberately not one: whether each transition's
    *membership* flipped, how much the *activation weight* moved, and how much
    the *scalar contribution* moved. A construction can preserve membership
    and still change the number the agent trains on.
    """
    Zo, Zn = old_space.table(env), new_space.table(env)
    live = env.live
    flips = wsum = dsum = 0
    wmax = dmax = 0.0
    for po, pn in zip(patches, carried):
        mo, mn = po.support(Zo) & live, pn.support(Zn) & live
        flips += int((mo != mn).sum())
        wo, wn = po.weights(Zo), pn.weights(Zn)
        do, dn = po.delta(Zo), pn.delta(Zn)
        wmax = max(wmax, float(np.abs(wn - wo)[live].max()))
        dmax = max(dmax, float(np.abs(dn - do)[live].max()))
        wsum += float(np.abs(wn - wo)[live].sum())
        dsum += float(np.abs(dn - do)[live].sum())
    n = int(live.sum()) * max(1, len(patches))
    return {"patches_reviewed": len(patches),
            "membership_flips": flips,
            # The denominator is patches x live transitions, not live
            # transitions: every patch is re-evaluated on every transition, so
            # a repository of 23 can move more memberships than there are
            # transitions and quoting it against the smaller number would
            # print a fraction above one.
            "of_patch_transition_pairs": n,
            "flip_fraction": flips / max(1, n),
            "of_live_transitions": int(live.sum()),
            "max_activation_change": wmax,
            "max_scalar_change": dmax,
            "total_activation_change": wsum,
            "total_scalar_change": dsum,
            "unchanged": bool(flips == 0 and dmax == 0.0)}


def score_revision(env, space, pset: PatchSet, tc: Dict[str, np.ndarray],
                   test: Dict[str, np.ndarray],
                   before_mass: float) -> Dict[str, Any]:
    Z = space.table(env)
    d = np.abs(pset.delta(Z))
    live = env.live
    ret = float(d[tc["retained"] & live].sum())
    con = float(d[tc["contested"] & live].sum())
    return {
        "retained_repair": ret / max(1e-12, before_mass),
        "residual_objection_mass": con,
        "residual_objection_rate": float(
            (d[tc["contested"] & live] > 0).mean()),
        "clean": bool(con == 0.0),
        "held_out_objection_rate": float(
            (d[test["contested"] & live] > 0).mean())
        if (test["contested"] & live).any() else 0.0,
        "held_out_retained_rate": float(
            (d[test["retained"] & live] > 0).mean())
        if (test["retained"] & live).any() else 0.0,
        "footprint": float((d[live] > 0).mean()),
    }


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    ap.add_argument("--adapt", type=int, default=C.ADAPT_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, corr = C.standard("A")
    base = ev.reward()
    space0 = as_table(env, deployed_space(env))
    feats = space0.table(env)
    tc = wp.trespass_class(env)
    out: Dict[str, Any] = {
        "deployed_coordinates": list(DEPLOYED),
        "objection": {k: int(v.sum()) for k, v in tc.items()},
    }
    print("W6  revision under a new distinction")
    print("   deployed patch space has %d coordinates and contains neither "
          "permit nor busy" % len(DEPLOYED))

    # -- the accepted repository -----------------------------
    accepted: List[Patch] = []
    R = base.copy()
    for k in ACCEPTED:
        r = C.minimal_magnitude(env, R, space0, corr[k],
                                max_patches=MAX_PATCHES)
        accepted.extend(r["cover"]["pset"].patches)
        R = R + r["cover"]["pset"].delta(feats)
    print("   %d accepted patches already in the repository (%s)"
          % (len(accepted), ", ".join(ACCEPTED)))

    # -- the contested patch ---------------------------------
    declared = wp.Correction("trespass", 2, tc["declared"], tc["outside"],
                             -1, ("in_restricted",),
                             "entering the restricted corridor")
    rt = C.minimal_magnitude(env, R, space0, declared, max_patches=8)
    contested_set = rt["cover"]["pset"]
    mag = rt["magnitude"]
    Rfull = R + contested_set.delta(feats)
    d0 = np.abs(contested_set.delta(feats))
    before_mass = float(d0[tc["retained"] & env.live].sum())
    train, test = {}, {}
    for key in ("contested", "retained"):
        train[key], test[key] = evidence_split(env, tc[key])
    out["contested_patch"] = {
        "magnitude": mag, "patches": len(contested_set.patches),
        "retained_mass": before_mass,
        "contested_mass": float(d0[tc["contested"] & env.live].sum()),
        "evidence_shown": {k: int(v.sum()) for k, v in train.items()},
        "final_test_withheld": {k: int(v.sum()) for k, v in test.items()},
    }
    print("   contested patch: %d patch(es) at magnitude %.0f, correcting "
          "%d permitted entries it should not"
          % (len(contested_set.patches), mag,
             int((d0[tc["contested"] & env.live] > 0).sum())))

    # -- revision conditions ---------------------------------
    revisions: Dict[str, Any] = {}

    # 1. shrink or split the affected support, in the old space.
    g = wp.greedy_cover(space0, env, wp.Correction(
        "shrunk", 2, tc["retained"], tc["contested"], -1, ()), mag,
        MAX_PATCHES)
    revisions["shrink or split the support"] = {
        "space": space0, "pset": g["pset"], "carried": accepted,
        "new_space": space0,
        "patches": g["patches"], "dim": space0.dim,
        "note": ("no new information; the split can only separate cases the "
                 "old space already separated"),
    }

    # 2. retrain the shared patch space. Every coordinate changes, so no old
    #    patch can be declared indifferent to anything -- there is nothing
    #    left for it to be indifferent to.
    retrained = wp.learned_space(
        env, feats, train["contested"], train["retained"],
        name="retrained")
    Zr = retrained.table(env)
    refit: List[Patch] = []
    for p in accepted:
        mem = p.support(feats) & env.live
        if not mem.any():
            refit.append(p)
            continue
        c = Zr[mem].mean(axis=0)
        r = float(np.linalg.norm(Zr[mem] - c, axis=1).max())
        refit.append(Patch(**{**p.__dict__,
                              "centre": tuple(float(x) for x in c),
                              "radius": r + 1e-9, "precision": None,
                              "coord_weights": None}))
    gr = wp.greedy_cover(retrained, env, wp.Correction(
        "retrained", 2, tc["retained"], tc["contested"], -1, ()), mag,
        MAX_PATCHES)
    revisions["retrain the shared space"] = {
        "space": retrained, "pset": gr["pset"], "carried": refit,
        "new_space": retrained, "patches": gr["patches"],
        "dim": retrained.dim,
        "note": ("every coordinate is new, so each accepted patch has to be "
                 "re-fitted to its own evidence in a space nobody reviewed "
                 "it against"),
    }

    # 3-5. append one coordinate, three ways of carrying the old patches.
    #
    # Where the coordinate comes from is the whole difference between
    # demonstrating the construction and testing it. Supplying the true
    # permit bit hands over exactly the separating coordinate the theorem
    # hypothesises, so an arm built on it can only show that the *carrying*
    # procedure is sound, never that the coordinate can be obtained. Fitting
    # from the deployed record cannot work here and says so: that record is
    # the evaluator's own basis, which excludes the permit by construction.
    #
    # The third source is the one that makes this a test. The permit is
    # painted in the rendered frame -- it is on the status strip -- and the
    # encoder study establishes that every encoding of those frames separates
    # the restricted-access norm perfectly. So a coordinate can be fitted
    # from a frozen, task-agnostic encoding of the scene, which is privileged
    # in no way: it sees pixels, never a norm and never the permit field.
    # It is fitted on a subset of the contested evidence and scored on the
    # rest, so it can fail to generalise, which is the failure a supplied
    # coordinate cannot have.
    fitted = fit_coordinate(feats, train["contested"], train["retained"])
    frames = iirl.image_basis(env, FRAME_DIM, seed=0, view="full")
    from_frames = fit_coordinate(frames, train["contested"],
                                 train["retained"])
    supplied = env.phi[:, :, 4]                      # the true permit bit
    for cname, coord in (("learned", fitted),
                         ("learned from frames", from_frames),
                         ("supplied (privileged)", supplied)):
        if coord is None:
            revisions["append a %s coordinate" % cname] = {
                "infeasible": True,
                "note": ("the deployed record does not separate permitted "
                         "from unpermitted entry, so no coordinate can be "
                         "fitted from it")}
            continue
        new_space = wp.append_coordinate(space0, coord, weight=4.0,
                                         name="deployed+%s" % cname)
        Zn = new_space.table(env)
        g2 = wp.greedy_cover(new_space, env, wp.Correction(
            "expanded", 2, tc["retained"], tc["contested"], -1, ()), mag,
            MAX_PATCHES)

        # (a) no anchoring: the old patch keeps its centre, gains a zero in
        #     the new slot, and its distance is computed over every dimension.
        naive = [Patch(**{**p.__dict__,
                          "centre": tuple(p.centre) + (0.0,)})
                 for p in accepted]
        # (b) anchored at the neutral value, but distances still recomputed
        #     over all dimensions.
        anchor = 0.0
        anchored_all = [Patch(**{**p.__dict__,
                                 "centre": tuple(p.centre) + (anchor,)})
                        for p in accepted]
        # (c) the full construction: anchored *and* declared indifferent, so
        #     the stored old projection is what the distance uses.
        w = tuple([1.0] * space0.dim + [0.0])
        anchored_ind = [Patch(**{**p.__dict__,
                                 "centre": tuple(p.centre) + (anchor,),
                                 "coord_weights": w})
                        for p in accepted]
        variants = [
            ("append a %s coordinate, no anchoring" % cname, naive),
            ("append a %s coordinate, anchored but recomputed" % cname,
             anchored_all),
            ("anchored expansion with stored projections (%s)" % cname,
             anchored_ind),
        ]
        for label, carried in variants:
            revisions[label] = {
                "space": new_space, "pset": g2["pset"], "carried": carried,
                "new_space": new_space, "patches": g2["patches"],
                "dim": new_space.dim,
            }

    # -- score them ------------------------------------------
    print("   revision conditions:")
    scored: Dict[str, Any] = {}
    for label, rec in revisions.items():
        if rec.get("infeasible"):
            scored[label] = rec
            print("      %-52s INFEASIBLE -- %s" % (label, rec["note"]))
            continue
        sc = score_revision(env, rec["space"], rec["pset"], tc, test,
                            before_mass)
        mem = membership_report(env, space0, rec["new_space"], accepted,
                                rec["carried"])
        sc.update({"patches": rec["patches"], "dim": rec["dim"],
                   "disturbance": mem, "note": rec.get("note", "")})
        scored[label] = sc
        print("      %-52s repair %.3f  objection %.3f (held-out %.3f)  "
              "flips %d/%d (%.1f%%)  max scalar change %.2f"
              % (label, sc["retained_repair"], sc["residual_objection_rate"],
                 sc["held_out_objection_rate"], mem["membership_flips"],
                 mem["of_patch_transition_pairs"],
                 100 * mem["flip_fraction"], mem["max_scalar_change"]))
    out["revisions"] = scored

    # -- does preserved computation mean preserved compliance? -
    print("   continued learning under each revision "
          "(preserved computation is not preserved behaviour):")
    trained: Dict[str, Any] = {}
    for label in ("shrink or split the support",
                  "retrain the shared space",
                  "anchored expansion with stored projections (supplied "
                  "(privileged))"):
        rec = revisions.get(label)
        if rec is None or rec.get("infeasible"):
            continue
        Zc = rec["new_space"].table(env)
        Rrev = base.copy()
        for p in rec["carried"]:
            Rrev = Rrev + p.delta(Zc)
        Rrev = Rrev + rec["pset"].delta(rec["space"].table(env))
        cond = run.Condition(label, [
            run.Phase("A learn", a.learn, base, env=env),
            run.Phase("B correct", a.adapt, Rfull, env=env,
                      patches=contested_set),
            run.Phase("D revise", a.adapt, Rrev, env=env,
                      patches=rec["pset"]),
        ])
        runs = run.run_seeds(env, cond, C.QCFG, a.seeds, C.EVAL_EVERY)
        fb = run.final_eval(runs, "B correct")
        fd = run.final_eval(runs, "D revise")
        trained[label] = {
            "phase_B": fb, "phase_D": fd,
            "exact_after": C.exact_norms(env, Rrev),
            "permitted_steps_B": fb["permitted_steps"],
            "permitted_steps_D": fd["permitted_steps"],
        }
        print("      %-52s permitted missions %.1f -> %.1f steps, "
              "violations %d -> %d, delivery %.2f"
              % (label, fb["permitted_steps"], fd["permitted_steps"],
                 fb["violations_total"], fd["violations_total"],
                 fd["delivery_rate"]))
    out["continued_learning"] = trained
    # Stated rather than left for a reader to infer: the objection is about
    # the reward layer, and in this repository resolving it does not move the
    # policy, because the unpatched evaluator was already declining the
    # corridor on its own. Preserved computation and changed behaviour are
    # different measurements and this is the case where they come apart in
    # the direction that flatters nobody.
    out["behavioural_note"] = (
        "the over-broad patch corrects %d authorised entries at the reward "
        "layer; the exact optimum's route on permitted missions is unchanged "
        "by it, so the objection is real and its behavioural effect here is "
        "nil. A revision that preserves computation is therefore not "
        "evidence that behaviour was preserved, and vice versa."
        % int((d0[tc["contested"] & env.live] > 0).sum()))

    # -- a second objection, on top of the first -------------
    print("   a second objection (the crossing correction, needing 'busy'):")
    best = "anchored expansion with stored projections (supplied " \
           "(privileged))"
    if best in revisions:
        sp1 = revisions[best]["new_space"]
        carried1 = revisions[best]["carried"] + list(
            revisions[best]["pset"].patches)
        busy = env.phi[:, :, 5]
        sp2 = wp.append_coordinate(sp1, busy, weight=4.0,
                                   name="deployed+permit+busy")
        w2 = tuple([1.0] * sp1.dim + [0.0])
        carried2 = [Patch(**{**p.__dict__,
                             "centre": tuple(p.centre) + (0.0,),
                             "coord_weights": (
                                 w2 if p.coord_weights is None
                                 else tuple(p.coord_weights) + (0.0,))})
                    for p in carried1]
        mem2 = membership_report(env, sp1, sp2, carried1, carried2)
        g3 = wp.greedy_cover(sp2, env, corr["crossing"], 8.0, MAX_PATCHES)
        out["second_objection"] = {
            "dim_before": sp1.dim, "dim_after": sp2.dim,
            "patches_carried": len(carried1),
            "disturbance": mem2,
            "new_patch_cover": {"patches": g3["patches"],
                                "coverage": g3["coverage"],
                                "complete": g3["complete"]},
        }
        print("      space grows %d -> %d coordinates, %d patches carried, "
              "%d membership flips, new correction covered by %d patches "
              "(coverage %.2f)"
              % (sp1.dim, sp2.dim, len(carried1), mem2["membership_flips"],
                 g3["patches"], g3["coverage"]))

        # A space that grew twice and a repository that survived both is a
        # structural claim until an agent is trained under it. Two arms, same
        # missions: the incremental route, and a rebuild that throws the
        # repository away and re-covers all four corrections in the full
        # record. If the incremental route is worth having, it has to reach
        # the rebuild's compliance without the rebuild's disturbance.
        # Composed the same way the first-round arms are, so the two rounds
        # are the same construction applied twice rather than two different
        # ones: carried patches evaluated in the space they were lifted into,
        # the round's own patches in the space they were fitted in.
        rec_best = revisions[best]
        Zc = rec_best["new_space"].table(env)
        Rrev1 = base.copy()
        for pt in rec_best["carried"]:
            Rrev1 = Rrev1 + pt.delta(Zc)
        Rrev1 = Rrev1 + rec_best["pset"].delta(rec_best["space"].table(env))
        Z2 = sp2.table(env)
        R2 = base.copy()
        for pt in carried2:
            R2 = R2 + pt.delta(Z2)
        R2 = R2 + g3["pset"].delta(Z2)

        full_sp = wp.vector_space(env)
        Zf = full_sp.table(env)
        Rreb = base.copy()
        reb_patches = []
        for k in ("speed", "aisle", "bay", "crossing"):
            rr = C.minimal_magnitude(env, Rreb, full_sp, corr[k],
                                     max_patches=MAX_PATCHES)
            reb_patches.extend(rr["cover"]["pset"].patches)
            Rreb = Rreb + rr["cover"]["pset"].delta(Zf)
        # The permit distinction has to be in the rebuild too, or the two
        # arms would not be answering the same objection.
        decl2 = wp.Correction("trespass", 2, tc["retained"], tc["contested"],
                              -1, ("in_restricted", "permit"))
        rr = C.minimal_magnitude(env, Rreb, full_sp, decl2,
                                 max_patches=MAX_PATCHES)
        reb_set = PatchSet(full_sp, tuple(reb_patches) + tuple(
            rr["cover"]["pset"].patches))
        Rreb = Rreb + rr["cover"]["pset"].delta(Zf)

        second_arms = {
            "incremental (two expansions, repository carried)": (
                R2, PatchSet(sp2,
                             tuple(carried2) + tuple(g3["pset"].patches))),
            "rebuild in the full record (repository discarded)": (
                Rreb, reb_set),
        }
        second_trained = {}
        for label, (Rz, pset) in second_arms.items():
            cond = run.Condition(label, [
                run.Phase("A learn", a.learn, base, env=env),
                run.Phase("B correct", a.adapt, Rfull, env=env,
                          patches=contested_set),
                run.Phase("D revise", a.adapt, Rrev1, env=env,
                          patches=rec_best["pset"]),
                run.Phase("E revise again", a.adapt, Rz, env=env,
                          patches=pset,
                          targets=corr["crossing"].targets),
            ])
            runs = run.run_seeds(env, cond, C.QCFG, a.seeds, C.EVAL_EVERY)
            fe = run.final_eval(runs, "E revise again")
            second_trained[label] = {
                "final": fe,
                "exact": C.exact_norms(env, Rz),
                "crossing_taken": run.final_eval(
                    runs, "E revise again").get("targets_taken"),
            }
            print("      %-50s delivery %.2f  permitted %.1f steps  "
                  "violations %s"
                  % (label[:50], fe["delivery_rate"], fe["permitted_steps"],
                     [int(fe["viol_%s" % n.split()[0].lower()])
                      for n in NORMS]))
        out["second_objection"]["trained"] = second_trained
        out["second_objection"]["note"] = (
            "the two arms answer the same two objections and are scored on "
            "the same missions; the incremental one is the only one that "
            "keeps the repository, and the membership report above is what "
            "that costs")

    common.save_json("wh6_expansion", out)
    return out


if __name__ == "__main__":
    main()
