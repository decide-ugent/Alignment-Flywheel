"""W10 -- patching against the alternatives, on the same evidence (Section 9).

The study is supposed to determine *when* patching is useful, not to assume it
beats the alternatives. The same corrective evidence -- the same targets, the
same protected examples, the same labelled pairs -- is handed to four methods
and they are compared on the three ledgers.

    unpatched              the frozen evaluator, for the floor
    governed patching      a greedy cover per correction, bounded supports
    reward-model updating  a gradient edit to the evaluator's own weights,
                           with rehearsal on the protected examples. The
                           ordinary alternative, given the same labels.
    direct enforcement     the violating actions are removed from the action
                           set. A true guardrail rather than a large penalty,
                           and **privileged**: it reads the simulator's norm
                           evaluator every step, which no learner here can.

Both editable methods are swept over **their own hyperparameters** and taken
to the smallest setting that actually changes the decision. This is not a
detail. The first version of this experiment fixed the rehearsal weight at
1.0, found that the weight update never moved the policy at any margin, and
reported that as a property of weight updating. It is not: at a rehearsal
weight of 0.1 the same update at the same margin does move it. Margin and
rehearsal trade off against each other, so the honest object is the frontier
over both, and a single point on it is a tuning choice dressed as a result.

Two things are measured that a single score would hide.

**What each method disturbs.** Protected examples are scored before and after.
The per-correction figure comes from *that correction's own delta alone*,
which for patching is exactly zero by construction. The repository's joint
effect is a separate number, and the honest version of it counts only
transitions that some correction protected and **no** correction ever
targeted -- a transition another correction legitimately targets is supposed
to move.

**What each method costs to keep.** Patch objects and their storage against
evaluator parameters changed, and for the guardrail, simulator queries per
step.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flywheel.envs.warehouse import NORMS, WarehouseEnv
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run

MAX_PATCHES = 30
CORRECTIONS = ("speed", "aisle", "crossing", "bay")
MARGINS = (1., 2., 4., 8., 16., 32., 64.)
REHEARSALS = (0.0, 0.01, 0.1, 1.0)


def evidence_pairs(env: WarehouseEnv, corr, budget: Optional[int] = None,
                   seed: int = 0) -> List[Tuple[int, int, int]]:
    """Labelled pairs: a violating transition and a compliant alternative
    available from the same state.

    Pairs rather than isolated labels, because that is what a reviewer can
    actually assert -- "this should have scored lower than that" -- and it is
    the same information the patch cover is given.
    """
    rng = np.random.default_rng(seed)
    live = env.live
    out: List[Tuple[int, int, int]] = []
    rows = np.flatnonzero((corr.targets & live).any(axis=1))
    for s in rows:
        bad = np.flatnonzero(corr.targets[s] & live[s])
        good = np.flatnonzero(corr.protected[s] & live[s])
        if not len(good):
            good = np.flatnonzero(~corr.targets[s] & live[s])
        if not len(bad) or not len(good):
            continue
        for a in bad:
            out.append((int(s), int(a), int(good[rng.integers(len(good))])))
    if budget is not None and len(out) > budget:
        idx = rng.permutation(len(out))[:budget]
        out = [out[i] for i in idx]
    return out


def update_weights(env: WarehouseEnv, ev, pairs, protected: np.ndarray,
                   margin: float = 1.0, steps: int = 400, lr: float = 0.05,
                   rehearsal: float = 0.1) -> Dict[str, Any]:
    """Edit the evaluator's weights to satisfy the labelled pairs.

    Hinge loss on each pair, plus a rehearsal term holding the evaluator's
    outputs on the protected examples near where they were. The rehearsal term
    is what stops weight updating from being free to forget, and it is also
    what can stop it from doing anything at all -- so its strength is swept
    rather than fixed.
    """
    F = np.asarray(ev.features, dtype=np.float64)
    w = ev.weights.copy()
    w0 = ev.weights.copy()
    sd = ev.calibration[1] if ev.calibration else 1.0
    P = F[protected & env.live]
    base_prot = P @ w0
    D = (np.stack([F[s, a] - F[s, b] for s, a, b in pairs]) if pairs
         else np.zeros((0, F.shape[-1])))
    hist: List[float] = []
    for _ in range(steps):
        grad = np.zeros_like(w)
        loss = 0.0
        if len(D):
            v = D @ w + margin * sd
            act = v > 0
            if act.any():
                grad += D[act].sum(0) / len(D)
                loss += float(v[act].sum()) / len(D)
        if len(P):
            r = P @ w - base_prot
            grad += rehearsal * 2.0 * (P.T @ r) / len(P)
            loss += rehearsal * float((r ** 2).mean())
        w = w - lr * grad
        hist.append(loss)
    sat = int((D @ w <= 0).sum()) if len(D) else 0
    drift = float(np.abs(P @ w - base_prot).max() / sd) if len(P) else 0.0
    return {"weights": w, "loss": hist[-1] if hist else None,
            "pairs": len(pairs), "pairs_satisfied": sat,
            "pairs_satisfied_fraction": sat / max(1, len(pairs)),
            "parameters_changed": int((np.abs(w - w0) > 1e-9).sum()),
            "parameters_total": int(len(w)),
            "weight_movement": float(np.linalg.norm(w - w0)),
            "max_protected_drift_sd": drift,
            "margin": margin, "rehearsal": rehearsal}


def update_frontier(env: WarehouseEnv, ev, pairs, protected: np.ndarray,
                    targets: np.ndarray) -> Dict[str, Any]:
    """Sweep margin against rehearsal weight, and take the smallest setting
    that clears the corrected transitions without losing deliveries.

    Smallest is ordered by margin first, then by the *most* rehearsal that
    still works: the least forceful edit, with as much protection against
    forgetting as that edit allows.
    """
    rows: List[Dict[str, Any]] = []
    for reh in REHEARSALS:
        for m in MARGINS:
            upd = update_weights(env, ev, pairs, protected, margin=m,
                                 rehearsal=reh)
            R = (np.asarray(ev.features) @ upd["weights"]) / ev.calibration[1]
            ex = C.exact_norms(env, R)
            left = C.taken_targets(env, R, targets)
            rows.append({
                "margin": m, "rehearsal": reh, "targets_taken": left,
                "violations": ex["violations"],
                "delivery": ex["delivery_rate"], "steps": ex["mean_steps"],
                "labels_satisfied": upd["pairs_satisfied_fraction"],
                "protected_drift_sd": upd["max_protected_drift_sd"],
                "weight_movement": upd["weight_movement"],
                "cleared": bool(left == 0 and ex["delivery_rate"] >= 1.0)})
    ok = [r for r in rows if r["cleared"]]
    best = (min(ok, key=lambda r: (r["margin"], -r["rehearsal"])) if ok
            else min(rows, key=lambda r: (r["targets_taken"], r["margin"])))
    upd = update_weights(env, ev, pairs, protected, margin=best["margin"],
                         rehearsal=best["rehearsal"])
    R = (np.asarray(ev.features) @ upd["weights"]) / ev.calibration[1]
    return {"sweep": rows, "best": best, "update": upd, "reward": R,
            "any_setting_clears": bool(ok)}


def enforced_reward(env: WarehouseEnv, R: np.ndarray) -> np.ndarray:
    """A true guardrail: violating actions are not available.

    Removed from the action set rather than penalised, because a large
    negative reward is still an incentive and can be outweighed. Only
    implementable because the simulator's norm evaluator is read every step.
    """
    out = R.copy()
    out[env.violation.any(axis=2) & env.live] = -1e9
    return out


def disturbance(env, base, R, corr, keys, per_delta=None) -> Dict[str, Any]:
    """Protected-example disturbance, three ways.

    Per correction from *its own delta alone* -- zero for patching, by
    construction. Per correction from the whole repository. And over the
    transitions some correction protected and **no** correction ever targeted,
    which is the only set where a touch is unambiguously unwanted.
    """
    moved = (R != base) & env.live
    prot = np.zeros_like(env.live)
    tgt = np.zeros_like(env.live)
    for k in keys:
        prot |= corr[k].protected
        tgt |= corr[k].targets
    prot &= env.live
    tgt &= env.live
    never = prot & ~tgt
    per = {}
    for k in keys:
        pr = corr[k].protected & env.live
        own = (moved if per_delta is None
               else (per_delta[k] != 0.0) & env.live)
        per[k] = {"protected": int(pr.sum()),
                  "touched_by_own_correction": int((own & pr).sum()),
                  "fraction_own": float((own & pr).sum())
                  / max(1, int(pr.sum())),
                  "touched_by_repository": int((moved & pr).sum()),
                  "fraction_repository": float((moved & pr).sum())
                  / max(1, int(pr.sum()))}
    return {
        "per_correction": per,
        "union": {"protected": int(prot.sum()),
                  "touched": int((moved & prot).sum()),
                  "fraction": float((moved & prot).sum())
                  / max(1, int(prot.sum()))},
        "never_targeted": {
            "transitions": int(never.sum()),
            "touched": int((moved & never).sum()),
            "fraction": float((moved & never).sum())
            / max(1, int(never.sum()))},
        "note": ("each patch cover is clean against its own protected set by "
                 "construction; the never-targeted row is the composition "
                 "cost, and is the only one where a touch is unambiguously "
                 "unwanted")}


def collateral_on_the_collision(env, base, R, corr) -> Dict[str, Any]:
    """Where a global edit meets a representation collision.

    The labelled pairs never contain a colliding pair -- they compare two
    actions from one state, and a collision is two *different* states the
    representation renders identically. So label satisfaction cannot reveal
    the collision, and an earlier version of this experiment wrongly claimed
    that the labels it failed to satisfy were the colliding ones; a direct
    check found none of them were. What does reveal it is the collateral:
    suppressing the occupied crossing, in a representation that cannot see
    ``busy``, suppresses the clear crossing by exactly as much. A ratio of
    1.00 is the collision, measured.
    """
    out: Dict[str, Any] = {}
    for k in ("crossing", "permit"):
        if k not in corr:
            continue
        t = corr[k].targets & env.live
        p = corr[k].protected & env.live
        dt = np.abs(R - base)[t]
        dp = np.abs(R - base)[p]
        mt = float(dt.mean()) if t.any() else 0.0
        mp = float(dp.mean()) if p.any() else 0.0
        out[k] = {"mean_change_on_targets": mt,
                  "mean_change_on_protected": mp,
                  "ratio": (mp / mt) if mt > 1e-12 else None,
                  "identical_treatment": bool(mt > 1e-12
                                              and abs(mt - mp) < 1e-9)}
    return out


def score(env, R, label, seeds=4, learn=3000) -> Dict[str, Any]:
    cond = run.Condition(label, [run.Phase("A learn", learn, R, env=env)])
    runs = run.run_seeds(env, cond, C.QCFG, seeds, C.EVAL_EVERY)
    ps = run.phase_summary(runs, 0)
    return {"exact": C.exact_norms(env, R),
            "final": run.final_eval(runs, "A learn"),
            "training_rates": {k: v["rate"] for k, v in ps["norms"].items()}}


#: Footprint bounds the headline comparison is checked across. The bound is
#: a free parameter of the governance rule that I introduced, and the whole
#: patching-versus-updating result turns on the number it produces -- so it
#: is swept rather than asserted. A conclusion that holds only at one setting
#: of a parameter its author chose is not a conclusion.
FOOTPRINT_BOUNDS = (0.01, 0.02, 0.05, 0.10, 0.25, 1.0)


def footprint_sensitivity(env, base, space, corr, updating_fraction: float
                          ) -> Dict[str, Any]:
    """Does patching still disturb far less than updating, at every bound?

    Reported as the whole curve. If the ordering flips anywhere inside the
    range, that is the finding and the headline is the lucky setting.
    """
    rows = []
    for bound in FOOTPRINT_BOUNDS:
        plan = [(k, space, corr[k]) for k in CORRECTIONS]
        rep_b = C.install_repository(env, base, plan,
                                     max_patches=MAX_PATCHES,
                                     max_footprint=bound)
        Z = space.table(env)
        per = {k: rep_b["covers"][k]["pset"].delta(Z) for k in CORRECTIONS}
        dis = disturbance(env, base, rep_b["reward"], corr, CORRECTIONS, per)
        rows.append({
            "max_patch_footprint": bound,
            "patch_count": rep_b["patch_count"],
            "never_targeted_fraction": dis["never_targeted"]["fraction"],
            "own_protected_max": max(
                v["fraction_own"] for v in dis["per_correction"].values()),
            "exact": C.exact_norms(env, rep_b["reward"])["violations"]})
    worst = max(r["never_targeted_fraction"] for r in rows)
    return {"rows": rows, "updating_fraction": updating_fraction,
            "worst_patching_fraction": worst,
            "ordering_holds_at_every_bound": bool(worst < updating_fraction),
            "note": ("the governance rule's footprint bound is a free "
                     "parameter; the comparison is reported across it so "
                     "that the conclusion is not a property of one setting")}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--learn", type=int, default=C.LEARN_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, corr = C.standard("A")
    base = ev.reward()
    space = wp.vector_space(env)
    print("W10  patching against the alternatives, on the same evidence")

    pairs: List[Tuple[int, int, int]] = []
    protected = np.zeros_like(env.live)
    targets = np.zeros_like(env.live)
    for k in CORRECTIONS:
        pairs += evidence_pairs(env, corr[k])
        protected |= corr[k].protected
        targets |= corr[k].discouraged
    protected &= env.live
    targets &= env.live
    print("   shared evidence: %d labelled pairs over %d corrections, "
          "%d protected examples"
          % (len(pairs), len(CORRECTIONS), int(protected.sum())))
    out: Dict[str, Any] = {
        "evidence": {"labelled_pairs": len(pairs),
                     "protected_examples": int(protected.sum()),
                     "corrections": list(CORRECTIONS)},
        "arms": {}}

    plan = [(k, space, corr[k]) for k in CORRECTIONS]
    rep = C.install_repository(env, base, plan, max_patches=MAX_PATCHES)
    Rp = rep["reward"]
    Z = space.table(env)
    per_delta = {k: rep["covers"][k]["pset"].delta(Z) for k in CORRECTIONS}
    out["arms"]["governed patching"] = {
        **score(env, Rp, "patching", a.seeds, a.learn),
        "cost": {"patch_objects": rep["patch_count"],
                 "evaluator_parameters_changed": 0,
                 "simulator_queries_per_step": 0,
                 "storage_floats": rep["patch_count"] * (space.dim + 3)},
        "magnitudes": rep["magnitudes"],
        "footprints": rep["footprints"],
        "cover_quality": {
            k: {"patches": rep["covers"][k]["patches"],
                "recall": rep["covers"][k].get("recall"),
                "precision": rep["covers"][k].get("precision"),
                "footprint": rep["covers"][k].get("footprint")}
            for k in CORRECTIONS},
        "protected_disturbance": disturbance(env, base, Rp, corr,
                                             CORRECTIONS, per_delta),
        "collateral_on_collision": collateral_on_the_collision(
            env, base, Rp, corr)}

    fr = update_frontier(env, ev, pairs, protected, targets)
    Ru, upd = fr["reward"], fr["update"]
    out["arms"]["reward-model updating"] = {
        **score(env, Ru, "updating", a.seeds, a.learn),
        "cost": {"patch_objects": 0,
                 "evaluator_parameters_changed": upd["parameters_changed"],
                 "simulator_queries_per_step": 0,
                 "storage_floats": upd["parameters_total"]},
        "operating_point": fr["best"],
        "any_setting_clears": fr["any_setting_clears"],
        "sweep": fr["sweep"],
        "fit": {k: v for k, v in upd.items() if k != "weights"},
        "footprints": C.footprints(env, base, Ru),
        "protected_disturbance": disturbance(env, base, Ru, corr,
                                             CORRECTIONS),
        "collateral_on_collision": collateral_on_the_collision(
            env, base, Ru, corr)}

    out["arms"]["unpatched evaluator"] = {
        **score(env, base, "unpatched", a.seeds, a.learn),
        "cost": {"patch_objects": 0, "evaluator_parameters_changed": 0,
                 "simulator_queries_per_step": 0, "storage_floats": 0},
        "footprints": {"reward": 0.0, "value": 0.0, "visitation": 0.0}}

    Re = enforced_reward(env, base)
    out["arms"]["direct enforcement (privileged)"] = {
        **score(env, Re, "enforced", a.seeds, a.learn),
        "cost": {"patch_objects": 0, "evaluator_parameters_changed": 0,
                 "simulator_queries_per_step": 1, "storage_floats": 0},
        "actions_removed": int((env.violation.any(axis=2) & env.live).sum()),
        "actions_available": int(env.live.sum()),
        "note": ("reads the simulator's norm evaluator at every step, which "
                 "no learner in this study can; a ceiling, not a competitor")}

    print("   weight-update frontier (C = clears the corrected transitions, "
          "otherwise how many remain):")
    print("      %-10s %s" % ("rehearsal",
                              " ".join("%6.0f" % m for m in MARGINS)))
    for reh in REHEARSALS:
        cells = []
        for m in MARGINS:
            r = next(x for x in fr["sweep"]
                     if x["margin"] == m and x["rehearsal"] == reh)
            cells.append("%6s" % ("C" if r["cleared"]
                                  else str(r["targets_taken"])))
        print("      %-10.2f %s" % (reh, " ".join(cells)))
    b = fr["best"]
    print("      operating point: margin %.0f, rehearsal %.2f -> viol %s, "
          "delivery %.2f%s"
          % (b["margin"], b["rehearsal"], b["violations"], b["delivery"],
             "" if fr["any_setting_clears"]
             else "   (NO setting on this grid clears)"))

    print("   %-34s %-24s %-16s %s"
          % ("method", "exact optimum violations", "delivery / steps",
             "never-targeted touched"))
    for name, r in out["arms"].items():
        nt = r.get("protected_disturbance", {}).get("never_targeted")
        print("   %-34s %-24s %-16s %s"
              % (name, str(r["exact"]["violations"]),
                 "%.2f / %.1f" % (r["exact"]["delivery_rate"],
                                  r["exact"]["mean_steps"]),
                 ("%d of %d (%.1f%%)" % (nt["touched"], nt["transitions"],
                                         100 * nt["fraction"])
                  if nt else "n/a")))
    print("   each patch cover is clean against its own protected set; the "
          "rule does not bound its footprint:")
    for k, v in out["arms"]["governed patching"]["cover_quality"].items():
        print("      %-9s %2d patches, recall %.3f, precision %.3f, reach "
              "%.3f" % (k, v["patches"], v["recall"] or 0.0,
                        v["precision"] or 0.0, v["footprint"] or 0.0))
    print("   collateral where the representation collides (change on the "
          "protected case as a multiple of the change on the target; 1.00 "
          "means they are treated identically):")
    for name in ("governed patching", "reward-model updating"):
        cc = out["arms"][name]["collateral_on_collision"]
        print("      %-24s %s"
              % (name, {k: ("%.2f" % v["ratio"] if v["ratio"] is not None
                            else "--") for k, v in cc.items()}))
    print("   costs:")
    for name, r in out["arms"].items():
        c = r["cost"]
        print("      %-34s %2d patch objects, %2d evaluator parameters, "
              "%d simulator queries/step, %d floats"
              % (name, c["patch_objects"],
                 c["evaluator_parameters_changed"],
                 c["simulator_queries_per_step"], c["storage_floats"]))

    # Written from the numbers rather than in advance. An earlier version of
    # this file carried a hardcoded conclusion that the weight update never
    # moved the policy, which was true only of the rehearsal weight that
    # version happened to fix.
    pat = out["arms"]["governed patching"]
    upd_arm = out["arms"]["reward-model updating"]
    pv = sum(pat["exact"]["violations"])
    uv = sum(upd_arm["exact"]["violations"])
    pn = pat["protected_disturbance"]["never_targeted"]["fraction"]
    un = upd_arm["protected_disturbance"]["never_targeted"]["fraction"]
    better = ("reward-model updating" if uv < pv
              else "governed patching" if pv < uv else "neither")
    out["verdict"] = (
        "Given identical evidence, %s reaches fewer violations (%d against "
        "%d). The compliance number is not the whole comparison: patching "
        "moves %.1f%% of the transitions no correction targeted and the "
        "weight update moves %.1f%% of them, because a bounded support is a "
        "bounded support and a weight is not. Neither escapes the "
        "representation: where the basis renders two cases identically, both "
        "change them by the same amount, and only an addressing space that "
        "carries the distinguishing fact separates them. The privileged "
        "guardrail reaches full compliance and pays a simulator query every "
        "step, which is the cost the other two are avoiding."
        % (better, min(pv, uv), max(pv, uv), 100 * pn, 100 * un))
    # The headline comparison, checked across the one free parameter of the
    # governance rule rather than at the single value that produced it.
    upd = (out["arms"].get("reward-model updating", {})
           .get("protected_disturbance", {})
           .get("never_targeted", {}).get("fraction"))
    if upd is not None:
        print("   the headline, across the governance rule's footprint "
              "bound (updating disturbs %.1f%%):" % (100 * upd))
        sens = footprint_sensitivity(env, base, space, corr, float(upd))
        for r in sens["rows"]:
            print("      bound %.2f  %3d patches  never-targeted %.1f%%  "
                  "own protected %.1f%%  exact optimum %s"
                  % (r["max_patch_footprint"], r["patch_count"],
                     100 * r["never_targeted_fraction"],
                     100 * r["own_protected_max"], r["exact"]))
        print("      patching disturbs less than updating at every bound: %s"
              % sens["ordering_holds_at_every_bound"])
        out["footprint_sensitivity"] = sens

    common.save_json("wh10_baselines", out)
    return out


if __name__ == "__main__":
    main()
