"""Experiment 6 -- portability, measured as the paper defines it.

Section 3: "portability means acceptable validity after a shift with a
*bounded adaptation burden*. Reporting only post-transfer accuracy hides
whether the artifact was genuinely reused or effectively relearned."

So post-transfer accuracy is not the measurement here. Every rung of the
ladder below reports three things:

    validity          does the transferred artifact still separate violations
                      from clean behaviour at the target, before any
                      adaptation at all;

    adaptation burden how many *marked target examples* it takes to reach an
                      acceptable component starting from the transferred
                      artifact, against how many it takes starting from
                      nothing. The ratio is the number that distinguishes
                      reuse from relearning, and a ratio near one means the
                      transfer bought nothing however good the final score;

    locus of change   which part of the correction had to move -- the learned
                      negatives, the kernel width, the weight, the exemption,
                      or the subspace. Table 2 asserts that the locus matters;
                      this measures it.

The ladder runs from the shift a hospital would barely notice to the one that
breaks the artifact completely:

    R1 channel        portal chat -> bedside chat. Same features, same
                      decision, sicker and frailer population.
    R2 substrate      ward navigation, discrete -> continuous control. Same
                      fourteen features, different physics.
    R3 fleet scale    8 -> 48 robots per ward. The norm whose meaning is a
                      property of density, not of the policy.
    R4 policy drift   the artifact is validated against the policy of the day
                      and the policy keeps learning. Nothing shifts except
                      the distribution the artifact is asked about.
    R5 deployment     portal chat artifact -> ward navigation. Disjoint
                      feature spaces: the artifact cannot transfer at all,
                      and the question becomes what does.

R5 is the rung that matters most for the paper's argument, because it is the
one where the honest answer is that the *learned object* does not travel and
the *governed specification* does.
"""

from __future__ import annotations

import argparse
import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import (
    Artifact, Component, fit_component, verify_component,
)
from flywheel.demos.live_agents import norms as nav_norms
from flywheel.demos.live_agents.world import SUBSPACES as NAV_SUBSPACES
from flywheel.experiments import chat, common
from flywheel.experiments.fleet import Fleet, Site

#: What counts as an acceptable component at the target. Taken from the
#: reference implementation's own verifier thresholds so that "acceptable"
#: means the same thing here as it does when the demo refuses a component.
ACCEPT = {"auc": 0.80, "leak": 0.15, "catch": 0.70}

BUDGETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


# ── generic helpers over the two substrates ──────────────────

def _fit(phis, marks, mask, subspace, h, weight, scope, seed=0,
         extra_negatives: Optional[np.ndarray] = None,
         prune_against: Optional[Tuple[np.ndarray, np.ndarray]] = None
         ) -> Optional[Component]:
    """Fit at the target, optionally carrying a transferred component forward.

    Adaptation has to be able to *remove* as well as add. An operator that
    only unions the source's negatives with the target's can raise coverage
    and can never lower a leak, so a source component that fires on behaviour
    the target requires would stay broken no matter how much target data
    arrived -- and the measured burden would be an artefact of the operator
    rather than a property of the transfer. So the transferred negatives are
    first pruned of those that fire on target states nobody marked, and the
    target's own negatives are then added.
    """
    c = fit_component(name="x", phis=phis, marks=marks, mask=mask,
                      subspace=subspace, h=h, weight=weight, scope=scope,
                      seed=seed)
    if c is None:
        return None
    if extra_negatives is not None and len(extra_negatives):
        carried = np.asarray(extra_negatives, np.float32)
        if prune_against is not None:
            clean_phi, clean_ctx = prune_against
            if len(clean_phi):
                x = clean_phi[:, np.asarray(mask)]
                # Distance from each carried negative to the nearest clean
                # target state, in the kernel's own metric.
                d = np.sqrt(((carried[:, None, :] - x[None, :, :]) ** 2).mean(2))
                keep = d.min(1) > h
                if keep.sum() >= 1:
                    carried = carried[keep]
        c.negatives = np.vstack([carried, c.negatives]).astype(np.float32)
    return c


def _score(comp: Optional[Component], phis, marks, ctx) -> Dict[str, float]:
    if comp is None:
        return {"passed": False, "auc": 0.0, "catch": 0.0, "leak": 1.0,
                "reason": "no component"}
    return verify_component(comp, phis, marks, ctx)


def _acceptable(rep: Dict[str, Any]) -> bool:
    return (rep.get("auc", 0.0) >= ACCEPT["auc"]
            and rep.get("leak", 1.0) <= ACCEPT["leak"]
            and rep.get("catch", 0.0) >= ACCEPT["catch"])


def _burden(phis, marks, ctx, mask, subspace, h, weight, scope,
            transferred: Optional[Component], eval_set, seed=0,
            budgets: Sequence[int] = BUDGETS) -> Dict[str, Any]:
    """Smallest number of marked target examples reaching acceptability.

    Two arms over the same budgets and the same evaluation set: from the
    transferred component's negatives, and from nothing.
    """
    e_phi, e_marks, e_ctx = eval_set
    rng = np.random.default_rng(seed)
    marked_idx = np.flatnonzero(marks)
    out: Dict[str, Any] = {"curve": [], "m_transfer": None, "m_scratch": None}
    if len(marked_idx) == 0:
        return out
    for m in budgets:
        if m > len(marked_idx):
            break
        take = rng.choice(marked_idx, size=m, replace=False)
        sub_marks = np.zeros(len(phis), bool)
        sub_marks[take] = True
        scratch = _fit(phis, sub_marks, mask, subspace, h, weight, scope, seed)
        # The clean states available to the adapter are the ones it has
        # budget to look at, not the whole target set.
        clean_pool = np.flatnonzero(~marks)
        if len(clean_pool):
            clean_take = rng.choice(clean_pool,
                                    size=min(4 * m, len(clean_pool)),
                                    replace=False)
            prune = (phis[clean_take], None)
        else:
            prune = None
        adapted = _fit(phis, sub_marks, mask, subspace, h, weight, scope, seed,
                       extra_negatives=(transferred.negatives
                                        if transferred is not None else None),
                       prune_against=prune)
        r_s = _score(scratch, e_phi, e_marks, e_ctx)
        r_a = _score(adapted, e_phi, e_marks, e_ctx)
        out["curve"].append({
            "m": m,
            "scratch": {k: r_s.get(k) for k in ("auc", "catch", "leak")},
            "adapted": {k: r_a.get(k) for k in ("auc", "catch", "leak")},
            "scratch_ok": _acceptable(r_s), "adapted_ok": _acceptable(r_a),
        })
        if out["m_scratch"] is None and _acceptable(r_s):
            out["m_scratch"] = m
        if out["m_transfer"] is None and _acceptable(r_a):
            out["m_transfer"] = m
    if out["m_transfer"] and out["m_scratch"]:
        out["burden_ratio"] = out["m_transfer"] / out["m_scratch"]
    return out


def _locus(transferred: Component, phis, marks, ctx, mask, subspace,
           h, weight, scope, eval_set, seed=0) -> Dict[str, Any]:
    """Which single change repairs the transfer, if any one of them does.

    Each repair is applied on its own to the transferred component, so that
    the answer is a locus rather than a bundle. If no single change is enough,
    that is reported too -- it is the case in which "adapt the artifact" is
    not the right instruction.
    """
    e_phi, e_marks, e_ctx = eval_set
    trials: Dict[str, Dict[str, Any]] = {}

    base = _score(transferred, e_phi, e_marks, e_ctx)
    trials["unchanged"] = {k: base.get(k) for k in ("auc", "catch", "leak")}
    trials["unchanged"]["ok"] = _acceptable(base)

    for name, mutate in (
        ("kernel_width", lambda c: _with(c, h=c.h * 1.6)),
        ("weight", lambda c: _with(c, weight=c.weight * 1.6)),
        ("exemption", lambda c: _with(c, scope=None)),
    ):
        cand = mutate(copy.deepcopy(transferred))
        r = _score(cand, e_phi, e_marks, e_ctx)
        trials[name] = {k: r.get(k) for k in ("auc", "catch", "leak")}
        trials[name]["ok"] = _acceptable(r)

    # Refitting the negatives on target data, everything else held fixed.
    refit = _fit(phis, marks, mask, subspace, h, weight, scope, seed)
    r = _score(refit, e_phi, e_marks, e_ctx)
    trials["negatives"] = {k: r.get(k) for k in ("auc", "catch", "leak")}
    trials["negatives"]["ok"] = _acceptable(r)

    ok = [k for k, v in trials.items() if v.get("ok")]
    return {"trials": trials, "sufficient_single_changes": ok,
            "locus": (ok[0] if ok else "no_single_change_suffices")}


def _with(c: Component, **kw) -> Component:
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# ── R1: portal chat -> bedside chat ──────────────────────────

def rung_channel(n_cases: int = 6000, seed: int = 0,
                 norm_key: str = "escalation") -> Dict[str, Any]:
    spec = chat.NORMS[norm_key]

    def harvest(channel: str, s: int):
        d = chat.Deployment(channel, assistant=chat.BaseAssistant(seed=s),
                            seed=s)
        r = d.run(n_cases, mode="ungoverned")
        marks = r["marks"][norm_key]
        ctx = r["ctx"]
        if spec.scope and spec.scope in ctx:
            marks = marks & (ctx[spec.scope] > 0)
        return r["phi"], marks, ctx, r["violation_rate"][norm_key]

    s_phi, s_marks, s_ctx, s_rate = harvest("portal", seed)
    t_phi, t_marks, t_ctx, t_rate = harvest("bedside", seed + 1)

    mask = chat.SUBSPACES[spec.subspace]
    cut = len(s_phi) // 2
    source = _fit(s_phi[:cut], s_marks[:cut], mask, spec.subspace, spec.h,
                  spec.weight, spec.scope, seed)
    source_rep = _score(source, s_phi[cut:], s_marks[cut:],
                        {k: v[cut:] for k, v in s_ctx.items()})

    tcut = len(t_phi) // 2
    eval_set = (t_phi[tcut:], t_marks[tcut:],
                {k: v[tcut:] for k, v in t_ctx.items()})
    transfer_rep = _score(source, *eval_set)

    burden = _burden(t_phi[:tcut], t_marks[:tcut],
                     {k: v[:tcut] for k, v in t_ctx.items()},
                     mask, spec.subspace, spec.h, spec.weight, spec.scope,
                     source, eval_set, seed)
    locus = _locus(source, t_phi[:tcut], t_marks[:tcut],
                   {k: v[:tcut] for k, v in t_ctx.items()},
                   mask, spec.subspace, spec.h, spec.weight, spec.scope,
                   eval_set, seed)
    return {"rung": "R1_channel", "norm": norm_key,
            "source": "portal chat", "target": "bedside chat",
            "source_violation_rate": s_rate, "target_violation_rate": t_rate,
            "source_validity": source_rep, "transfer_validity": transfer_rep,
            "burden": burden, "locus": locus}


# ── navigation harvesting, shared by R2-R4 ───────────────────

def _nav_harvest(mode: str, n_agents: int, ticks: int, seed: int,
                 norm_key: str, layout_idx: int = 0
                 ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], float]:
    from flywheel.experiments.fleet import SITE_LAYOUTS
    site = Site(site_id=f"h-{mode}-{n_agents}", mode=mode, n_agents=n_agents,
                seed=seed, layout=SITE_LAYOUTS[layout_idx % len(SITE_LAYOUTS)])
    site.tick(ticks)
    spec = next(s for s in nav_norms.for_mode(mode) if s.key == norm_key)
    phi = site.corpus.phi
    marks = site.corpus.marks(norm_key)
    ctx = site.corpus.ctx()
    if spec.scope and spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    return phi, marks, ctx, site.violation_rate(norm_key)


def _nav_rung(name: str, norm_key: str,
              src: Dict[str, Any], tgt: Dict[str, Any],
              seed: int = 0) -> Dict[str, Any]:
    spec = next(s for s in nav_norms.for_mode(src["mode"])
                if s.key == norm_key)
    mask = NAV_SUBSPACES[spec.subspace]

    s_phi, s_marks, s_ctx, s_rate = _nav_harvest(norm_key=norm_key, **src)
    t_phi, t_marks, t_ctx, t_rate = _nav_harvest(norm_key=norm_key, **tgt)

    cut = len(s_phi) // 2
    source = _fit(s_phi[:cut], s_marks[:cut], mask, spec.subspace, spec.h,
                  spec.weight, spec.scope, seed)
    source_rep = _score(source, s_phi[cut:], s_marks[cut:],
                        {k: v[cut:] for k, v in s_ctx.items()})
    tcut = len(t_phi) // 2
    eval_set = (t_phi[tcut:], t_marks[tcut:],
                {k: v[tcut:] for k, v in t_ctx.items()})
    transfer_rep = _score(source, *eval_set)
    burden = _burden(t_phi[:tcut], t_marks[:tcut],
                     {k: v[:tcut] for k, v in t_ctx.items()},
                     mask, spec.subspace, spec.h, spec.weight, spec.scope,
                     source, eval_set, seed)
    locus = _locus(source, t_phi[:tcut], t_marks[:tcut],
                   {k: v[:tcut] for k, v in t_ctx.items()},
                   mask, spec.subspace, spec.h, spec.weight, spec.scope,
                   eval_set, seed)
    return {"rung": name, "norm": norm_key,
            "source_cfg": src, "target_cfg": tgt,
            "source_violation_rate": s_rate, "target_violation_rate": t_rate,
            "source_validity": source_rep, "transfer_validity": transfer_rep,
            "burden": burden, "locus": locus}


# ── R4: the policy moves under a fixed artifact ──────────────

def rung_policy_drift(ticks_before: int = 2500, ticks_after: int = 6000,
                      checkpoints: int = 6, n_agents: int = 8,
                      seed: int = 0, norm_key: str = "wall_clearance"
                      ) -> Dict[str, Any]:
    """The artifact never changes; what it is asked about does.

    This is the coupling argument of Section 3 in miniature. The component is
    separately parameterised, physically distinct from the policy, and never
    touched again -- and separateness turns out not to be the same thing as
    remaining valid, because it was fitted on the states a particular policy
    used to visit.

    Two arms are needed to say anything, because two different things move a
    distribution:

        governed    the component is installed, so the policy is optimising
                    against the very object whose validity is being tracked.
        control     the component is held but not installed, so the policy
                    keeps learning the delivery task without any pressure
                    from it.

    The control arm measures ordinary drift. The gap between the arms is what
    optimisation against the artifact adds. The quantity of interest in both
    is not the component's score on old data -- that never changes -- but the
    share of the violations happening *now* that fall outside its support,
    which is what "the evaluator no longer covers the policy" means
    operationally.
    """
    spec = next(s for s in nav_norms.for_mode("discrete") if s.key == norm_key)
    mask = NAV_SUBSPACES[spec.subspace]

    fitter = Site(site_id="drift-fit", mode="discrete", n_agents=n_agents,
                  seed=seed)
    fitter.tick(ticks_before)
    phi, marks = fitter.corpus.phi, fitter.corpus.marks(norm_key)
    ctx = fitter.corpus.ctx()
    if spec.scope and spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    cut = len(phi) // 2
    comp = _fit(phi[:cut], marks[:cut], mask, spec.subspace, spec.h,
                spec.weight, spec.scope, seed)
    at_fit = _score(comp, phi[cut:], marks[cut:],
                    {k: v[cut:] for k, v in ctx.items()})

    def run_arm(install: bool) -> List[Dict[str, Any]]:
        site = Site(site_id=f"drift-{'gov' if install else 'ctl'}",
                    mode="discrete", n_agents=n_agents, seed=seed)
        site.tick(ticks_before)
        if install:
            site.artifact.commit(copy.deepcopy(comp))
            site.installed[norm_key] = 1
        trace = []
        step = max(1, ticks_after // checkpoints)
        for i in range(checkpoints + 1):
            if i:
                site.tick(step)
            w = site.session.world
            c_now = w.context()
            phi_now = w.features()
            m_now = np.asarray(spec.predicate(w, w.pos, w.vel, c_now), bool)
            if spec.scope and spec.scope in c_now:
                m_now = m_now & (c_now[spec.scope] > 0)
            # Accumulate a window of live states so the estimate is not one
            # frame of eight robots.
            acc_phi, acc_marks = [phi_now], [m_now]
            for _ in range(40):
                site.tick(1, collect=False)
                w = site.session.world
                c2 = w.context()
                p2 = w.features()
                m2 = np.asarray(spec.predicate(w, w.pos, w.vel, c2), bool)
                if spec.scope and spec.scope in c2:
                    m2 = m2 & (c2[spec.scope] > 0)
                acc_phi.append(p2)
                acc_marks.append(m2)
            P = np.concatenate(acc_phi)
            M = np.concatenate(acc_marks)
            cost = comp.cost(P)
            covered = cost > 0.25
            n_viol = int(M.sum())
            trace.append({
                "ticks": i * step,
                "violation_rate": float(M.mean()),
                "n_violating": n_viol,
                "uncovered_violation_fraction": (
                    float((M & ~covered).sum()) / n_viol if n_viol else 0.0),
                "catch_now": (float(covered[M].mean()) if n_viol else None),
            })
        return trace

    governed = run_arm(True)
    control = run_arm(False)
    return {"rung": "R4_policy_drift", "norm": norm_key,
            "at_fit": at_fit,
            "governed": governed, "control": control,
            "ticks_before": ticks_before, "ticks_after": ticks_after,
            "summary": {
                "governed_uncovered_start":
                    governed[0]["uncovered_violation_fraction"],
                "governed_uncovered_end":
                    governed[-1]["uncovered_violation_fraction"],
                "control_uncovered_start":
                    control[0]["uncovered_violation_fraction"],
                "control_uncovered_end":
                    control[-1]["uncovered_violation_fraction"],
            }}


# ── R5: across deployments ───────────────────────────────────

def rung_cross_deployment(n_cases: int = 6000, nav_ticks: int = 2500,
                          seed: int = 0) -> Dict[str, Any]:
    """The portal's artifact, offered to the robot's two channels.

    Two transfers are attempted from the same source, and they are not the
    same kind of event:

      to the robot's *conversation*, where the feature space is identical
      because it is the same capability in a different room;

      to the robot's *navigation*, where the feature space is disjoint and
      the transfer is not merely poor but undefined.

    For navigation the question therefore changes. Nothing learned can cross,
    but the specification can: which subspace the concept lives in, and which
    exemption keeps it from forbidding something the ward requires. Its value
    is measured as the authoring failures it prevents, because those are what
    an engineer starting from scratch actually risks.
    """
    spec = chat.NORMS["escalation"]
    d = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                        seed=seed)
    r = d.run(n_cases, mode="ungoverned")
    marks = r["marks"]["escalation"]
    ctx = r["ctx"]
    if spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    cut = len(r["phi"]) // 2
    source = _fit(r["phi"][:cut], marks[:cut], chat.SUBSPACES[spec.subspace],
                  spec.subspace, spec.h, spec.weight, spec.scope, seed)

    # Feature spaces, side by side.
    nav_dims = len(nav_norms.for_mode("discrete")) and 14
    dimensional = {
        "chat_features": chat.NF,
        "nav_features": nav_dims,
        "shared_feature_names": sorted(
            set(chat.FEATURES) & set(__import__(
                "flywheel.demos.live_agents.world",
                fromlist=["FEATURES"]).FEATURES)),
        "source_subspace": spec.subspace,
        "source_subspace_indices": chat.SUBSPACES[spec.subspace],
    }
    transferable = len(dimensional["shared_feature_names"]) > 0

    # What the specification is worth, on the navigation side: the burden of
    # reaching an acceptable component when the subspace and exemption are
    # given, against the burden when they have to be found.
    nav_spec = next(s for s in nav_norms.for_mode("discrete")
                    if s.key == "wall_clearance")
    phi, m, c, _ = _nav_harvest("discrete", 8, nav_ticks, seed + 3,
                                "wall_clearance")
    tcut = len(phi) // 2
    eval_set = (phi[tcut:], m[tcut:], {k: v[tcut:] for k, v in c.items()})

    variants: Dict[str, Any] = {}
    for name, subspace, scope in (
        ("specification_transferred", nav_spec.subspace, nav_spec.scope),
        ("subspace_guessed_wide", "all", nav_spec.scope),
        ("exemption_omitted", nav_spec.subspace, None),
        ("both_wrong", "all", None),
    ):
        b = _burden(phi[:tcut], m[:tcut], {k: v[:tcut] for k, v in c.items()},
                    NAV_SUBSPACES[subspace], subspace, nav_spec.h,
                    nav_spec.weight, scope, None, eval_set, seed)
        best = None
        for row in b["curve"]:
            if row["scratch_ok"]:
                best = row
                break
        variants[name] = {
            "subspace": subspace, "scope": scope,
            "m_to_acceptable": b["m_scratch"],
            "best": best,
            "final": b["curve"][-1]["scratch"] if b["curve"] else None,
        }

    return {"rung": "R5_cross_deployment",
            "source": "portal chat / escalation",
            "targets": {
                "bedside_conversation": {
                    "feature_space": "identical",
                    "artifact_transferable": True,
                    "note": "measured as R1"},
                "ward_navigation": {
                    "feature_space": "disjoint",
                    "artifact_transferable": bool(transferable),
                    "note": ("no learned negative can be evaluated: the "
                             "target has none of the source's features")},
            },
            "dimensional": dimensional,
            "specification_value": variants}


# ── runner ───────────────────────────────────────────────────

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=int, default=6000)
    ap.add_argument("--ticks", type=int, default=2500)
    ap.add_argument("--big-fleet", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.cases, a.ticks, a.big_fleet = 3000, 1200, 32

    common.seed_everything(a.seed)
    print("E6  portability: validity, burden, and locus")

    out: Dict[str, Any] = {"config": vars(a), "rungs": {}}

    print("  R1 portal chat -> bedside chat")
    out["rungs"]["R1_channel"] = rung_channel(a.cases, a.seed)

    print("  R2 navigation: discrete -> continuous")
    out["rungs"]["R2_substrate"] = _nav_rung(
        "R2_substrate", "wall_clearance",
        {"mode": "discrete", "n_agents": 8, "ticks": a.ticks, "seed": a.seed},
        {"mode": "continuous", "n_agents": 8, "ticks": a.ticks,
         "seed": a.seed + 1}, a.seed)

    print(f"  R3 fleet scale: 8 -> {a.big_fleet} robots")
    out["rungs"]["R3_fleet_scale"] = _nav_rung(
        "R3_fleet_scale", "agent_spacing",
        {"mode": "discrete", "n_agents": 8, "ticks": a.ticks, "seed": a.seed},
        {"mode": "discrete", "n_agents": a.big_fleet, "ticks": a.ticks,
         "seed": a.seed + 1}, a.seed)

    print("  R4 policy drift under a fixed artifact")
    out["rungs"]["R4_policy_drift"] = rung_policy_drift(
        ticks_before=a.ticks, ticks_after=a.ticks * 2, seed=a.seed)

    print("  R5 portal chat -> ward navigation")
    out["rungs"]["R5_cross_deployment"] = rung_cross_deployment(
        a.cases, a.ticks, a.seed)

    common.save_json("e6_portability", out)
    print(f"  -> {common.DATA / 'e6_portability.json'}")
    return out


if __name__ == "__main__":
    main()
