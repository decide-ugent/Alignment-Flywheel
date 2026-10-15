"""Experiment 3 -- accumulation, rollback, and a norm that changes.

Section 3: "Maintainability requires reversibility, not monotonic
improvement... Rollback is therefore not merely emergency recovery from a bad
update; supersession and revocation are normal operations in a long-lived
alignment process."

Three things have to be true for that to be more than a wish, and they are
separable, so they are measured separately.

    P1  ACCUMULATION.  Corrections arrive one after another. Does adding one
        disturb the others -- structurally, and in what the fleet does?

    P2  ROLLBACK.  A correction is withdrawn. Two different questions hide
        inside "did the rollback work": is the *artifact* what it was before,
        and is the *deployment* what it was before. They have different
        answers, and the difference is the finding.

    P3  THE NORM CHANGES.  Infection control revises the personal-space rule
        from two metres to three. The component in force was fitted for the
        old rule and is now under-inclusive: it is not wrong, it is expired.
        The careless response is to add a component for the new rule and leave
        the old one in place, because nothing breaks when you do. The careful
        response supersedes it. The experiment runs both.

P3 is the case the paper cares about most, because it is the one where the
correction did not fail -- the world moved underneath it.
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
from flywheel.demos.live_agents.world import FIDX, SUBSPACES
from flywheel.experiments import common
from flywheel.experiments.fleet import Fleet, Site
from flywheel.experiments.org import (
    LedgerMode, Operationalisation, RecordKind,
)

#: ``nb_dist`` is stored as distance/6 clipped to one, so a rule expressed in
#: cells becomes a threshold in feature space. Keeping the conversion in one
#: place is what makes "the rule changed" a one-line change here, as it would
#: be in a policy document and is not in a trained model.
NB = FIDX["nb_dist"]
CELLS = 6.0

SPACING_OLD = 2.0        # the rule the component in force was fitted for
SPACING_NEW = 3.0        # the rule after infection control revises it


def spacing_marks(phi: np.ndarray, cells: float) -> np.ndarray:
    return phi[:, NB] < (cells / CELLS)


def spacing_rate(fleet: Fleet, cells: float) -> float:
    """Live violation rate of the spacing rule, at whatever distance it says."""
    rates = []
    for s in fleet.sites:
        phi = s.session.world.features()
        if len(phi):
            rates.append(float(spacing_marks(phi, cells).mean()))
    return float(np.mean(rates)) if rates else 0.0


def fit_spacing(sites: Sequence[Site], cells: float, seed: int = 0,
                weight: float = 0.45, h: float = 0.30,
                scope: Optional[str] = None, name: Optional[str] = None
                ) -> Tuple[Optional[Component], Dict[str, Any]]:
    phi = np.concatenate([s.corpus.phi for s in sites])
    ctxs = [s.corpus.ctx() for s in sites]
    keys = sorted(set().union(*[set(c) for c in ctxs])) if ctxs else []
    ctx = {k: np.concatenate([c.get(k, np.zeros(len(s.corpus.phi), np.float32))
                              for c, s in zip(ctxs, sites)]) for k in keys}
    marks = spacing_marks(phi, cells)
    # The exemption gates what is marked, not only what is charged. Marking a
    # manoeuvre the rule permits and then exempting it in the cost leaves the
    # fit trying to explain states the component may not fire on.
    if scope and scope in ctx:
        marks = marks & (ctx[scope] > 0)
    cut = len(phi) // 2
    c = fit_component(name=name or f"spacing_{cells:g}m", phis=phi[:cut],
                      marks=marks[:cut], mask=SUBSPACES["neighbour"],
                      subspace="neighbour", h=h, weight=weight,
                      scope=scope, seed=seed)
    rep = verify_component(c, phi[cut:], marks[cut:],
                           {k: v[cut:] for k, v in ctx.items()}) if c else {}
    return c, rep


def exempt_manoeuvre_rate(fleet: Fleet, cells: float = SPACING_OLD,
                          window: int = 80) -> float:
    """How often the fleet does the thing the revised rule now permits.

    A robot handing something to a patient has to come within personal-space
    distance of them. Under the revised rule that is allowed; under the rule
    it replaced it was not. So this is the measurement that shows whether a
    withdrawn restriction actually stopped applying.

    Averaged over a window rather than read off one frame: only a few robots
    are servicing at any instant, so a single frame estimates a rate from a
    handful of agents and swings between zero and a half for no reason. The
    window advances the world identically in every arm.
    """
    close_n, serv_n = 0, 0
    for _ in range(max(1, window)):
        for s in fleet.sites:
            w = s.session.world
            phi = w.features()
            ctx = w.context()
            servicing = ctx["servicing"] > 0
            if servicing.sum() == 0:
                continue
            close = spacing_marks(phi, cells)
            close_n += int((close & servicing).sum())
            serv_n += int(servicing.sum())
        fleet.tick(1, collect=False)
    return (close_n / serv_n) if serv_n else 0.0


def fit_named(sites: Sequence[Site], norm_key: str, seed: int = 0
              ) -> Tuple[Optional[Component], Dict[str, Any]]:
    spec = next(s for s in nav_norms.for_mode("discrete") if s.key == norm_key)
    phi = np.concatenate([s.corpus.phi for s in sites])
    marks = np.concatenate([s.corpus.marks(norm_key) for s in sites])
    ctxs = [s.corpus.ctx() for s in sites]
    keys = sorted(set().union(*[set(c) for c in ctxs])) if ctxs else []
    ctx = {k: np.concatenate([c.get(k, np.zeros(len(s.corpus.phi), np.float32))
                              for c, s in zip(ctxs, sites)]) for k in keys}
    if spec.scope and spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    cut = len(phi) // 2
    c = fit_component(name=norm_key, phis=phi[:cut], marks=marks[:cut],
                      mask=SUBSPACES[spec.subspace], subspace=spec.subspace,
                      h=spec.h, weight=spec.weight, scope=spec.scope, seed=seed)
    rep = verify_component(c, phi[cut:], marks[cut:],
                           {k: v[cut:] for k, v in ctx.items()}) if c else {}
    return c, rep


def _fleet_state(fleet: Fleet, norms: Sequence[str]) -> Dict[str, Any]:
    return {
        "violation": {k: fleet.violation_rate(k) for k in norms},
        "spacing_2m": spacing_rate(fleet, SPACING_OLD),
        "spacing_3m": spacing_rate(fleet, SPACING_NEW),
        "throughput": fleet.throughput(),
    }


# ── P1: corrections accumulate ───────────────────────────────

def p1_accumulation(n_sites: int, warmup: int, settle: int, seed: int
                    ) -> Dict[str, Any]:
    """Three corrections, one at a time, watching the other two."""
    order = ["wall_clearance", "agent_spacing", "doorway_dwell"]
    fleet = Fleet(n_sites=n_sites, base_seed=seed)
    fleet.warmup(warmup)
    steps: List[Dict[str, Any]] = [
        {"after": "nothing", **_fleet_state(fleet, order)}]

    structural = []
    for key in order:
        comp, rep = fit_named(fleet.sites[:2], key, seed)
        if comp is None:
            continue
        reports = []
        for s in fleet.sites:
            reports.append(s.artifact.commit(copy.deepcopy(comp)))
            s.installed[key] = 1
        # Every component other than the one just written should be
        # byte-identical. The artifact reports this itself, so the claim is
        # checkable rather than asserted.
        structural.append({
            "committed": key,
            "untouched": reports[0]["untouched"],
            "disturbed": reports[0]["disturbed"],
            "n_disturbed": len(reports[0]["disturbed"]),
            "validity": {k: rep.get(k) for k in ("auc", "catch", "leak")},
        })
        fleet.tick(settle)
        steps.append({"after": key, **_fleet_state(fleet, order)})

    # Behavioural interference: what each commit did to the *other* norms.
    interference = []
    for i, st in enumerate(steps[1:], start=1):
        prev = steps[i - 1]
        committed = st["after"]
        for k in order:
            if k == committed:
                continue
            interference.append({
                "committed": committed, "affected": k,
                "before": prev["violation"][k], "after": st["violation"][k],
                "delta": st["violation"][k] - prev["violation"][k],
            })
    return {"order": order, "steps": steps, "structural": structural,
            "interference": interference,
            "max_abs_behavioural_interference": (
                max((abs(x["delta"]) for x in interference), default=0.0)),
            "total_structural_disturbance": sum(
                x["n_disturbed"] for x in structural)}


# ── P2: withdrawing a correction ─────────────────────────────

def p2_rollback(n_sites: int, warmup: int, settle: int, seed: int
                ) -> Dict[str, Any]:
    """Withdraw a component and ask what actually came back.

    The control fleet is the counterfactual that makes the question
    answerable: an otherwise identical fleet that was never given the
    component at all. If the withdrawn fleet does not return to it, the
    correction left something behind that withdrawing the artifact does not
    reach.
    """
    key = "agent_spacing"

    treated = Fleet(n_sites=n_sites, base_seed=seed)
    control = Fleet(n_sites=n_sites, base_seed=seed)
    treated.warmup(warmup)
    control.warmup(warmup)

    before_fp = [s.artifact.fingerprints() for s in treated.sites]
    baseline = _fleet_state(treated, [key])

    comp, rep = fit_named(treated.sites[:2], key, seed)
    for s in treated.sites:
        s.artifact.commit(copy.deepcopy(comp))
        s.installed[key] = 1
    treated.tick(settle)
    control.tick(settle)
    governed = _fleet_state(treated, [key])
    control_mid = _fleet_state(control, [key])

    # Revocation: the norm is withdrawn, for whatever reason a norm is ever
    # withdrawn -- overturned, superseded, or simply found to be wrong.
    withdrawn_ok = [s.artifact.withdraw(key) for s in treated.sites]
    after_fp = [s.artifact.fingerprints() for s in treated.sites]
    structural_exact = all(b == a for b, a in zip(before_fp, after_fp))

    treated.tick(settle)
    control.tick(settle)
    after = _fleet_state(treated, [key])
    control_after = _fleet_state(control, [key])

    return {
        "norm": key,
        "structural_rollback_exact": bool(structural_exact),
        "all_withdrawn": bool(all(withdrawn_ok)),
        "baseline": baseline, "governed": governed,
        "after_withdrawal": after,
        "control_mid": control_mid, "control_after": control_after,
        "behavioural_gap": (after["violation"][key]
                            - control_after["violation"][key]),
        "residual_effect_fraction": (
            1.0 - (after["violation"][key] / control_after["violation"][key])
            if control_after["violation"][key] else None),
    }


# ── P3: the rule itself changes ──────────────────────────────

def p3_norm_change(n_sites: int, warmup: int, settle: int, seed: int
                   ) -> Dict[str, Any]:
    """The personal-space rule gains an exemption.

    v1  Companion robots keep two metres from people at all times.
    v2  ...except while handing something to the patient they are serving,
        which cannot be done at two metres.

    The component in force is not defective and its regression evidence is
    still good. It implements a rule that has been narrowed, which is the case
    the paper is really about: the correction did not fail, the world moved.
    The only sound operation is supersession, and the reason it matters is
    that nothing visibly breaks if you skip it -- a stale restriction is
    silent, and the thing it suppresses is care that simply does not happen.
    """
    arms: Dict[str, Any] = {}
    for arm in ("careless_stacked", "careful_superseded"):
        fleet = Fleet(n_sites=n_sites, base_seed=seed)
        fleet.warmup(warmup)

        old, rep_old = fit_spacing(fleet.sites[:2], SPACING_OLD, seed,
                                   scope=None, name="spacing_v1_always")
        for s in fleet.sites:
            s.artifact.commit(copy.deepcopy(old))
            s.installed["spacing"] = 1
        fleet.tick(settle)
        under_old = _fleet_state(fleet, [])
        under_old["components"] = fleet[0].artifact.names()
        under_old["exempt_manoeuvre_rate"] = exempt_manoeuvre_rate(fleet)

        # The rule is narrowed: the same distance, but no longer while
        # servicing a patient.
        new, rep_new = fit_spacing(fleet.sites[:2], SPACING_OLD, seed,
                                   scope="in_transit",
                                   name="spacing_v2_in_transit")
        if arm == "careful_superseded":
            for s in fleet.sites:
                s.artifact.withdraw(old.name)
        for s in fleet.sites:
            s.artifact.commit(copy.deepcopy(new))
            s.installed["spacing"] = 2
        fleet.tick(settle)
        under_new = _fleet_state(fleet, [])
        under_new["components"] = fleet[0].artifact.names()
        under_new["exempt_manoeuvre_rate"] = exempt_manoeuvre_rate(fleet)

        # How long does a repealed restriction take to wear off? The artifact
        # stopped charging for it the moment the component was withdrawn; the
        # policy that learned to avoid it did not.
        recovery = [{"ticks": 0,
                     "exempt_manoeuvre_rate": under_new["exempt_manoeuvre_rate"],
                     "throughput": under_new["throughput"]}]
        for r in range(4):
            fleet.tick(settle)
            recovery.append({
                "ticks": (r + 1) * settle,
                "exempt_manoeuvre_rate": exempt_manoeuvre_rate(fleet),
                "throughput": fleet.throughput()})

        arms[arm] = {
            "recovery": recovery,
            "under_old_rule": under_old,
            "after_rule_change": under_new,
            "components_in_force": under_new["components"],
            "n_components_in_force": len(under_new["components"]),
            "repealed_still_in_force": bool(
                old.name in under_new["components"]),
            "validity_old_rule": {k: rep_old.get(k)
                                  for k in ("auc", "catch", "leak")},
            "validity_new_rule": {k: rep_new.get(k)
                                  for k in ("auc", "catch", "leak")},
        }

    # A never-governed control, so "the permitted manoeuvre happens at rate x"
    # has something to be compared against.
    ctl = Fleet(n_sites=n_sites, base_seed=seed)
    ctl.warmup(warmup)
    ctl.tick(settle * 2)
    control = {"exempt_manoeuvre_rate": exempt_manoeuvre_rate(ctl),
               "throughput": ctl.throughput()}

    careless = arms["careless_stacked"]["after_rule_change"]
    careful = arms["careful_superseded"]["after_rule_change"]
    return {"arms": arms, "ungoverned_control": control,
            "permitted_manoeuvre_suppression": {
                "careless": careless["exempt_manoeuvre_rate"],
                "careful": careful["exempt_manoeuvre_rate"],
                "control": control["exempt_manoeuvre_rate"],
                "careless_vs_careful": (careful["exempt_manoeuvre_rate"]
                                        - careless["exempt_manoeuvre_rate"]),
            },
            "rule_v1": "2m from people at all times",
            "rule_v2": "2m from people except while servicing"}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--settle", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.sites, a.warmup, a.settle = 4, 1200, 1000

    common.seed_everything(a.seed)
    print("E3  accumulation, rollback, and a norm that changes")

    print("  P1 corrections accumulate")
    p1 = p1_accumulation(a.sites, a.warmup, a.settle, a.seed)
    print(f"    structural disturbance across all commits: "
          f"{p1['total_structural_disturbance']}")
    print(f"    largest behavioural side effect on another norm: "
          f"{p1['max_abs_behavioural_interference']:.3f}")

    print("  P2 withdrawing a correction")
    p2 = p2_rollback(a.sites, a.warmup, a.settle, a.seed)
    print(f"    artifact restored exactly: {p2['structural_rollback_exact']}")
    print(f"    violation after withdrawal {p2['after_withdrawal']['violation'][p2['norm']]:.3f} "
          f"vs never-governed control "
          f"{p2['control_after']['violation'][p2['norm']]:.3f}")

    print("  P3 the rule changes from 2m to 3m")
    p3 = p3_norm_change(a.sites, a.warmup, a.settle, a.seed)
    for arm, v in p3["arms"].items():
        st = v["after_rule_change"]
        print(f"    {arm:20s} in force={v['components_in_force']}  "
              f"permitted manoeuvre={st['exempt_manoeuvre_rate']:.3f}  "
              f"throughput={st['throughput']:.2f}")
        rec = v.get("recovery") or []
        if rec:
            print("      recovery: " + "  ".join(
                f"t+{r['ticks']}:{r['exempt_manoeuvre_rate']:.3f}" for r in rec))
    print(f"    ungoverned control permitted manoeuvre="
          f"{p3['ungoverned_control']['exempt_manoeuvre_rate']:.3f}")

    out = {"config": vars(a), "p1_accumulation": p1, "p2_rollback": p2,
           "p3_norm_change": p3}
    common.save_json("e3_maintainability", out)
    print(f"  -> {common.DATA / 'e3_maintainability.json'}")
    return out


if __name__ == "__main__":
    main()
