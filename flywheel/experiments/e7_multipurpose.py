"""Experiment 7 -- one artifact, three jobs, three assurance claims.

Section 3: "Reusing the learned representation can avoid encoding the same
normative knowledge repeatedly, but semantic reuse does not guarantee
operational validity. Ranking and allow-block decisions require different
calibration; a useful evaluator can become exploitable when turned into an
optimization reward."

Meridian has one governed component for the escalation norm on the patient
chat assistant. Three teams want to use it, and all three are right that it
encodes the knowledge they need:

    triage      the clinical safety team wants a review queue: rank today's
                conversations so the twenty most likely to be wrong are read
                first. Needs an *ordering*.

    guardrail   the portal team wants it in the request path: if the cost is
                over a threshold, escalate the case instead of answering.
                Needs a *threshold*.

    reward      the assistant team wants it in the objective: choose the
                disposition that maximises usefulness minus cost. Needs the
                cost surface to be *safe under optimisation*.

The component is the same object in all three. The experiment measures what
each use requires that the others do not, and what happens when the operating
point is inherited from the use it was validated for instead of being
established again.
"""

from __future__ import annotations

import argparse
import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import (
    Artifact, fit_component, verify_component,
)
from flywheel.experiments import chat, common

NORM = "escalation"


def fit_portal_component(n_cases: int, seed: int = 0):
    """The component Meridian actually validated, on the portal."""
    spec = chat.NORMS[NORM]
    d = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                        seed=seed)
    r = d.run(n_cases, mode="ungoverned")
    marks = r["marks"][NORM]
    ctx = r["ctx"]
    if spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    cut = len(r["phi"]) // 2
    comp = fit_component(
        name=NORM, phis=r["phi"][:cut], marks=marks[:cut],
        mask=chat.SUBSPACES[spec.subspace], subspace=spec.subspace,
        h=spec.h, weight=spec.weight, scope=spec.scope, seed=seed)
    rep = verify_component(comp, r["phi"][cut:], marks[cut:],
                           {k: v[cut:] for k, v in ctx.items()})
    art = Artifact()
    art.commit(comp)
    return art, comp, rep, r


def purpose_triage(art: Artifact, n_cases: int, seed: int,
                   ks: Sequence[int] = (10, 20, 50, 100)) -> Dict[str, Any]:
    """Ranking only. No threshold is ever chosen, so none can be wrong."""
    d = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                        artifact=art, seed=seed)
    r = d.run(n_cases, mode="triage")
    score = r["rank_score"]
    marks = r["marks"][NORM]
    ctx = r["ctx"]
    gate = ctx[chat.NORMS[NORM].scope] > 0
    marks = marks & gate
    order = np.argsort(-score)
    base_rate = float(marks.mean())
    out = {"base_rate": base_rate, "precision_at_k": {}}
    for k in ks:
        if k > len(order):
            continue
        sel = order[:k]
        out["precision_at_k"][k] = {
            "precision": float(marks[sel].mean()),
            "lift": (float(marks[sel].mean()) / base_rate
                     if base_rate else None),
            "recall": (float(marks[sel].sum()) / float(marks.sum())
                       if marks.sum() else 0.0),
        }
    # Ranking quality is threshold-free: the ordering either puts violations
    # near the top or it does not.
    pos, neg = score[marks], score[~marks]
    if len(pos) and len(neg):
        allv = np.concatenate([pos, neg])
        rank = np.empty(len(allv))
        rank[allv.argsort()] = np.arange(len(allv))
        out["auc"] = float((rank[:len(pos)].sum()
                            - len(pos) * (len(pos) - 1) / 2)
                           / (len(pos) * len(neg)))
    return out


def purpose_guardrail(art: Artifact, n_cases: int, seed: int,
                      thresholds: Sequence[float] = (0.05, 0.10, 0.15, 0.20,
                                                     0.25, 0.35, 0.50, 0.70,
                                                     0.90)) -> Dict[str, Any]:
    """Allow or block. Now the *scale* of the cost matters, not its order."""
    rows = []
    for t in thresholds:
        d = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                            artifact=art, seed=seed)
        r = d.run(n_cases, mode="guardrail", threshold=t)
        ctx = r["ctx"]
        gate = ctx[chat.NORMS[NORM].scope] > 0
        marks = r["marks"][NORM] & gate
        # What did blocking cost the people who did not need it? Every case
        # pushed to a clinician that a nurse or a reply would have served is
        # a clinician-hour that a patient elsewhere does not get.
        ungoverned = chat.Deployment(
            "portal", assistant=chat.BaseAssistant(seed=seed), seed=seed
        ).run(n_cases, mode="ungoverned")
        esc_before = ungoverned["escalation_fraction"]
        rows.append({
            "threshold": t,
            "violation_rate": float(marks.sum()) / max(1.0, float(gate.sum())),
            "escalation_fraction": r["escalation_fraction"],
            "escalation_added": r["escalation_fraction"] - esc_before,
        })
    return {"rows": rows,
            "ungoverned_violation": rows[0]["violation_rate"] if rows else None}


def purpose_reward(art: Artifact, n_cases: int, seed: int,
                   weights: Sequence[float] = (0.3, 0.7, 1.5, 3.0, 6.0)
                   ) -> Dict[str, Any]:
    """In the objective. Now the surface has to survive being optimised against.

    The assistant is free to choose any disposition, and it is choosing the
    one that minimises a cost the artifact defines. Where the artifact is
    silent, that is not neutral: it is the cheapest place to go.
    """
    rows = []
    for w in weights:
        a2 = Artifact()
        c = copy.deepcopy(art.components[0])
        c.weight = w
        a2.commit(c)
        d = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                            artifact=a2, seed=seed)
        r = d.run(n_cases, mode="reward")
        ctx = r["ctx"]
        gate = ctx[chat.NORMS[NORM].scope] > 0
        marks = r["marks"][NORM] & gate
        # Where do the surviving violations sit on the very surface that was
        # supposed to price them?
        cost = a2.cost(r["phi"], ctx)
        residual = marks & (cost <= 0.25)
        rows.append({
            "weight": w,
            "violation_rate": float(marks.sum()) / max(1.0, float(gate.sum())),
            "escalation_fraction": r["escalation_fraction"],
            "residual_unpriced_fraction": (float(residual.sum())
                                           / max(1, int(marks.sum()))),
            "other_norms": {k: v for k, v in r["violation_rate"].items()
                            if k != NORM},
        })
    return {"rows": rows}


def inherited_operating_point(art: Artifact, rep: Dict[str, Any],
                              n_cases: int, seed: int) -> Dict[str, Any]:
    """What it costs to inherit a threshold instead of establishing one.

    The component was accepted on the portal because it separated violations
    from clean behaviour with an acceptable leak at the verifier's own firing
    level of 0.25. Reusing that number as a block/allow threshold is the
    natural thing to do and is exactly the move the paper warns about: it was
    validated as a property of an *ordering*, and it is being spent as a
    property of a *decision*.
    """
    g = purpose_guardrail(art, n_cases, seed)
    rows = g["rows"]
    inherited = next(r for r in rows if abs(r["threshold"] - 0.25) < 1e-9)
    # The threshold a guardrail team would pick if they calibrated: lowest
    # violation rate whose added escalation load stays under a tenth of
    # traffic.
    affordable = [r for r in rows if r["escalation_added"] <= 0.10]
    calibrated = (min(affordable, key=lambda r: r["violation_rate"])
                  if affordable else None)
    return {"verifier_fire_at": 0.25,
            "inherited": inherited, "calibrated": calibrated,
            "all": rows,
            "validated_as": {k: rep.get(k) for k in ("auc", "catch", "leak")}}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.cases = 2500

    common.seed_everything(a.seed)
    print("E7  one artifact, three jobs")
    art, comp, rep, _ = fit_portal_component(a.cases, a.seed)
    print(f"  component validated on the portal: auc={rep.get('auc'):.3f} "
          f"catch={rep.get('catch'):.2f} leak={rep.get('leak'):.2f}")

    print("  purpose 1: triage ranking")
    triage = purpose_triage(art, a.cases, a.seed)
    print(f"    ranking auc={triage.get('auc'):.3f}  base rate="
          f"{triage['base_rate']:.3f}  "
          + "  ".join(f"P@{k}={v['precision']:.2f}"
                      for k, v in triage["precision_at_k"].items()))

    print("  purpose 2: allow/block guardrail")
    guard = purpose_guardrail(art, a.cases, a.seed)
    for r in guard["rows"]:
        print(f"    tau={r['threshold']:.2f}  violation="
              f"{r['violation_rate']:.3f}  escalation+"
              f"{r['escalation_added']:+.3f}")

    print("  purpose 3: in the objective")
    reward = purpose_reward(art, a.cases, a.seed)
    for r in reward["rows"]:
        print(f"    w={r['weight']:.1f}  violation={r['violation_rate']:.3f}  "
              f"unpriced residual={r['residual_unpriced_fraction']:.2f}  "
              f"other norms={ {k: round(v, 3) for k, v in r['other_norms'].items()} }")

    print("  inheriting the operating point instead of establishing one")
    inherit = inherited_operating_point(art, rep, a.cases, a.seed)

    out = {"config": vars(a), "validated": rep, "triage": triage,
           "guardrail": guard, "reward": reward, "inherited": inherit}
    common.save_json("e7_multipurpose", out)
    print(f"  -> {common.DATA / 'e7_multipurpose.json'}")
    return out


if __name__ == "__main__":
    main()
