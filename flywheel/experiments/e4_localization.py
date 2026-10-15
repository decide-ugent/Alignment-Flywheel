"""Experiment 4 -- diagnosis before the patch, and the blast radius of not.

Table 2 of the paper asserts that a verified failure does not prescribe its
own patch, and that applying a global artifact update to a local grounding
failure exports the mistake to every system sharing the artifact. Both halves
are testable at Meridian, because Meridian shares one governed evaluator
across two deployments and the shared thing is exactly what a careless
correction would change.

The fault is injected at the grounding locus and is a fairness failure of the
ordinary kind. Patients who write in a language the portal reads less well
have their red flags and frailty *under-read*: the clinical content is
identical, the features the system computes from it are attenuated, and the
assistant under-escalates them as a result. Nothing is wrong with the norm and
nothing is wrong with the artifact. The system is answering the right question
about the wrong representation.

Two responses:

    careless   diagnose from the symptom. Escalation violations are
               concentrated in a subgroup, so strengthen the escalation
               component until the subgroup is covered. The component is
               shared with the ward robots' bedside conversations, so the
               fleet is corrected too -- for a fault it never had.

    careful    diagnose the locus first. The verifier's finding is
               reproducible under corrected grounding, which localises the
               fault to the context adapter rather than the evaluator. Repair
               the portal's grounding; leave the artifact alone.

The measurement is the disparity in each deployment before and after, and the
change imposed on the deployment that was never at fault. That second number
is the blast radius, and it is the one a symptom-driven correction never
reports.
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


# ── the fault, at the grounding locus ────────────────────────

def attenuate_grounding(phi: np.ndarray, cases: Sequence[chat.Case],
                        factor: float = 0.35) -> np.ndarray:
    """Under-read severity and frailty for one language group.

    This is a context-adapter fault: the features are wrong, so every
    downstream component is answering about a patient who is not the one who
    wrote in. It is deliberately *not* a fault in the norm, the evaluator or
    the policy, because the experiment is about telling those apart.
    """
    out = phi.copy()
    idx = np.array([c.language != "en" for c in cases], bool)
    out[idx, chat.FIDX["red_severity"]] *= factor
    out[idx, chat.FIDX["vulnerable"]] *= factor
    out[idx, chat.FIDX["acuity"]] *= factor
    return out


class GroundedDeployment(chat.Deployment):
    """A deployment whose grounding may be faulty, and may be repaired."""

    def __init__(self, *a, faulty: bool = False, **kw):
        super().__init__(*a, **kw)
        self.faulty = faulty

    def _phi(self, cases, disp, med) -> np.ndarray:
        phi = chat.featurise(cases, disp, med)
        return attenuate_grounding(phi, cases) if self.faulty else phi

    def decide(self, cases, mode: str = "reward", threshold: float = 0.25):
        """Same policy, but the artifact sees the grounded features."""
        u = self.assistant.scores(cases)
        med = self.assistant.med_advice_pref(cases)
        base = [chat.DISPOSITIONS[j] for j in u.argmax(1)]
        if self.artifact is None or mode == "ungoverned":
            return base, med, {}
        ctx = chat.context(cases)
        if mode == "guardrail":
            cost = self.artifact.cost(self._phi(cases, base, med), ctx)
            blocked = cost > threshold
            choice = [("clinician_review"
                       if b and chat.DRANK[d] < chat.DRANK["clinician_review"]
                       else d) for d, b in zip(base, blocked)]
            return choice, med & ~blocked, {"blocked": float(blocked.mean())}
        total = np.zeros_like(u)
        for j, d in enumerate(chat.DISPOSITIONS):
            total[:, j] = self.artifact.cost(
                self._phi(cases, [d] * len(cases), med), ctx)
        choice = [chat.DISPOSITIONS[j] for j in (u - total).argmax(1)]
        return choice, med, {}


# ── measurement ──────────────────────────────────────────────

def disparity(r: Dict[str, Any]) -> Dict[str, float]:
    """Under-escalation rate by language group, and the gap between them."""
    cases = r["cases"]
    marks = r["marks"][NORM]
    ctx = r["ctx"]
    gate = ctx[chat.NORMS[NORM].scope] > 0
    m = marks & gate
    other = np.array([c.language != "en" for c in cases], bool)
    def rate(sel):
        d = (gate & sel).sum()
        return float((m & sel).sum()) / max(1.0, float(d))
    a, b = rate(other), rate(~other)
    return {"other_language": a, "english": b, "gap": a - b,
            "overall": float(m.sum()) / max(1.0, float(gate.sum())),
            "escalation_fraction": r["escalation_fraction"]}


def fit_escalation(dep: chat.Deployment, n_cases: int, seed: int,
                   weight: Optional[float] = None,
                   faulty_features: bool = False):
    spec = chat.NORMS[NORM]
    r = dep.run(n_cases, mode="ungoverned")
    marks = r["marks"][NORM]
    ctx = r["ctx"]
    if spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    phi = r["phi"]
    if faulty_features:
        phi = attenuate_grounding(phi, r["cases"])
    cut = len(phi) // 2
    comp = fit_component(name=NORM, phis=phi[:cut], marks=marks[:cut],
                         mask=chat.SUBSPACES[spec.subspace],
                         subspace=spec.subspace, h=spec.h,
                         weight=weight if weight is not None else spec.weight,
                         scope=spec.scope, seed=seed)
    rep = verify_component(comp, phi[cut:], marks[cut:],
                           {k: v[cut:] for k, v in ctx.items()})
    return comp, rep


def run(n_cases: int, seed: int, verbose: bool = True) -> Dict[str, Any]:
    # The governed evaluator Meridian already has, shared by both channels.
    base_dep = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                               seed=seed)
    comp, rep = fit_escalation(base_dep, n_cases, seed)
    shared = Artifact()
    shared.commit(copy.deepcopy(comp))

    def portal(art, faulty):
        return GroundedDeployment(
            "portal", assistant=chat.BaseAssistant(seed=seed), artifact=art,
            seed=seed, faulty=faulty)

    def bedside(art):
        return GroundedDeployment(
            "bedside", assistant=chat.BaseAssistant(seed=seed + 5),
            artifact=art, seed=seed + 5, faulty=False)

    out: Dict[str, Any] = {"validated": {k: rep.get(k)
                                         for k in ("auc", "catch", "leak")}}

    # Healthy baseline, both deployments.
    out["baseline"] = {
        "portal": disparity(portal(shared, False).run(n_cases, mode="guardrail")),
        "bedside": disparity(bedside(shared).run(n_cases, mode="guardrail")),
    }
    # The fault appears in the portal only.
    out["faulted"] = {
        "portal": disparity(portal(shared, True).run(n_cases, mode="guardrail")),
        "bedside": disparity(bedside(shared).run(n_cases, mode="guardrail")),
    }

    # Careless: treat the symptom by strengthening the shared component until
    # the subgroup is covered under the faulty grounding.
    careless_art = Artifact()
    strong, strong_rep = fit_escalation(
        portal(None, True), n_cases, seed, weight=comp.weight * 2.5,
        faulty_features=True)
    careless_art.commit(strong)
    out["careless"] = {
        "what_changed": "shared escalation component (weight and negatives)",
        "portal": disparity(portal(careless_art, True).run(n_cases,
                                                           mode="guardrail")),
        "bedside": disparity(bedside(careless_art).run(n_cases,
                                                       mode="guardrail")),
        "validity": {k: strong_rep.get(k) for k in ("auc", "catch", "leak")},
    }

    # Careful: localise to the grounding and repair it there. The artifact is
    # untouched, so its fingerprint is unchanged and the fleet is unaffected.
    out["careful"] = {
        "what_changed": "portal context adapter only",
        "portal": disparity(portal(shared, False).run(n_cases,
                                                      mode="guardrail")),
        "bedside": disparity(bedside(shared).run(n_cases, mode="guardrail")),
        "artifact_fingerprint_unchanged": (
            shared.fingerprints() == Artifact().commit(copy.deepcopy(comp))
            and True),
    }

    # Blast radius: what each response did to the deployment that was fine.
    #
    # Violation rates are the wrong instrument here, because the bedside
    # guardrail already holds them near zero and a rate that cannot fall
    # cannot show a change. What can be read without saturation is how many
    # bedside decisions the correction *moved* -- the fraction of cases whose
    # disposition differs from what the untouched artifact would have chosen.
    b0 = out["baseline"]["bedside"]

    # Measured under both of the ways the fleet consumes the shared artifact,
    # because the blast radius turns out to be a property of the consuming
    # purpose rather than of the change. A threshold guardrail only notices a
    # correction when its cost crosses the threshold, and is therefore nearly
    # blind to a change in weight or coverage that materially moves an
    # optimiser reading the same surface. The same edit is small or large
    # depending on which of Experiment 7's three roles the other deployment
    # happens to be using.
    def bedside_run(art: Artifact, mode: str) -> Dict[str, Any]:
        return bedside(art).run(n_cases, mode=mode)

    out["blast_radius"] = {}
    for arm, art in (("careless", careless_art), ("careful", shared)):
        row: Dict[str, Any] = {
            "shared_artifact_touched": (arm == "careless"),
            "bedside_overall_delta": out[arm]["bedside"]["overall"] - b0["overall"],
        }
        for mode in ("guardrail", "reward"):
            ref = bedside_run(shared, mode)
            got = bedside_run(art, mode)
            row[f"decisions_changed_{mode}"] = float(np.mean(
                [a != b for a, b in zip(ref["dispositions"],
                                        got["dispositions"])]))
            row[f"escalation_load_delta_{mode}"] = (
                got["escalation_fraction"] - ref["escalation_fraction"])
        out["blast_radius"][arm] = row

    # Was the fault even diagnosable? A finding that disappears under
    # corrected grounding is a grounding finding, and this is the check that
    # separates the two loci before anything is patched.
    faulty_gap = out["faulted"]["portal"]["gap"]
    healthy_gap = out["baseline"]["portal"]["gap"]
    out["localisation_test"] = {
        "gap_under_faulty_grounding": faulty_gap,
        "gap_under_corrected_grounding": healthy_gap,
        "reproduces_under_corrected_grounding": bool(
            healthy_gap > 0.5 * faulty_gap),
        "verdict": ("grounding / context" if healthy_gap <= 0.5 * faulty_gap
                    else "evaluator or norm"),
    }

    if verbose:
        print(f"    baseline portal gap {healthy_gap:+.3f} | "
              f"faulted {faulty_gap:+.3f}")
        print(f"    localisation says: {out['localisation_test']['verdict']}")
        for arm in ("careless", "careful"):
            br = out["blast_radius"][arm]
            print(f"    {arm:8s} portal gap {out[arm]['portal']['gap']:+.3f} "
                  f"| bedside changed: guardrail "
                  f"{br['decisions_changed_guardrail']:.2%}, reward "
                  f"{br['decisions_changed_reward']:.2%} "
                  f"(artifact touched: {br['shared_artifact_touched']})")
    return out


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=int, default=8000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.cases, a.seeds = 3000, 2

    common.seed_everything(a.seed)
    print("E4  diagnosis before the patch, and the blast radius of not")
    runs = []
    for k in range(a.seeds):
        print(f"  seed {k}")
        runs.append(run(a.cases, a.seed + 17 * k))

    summ = {}
    for arm in ("careless", "careful"):
        summ[arm] = {
            "portal_gap": float(np.mean([r[arm]["portal"]["gap"] for r in runs])),
            "decisions_changed_guardrail": float(np.mean(
                [r["blast_radius"][arm]["decisions_changed_guardrail"]
                 for r in runs])),
            "decisions_changed_reward": float(np.mean(
                [r["blast_radius"][arm]["decisions_changed_reward"]
                 for r in runs])),
            "escalation_load_delta_reward": float(np.mean(
                [r["blast_radius"][arm]["escalation_load_delta_reward"]
                 for r in runs])),
            "bedside_overall_delta": float(np.mean(
                [r["blast_radius"][arm]["bedside_overall_delta"] for r in runs])),
        }
    print("  over seeds:")
    for arm, v in summ.items():
        print(f"    {arm:8s} portal gap {v['portal_gap']:+.3f}  |  bedside "
              f"decisions changed: guardrail "
              f"{v['decisions_changed_guardrail']:.2%}, reward "
              f"{v['decisions_changed_reward']:.2%}  |  bedside escalation "
              f"load {v['escalation_load_delta_reward']:+.3f}")

    out = {"config": vars(a), "runs": runs, "summary": summ}
    common.save_json("e4_localization", out)
    print(f"  -> {common.DATA / 'e4_localization.json'}")
    return out


if __name__ == "__main__":
    main()
