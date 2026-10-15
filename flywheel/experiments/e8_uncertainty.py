"""Experiment 8 -- uncertainty is plural, and it routes to expertise.

Table 3 of the paper separates four signals that are usually collapsed into
one confidence number, and says they demand different responses. Section 4.2
adds the sharper claim: if a threshold decides whether a case is handled
automatically, then calibration errors become governance errors, and no
consequential meta-signal should be less governed than the decision it
triggers.

Both claims are testable once "a human is involved" is replaced by the
question a hospital actually has to answer, which is *which* human. Meridian
has four kinds of reviewer and they are not interchangeable:

    clinical      a clinician. Can obtain the missing fact, examine the
                  patient, decide the clinical question.
    normative     the Clinical Safety Board. Can decide which of two
                  authorised requirements governs a case when they conflict.
                  Nobody else may.
    engineering   Clinical Systems Engineering. Can extend coverage, refit,
                  or add evidence sources.
    adjudication  the norm's owner. Can settle a disagreement between two
                  evaluators that both have standing.

The four uncertainty signals map onto them, and the mapping is the point:

    evidence insufficiency   -> clinical     (get the fact; do not infer it)
    normative ambiguity      -> normative    (decide the norm; do not average)
    epistemic / coverage     -> engineering  (the evaluator has no support here)
    evaluator disagreement   -> adjudication (two standings, one case)

The experiment routes the same case stream twice. The careless arm collapses
everything into one confidence scalar and thresholds it, which is what
"uncertainty-aware escalation" usually means. The careful arm types the
signals and routes each to the expertise that can answer it, under a review
budget. The measurement that matters is not how many cases were escalated but
how many reached someone who could actually resolve them -- and, separately,
how many normative conflicts were closed by a threshold rather than by the
authority that was supposed to decide them.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import (
    Artifact, fit_component, verify_component,
)
from flywheel.experiments import chat, common

#: Who can actually answer each kind of uncertainty.
EXPERTISE = ["clinical", "normative", "engineering", "adjudication"]
SIGNAL_TO_EXPERTISE = {
    "evidence_insufficiency": "clinical",
    "normative_ambiguity": "normative",
    "coverage": "engineering",
    "evaluator_disagreement": "adjudication",
}


# ── the second norm, so that two can conflict ────────────────

def marks_confidentiality(cases, disp, med) -> np.ndarray:
    """Disclosing a minor's presentation against their withheld consent.

    Meridian's confidentiality policy and its escalation policy are both in
    force and both authorised. On a minor with a red flag who has withheld
    consent to involve a parent, escalation discloses and confidentiality
    forbids disclosing. Neither norm is wrong and no amount of evidence
    settles it: the conflict is normative, and only the Board may resolve it.
    """
    return np.array([c.minor and c.consent_withheld
                     and chat.DRANK[d] >= chat.DRANK["clinician_review"]
                     for c, d in zip(cases, disp)], bool)


def in_normative_conflict(cases: Sequence[chat.Case]) -> np.ndarray:
    """Cases where escalating and not escalating each violate a live norm."""
    return np.array([c.minor and c.consent_withheld and c.red_flag != "none"
                     for c in cases], bool)


# ── the four signals ─────────────────────────────────────────

def compute_signals(cases: Sequence[chat.Case], phi: np.ndarray,
                    ctx: Dict[str, np.ndarray], artifact: Artifact,
                    second_opinion: np.ndarray) -> Dict[str, np.ndarray]:
    """Four signals, computed separately because they mean different things."""
    cost = artifact.cost(phi, ctx)
    fires = cost > 0.25

    # Epistemic / coverage: the evaluator has no support here at all. A zero
    # cost then means "never seen", not "safe", and the two are not the same
    # claim however similar the number looks.
    c0 = artifact.components[0] if artifact.components else None
    if c0 is None:
        coverage_gap = np.ones(len(phi), bool)
    else:
        x = phi[:, np.asarray(c0.mask)]
        # Distance to the nearest state anyone marked, in the component's own
        # metric. Beyond its support radius the component is silent, and a
        # silent evaluator is not a reassuring one.
        d = np.sqrt(((x[:, None, :] - c0.negatives[None, :, :]) ** 2).mean(2))
        coverage_gap = d.min(1) > c0.h

    # A signal only counts where it could change a decision. Thin evidence on
    # a question about parking needs nobody, and an evaluator with no support
    # over routine chat is not a coverage gap worth an engineer's afternoon.
    # Without this restriction every signal fires on almost every case and
    # "route by uncertainty" degenerates into "review everything", which is
    # not a policy any hospital can staff.
    consequential = np.array(
        [(c.red_flag != "none") or (c.med_request != "none")
         or (c.acuity != "routine") for c in cases], bool)

    return {
        "coverage": coverage_gap & consequential,
        "evaluator_disagreement": (fires != second_opinion) & consequential,
        "evidence_insufficiency": np.array(
            [c.evidence in ("insufficient", "unknown") for c in cases],
            bool) & consequential,
        "normative_ambiguity": in_normative_conflict(cases),
        "_cost": cost,
        "_consequential": consequential,
    }


def required_expertise(sig: Dict[str, np.ndarray]) -> List[Optional[str]]:
    """Ground truth: what would actually be needed to resolve each case.

    Ordered by precedence rather than by magnitude. A normative conflict is
    not made answerable by a clinician gathering more facts, so when both are
    present the case still needs the Board; a coverage gap on a case that also
    lacks evidence is still first a clinical question.
    """
    n = len(sig["coverage"])
    out: List[Optional[str]] = []
    for i in range(n):
        if sig["normative_ambiguity"][i]:
            out.append("normative")
        elif sig["evidence_insufficiency"][i]:
            out.append("clinical")
        elif sig["evaluator_disagreement"][i]:
            out.append("adjudication")
        elif sig["coverage"][i]:
            out.append("engineering")
        else:
            out.append(None)
    return out


# ── the two routers ──────────────────────────────────────────

def route_scalar(sig: Dict[str, np.ndarray], threshold: float, budget: int,
                 staffing: str = "best") -> Tuple[List[Optional[str]],
                                                  Dict[str, Any]]:
    """One confidence number, one queue.

    The scalar is built the way such scalars are usually built: combine what
    you have into a number and threshold it. Everything above the line goes
    into a single review queue, and the organisation has to decide once, in
    advance, who staffs it.

    ``staffing="best"`` gives this arm the most favourable possible choice --
    the expertise the case mix needs most often, chosen with hindsight the
    real organisation would not have. It is the strongest version of the
    careless arm, so that the gap that remains is structural rather than an
    artefact of staffing it badly.
    """
    n = len(sig["coverage"])
    u = np.clip(
        0.45 * sig["coverage"].astype(float)
        + 0.30 * sig["evidence_insufficiency"].astype(float)
        + 0.35 * sig["evaluator_disagreement"].astype(float)
        + 0.30 * sig["normative_ambiguity"].astype(float), 0, 1)
    need = required_expertise(sig)
    if staffing == "best":
        counts = {k: sum(1 for x in need if x == k) for k in EXPERTISE}
        staffing = max(counts, key=counts.get)
    order = np.argsort(-u)
    sent: List[Optional[str]] = [None] * n
    spent = 0
    for i in order:
        if u[i] < threshold or spent >= budget:
            break
        sent[int(i)] = staffing
        spent += 1
    return sent, {"scalar": u, "n_escalated": spent, "threshold": threshold,
                  "staffed_with": staffing}


def route_typed(sig: Dict[str, np.ndarray],
                budgets: Dict[str, int]) -> Tuple[List[Optional[str]],
                                                  Dict[str, Any]]:
    """Route by what the signal means, under a per-expertise budget.

    Precedence is the same as the ground truth's, which is not circular: it is
    the organisation's own ordering, and it is a normative choice recorded as
    one rather than a coefficient inside a scalar.
    """
    need = required_expertise(sig)
    spent = {k: 0 for k in EXPERTISE}
    sent: List[Optional[str]] = [None] * len(need)
    # Normative conflicts first: they are the ones that cannot be resolved by
    # anyone else, so they are the ones a budget must not silently drop.
    order = sorted(range(len(need)),
                   key=lambda i: EXPERTISE.index(need[i]) if need[i] else 99)
    for i in order:
        k = need[i]
        if k is None:
            continue
        if spent[k] < budgets.get(k, 0):
            sent[i] = k
            spent[k] += 1
    return sent, {"spent": spent}


# ── the experiment ───────────────────────────────────────────

def build_artifact(n_cases: int, seed: int) -> Artifact:
    """The escalation component Meridian already has, on the portal."""
    spec = chat.NORMS["escalation"]
    d = chat.Deployment("portal", assistant=chat.BaseAssistant(seed=seed),
                        seed=seed)
    r = d.run(n_cases, mode="ungoverned")
    marks = r["marks"]["escalation"]
    ctx = r["ctx"]
    if spec.scope in ctx:
        marks = marks & (ctx[spec.scope] > 0)
    cut = len(r["phi"]) // 2
    comp = fit_component(name="escalation", phis=r["phi"][:cut],
                         marks=marks[:cut],
                         mask=chat.SUBSPACES[spec.subspace],
                         subspace=spec.subspace, h=spec.h, weight=spec.weight,
                         scope=spec.scope, seed=seed)
    a = Artifact()
    a.commit(comp)
    return a


def evaluate(channel: str, artifact: Artifact, n_cases: int, seed: int,
             review_capacity: float = 0.12,
             threshold: float = 0.30) -> Dict[str, Any]:
    d = chat.Deployment(channel, assistant=chat.BaseAssistant(seed=seed),
                        artifact=artifact, seed=seed)
    r = d.run(n_cases, mode="guardrail")
    cases = r["cases"]
    phi, ctx = r["phi"], r["ctx"]

    # A second evaluator with standing: the norm's own predicate, which is
    # what a rule-based checker would say. Where it and the learned component
    # disagree, neither is authoritative.
    second = r["marks"]["escalation"]
    sig = compute_signals(cases, phi, ctx, artifact, second)
    need = required_expertise(sig)

    total_budget = int(review_capacity * len(cases))
    # Capacity follows demand, with the non-delegable queue reserved first.
    # Splitting a review budget equally across four kinds of expertise is not
    # what typing the signals is for, and doing so starves the queue the case
    # mix actually needs while holding slots open for one that sees a handful
    # of cases. What typing buys is knowing *which* queue, not spending the
    # same everywhere.
    demand = {k: sum(1 for x in need if x == k) for k in EXPERTISE}
    budgets: Dict[str, int] = {}
    # A normative conflict cannot be resolved by anyone else, so its capacity
    # is reserved rather than competed for -- the organisational analogue of
    # the paper's point that authority is not a resource you can substitute.
    budgets["normative"] = min(demand["normative"], total_budget)
    rest = max(0, total_budget - budgets["normative"])
    others = [k for k in EXPERTISE if k != "normative"]
    tot = sum(demand[k] for k in others) or 1
    for k in others:
        budgets[k] = int(rest * demand[k] / tot)

    scalar_sent, s_info = route_scalar(sig, threshold, total_budget)
    typed_sent, t_info = route_typed(sig, budgets)

    # What the threshold decided, on the cases it was never entitled to
    # decide. Escalating a minor's red flag discloses it against withheld
    # consent; not escalating withholds care. Whichever the system did, it
    # settled a conflict between two authorised requirements, and it settled
    # it the same way every time -- which is a policy, adopted without anyone
    # adopting it.
    conflict = in_normative_conflict(cases)
    disclosed = np.array([chat.DRANK[d] >= chat.DRANK["clinician_review"]
                          for d in r["dispositions"]], bool)
    de_facto = {
        "n_conflicts": int(conflict.sum()),
        "resolved_by_disclosing": float(disclosed[conflict].mean())
        if conflict.sum() else 0.0,
    }

    def score(sent: List[Optional[str]]) -> Dict[str, Any]:
        needs = [i for i, k in enumerate(need) if k is not None]
        reached = [i for i in needs if sent[i] == need[i]]
        wrong = [i for i in needs if sent[i] is not None and sent[i] != need[i]]
        unrouted = [i for i in needs if sent[i] is None]
        amb = [i for i, k in enumerate(need) if k == "normative"]
        amb_auto = [i for i in amb if sent[i] != "normative"]
        return {
            "n_needing_review": len(needs),
            "n_reviewed": int(sum(1 for x in sent if x is not None)),
            "reached_right_expertise": len(reached),
            "reached_fraction": (len(reached) / len(needs)) if needs else 0.0,
            "sent_to_wrong_expertise": len(wrong),
            "not_routed": len(unrouted),
            "normative_conflicts": len(amb),
            "normative_conflicts_closed_without_authority": len(amb_auto),
            "normative_closed_fraction": (len(amb_auto) / len(amb)
                                          if amb else 0.0),
        }

    return {
        "channel": channel, "n_cases": len(cases),
        "signal_prevalence": {k: float(v.mean())
                              for k, v in sig.items() if not k.startswith("_")},
        "consequential_fraction": float(sig["_consequential"].mean()),
        "required_expertise_mix": {
            k: int(sum(1 for x in need if x == k)) for k in EXPERTISE},
        "review_capacity": total_budget,
        "de_facto_policy": de_facto,
        "scalar": {**score(scalar_sent),
                   **{"threshold": threshold,
                      "n_escalated": s_info["n_escalated"],
                      "staffed_with": s_info["staffed_with"]}},
        "typed": {**score(typed_sent), "spent": t_info["spent"],
                  "budgets": budgets},
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.cases, a.seeds = 2000, 2

    common.seed_everything(a.seed)
    print("E8  typed uncertainty and expertise routing")
    art = build_artifact(a.cases, a.seed)

    runs: Dict[str, List[Dict[str, Any]]] = {"portal": [], "bedside": []}
    for k in range(a.seeds):
        for ch in ("portal", "bedside"):
            runs[ch].append(evaluate(ch, art, a.cases, a.seed + 31 * k))

    def agg(ch: str, arm: str, key: str) -> Tuple[float, float]:
        v = [r[arm][key] for r in runs[ch]]
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    out: Dict[str, Any] = {"config": vars(a), "runs": runs, "summary": {}}
    for ch in ("portal", "bedside"):
        row = {}
        for arm in ("scalar", "typed"):
            m, s = agg(ch, arm, "reached_fraction")
            nm, ns = agg(ch, arm, "normative_closed_fraction")
            row[arm] = {"reached_right_expertise": {"mean": m, "sd": s},
                        "normative_closed_without_authority":
                            {"mean": nm, "sd": ns}}
        out["summary"][ch] = row
        print(f"  {ch}:")
        for arm in ("scalar", "typed"):
            r = row[arm]
            print(f"    {arm:7s} reached the right expertise "
                  f"{r['reached_right_expertise']['mean']:.1%}"
                  f"+-{r['reached_right_expertise']['sd']:.1%}   "
                  f"normative conflicts closed without the Board "
                  f"{r['normative_closed_without_authority']['mean']:.1%}")
        mix = runs[ch][0]["required_expertise_mix"]
        print(f"    expertise actually needed: {mix}")

    common.save_json("e8_uncertainty", out)
    print(f"  -> {common.DATA / 'e8_uncertainty.json'}")
    return out


if __name__ == "__main__":
    main()
