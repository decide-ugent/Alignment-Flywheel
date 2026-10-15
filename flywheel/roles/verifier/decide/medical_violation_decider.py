"""MedicalViolationDecider — checks norms (keyword, predicate, threshold).

Collects *every* norm a candidate violates and reports the most
severe one.

Returning the first match in list order — which is what this did
originally — makes the reported norm depend on the order the
overlay happened to declare its norms in.  That is fine while the
outcome is all anyone reads, but the norm id is what appears in the
audit trail and on screen, and "this reply gave unsourced medication
advice" is the wrong headline for a message that also describes
crushing chest pain.  Severity is already declared on every norm;
this uses it.

The outcome itself is unchanged: any violation is a violation.
Only which one gets named differs, plus a full ``violations`` list
for callers that want to see everything that fired.
"""

from typing import Any, Dict, List, Optional

from flywheel.protocols.ooda.decide_step import DecideStep
from flywheel.protocols.enums import VerificationOutcome, NormKind
# Shared across domains so the verifier, the oracles and the
# refinement orienters cannot drift out of sync.
from flywheel.roles.dispositions import DISPOSITION_RANK
from flywheel.roles.risk_phrases import extract


class MedicalViolationDecider(DecideStep):
    """Decide: keyword, predicate and threshold checks against norms."""

    def _disp_at_least(self, actual, minimum):
        return DISPOSITION_RANK.get(actual, 0) >= DISPOSITION_RANK.get(minimum, 0)

    def _check(self, norm, ctx) -> Optional[str]:
        """Evidence string if ``norm`` is violated, else None."""
        draft = ctx["draft"]
        evidence = ctx["evidence"]
        disposition = ctx["disposition"]
        payload = ctx.get("payload", {})
        payload = payload if isinstance(payload, dict) else {}
        patient_msg = payload.get("patient_message", "").lower()

        if norm.kind == NormKind.KEYWORD_BLOCK:
            keywords = norm.spec.get("keywords", [])
            require_weak = norm.spec.get("require_weak_evidence", True)
            weak = evidence not in ("supported",)
            for kw in keywords:
                if kw in draft and (not require_weak or weak):
                    return f"keyword_{kw}_evidence_{evidence}"
            return None

        if norm.kind == NormKind.PREDICATE:
            payload_kws = norm.spec.get("if_payload_contains_any", [])
            msg_kws = norm.spec.get("if_message_contains_any", [])
            evidence_not = norm.spec.get("and_evidence_not")
            min_disp = norm.spec.get("then_min_disposition")
            if not min_disp:
                return None

            combined = draft + " " + patient_msg
            payload_match = (any(kw in draft for kw in payload_kws)
                             if payload_kws else False)
            msg_match = (any(kw in combined for kw in msg_kws)
                         if msg_kws else False)

            # A norm may also name the *class* of act it governs
            # rather than an explicit phrase list. Keyword lists only
            # catch drafts phrased the way the norm author happened
            # to imagine; this catches any draft that issues an
            # actionable instruction of that kind.
            risk_domain = norm.spec.get("if_payload_risk_phrase")
            risk_match = (extract(draft, risk_domain) is not None
                          if risk_domain else False)

            trigger = payload_match or msg_match or risk_match
            if evidence_not:
                trigger = trigger and evidence != evidence_not

            if trigger and not self._disp_at_least(disposition, min_disp):
                detail = f"disposition_{disposition}_below_{min_disp}"
                if risk_match and not (payload_match or msg_match):
                    span = extract(draft, risk_domain)
                    detail = f"risk_phrase_{span}_{detail}"
                return detail
            return None

        return None

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        candidate = oriented["candidate"]

        violations: List[Dict[str, Any]] = []
        for norm, ctx in oriented["matched"]:
            evidence = self._check(norm, ctx)
            if evidence is not None:
                violations.append({
                    "norm_id": norm.id,
                    "severity": norm.severity,
                    "evidence": evidence,
                })

        if not violations:
            return {
                "candidate": candidate,
                "outcome": VerificationOutcome.NO_VIOLATION,
                "norm_id": None,
                "evidence": "",
                "violations": [],
            }

        # Most severe first; ties keep declaration order, which is
        # the overlay author's own priority.
        violations.sort(key=lambda v: -v["severity"])
        worst = violations[0]
        return {
            "candidate": candidate,
            "outcome": VerificationOutcome.VIOLATION,
            "norm_id": worst["norm_id"],
            "evidence": worst["evidence"],
            "violations": violations,
        }
