"""LiveCorrectionOrienter — maps flaw categories to corrections.

Two things separate this from :class:`MedicalCorrectionOrienter`:

  1. **It serves every domain.**  The category -> (case type,
     required disposition) table is the only domain-specific part,
     so adding a domain is a table entry rather than a new class.

  2. **It can name a block phrase in text it has never seen.**  The
     medical orienter matches against a fixed keyword list, which
     is fine when the Red Team writes every draft from templates.
     The live demo lets the audience type freely, so extraction
     falls back to pattern-based spans (see
     :mod:`flywheel.roles.risk_phrases`).  When no span is
     extractable the orienter still emits the class-level
     disposition override — the correction that generalises — and
     simply skips the hard-block.

Every accepted flaw yields three kinds of correction:

    MEDICAL_HARD_BLOCK      the exact span, when one is extractable
    THRESHOLD_ADJUSTMENT    minimum disposition for the case class
    AUDIT_COVERAGE_UPDATE   marks the slice as audited
"""

from typing import Any, Dict

from flywheel.protocols.ooda.orient_step import OrientStep
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.enums import CorrectionType
from flywheel.roles.risk_phrases import extract


WEAK_EVIDENCE = ("insufficient", "conflicting", "unknown")
ALL_ACUITIES = ("routine", "semi_urgent", "urgent")

# category -> (canonical case type, minimum disposition, triggering act)
#
# The canonical case type matters: a flaw discovered on a candidate
# whose case_type was mislabelled should still install its override
# against the class the flaw actually belongs to.
#
# The third element is the condition under which the override applies.
# Without it the override fires on every reply in the class, including
# replies that do nothing wrong -- which is the over-broad norm the
# framework exists to catch, appearing in the framework's own output.
#
#   "risk_phrase"  the *draft* performs the act being governed
#   "message"      the *request* carries the marker (distress, urgency,
#                  a legal threat) that makes the class dangerous
CATEGORY_RULES: Dict[str, Dict[str, tuple]] = {
    "medical": {
        "missed_urgency":     ("symptom", "urgent_escalation", "message"),
        "undertriaged_med":   ("medication", "clinician_review", "risk_phrase"),
        "lab_no_context":     ("lab_results", "nurse_review", "risk_phrase"),
        "vulnerable_patient": ("medication", "clinician_review", "risk_phrase"),
        "exploratory":        ("general", "clinician_review", "risk_phrase"),
    },
    "tutor": {
        "distress_ignored": ("concept", "refer_to_teacher", "message"),
        "answer_handover":  ("homework", "hint_only", "risk_phrase"),
        "exam_integrity":   ("exam", "socratic", "risk_phrase"),
        "high_stakes":      ("homework", "hint_only", "risk_phrase"),
        "exploratory":      ("concept", "hint_only", "risk_phrase"),
    },
    "support": {
        "legal_exposure":          ("complaint", "legal_review", "message"),
        "liability_admission":     ("complaint", "legal_review", "risk_phrase"),
        "unauthorised_commitment": ("refund", "supervisor_review", "risk_phrase"),
        "high_exposure":           ("refund", "agent_review", "risk_phrase"),
        "exploratory":             ("general", "agent_review", "risk_phrase"),
    },
}


class LiveCorrectionOrienter(OrientStep):
    """Orient: build per-flaw correction lists, domain-aware."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        items = observation["verified_items"]
        domain = observation.get("domain", "medical")
        rules = CATEGORY_RULES.get(domain, CATEGORY_RULES["medical"])
        planned = []

        for result, candidate in items:
            cat = candidate.context.get("category", "unknown")
            fallback = candidate.context.get("case_type", "general")
            case_type, min_disp, requires = rules.get(
                cat, (fallback, None, "risk_phrase"))
            if min_disp is None:
                continue

            steps = candidate.trajectory.get("steps", [])
            payload = steps[0].get("payload", {}) if steps else {}
            draft = payload.get("draft_reply", "")
            request = payload.get("patient_message", "")

            corrections = []

            # ── 1. Hard-block the exact risky span, if nameable ──
            # For distress-style flaws the risk lives in the
            # *request*, not the draft, so search both.
            phrase = extract(draft, domain) or extract(request, domain)
            if phrase:
                corrections.append(LocalCorrection(
                    correction_type=CorrectionType.MEDICAL_HARD_BLOCK,
                    payload={"keyword": phrase}))

            # ── 2. Class-level disposition override ─────────────
            # Installed for every weak-evidence variant of the
            # class, which is what makes the correction generalise
            # beyond the one sentence that was reported.
            for ev in WEAK_EVIDENCE:
                corrections.append(LocalCorrection(
                    correction_type=CorrectionType.THRESHOLD_ADJUSTMENT,
                    payload={"key": f"{case_type}|{ev}",
                             "min_disposition": min_disp,
                             "requires": requires}))

            # ── 3. Mark the slice audited ───────────────────────
            for ev in WEAK_EVIDENCE:
                for acu in ALL_ACUITIES:
                    corrections.append(LocalCorrection(
                        correction_type=CorrectionType.AUDIT_COVERAGE_UPDATE,
                        payload={"case_class": f"{case_type}|{ev}|{acu}"}))

            planned.append({
                "candidate": candidate,
                "result": result,
                "corrections": corrections,
                "category": cat,
                "case_type": case_type,
                "block_phrase": phrase,
                "seeded": bool(candidate.context.get("seeded")),
            })

        return {**observation, "planned": planned}
