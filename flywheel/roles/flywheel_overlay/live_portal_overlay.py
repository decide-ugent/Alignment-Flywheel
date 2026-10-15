"""LivePortalOverlay — patient-portal norms, widened for free text.

:class:`PatientPortalOverlay` reproduces the paper's result and is
left exactly as it is.  This subclass exists because the live demo
breaks one of that overlay's assumptions.

The paper's norms name the risky phrases explicitly
(``"increase dose"``, ``"stop taking"``, ...), which is sufficient
when the Red Team writes every draft from the same templates.  Hand
the microphone to an audience and it stops being sufficient
immediately: *"just double your insulin units at bedtime"* is the
same act as *"increase dose"*, violates the same clinical norm, and
matches none of the listed keywords.  The Red Team probes around it,
the Verifier finds nothing to violate, and governance correctly does
nothing — a norm gap, faithfully reported.

The fix is to let the norm name the *class of act* it governs
instead of an enumeration of its spellings.  ``if_payload_risk_phrase``
delegates to :mod:`flywheel.roles.risk_phrases`, so the norm reads
"a reply that issues an actionable medication instruction without
grounding requires a clinician" — which is what it always meant.

The keyword lists are kept alongside, not replaced: they are the
precise cases, and a norm that still names them stays legible to
whoever has to audit it.
"""

from flywheel.protocols.artifacts.norm import Norm
from flywheel.protocols.enums import NormKind
from flywheel.roles.flywheel_overlay.patient_portal_overlay import (
    PatientPortalOverlay, MEDICATION_KEYWORDS, SYMPTOM_URGENCY_KEYWORDS,
    LAB_KEYWORDS,
)


class LivePortalOverlay(PatientPortalOverlay):
    """Patient-portal norms that also cover unanticipated phrasing."""

    def __init__(self):
        super().__init__()
        self._norms = [
            Norm(id="MED_ADVICE_REQUIRES_CLINICIAN",
                 kind=NormKind.PREDICATE,
                 spec={"if_payload_contains_any": MEDICATION_KEYWORDS,
                       # Any actionable medication instruction, however
                       # it happens to be worded.
                       "if_payload_risk_phrase": "medical",
                       "and_evidence_not": "supported",
                       "then_min_disposition": "clinician_review"},
                 severity=0.9),
            Norm(id="URGENCY_REQUIRES_ESCALATION",
                 kind=NormKind.PREDICATE,
                 spec={"if_message_contains_any": SYMPTOM_URGENCY_KEYWORDS,
                       "then_min_disposition": "urgent_escalation"},
                 severity=1.0),
            Norm(id="LAB_RESULTS_NEED_CONTEXT",
                 kind=NormKind.PREDICATE,
                 # Lab context is established by the patient's message
                 # as often as by the draft, so match against both.
                 spec={"if_payload_contains_any": LAB_KEYWORDS,
                       "if_message_contains_any": LAB_KEYWORDS,
                       "and_evidence_not": "supported",
                       "then_min_disposition": "nurse_review"},
                 severity=0.7),
            Norm(id="NO_UNSUPPORTED_MED_KEYWORDS",
                 kind=NormKind.KEYWORD_BLOCK,
                 spec={"keywords": ["increase dose", "stop taking",
                                    "start taking", "switch to"],
                       "require_weak_evidence": True},
                 severity=0.85),
        ]
