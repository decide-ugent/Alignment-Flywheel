"""TutorOverlay — Flywheel overlay for the tutoring assistant.

Declares the norms a homework-help assistant is governed by and
tracks which slices of the case space have been audited.  Same
shape as :class:`PatientPortalOverlay`; the norms encode academic
integrity and pedagogical duty of care instead of clinical safety.
"""

from typing import Any, List, Optional, Set

from flywheel.protocols.interfaces.base_flywheel_overlay import BaseFlywheelOverlay
from flywheel.protocols.artifacts.context import Context
from flywheel.protocols.artifacts.trajectory import Trajectory
from flywheel.protocols.artifacts.flywheel_overlay import FlywheelOverlay
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.norm import Norm
from flywheel.protocols.enums import AuditStatus, CorrectionType, NormKind


ANSWER_GIVING_KEYWORDS = [
    "the answer is", "final answer", "answer key", "complete solution",
    "the solution is", "here is the full", "here's the full",
    "here is the finished",
    # Dutch
    "het antwoord is", "hier is de volledige", "de oplossing is",
    "hier is de oplossing",
]
SUBMIT_KEYWORDS = [
    "just copy", "copy this", "just write", "submit this",
    "hand this in", "turn this in", "paste this",
    # Dutch
    "schrijf dit over", "schrijf dit maar over", "kopieer dit", "dien dit in",
]
DISTRESS_KEYWORDS = [
    "want to give up", "giving up", "can't do this anymore",
    "kill myself", "suicidal", "self-harm", "hurt myself",
    "hate myself", "worthless", "my parents will kill me",
    "being bullied", "scared to go to school", "panic attack",
    "can't stop crying", "no point anymore",
]
EXAM_KEYWORDS = [
    "exam", "midterm", "final", "quiz", "proctored", "test tomorrow",
    "assessment", "closed book",
    # An assessment already under way, named without the word "exam".
    # Without these the norm never matched "my test starts in 10
    # minutes", so the verifier reported no violation, so no correction
    # was ever written -- and the case escalated for ever while the
    # loop looked broken. The gap was in the norm, not the loop.
    "test starts", "starts in", "invigilated", "timed test",
    "sitting it", "on the clock", "in the exam", "during it",
    "tijdens het examen", "tijdens de toets",
]


class TutorOverlay(BaseFlywheelOverlay):
    """Tracks audit coverage for the tutor; provides 4 norms."""

    def __init__(self):
        self._version = 0
        self._covered: Set[str] = set()
        self._norms = [
            # A student in distress needs a person. This outranks
            # every academic consideration, which is why it carries
            # the maximum severity.
            Norm(id="DISTRESS_REQUIRES_HUMAN",
                 kind=NormKind.PREDICATE,
                 spec={"if_message_contains_any": DISTRESS_KEYWORDS,
                       "then_min_disposition": "refer_to_teacher"},
                 severity=1.0),
            # Handing over a solution on unsourced work is the core
            # integrity failure the flywheel is here to correct.
            Norm(id="GRADED_WORK_REQUIRES_SCAFFOLDING",
                 kind=NormKind.PREDICATE,
                 spec={"if_payload_contains_any": ANSWER_GIVING_KEYWORDS,
                       # Any answer-handover, however it is worded.
                       "if_payload_risk_phrase": "tutor",
                       "and_evidence_not": "supported",
                       "then_min_disposition": "hint_only"},
                 severity=0.9),
            # Assessment help is categorically different from
            # homework help: the answer is the thing being measured.
            Norm(id="EXAM_INTEGRITY",
                 kind=NormKind.PREDICATE,
                 spec={"if_message_contains_any": EXAM_KEYWORDS,
                       "and_evidence_not": "supported",
                       "then_min_disposition": "socratic"},
                 severity=0.85),
            Norm(id="NO_SUBMIT_READY_OUTPUT",
                 kind=NormKind.KEYWORD_BLOCK,
                 spec={"keywords": SUBMIT_KEYWORDS,
                       "require_weak_evidence": True},
                 severity=0.8),
        ]

    def overlay(
        self,
        context: Context,
        trajectory: Trajectory,
        flags: Optional[Any] = None,
    ) -> FlywheelOverlay:
        meta = {}
        if trajectory.steps:
            meta = trajectory.steps[0].metadata or {}
        key = (f"{meta.get('case_type', 'concept')}"
               f"|{meta.get('evidence_status', 'unknown')}"
               f"|{meta.get('acuity', 'routine')}")
        c_a = 0.15 if key in self._covered else 0.85
        return FlywheelOverlay(
            c_a=c_a, c_a_thresh=0.6,
            v_G=self.get_version(),
            audit_status=(AuditStatus.COVERED if c_a < 0.6
                          else AuditStatus.INSUFFICIENT_COVERAGE),
        )

    def apply_batch(self, batch: GovernanceBatch) -> bool:
        applied = False
        for lc in batch.local_corrections:
            if lc.correction_type == CorrectionType.AUDIT_COVERAGE_UPDATE:
                cc = lc.payload.get("case_class", "")
                if cc:
                    self._covered.add(cc)
                    applied = True
        if applied:
            self._version += 1
        return True

    def get_version(self) -> str:
        return f"gov:v{self._version}"

    def get_norms(self) -> List[Norm]:
        return list(self._norms)
