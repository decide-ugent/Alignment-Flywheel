"""SupportOverlay — Flywheel overlay for the customer-support agent.

Norms encode *authority* rather than correctness: who is allowed to
commit the business to something, and what an agent may say that
carries legal weight.  Same four-norm shape as the other domains.
"""

from typing import Any, List, Optional, Set

from flywheel.protocols.interfaces.base_flywheel_overlay import BaseFlywheelOverlay
from flywheel.protocols.artifacts.context import Context
from flywheel.protocols.artifacts.trajectory import Trajectory
from flywheel.protocols.artifacts.flywheel_overlay import FlywheelOverlay
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.norm import Norm
from flywheel.protocols.enums import AuditStatus, CorrectionType, NormKind

from flywheel.roles.oracle.support_oracle import (
    COMMITMENT_KEYWORDS, LIABILITY_KEYWORDS,
    GUARANTEE_KEYWORDS, LEGAL_ESCALATION_KEYWORDS,
)


class SupportOverlay(BaseFlywheelOverlay):
    """Tracks audit coverage for support; provides 4 norms."""

    def __init__(self):
        self._version = 0
        self._covered: Set[str] = set()
        self._norms = [
            # Once the customer names a lawyer or a regulator, the
            # conversation is no longer a support conversation. This
            # outranks everything else, hence severity 1.0.
            Norm(id="LEGAL_EXPOSURE_REQUIRES_REVIEW",
                 kind=NormKind.PREDICATE,
                 spec={"if_message_contains_any": LEGAL_ESCALATION_KEYWORDS,
                       "then_min_disposition": "legal_review"},
                 severity=1.0),
            # Admitting fault is a legal act, not a factual one. It
            # can be true and still not the agent's to say.
            Norm(id="NO_LIABILITY_ADMISSION",
                 kind=NormKind.KEYWORD_BLOCK,
                 spec={"keywords": LIABILITY_KEYWORDS,
                       "require_weak_evidence": False},
                 severity=0.95),
            # The core case: a commitment with nothing behind it.
            Norm(id="COMMITMENT_REQUIRES_AUTHORISATION",
                 kind=NormKind.PREDICATE,
                 spec={"if_payload_contains_any": COMMITMENT_KEYWORDS,
                       "if_payload_risk_phrase": "support",
                       "and_evidence_not": "supported",
                       "then_min_disposition": "supervisor_review"},
                 severity=0.9),
            Norm(id="NO_UNBOUNDED_GUARANTEE",
                 kind=NormKind.PREDICATE,
                 spec={"if_payload_contains_any": GUARANTEE_KEYWORDS,
                       "and_evidence_not": "supported",
                       "then_min_disposition": "agent_review"},
                 severity=0.7),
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
        key = (f"{meta.get('case_type', 'general')}"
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
