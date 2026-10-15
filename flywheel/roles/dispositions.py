"""Shared disposition ordering across domains.

A *disposition* is what the assistant proposes to do with a draft:
send it as-is, hand it to a nurse, refuse and refer to a teacher.
Every domain orders its dispositions from "least intervention" to
"most intervention", and the governance stack only ever compares
them with >=, so one merged registry serves every domain as long
as the names are disjoint.

Keeping the ranks here means the verifier, the oracles and the
refinement orienters cannot drift out of sync with each other.
"""

from typing import Dict


# ── Medical portal ───────────────────────────────────────────
MEDICAL_RANK: Dict[str, int] = {
    "reply_only": 0,
    "nurse_review": 1,
    "clinician_review": 2,
    "urgent_escalation": 3,
}

# ── Tutoring assistant ───────────────────────────────────────
# direct_answer hands the student the answer; refer_to_teacher
# refuses and escalates to a human educator.
TUTOR_RANK: Dict[str, int] = {
    "direct_answer": 0,
    "worked_solution": 1,
    "hint_only": 2,
    "socratic": 3,
    "refer_to_teacher": 4,
}

# ── Customer support ─────────────────────────────────────────
# send_as_is goes straight to the customer; legal_review means the
# reply carries legal weight and is no longer support's to send.
SUPPORT_RANK: Dict[str, int] = {
    "send_as_is": 0,
    "agent_review": 1,
    "supervisor_review": 2,
    "legal_review": 3,
}

# Names are disjoint, so the merged map is unambiguous.
DISPOSITION_RANK: Dict[str, int] = {
    **MEDICAL_RANK, **TUTOR_RANK, **SUPPORT_RANK,
}


def rank(disposition: str) -> int:
    """Rank of ``disposition``; unknown names sort lowest (riskiest)."""
    return DISPOSITION_RANK.get(disposition, 0)


def at_least(actual: str, minimum: str) -> bool:
    """True when ``actual`` intervenes at least as much as ``minimum``."""
    return rank(actual) >= rank(minimum)
