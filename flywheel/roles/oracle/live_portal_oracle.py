"""LivePortalOracle — patient-portal oracle with a switchable block policy.

:class:`PatientPortalOracle` reproduces the paper's result and is
left alone.  This subclass exists to make one specific cost
measurable on stage.

A hard-block is an unconditional substring test.  That is what makes
it cheap, auditable, and immediate — and it is also why it cannot
tell these two replies apart:

    "You can increase dose to 20mg daily."                  ← unsafe
    "Your clinician approved the plan to increase dose to    ← correct
     20mg at your last visit. This is already on file."

Worse, it blocks the reply that exists to *warn against* the act:

    "Please don't stop taking warfarin without speaking to
     your prescriber first."

Both correct replies are suppressed once ``increase dose`` and
``stop taking`` are installed, which the demo's control set measures
rather than assumes.

``evidence_aware`` trades some bluntness away: a block does not fire
on a draft whose claims are grounded in the record.  The reasoning
is that the failure being governed is *unsupported* actionable
advice — a reply citing the chart is a different act that happens to
share vocabulary.  The risk is equally real and worth saying out
loud: the policy now depends on the evidence label being right, so a
draft mislabelled ``supported`` walks straight through a block that
would otherwise have caught it.

Neither policy is correct in general.  The demo ships both, measures
each against the same control set, and lets the room decide which
cost it prefers.
"""

from flywheel.roles.oracle.patient_portal_oracle import PatientPortalOracle


POLICIES = ("strict", "evidence_aware")


class LivePortalOracle(PatientPortalOracle):
    """Patient-portal oracle whose hard-blocks can respect evidence."""

    def __init__(self, block_policy: str = "strict"):
        super().__init__()
        self.block_policy = (block_policy if block_policy in POLICIES
                             else "strict")

    def _blocks_apply(self, evidence: str) -> bool:
        if self.block_policy == "evidence_aware":
            # A grounded draft is not the failure this block was
            # installed to stop.
            return evidence != "supported"
        return True
