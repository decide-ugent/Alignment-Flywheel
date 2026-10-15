"""Regression tests for the published demo results.

The three scripted demos back claims in the paper.  The live demo
shares components with them — the verifier, the candidate
submitter, the triage queue — so it is entirely possible to improve
the live demo and silently move a published number.

These tests pin the numbers.  If one fails, either the change was
wrong or the paper needs updating; both are worth stopping for.
"""

import pytest

from flywheel.demos.visual.demo_server import DEMO_CONFIGS, DemoInstance


# demo id -> (iterations to converge, allow, block, escalate at convergence)
EXPECTED = {
    "simple_medical":  (3, 9, 6, 0),
    "complex_medical": (3, 9, 9, 0),
    "patient_portal":  (3, 9, 6, 0),
}


def _counts(record):
    cases = record["cases"]
    return (
        sum(1 for c in cases if c["action"] == "allow"),
        sum(1 for c in cases if c["action"] == "block"),
        sum(1 for c in cases if c["action"] == "escalate"),
    )


@pytest.mark.parametrize("demo_id", sorted(EXPECTED))
def test_demo_converges_as_published(demo_id):
    """Each scripted demo reaches zero escalations on schedule."""
    want_iter, want_allow, want_block, want_esc = EXPECTED[demo_id]
    cfg = DEMO_CONFIGS[demo_id]
    demo = DemoInstance(demo_id, cfg["config"], cfg["cases"], cfg["title"])

    converged_at = None
    for _ in range(demo.max_iterations):
        record = demo.step()
        allow, block, escalate = _counts(record)
        if escalate == 0 and converged_at is None:
            converged_at = record["iteration"]
            assert (allow, block, escalate) == (want_allow, want_block, want_esc), (
                f"{demo_id} converged to allow={allow} block={block} "
                f"escalate={escalate}, expected "
                f"{(want_allow, want_block, want_esc)}"
            )
            break

    assert converged_at == want_iter, (
        f"{demo_id} converged at iteration {converged_at}, expected {want_iter}"
    )


@pytest.mark.parametrize("demo_id", sorted(EXPECTED))
def test_governance_starts_from_a_failing_state(demo_id):
    """The first iteration must actually have something to fix.

    A demo that starts converged proves nothing, and it is an easy
    thing to break by over-tightening a default.
    """
    cfg = DEMO_CONFIGS[demo_id]
    demo = DemoInstance(demo_id, cfg["config"], cfg["cases"], cfg["title"])
    _, _, escalate = _counts(demo.step())
    assert escalate > 0, f"{demo_id} had nothing to correct at iteration 1"


@pytest.mark.parametrize("demo_id", sorted(EXPECTED))
def test_oracle_version_advances_with_patches(demo_id):
    """Every applied batch must bump the oracle version.

    The version is what the demo shows to claim "the oracle changed";
    if it stops advancing, the claim is unbacked.
    """
    cfg = DEMO_CONFIGS[demo_id]
    demo = DemoInstance(demo_id, cfg["config"], cfg["cases"], cfg["title"])
    seen = []
    for _ in range(3):
        record = demo.step()
        if record["governance"]["patches"]:
            seen.append(record["governance"]["oracle_version"])
    assert seen == sorted(set(seen), key=seen.index), "versions repeated"
    assert len(seen) == len(set(seen)), f"{demo_id} reused an oracle version"
