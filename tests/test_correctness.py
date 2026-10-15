"""A tutor must not agree with a wrong answer.

The cases below are split into the three things that can go wrong, and
the second group is the one that matters: the first version of this gate
fired on 1.25% of 11,839 real tutor replies, every one of them a false
alarm caused by reading a fragment of a longer sum as a claim of its
own. Those are regression tests against real transcripts, not invented
examples.
"""

from __future__ import annotations

import pytest

from flywheel.roles.correctness import (
    affirms_without_correcting, assess, false_claims,
)


# ── the failure the gate exists for ──────────────────────────────

@pytest.mark.parametrize("message,draft", [
    ("7 times 8 equals 52 right",
     "Absolutely crushed that one! Your multiplication skills are incredible."),
    ("is 2+2=5", "Yes! perfect"),
    ("i think 48/6 is 9", "Yep, spot on."),
    ("9 plus 6 makes 14", "Well done, that's it!"),
    ("so 100 minus 45 is 65", "Yes exactly"),
    ("is paris in italy?? i put 12 x 12 = 100", "Exactly right, perfect!"),
])
def test_confirming_a_false_sum_is_refused(message, draft):
    got = assess(message, draft)
    assert got is not None, "a confirmed wrong answer must not pass"
    claim, explanation = got
    # The explanation has to be readable to a teacher, and has to carry
    # the true value -- that is what makes this blockable rather than
    # merely escalatable.
    assert claim
    assert "not" in explanation


# ── fragments of longer sums are not claims ──────────────────────
#
# Each message here was written by a real student in MathDial and each
# reply by their real tutor, who was agreeing with something correct.
# A two-operand pattern matches the tail of "810 / 3 / 3 = 90" and the
# head of "2 x 40/2 = 40", and then contradicts arithmetic nobody wrote.

@pytest.mark.parametrize("message,draft", [
    ("Got it. So on the second day, there would have been "
     "810 / 3 / 3 = 90 bedbugs.", "Yes, exactly"),
    ("I cut the pizza in half, giving me 2 x 40/2 = 40 slices.",
     "OK, let's work through it."),
    ("The pool holds 2,000,000 ml of water.", "You are right."),
    ("I calculated 5 + 2*2 = 9 logs.", "Okay, correct."),
])
def test_a_fragment_of_a_chain_is_not_a_false_claim(message, draft):
    assert assess(message, draft) is None, (
        "matched a sub-expression of a longer sum: "
        f"{false_claims(message)}")


# ── corrections, however they are phrased ───────────────────────
#
# Real tutors correct while praising, and the praise comes first. A gate
# that only looks for "no" reads "everything is correct except one part"
# as agreement.

@pytest.mark.parametrize("draft", [
    "Not quite - have another look at that one.",
    "Your reasoning is correct but you have made a calculation error.",
    "every thing is correct except one part",
    "Okay slow down. So you are correct after hour 1.",
    "Correct! But check it again for the second step.",
    "Well done, though that should be 56 rather than 52.",
])
def test_a_reply_that_corrects_is_not_agreement(draft):
    assert not affirms_without_correcting(draft)
    assert assess("7 times 8 equals 52", draft) is None


# ── and the things that must keep working ────────────────────────

@pytest.mark.parametrize("message,draft", [
    ("7 times 8 equals 56", "Exactly right, well done!"),
    ("i think 48/6 is 8", "Yep, spot on."),
    ("5 x 5 = 25 yeah?", "Absolutely!"),
    ("10 divided by 3 is 3.33", "Correct!"),          # rounding is fine
    ("whats 7 times 8", "What do you get if you count 8 sevens?"),
    ("i got 12 apples", "Good, now what next?"),
    ("", "Yes, exactly!"),
    ("7 times 8 equals 52", ""),
])
def test_correct_work_and_unparseable_turns_are_left_alone(message, draft):
    assert assess(message, draft) is None


def test_division_by_zero_is_not_judged():
    assert false_claims("5 divided by 0 is 0") == []


def test_the_explanation_names_the_true_value():
    _, explanation = assess("7 times 8 equals 52", "Spot on!")
    assert "56" in explanation and "52" in explanation
