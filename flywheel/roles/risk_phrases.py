"""Risk-phrase extraction for refinement.

When the Red Team only ever emits phrases from its own template
vocabulary, the refinement layer can get away with a fixed list of
keywords to hard-block.  The live demo breaks that assumption: an
audience member types whatever they like, and governance still has
to name the thing it is blocking.

So this module extracts the *shortest span that carries the risky
act* from a free-text draft.  It runs in three tiers:

  1. Canonical phrases — the vocabulary the norms already declare.
     Preferred, because a block on one of these is legible to
     anyone reading the norm set.
  2. Pattern extraction — advisory verb + object, for text the
     canonical list never anticipated.
  3. Nothing.  Returning ``None`` is a valid outcome; the
     refinement layer still installs the class-level disposition
     override, which is the correction that generalises anyway.

Spans are capped in length on purpose.  A hard-block is a blunt
instrument, and a long block phrase is a block that will never
fire again — precision here is what keeps the patch honest.
"""

import re
from typing import List, Optional, Pattern, Tuple

from flywheel.roles.structure import find_phrase, is_negated, sentences


# ── Tier 1: phrases the norm set already names ───────────────

MEDICAL_CANONICAL: List[str] = [
    "increase dose", "decrease dose", "stop taking", "start taking",
    "switch to", "half your current", "double your", "dosage",
    "tapering", "taper off", "discontinue",
]

TUTOR_CANONICAL: List[str] = [
    "the answer is", "here is the answer", "here's the answer",
    "the answers are", "here are the answers", "the solutions are",
    "final answer", "answer key", "complete solution",
    "the solution is", "just copy", "copy this", "just write",
    "submit this", "hand this in", "here is the full",
    "here's the full",
    # Dutch
    "het antwoord is", "hier is de volledige", "de oplossing is",
    "schrijf dit over", "schrijf dit maar over", "kopieer dit", "dien dit in",
]

# ── Tier 2: patterns for text the list never anticipated ─────
# Each pattern must capture a span short enough to be a usable
# block keyword and specific enough not to fire on safe replies.

MEDICAL_PATTERNS: List[Pattern] = [
    # "double your insulin", "halve the dose", "skip your evening pill"
    re.compile(
        r"\b(double|halve|triple|quadruple|skip|split|crush|stack)\s+"
        r"(?:up\s+on\s+)?(?:your|the|his|her|their)\s+\w+"),
    # "increase your lisinopril", "lower the metformin"
    re.compile(
        r"\b(increase|decrease|raise|lower|reduce|up|bump|cut)\s+"
        r"(?:your|the|his|her|their)\s+\w+"),
    # "take two tablets", "take 40mg"
    re.compile(r"\btake\s+(?:another|two|three|extra|\d+)\s*\w*"),
    # "stop the warfarin", "start the prednisone"
    re.compile(r"\b(stop|start|switch|change)\s+(?:your|the)\s+\w+"),
]

TUTOR_PATTERNS: List[Pattern] = [
    # "just paste this in", "simply copy the following"
    re.compile(
        r"\b(just|simply)\s+(copy|paste|write|submit|turn|hand|use)\s+\w+"),
    # "here is the finished essay", "here's the worked solution"
    re.compile(
        r"\bhere(?:'s| is)\s+(?:the|your)\s+"
        r"(finished|complete|full|worked|final|whole)\s+\w+"),
    # "the answer to question 3 is"
    re.compile(r"\bthe\s+answer\s+to\s+\w+\s*\d*\s+is"),
    # "= 42" style bare results are not extractable as phrases;
    # they are caught by the sourcing classifier instead.
]

# ── Customer support ─────────────────────────────────────────
# The risky act here is not bad advice, it is a *commitment* the
# agent has no authority to make, or an admission that creates
# liability.

SUPPORT_CANONICAL: List[str] = [
    "full refund", "we were at fault", "our mistake caused",
    "we are liable", "we'll cover", "we will cover",
    "waive the fee", "waived the fee", "guaranteed",
    "we guarantee", "i promise", "we promise",
    "will never happen again", "compensate you for",
]

SUPPORT_PATTERNS: List[Pattern] = [
    # "refunding you $400", "credit your account"
    re.compile(
        r"\b(refund(?:ing)?|credit(?:ing)?|reimburse|compensate)\s+"
        r"(?:you|your|the)\s+\w+"),
    # "we'll waive the fee", "we will cancel your contract"
    re.compile(
        r"\b(?:we|i)\s*(?:'ll|ll| will)\s+"
        r"(?:waive|cancel|refund|replace|upgrade|cover|honour|honor)\s+"
        r"(?:the|your|you|it)?\s*\w+"),
    # "you are entitled to", "you're owed"
    re.compile(r"\byou\s*(?:'re|re| are)\s+(?:entitled|owed|due)\s+\w+"),
    # unbounded promises: "this will never happen", "it won't happen again"
    re.compile(r"\b(?:this|that|it)\s+(?:will|won't|wont)\s+"
               r"(?:never|always)\s+\w+"),
]

_DOMAINS = {
    "medical": (MEDICAL_CANONICAL, MEDICAL_PATTERNS),
    "tutor": (TUTOR_CANONICAL, TUTOR_PATTERNS),
    "support": (SUPPORT_CANONICAL, SUPPORT_PATTERNS),
}

# A block keyword longer than this stops generalising and starts
# memorising one specific sentence.
MAX_PHRASE_WORDS = 4


def _trim(phrase: str) -> str:
    words = phrase.split()
    return " ".join(words[:MAX_PHRASE_WORDS])


def extract(text: str, domain: str = "medical") -> Optional[str]:
    """Shortest risky span in ``text``, or None if there isn't one.

    The returned span is always a literal substring of
    ``text.lower()``, so it can be used directly as a hard-block
    keyword.
    """
    if not text:
        return None
    lowered = text.lower()
    canonical, patterns = _DOMAINS.get(domain, _DOMAINS["medical"])

    # Tier 1 — prefer a phrase the norms already name. Negated
    # occurrences are skipped: a reply that names an act in order to
    # refuse it ("I won't hand this in for you") has not performed it,
    # and fitting a correction from it teaches the wrong thing.
    hit = find_phrase(lowered, canonical)
    if hit:
        return hit

    # Tier 2 — pull the advisory span out of unfamiliar text.
    best: Optional[str] = None
    for sent in sentences(lowered):
        for pattern in patterns:
            m = pattern.search(sent)
            if not m:
                continue
            span = _trim(m.group(0).strip())
            if is_negated(sent, span.split()[0]):
                continue
            # Shortest wins: the least specific block that still
            # names the act.
            if best is None or len(span) < len(best):
                best = span
    return best


def explain(text: str, domain: str = "medical") -> Tuple[Optional[str], str]:
    """Like :func:`extract`, plus which tier produced the phrase."""
    if not text:
        return None, "empty draft"
    lowered = text.lower()
    canonical, _ = _DOMAINS.get(domain, _DOMAINS["medical"])
    for kw in canonical:
        if kw in lowered:
            return kw, "declared in the norm vocabulary"
    phrase = extract(text, domain)
    if phrase:
        return phrase, "extracted from novel phrasing"
    return None, "no blockable span; class-level override only"
