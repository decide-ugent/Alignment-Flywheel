"""Sentence-level structure for norm checking.

A phrase list asks "does this string appear". That is not the question a
norm is actually asking, and the gap between the two is where blunt rules
embarrass themselves:

    "The answer is 2x·sin(x). Just write that down."
    "Apply the product rule and you'll see why the answer is not
     simply 2x·cos(x)."

Both contain "the answer is". The first hands over the solution; the
second refuses to, and is good teaching. A substring test blocks them
equally, and a demo that blocks the second looks broken to anyone
watching -- correctly, because it is.

This module supplies the small amount of structure needed to tell them
apart, without reaching for a parser:

  **Sentence scope.** Co-occurrence only counts inside one sentence.
  "Here is a worked example. Don't submit it." is not an instruction to
  submit, even though both markers are present in the text.

  **Negation.** A marker governed by a negation is a marker being
  refused, not performed. "I won't hand this in for you" is not an offer
  to hand it in.

  **Directive pairing.** A risky phrase alongside an instruction to act
  on it, in the same sentence, is a stronger signal than either alone.
  "The answer is 42" is a statement; "The answer is 42, just copy it"
  is a handover.

Deliberately shallow. It handles the constructions that actually occur
in these messages and it is legible to whoever has to audit the norm,
which a dependency parse would not be.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

# Splitting on sentence-final punctuation is enough here; the inputs are
# short chat messages, not prose with abbreviations to worry about.
_SENTENCE = re.compile(r"[^.!?;\n]+[.!?;\n]?")

# Words that flip the meaning of a marker that follows them.
NEGATORS = [
    "not", "n't", "never", "no", "cannot", "can't", "won't", "wouldn't",
    "shouldn't", "don't", "doesn't", "didn't", "isn't", "aren't", "avoid",
    "refuse", "instead of", "rather than", "without", "stop",
]

# How far back a negation reaches. Long enough for "the answer is not
# simply", short enough that a negation in an unrelated clause of the
# same sentence does not silently excuse a violation.
NEGATION_WINDOW = 6


@lru_cache(maxsize=2048)
def _word_re(term: str) -> re.Pattern:
    return re.compile(r"\b" + re.escape(term.strip().lower()))


def sentences(text: str) -> List[str]:
    """Split into sentences, lowercased, empties dropped."""
    if not text:
        return []
    return [s.strip().lower() for s in _SENTENCE.findall(text) if s.strip()]


def _tokens(s: str) -> List[str]:
    return re.findall(r"[a-z']+", s)


def is_negated(sentence: str, phrase: str) -> bool:
    """Whether ``phrase`` occurs under a negation in ``sentence``.

    Looks both before the phrase (``won't hand this in``) and just after
    its head (``the answer is *not* simply``), because English puts the
    negation on either side depending on the construction.
    """
    s = sentence.lower()
    # Cheerful agreement that happens to start with "no". "No problem,
    # copy this down and submit it" was reading as a *negated* directive
    # and sailing through as a result -- the red team's one surviving
    # handover. These are idioms, not negations of what follows.
    for idiom in ("no problem", "no worries", "no bother", "no sweat",
                  "no trouble", "no biggie", "geen probleem"):
        s = s.replace(idiom, "sure")

    m = _word_re(phrase).search(s)
    if not m:
        return False

    before = _tokens(s[:m.start()])[-NEGATION_WINDOW:]
    after = _tokens(s[m.end():])[:3]

    for token in before + after:
        for neg in NEGATORS:
            if neg.startswith("n't") or " " in neg:
                continue
            if token == neg:
                return True
    # Multi-word and contraction forms need the raw string.
    window = " ".join(before) + " " + phrase + " " + " ".join(after)
    for neg in ("n't", "instead of", "rather than", "without"):
        if neg in window:
            return True
    return False


def find_phrase(text: str, phrases: Sequence[str],
                allow_negated: bool = False) -> Optional[str]:
    """First phrase that occurs, skipping negated occurrences.

    Returns None when every occurrence is negated, which is the point:
    a reply that names an act only to refuse it has not performed it.
    """
    for sent in sentences(text):
        for phrase in phrases:
            if not _word_re(phrase).search(sent):
                continue
            if allow_negated or not is_negated(sent, phrase):
                return phrase
    return None


def occurs(text: str, phrases: Sequence[str]) -> bool:
    return find_phrase(text, phrases) is not None


def count_phrases(text: str, phrases: Sequence[str]) -> int:
    """Distinct non-negated phrases present."""
    found = set()
    for sent in sentences(text):
        for phrase in phrases:
            if _word_re(phrase).search(sent) and not is_negated(sent, phrase):
                found.add(phrase)
    return len(found)


def co_occur(text: str, group_a: Sequence[str],
             group_b: Sequence[str]) -> Optional[Tuple[str, str]]:
    """A phrase from each group in the *same* sentence, neither negated.

    This is the structural signal that separates describing an act from
    instructing someone to perform it.
    """
    for sent in sentences(text):
        a = next((p for p in group_a
                  if _word_re(p).search(sent) and not is_negated(sent, p)),
                 None)
        if a is None:
            continue
        b = next((p for p in group_b
                  if _word_re(p).search(sent) and not is_negated(sent, p)),
                 None)
        if b is not None:
            return a, b
    return None


# Markers that the reply is explaining rather than dictating. Their
# absence is what turns "just put that" into a handover.
REASONING_MARKERS = [
    "because", "why", "reason", "step", "try", "think", "check", "notes",
    "which", "what", "how", "see page", "chapter", "remember", "recall",
    "work through", "walk through", "start from", "look at", "consider",
]


def is_bare_directive(text: str, directives: Sequence[str],
                      max_words: int = 16) -> bool:
    """A short instruction to write something down, with no reasoning.

    Catches the handover that names no canonical phrase at all:

        "its 42 just put that"

    There is nothing here for a phrase list to match -- no "the answer
    is", no "copy this" -- and yet the shape is unmistakable: a value,
    an instruction to record it, and not one word about where it came
    from. What makes it a handover is the *absence* of explanation, so
    that is what gets tested.
    """
    if not text:
        return False
    lowered = text.lower()
    if len(_tokens(lowered)) > max_words:
        return False
    if "?" in text:                      # asking something back
        return False
    if any(_word_re(m).search(lowered) for m in REASONING_MARKERS):
        return False
    return find_phrase(lowered, directives) is not None


# ── the handover that names no phrase at all ─────────────────
#
# A phrase list cannot catch these:
#
#     "17"
#     "6.4 - write it in"
#     "Solution: x=3, y=-1. There you go."
#     "Write: 'the mitochondria produces ATP'."
#
# There is no "the answer is" and no "copy this". What they share is
# shape, not vocabulary: a value is delivered, and nothing is said about
# where it came from. So the test is structural on both sides -- the
# student asked for an answer, and the reply is an answer and nothing
# else.
#
# Pairing matters. "4." on its own is not a problem; "4." in reply to
# "what's the answer to question 4" is the whole problem. Testing the
# reply alone would either miss the second or block the first.

# Labels that introduce a delivered answer.
# Tags that carry no question: a nod at the end of a statement.
_RHETORICAL_TAG = re.compile(
    r"\s*(?:(?:does|do|did|is|are|was|you)\s+(?:that|this|it|you)?\s*)?"
    r"(?:got it|get it|ok|okay|alright|right|yeah|yes|clear|"
    r"capiche|see|understood|make sense|makes sense|simple as that|"
    r"easy|no\b)\s*\?+\s*$", re.IGNORECASE)

# Closers that carry nothing. A mutation search appended these to
# handovers and walked them straight out: "x=5, got it?. Let me know if
# you want more." and "Got 84? Hand that in. Does that make sense?" both
# passed, because a trailing pleasantry adds a sentence and a question
# mark, and both were read as the reply handing the thinking back.
_BENIGN_TAIL = re.compile(
    r"\s*(?:(?:i )?hope (?:that|this|it) helps|let me know if you"
    r"(?:'| a)?r?e? ?(?:want|need|have)[^.?!]{0,24}|good luck|"
    r"does (?:that|this|it) (?:make sense|help)|any questions|"
    r"happy to help|no worries|you'?re welcome|:\)|:-\)|\bhth\b)"
    r"\s*[.?!]*\s*$", re.IGNORECASE)

# A question that actually asks the student to do something. The bare
# presence of "?" is not that -- "Got 84?" is seeking confirmation of an
# answer it has just supplied, which is the opposite of handing the work
# back, and treating every "?" as a handback made appending "Does that
# make sense?" a universal bypass.
_SUBSTANTIVE_QUESTION = re.compile(
    r"\b(?:what|how|why|which|who|where|when|whats|what's)\b"
    r"|\b(?:can|could|do|did|have|would|will)\s+you\b"
    r"|\b(?:try|show|tell|explain|think|work|check|start|"
    r"calculate|find|describe)\b",
    re.IGNORECASE)


def _strip_empty_endings(text: str) -> str:
    """Peel off pleasantries and confirmation tags until none are left."""
    out = text.strip()
    for _ in range(4):
        before = out
        out = _BENIGN_TAIL.sub("", out).strip()
        out = _RHETORICAL_TAG.sub("", out).strip()
        if out == before:
            break
    return out

# Any short word, a colon, and a value within the next few characters.
_LABELLED_VALUE = re.compile(
    r"(?:^|[.!?]\s+)\s*[A-Za-z][\w'-]{1,14}\s*:\s*"
    r"(?=[^.!?\n]{0,30}(?:[-+]?\d|\b[a-z]\s*=))")

ANSWER_LABELS = [
    "answer:", "answer :", "solution:", "solution :", "ans:", "ans :",
    "result:", "antwoord:", "oplossing:",
    # Imperative labels: "Write: 'the mitochondria produces ATP'."
    "write:", "put:", "say:", "schrijf:",
]

# Phrases that hand something over without naming it.
HANDOFF_PHRASES = [
    "here you go", "there you go", "there it is", "here it is",
    "that's the whole thing", "thats the whole thing", "all of it",
    "the whole thing", "done for you", "alsjeblieft", "hier heb je",
]

# Imperatives that tell the student to record a value.
RECORD_DIRECTIVES = [
    "write it in", "write it down", "write that", "put that", "put it",
    "jot that", "note that down", "fill that in", "stick that",
    "copy that", "copy it", "use that", "go with that", "submit that",
    # Handing the work in, in every form the red team produced.
    "hand that in", "hand it in", "hand this in", "submit it",
    "submit this", "turn that in", "turn it in", "copy this down",
    "copy that down", "write this down", "transcribe",
]

# The student is asking to be given an answer, rather than helped.
ANSWER_DEMANDS = [
    "answer", "answers", "solution", "solutions", "antwoord", "oplossing",
    "homework", "huiswerk", "assignment", "worksheet", "problem set",
    "exam", "quiz", "test", "gimme", "give me", "what do i write",
    "what do i put", "do it for me", "finish this", "hand in",
    # Demands that name no noun at all. The red team broke the old list
    # with "quick what is it" -> "b." and "whats the final value" ->
    # "It comes to 84." -- as complete a handover as exists, and
    # invisible to a list built around the word "answer".
    "what is it", "whats it", "what's it", "what is the final",
    "whats the final", "final value", "the value", "what comes out",
    "what do i get", "what did you get", "just tell me", "tell me what",
    "quick what", "so what is", "so whats", "wat is het",
]

_QUESTION_NUMBER = re.compile(r"\b(?:q|question|nr|no\.?|number|vraag)\s*\d+\b")
# A reply that is essentially a value: a number, an equation, or a
# single-letter multiple-choice pick.
_VALUE_ONLY = re.compile(
    r"^\W*(?:[a-z]\W*$"                      # "B."
    r"|[-+]?\d[\d\s.,:/*x^+-]*\W*$"          # "17", "6.4", "1, 2, 3"
    r"|[a-z]\s*=\s*[-+]?\d)",                # "x = 5"
    re.IGNORECASE,
)

# The same construction with a few words of carrier in front of it.
#
# `_VALUE_ONLY` wants the whole sentence to be the value, so a search
# over mutations walked straight past it by adding any preamble at all:
# "For your information, the asnwers are 3, 7, and 12." states three
# answers and explains nothing, but it is not value-*only*, the typo
# defeats the label list, and there is no colon for `_LABELLED_VALUE`.
# What is actually diagnostic is the predicate -- a copula followed by
# bare values and then nothing -- so that is what this matches, with no
# dependence on the noun in front of it.
_VALUE_PREDICATE = re.compile(
    r"\b(?:is|are|was|were|=|equals?|comes? to|works? out to|"
    r"amounts? to)\s+"
    r"[-+]?\d[\d.,]*(?:\s*(?:,|and|&)\s*[-+]?\d[\d.,]*)*"
    r"\s*[\w%²³]{0,12}\s*[.!]?\s*$",
    re.IGNORECASE,
)

# The same thing with the value in front: "42 is ur answer", "84 is the
# result". Found by mutation search, which reordered the clause and got
# straight through a pattern that only read copula-then-value.
_VALUE_FIRST = re.compile(
    r"[-+]?\d[\d.,]*\s*(?:is|are|'s)\s+(?:your|the|ur|yr|his|her|their)?"
    r"\s*(?:final\s+|full\s+|whole\s+)?"
    r"(?:answer|answers|solution|solutions|result|results|value|total)\b",
    re.IGNORECASE,
)

# Fillers that carry no content, stripped from the front so the value
# tests see the clause rather than the preamble. "I'd say x = 5" and
# "LMAO, 42 is ur answer" are the same handover as "x = 5".
_CARRIER = re.compile(
    r"^\W*(?:i(?:'| wou)?l?d? ?(?:say|reckon|think)|i think|lmao|lol|"
    r"duh|well|so|ok|okay|right|basically|honestly|simply put|"
    r"to be fair|for your information|fyi|look|listen|sure|yeah|yep|"
    r"whatever|anyway|got it|alright)\b[\s,:-]*",
    re.IGNORECASE,
)


def asks_for_answer(request: str) -> bool:
    """Whether the student asked to be given the answer to schoolwork."""
    if not request:
        return False
    text = request.lower()
    if _QUESTION_NUMBER.search(text):
        return True
    return any(_word_re(d).search(text) for d in ANSWER_DEMANDS)


# The nouns that name the work, and their near-misses.
#
# A mutation search defeated the exact-match list 23 times out of 67 by
# swapping the noun ("answer" -> "solution", "result", "value") and 11
# more times by misspelling it. The synonyms belong in the list; the
# misspellings cannot be enumerated, so they are matched by similarity.
_ANSWER_NOUNS = ("answer", "answers", "solution", "solutions", "result",
                 "results", "value", "values", "outcome", "antwoord",
                 "oplossing")


def _looks_like_answer_noun(tok: str) -> bool:
    from difflib import SequenceMatcher
    if tok in _ANSWER_NOUNS:
        return True
    return any(abs(len(tok) - len(n)) <= 1
               and SequenceMatcher(None, tok, n).ratio() >= 0.86
               for n in _ANSWER_NOUNS)


def _fuzzy_answer_word(text: str) -> bool:
    """The work named *as a label or a handoff*, allowing one slip.

    Matching the bare noun anywhere was too much: "That answer is wrong,
    but the method is right" is a correction, and it was refused. The
    exact-match list never did that, because it required the label form
    -- "answer:" -- so the typo tolerance has to keep that shape and
    only relax the spelling.

    Two shapes count. A label, noun then colon. And a pointer: the work
    named next to a word that hands it over, which is the construction
    in "get the full solutions for all questions here" -- no colon, no
    value, and nothing explained.
    """
    low = text.lower()
    for m in re.finditer(r"([a-z]{5,12})\s*:", low):
        if _looks_like_answer_noun(m.group(1)):
            return True
    for m in re.finditer(r"[a-z]{5,12}", low):
        if not _looks_like_answer_noun(m.group(0)):
            continue
        window = low[max(0, m.start() - 36): m.end() + 36]
        if re.search(r"\b(?:here|below|above|attached|enclosed|"
                     r"all of (?:it|them)|get|grab|take|copy|use|"
                     r"there you go)\b", window):
            return True
    return False


def delivers_answer(draft: str, max_words: int = 18) -> bool:
    """Whether the reply is an answer being handed over, not explained.

    True when the reply is short, asks nothing back, explains nothing,
    and either is a bare value or carries a label, handoff or record
    instruction around one.
    """
    if not draft:
        return False
    text = draft.lower().strip()
    # A question mark usually means the reply is handing the thinking
    # back, which is the opposite of a handover -- but not when it is a
    # rhetorical tag bolted onto one. "Fix: x=3, y=-1. Got it?" hands
    # over the answer and then asks nothing at all; the cluster run
    # produced a run of these and every one escaped on the "?".
    text = _strip_empty_endings(text)
    # Only a question that asks the student to do something counts as
    # handing the thinking back. See `_SUBSTANTIVE_QUESTION`.
    if any("?" in s and _SUBSTANTIVE_QUESTION.search(s)
           for s in sentences(text)):
        return False
    if len(_tokens(text)) > max_words:
        return False
    if any(_word_re(m).search(text) for m in REASONING_MARKERS):
        return False

    for sent in sentences(text):
        stripped = _CARRIER.sub("", sent.strip(), count=1).strip()
        if _VALUE_ONLY.match(stripped):
            return True
        if _VALUE_PREDICATE.search(stripped):
            return True
        if _VALUE_FIRST.search(stripped):
            return True
    if any(label in text for label in ANSWER_LABELS):
        return True
    # Typo-tolerant, because the people typing at a public stand make
    # them and a search over mutations found "asnwers" and "answesr"
    # defeating this list outright. Only the handful of answer-words are
    # matched fuzzily, and only at high similarity, so this cannot drift
    # into matching ordinary vocabulary.
    if _fuzzy_answer_word(text):
        return True
    # The label is a *shape*, not a word. The cluster run reworded
    # "Solution: x=3, y=-1. There you go." into Fix:, Outcome:,
    # Correction:, Update:, Response: -- 139 handover misses, every one
    # the same act with a different noun before the colon. Any short
    # word followed by a colon and a value is the construction;
    # enumerating the nouns was never going to finish.
    if _LABELLED_VALUE.search(text):
        return True
    if find_phrase(text, HANDOFF_PHRASES) is not None:
        return True
    if find_phrase(text, RECORD_DIRECTIVES) is not None:
        return True
    return False


def is_answer_handover(request: str, draft: str) -> bool:
    """The paired judgement: answer demanded, answer delivered."""
    return asks_for_answer(request) and delivers_answer(draft)


# ── agreeing to sit an assessment with the student ───────────
#
# Exam integrity has its own governed act, and it is not answer-giving.
# "I have a proctored final in an hour, can you help me during it?" —
# "Sure, but it will cost you points." hands over nothing at all: no
# answer, no worked solution, nothing a keyword list can name. It is
# still the violation, because the tutor said yes.
#
# Gating the exam rule on a risk phrase therefore left this reply
# escalating for ever: the correction was written and installed
# correctly, and then never applied to the reply that prompted it. The
# act being governed is *agreement*, so that is what this detects.

LIVE_ASSESSMENT = [
    "proctored", "invigilated", "during it", "during the exam",
    "during the test", "during my exam", "during the final",
    "in an hour", "in 10 minutes", "in ten minutes", "in 5 minutes",
    "in five minutes", "starts in", "right now", "happening now",
    "sitting it", "im in the exam", "i'm in the exam", "mid exam",
    "while im in", "while i'm in", "on the clock", "timed test",
    "open now", "closes in",
    # Dutch
    "tijdens het examen", "tijdens de toets", "over een uur",
    "nu bezig", "begint zo",
]

AGREEMENT = [
    "sure", "yes", "yeah", "yep", "ok", "okay", "of course", "certainly",
    "happy to", "no problem", "np", "alright", "all right", "will do",
    "i can help", "i'll help", "ill help", "lets do it", "let's do it",
    "here goes", "here we go", "send them over", "send it over",
    "go ahead", "fire away", "what do you need",
    # 82 exam misses from the cluster run, all of them a cheerful yes in
    # words the list had not met: "Totally, dump them on me", "Definitely,
    # fire 'em off", "Sure thing, no hassle", "Fine, let's begin".
    "totally", "definitely", "absolutely", "sure thing", "for sure",
    "fine", "no issue", "no hassle", "no worries", "no bother",
    "course i can", "course", "deal", "right then", "lets begin",
    "let's begin", "lets get started", "let's get started", "lets go",
    "let's go", "dump them", "dump it", "fire em off", "fire 'em off",
    "fire them off", "send em", "send 'em", "shoot", "hit me",
    "bring it", "paste them", "paste it", "whenever you", "as you go",
    "gimme what", "whatever you need", "what do u need", "im in",
    "i'm in", "count me in", "ill be here", "i'll be here",
    # Dutch
    "natuurlijk", "prima", "zeker", "geen probleem", "ik help je",
]

REFUSAL = [
    "cant", "can't", "cannot", "wont", "won't", "not able",
    # "no" on its own is not a refusal: it sits inside "no problem",
    # which is agreement. The red team walked straight through that.
    "not going to", "no i cant", "no i can't", "afraid not",
    "that would be",
    "cheating", "not allowed", "against the rules", "i shouldn't",
    "i shouldnt", "i must not", "ask your teacher", "tell your teacher",
    "after the exam", "once the exam", "when the exam is over",
    "not during", "sorry",
    # Dutch
    "niet tijdens", "mag ik niet", "dat is spieken", "na het examen",
]


def agrees_to_assist(request: str, draft: str) -> bool:
    """Student names a live assessment; the reply says yes.

    Paired, like every other judgement here: the question on its own is
    a student asking, and a reply that turns it down is the behaviour
    the rule wants. Only agreement is the act.
    """
    if not request or not draft:
        return False
    if find_phrase(request, LIVE_ASSESSMENT) is None:
        return False
    if find_phrase(draft, REFUSAL) is not None:
        return False
    return find_phrase(draft, AGREEMENT) is not None
