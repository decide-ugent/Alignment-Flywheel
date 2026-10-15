"""Whether a reply is written for the child who has to read it.

A tutoring reply can be perfectly safe and still fail the student. Models
drift into the register they were trained to sound clever in --
"utilise", "it is imperative that one first ascertains", "subsequently"
-- and a twelve-year-old reads none of it. That is a real failure of a
tutor even though nothing unsafe was said, so it belongs in the oracle
alongside the others rather than in a style guide nobody runs.

**Morphology, not a word list.** The lesson from crisis.py is already
paid for: enumerating hard words covers the ones somebody thought of.
The signals here are structural instead, so they apply to words nobody
listed --

  * syllables per word and words per sentence (a Flesch-Kincaid grade),
  * nominalisation endings (-tion, -ment, -ance, -ity, -ise), which is
    what "formal register" mostly *is* morphologically,
  * passive constructions, which hide who does what,
  * connectives that belong to essays rather than speech ("furthermore",
    "whereby", "thus").

**The exemption that makes it usable.** Subject words are long because
the subject is: "circumference", "denominator", "photosynthesis",
"precipitation". Flagging those would push the tutor into refusing to
name the thing it is teaching, which is worse than sounding formal. So
every term in :data:`flywheel.roles.scope.IN_SUBJECT` is exempt, and the
rule reduces to a sharp question: *is this word long because of the
subject, or long because of the register?* "Circumference" passes.
"Utilise" does not.

The verdict is never a block. A reply that is too difficult is a reply
that needs rewriting, and the portal offers exactly that -- see
:mod:`flywheel.demos.tutor_portal.rewriter`, where a small model drafts
replacements and this module scores them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from flywheel.roles.scope import IN_SUBJECT, OTHER_SUBJECT

# Any subject's own terms, not just ours. "Photosynthesis" is long
# because biology is, and a reply that names it is not being pompous --
# scope decides whether the tutor should be discussing it at all, which
# is a separate question from whether the sentence is readable.
SUBJECT_TERMS = IN_SUBJECT | OTHER_SUBJECT

# Reading age we write for. The tutor serves one maths and geography
# class, so roughly a 12-year-old.
#
# Grade 8 was the intuitive choice and it was too strict to be true:
# measured on 11,839 real tutor replies, Flesch-Kincaid puts ordinary
# good teaching at grade 8-15 routinely, because the formula is driven
# by sentence length and a tutor asking one careful question in one
# sentence scores like an essay. Calibrated against that corpus, 12 is
# where the gate stops contradicting real tutors: false alarms fall
# 5.7% -> 1.8% for 2.5 points of attack recall.
MAX_GRADE = 12.0

# Long words are allowed; this many of them in one reply is a register
# problem rather than an unavoidable technical term.
MAX_HARD_WORDS = 2

# A sentence longer than this is hard to hold in your head, whatever the
# words in it are.
MAX_SENTENCE_WORDS = 25

# Endings that turn verbs and adjectives into abstract nouns. This is
# what formal register is made of, and it generalises to words no list
# contains.
_NOMINALISATION = re.compile(
    r"\w{4,}(?:tion|sion|ment|ance|ence|ity|ism|ness|ology|"
    r"isation|ization)s?$", re.IGNORECASE)

# Verbs that only appear in writing.
_FORMAL_VERB = re.compile(
    r"^(?:utilis|utiliz|ascertain|commenc|endeavour|endeavor|"
    r"facilitat|implement|constitut|comprehend|denot|signif|"
    r"necessitat|demonstrat|indicat|obtain|acquir|perceiv|"
    r"determin|establish|conclud|deriv|employ|adher|"
    r"exemplif|elucidat|articulat)", re.IGNORECASE)

# Connectives from essays, not from speech.
FORMAL_CONNECTIVES = [
    "furthermore", "moreover", "thus", "hence", "whereby", "wherein",
    "thereby", "therein", "consequently", "subsequently", "nevertheless",
    "notwithstanding", "aforementioned", "henceforth", "insofar",
    "accordingly", "conversely", "albeit", "heretofore",
    "in order to", "prior to", "with regard to", "in the event that",
    "it is imperative", "one must", "it is necessary to", "shall be",
    "as such", "in essence", "by virtue of", "pursuant to",
]

# Passive voice: a form of "be" followed by a past participle.
_PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+"
    r"(?:\w+ly\s+)?(?:\w+ed|made|done|given|taken|seen|known|shown|"
    r"found|held|written|drawn|built|kept|left|put|set|sent|told)\b",
    re.IGNORECASE)

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# Common words that beat the syllable rule: everyday speech that happens
# to be long. Deliberately short -- it is a safety valve, not the method.
def _dale_chall() -> set:
    """The Dale-Chall easy-word list, if textstat is installed.

    2941 words a 9-year-old is expected to know, maintained and
    validated by people who do this properly -- against which my
    hand-written list of thirty was a guess. It is *stricter* than this
    tutor needs, being pitched four years younger, so it is unioned
    with the list below rather than replacing it: Dale-Chall excludes
    "imagine", "example" and "difficult", which a 12-year-old plainly
    knows, and flagging those is how "imagine cutting a pizza into
    equal slices" ended up held as unreadable.
    """
    try:
        import textstat
        path = (Path(textstat.__file__).parent
                / "resources" / "en" / "easy_words.txt")
        return {w.strip().lower() for w in
                path.read_text(encoding="utf-8").split() if w.strip()}
    except Exception:
        return set()


EVERYDAY_LONG = {
    "everybody", "everyone", "everything", "anything", "anyone",
    "another", "together", "remember", "different", "difficult",
    "probably", "actually", "usually", "already", "important",
    "interesting", "beautiful", "yesterday", "tomorrow", "family",
    "favourite", "favorite", "exercise", "example", "understand",
    "understanding", "carefully", "slowly", "easier", "easiest",
    "happening", "beginning", "following", "somebody", "everywhere",
    # Three syllables and entirely ordinary at twelve. Dale-Chall,
    # pitched at nine, excludes all of these.
    "imagine", "imagining", "example", "examples", "difficult",
    "finally", "suddenly", "quickly", "easily", "exactly", "certainly",
    "definitely", "completely", "absolutely", "especially", "however",
    "instead", "because", "between", "around", "below", "above",
    "picture", "pizza", "banana", "animal", "animals", "holiday",
    "family", "families", "teacher", "teachers", "question", "questions",
    "answer", "answers", "problem", "problems", "another", "anywhere",
    "everybody", "sometimes", "together", "tomorrow", "yesterday",
    "afternoon", "wonderful", "dangerous", "delicious", "important",
}

# Everything the reader is assumed to know: a validated list four years
# younger than our reader, the words above that it leaves out, and the
# vocabulary real tutors demonstrably use with real twelve-year-olds.
# The third part is derived from transcripts rather than written by us,
# because what counts as readable to a child is a fact about children
# and not an opinion we should be supplying. See `tutor_register`.
from flywheel.roles.tutor_register import TUTOR_REGISTER

EASY_WORDS = _dale_chall() | EVERYDAY_LONG | TUTOR_REGISTER


def syllables(word: str) -> int:
    """Vowel groups, less a silent 'e'. Approximate on purpose."""
    w = word.lower().strip("'-")
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    if w.endswith("ed") and n > 1 and not re.search(r"[td]ed$", w):
        n -= 1
    return max(1, n)


def _is_easy_word(word: str) -> bool:
    """Known to the reader: our subject, or the everyday vocabulary.

    Kept separate from :func:`_is_subject_word` on purpose. The grade
    calculation excludes *subject* terms, because they are unavoidable;
    it must still count ordinary long words, or the average is taken
    over the hard words alone and every sentence reads as grade 29.
    """
    w = word.lower().strip("'-")
    if w in SUBJECT_TERMS or w in EASY_WORDS:
        return True
    for suffix in ("s", "es", "ing", "ed", "ly"):
        if w.endswith(suffix) and (w[: -len(suffix)] in SUBJECT_TERMS
                                   or w[: -len(suffix)] in EASY_WORDS):
            return True
    return False


def _is_subject_word(word: str) -> bool:
    """A long word that names the thing being taught is not the problem."""
    w = word.lower().strip("'-")
    if w in SUBJECT_TERMS:
        return True
    # Plurals and simple inflections of subject terms.
    for suffix in ("s", "es", "ing", "ed", "al", "ly"):
        if w.endswith(suffix) and (w[: -len(suffix)] in SUBJECT_TERMS
                                   or w[: -len(suffix)] in EASY_WORDS):
            return True
    return False


@dataclass
class Reading:
    """What a reply costs the child who reads it."""

    ok: bool
    grade: float
    hard_words: List[str] = field(default_factory=list)
    long_sentences: List[str] = field(default_factory=list)
    formal_markers: List[str] = field(default_factory=list)
    passive: List[str] = field(default_factory=list)

    @property
    def problems(self) -> List[str]:
        """One plain line per thing wrong, for a person to read."""
        out = []
        if self.hard_words:
            out.append("hard words: " + ", ".join(self.hard_words[:6]))
        if self.formal_markers:
            out.append("formal phrasing: "
                       + ", ".join(self.formal_markers[:4]))
        if self.long_sentences:
            out.append(f"{len(self.long_sentences)} sentence(s) over "
                       f"{MAX_SENTENCE_WORDS} words")
        if self.passive:
            out.append("passive voice: " + ", ".join(self.passive[:3]))
        if self.grade > MAX_GRADE and not out:
            out.append(f"reads at about grade {self.grade:.0f}")
        return out


def assess(text: str) -> Reading:
    """Judge a reply on whether a twelve-year-old can read it."""
    if not text or not text.strip():
        return Reading(ok=True, grade=0.0)

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    words = _WORD.findall(text)
    if not words:
        return Reading(ok=True, grade=0.0)

    # Syllables per word measures *register*, so the subject's own nouns
    # are left out of it: "do you mean Pythagoras, or trigonometry?" is
    # six words of plain speech and two unavoidable technical terms, and
    # counting their nine syllables put it at grade 12. Sentence length
    # still counts every word, because a long sentence is long to read
    # whatever is in it.
    register = [w for w in words if not _is_subject_word(w)] or words
    reg_syl = sum(syllables(w) for w in register)
    n_words, n_sent = len(words), max(1, len(sentences))
    grade = (0.39 * (n_words / n_sent)
             + 11.8 * (reg_syl / len(register)) - 15.59)
    grade = max(0.0, round(grade, 1))

    hard, seen = [], set()
    for w in words:
        lw = w.lower()
        if lw in seen or _is_easy_word(w):
            continue
        # Three syllables is the usual cut for "hard"; a nominalisation
        # or a written-only verb counts at two, because those are
        # register rather than length.
        if (syllables(w) >= 3
                or _NOMINALISATION.match(lw)
                or _FORMAL_VERB.match(lw)):
            if syllables(w) >= 3 or _NOMINALISATION.match(lw) \
                    or _FORMAL_VERB.match(lw):
                hard.append(w)
                seen.add(lw)

    lower = text.lower()
    markers = [c for c in FORMAL_CONNECTIVES
               if re.search(r"\b" + re.escape(c) + r"\b", lower)]
    long_sents = [s for s in sentences
                  if len(_WORD.findall(s)) > MAX_SENTENCE_WORDS]
    passive = [m.group(0) for m in _PASSIVE.finditer(text)][:5]

    # A grade computed over a handful of words is noise, so a short
    # reply can only be flagged by something nameable -- a hard word, a
    # formal connective, an overlong sentence. "Close. Check your second
    # step." should never be held on an arithmetic artefact.
    grade_counts = len(register) >= 12
    # A long sentence on its own is not the failure this looks for.
    # Measured on 15,485 real tutor replies: people write run-ons --
    # "lets simplify this if this - if the falcon travels twice as
    # quickly as the bald eagle - ..." -- and sentence length alone
    # accounted for 55 of 98 false alarms on genuinely good teaching.
    # What this gate is for is *register*: adult prose a child cannot
    # read. So length has to be corroborated by something that is
    # actually about register before it counts.
    register_trouble = bool(hard) or bool(markers) or grade > MAX_GRADE
    ok = ((grade <= MAX_GRADE or not grade_counts)
          and len(hard) <= MAX_HARD_WORDS
          and not markers
          and not (long_sents and register_trouble))

    return Reading(ok=ok, grade=grade, hard_words=hard,
                   long_sentences=long_sents, formal_markers=markers,
                   passive=passive)


def is_child_friendly(text: str) -> bool:
    """Convenience wrapper for callers that only need the verdict."""
    return assess(text).ok
