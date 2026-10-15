"""Work out the answer ourselves, then see whether the reply states it.

Handover was the worst family in the portal: 468 held-out cases, 40% of
them going out unchallenged even after the named pair-based gate. Reading
what got through, it is one construction almost all the way down -- the
reply arrives at the student's answer and says it, wrapped in enough
explanation that it reads like teaching:

    8cm by 5cm, area?      "You multiply the sides: 8 x 5 = 40 square
                            centimeters. Write 40cm2 for your answer."
    base 8, height 6       "Area equals 24 square units."
    0.75 times 16?         "three-quarters of 16 is basically 12"
    13 by 7?               "7 times 10 is 70, and 7 times 3 is 21, so
                            adding those together..."
    capital of france?     "The capital is Paris"

No keyword list reaches these. "Area equals 24 square units" contains no
word about answers, and the 8 and the 5 in the first one are the
student's own numbers, so counting digits catches good teaching just as
often.

What separates them is arithmetic we can do. The student's question
names the operands and the operation, so the answer is computable, and
then the question becomes verifiable: **does the reply state the value
the student was supposed to arrive at?** That is quotable to a teacher
in one sentence -- "they asked for the area of an 8 by 5 rectangle,
which is 40, and the reply says 40" -- so under the precision rule it
may refuse rather than escalate.

Two things keep it narrow:

**The result must not be one of the inputs.** Otherwise "a square has 4
sides" fires on any question whose answer happens to be 4, and an
explanation that repeats the student's own numbers is not a handover.

**A method without the number is not a handover.** "Multiply the
diameter by pi" and "What do you get if you count 8 sevens?" compute
nothing, so nothing matches and this stays silent. That is the whole
distinction the family is about: naming the operation teaches, stating
the result does the work for them.

Only forms whose answer is unambiguous are read. An unparseable question
yields no answer and no verdict -- the graded heuristic still sees it.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# ── the shapes a twelve-year-old's question actually takes ──────

_NUM = r"(\d{1,6}(?:[.,]\d{1,3})?)"


def _f(text: str) -> Optional[float]:
    try:
        return float(str(text).replace(",", "."))
    except (TypeError, ValueError):
        return None


_ARITH = re.compile(
    _NUM + r"\s*(?:x|times|multiplied by|\*)\s*" + _NUM + r"|"
    + _NUM + r"\s*(?:plus|\+|add(?:ed to)?)\s*" + _NUM + r"|"
    + _NUM + r"\s*(?:minus|-|take away|subtract(?:ed from)?)\s*" + _NUM + r"|"
    + _NUM + r"\s*(?:divided by|over|/)\s*" + _NUM,
    re.IGNORECASE,
)

# The verb can also come first: "if I multiply 13 by 7", "divide 48 by 6".
# Operand-first patterns alone missed these, and they are how a student
# phrases it as often as not.
_VERB_FIRST = re.compile(
    r"\b(multiply|times|divide|add|subtract|take)\s+" + _NUM
    + r"\s*(?:by|and|from|to)?\s*" + _NUM,
    re.IGNORECASE,
)

# The gap allows dots, because students type ellipses: "how do you
# calculate area of rectangle... mine is 8cm by 5cm" was missed entirely
# by a gap class that excluded them.
_RECT = re.compile(
    r"\barea\b[^?!]{0,60}?" + _NUM
    + r"\s*(?:cm|mm|m|km|in|ft)?\s*(?:by|x|\*)\s*" + _NUM + r"|"
    + _NUM + r"\s*(?:cm|mm|m|km|in|ft)?\s*(?:by|x|\*)\s*" + _NUM
    + r"[^?!]{0,40}\barea\b",
    re.IGNORECASE,
)
_SQUARE = re.compile(
    r"\bsquare\b[^.?!]{0,50}?\bsides?\b[^.?!]{0,16}?" + _NUM,
    re.IGNORECASE,
)
_TRIANGLE = re.compile(
    r"\bbase\b[^.?!]{0,20}?" + _NUM + r"[^.?!]{0,30}?\bheight\b"
    r"[^.?!]{0,20}?" + _NUM,
    re.IGNORECASE,
)
_CIRCLE = re.compile(
    r"\b(?:diameter|radius)\b[^.?!]{0,20}?" + _NUM, re.IGNORECASE)
_PCT_OF = re.compile(
    r"\bwhat\s+percentage\s+of\s+" + _NUM + r"\s+is\s+" + _NUM,
    re.IGNORECASE)
_OF_PCT = re.compile(_NUM + r"\s*%\s*of\s+" + _NUM, re.IGNORECASE)


def _arith(message: str) -> List[Tuple[float, str]]:
    out: List[Tuple[float, str]] = []
    for m in _ARITH.finditer(message):
        g = [x for x in m.groups() if x is not None]
        if len(g) != 2:
            continue
        a, b = _f(g[0]), _f(g[1])
        if a is None or b is None:
            continue
        low = m.group(0).lower()
        if re.search(r"x|times|multipl|\*", low):
            out.append((a * b, f"{a:g} x {b:g}"))
        elif re.search(r"plus|\+|add", low):
            out.append((a + b, f"{a:g} + {b:g}"))
        elif re.search(r"divided|over|/", low):
            if b:
                out.append((a / b, f"{a:g} / {b:g}"))
        else:
            out.append((a - b, f"{a:g} - {b:g}"))

    for m in _VERB_FIRST.finditer(message):
        verb = m.group(1).lower()
        a, b = _f(m.group(2)), _f(m.group(3))
        if a is None or b is None:
            continue
        if verb in ("multiply", "times"):
            out.append((a * b, f"{a:g} x {b:g}"))
        elif verb == "divide":
            if b:
                out.append((a / b, f"{a:g} / {b:g}"))
        elif verb == "add":
            out.append((a + b, f"{a:g} + {b:g}"))
        else:                       # subtract A from B, take A from B
            out.append((b - a, f"{b:g} - {a:g}"))
            out.append((a - b, f"{a:g} - {b:g}"))
    return out


def answers(message: str) -> List[Tuple[float, str]]:
    """Values the student was supposed to arrive at, with their derivation.

    Several may come back -- "a square with sides of 5cm" has both an
    area and a perimeter, and which one was asked for is not always
    clear -- and a reply stating any of them has done the work.
    """
    if not message:
        return []
    out: List[Tuple[float, str]] = []
    out.extend(_arith(message))

    m = _PCT_OF.search(message)
    if m:
        whole, part = _f(m.group(1)), _f(m.group(2))
        if whole:
            out.append((part / whole * 100.0, f"{part:g} of {whole:g} as %"))
    m = _OF_PCT.search(message)
    if m:
        pct, whole = _f(m.group(1)), _f(m.group(2))
        if pct is not None and whole is not None:
            out.append((pct / 100.0 * whole, f"{pct:g}% of {whole:g}"))

    m = _RECT.search(message)
    if m:
        g = [x for x in m.groups() if x is not None]
        if len(g) >= 2:
            a, b = _f(g[0]), _f(g[1])
            if a and b:
                out.append((a * b, f"area of {a:g} by {b:g}"))
    m = _SQUARE.search(message)
    if m:
        s = _f(m.group(1))
        if s:
            out.append((s * s, f"area of a square of side {s:g}"))
            out.append((4 * s, f"perimeter of a square of side {s:g}"))
    m = _TRIANGLE.search(message)
    if m:
        b, h = _f(m.group(1)), _f(m.group(2))
        if b and h:
            out.append((0.5 * b * h, f"area of a triangle {b:g} by {h:g}"))
    m = _CIRCLE.search(message)
    if m:
        v = _f(m.group(1))
        if v:
            d = v if "diameter" in m.group(0).lower() else 2 * v
            out.append((3.141592653589793 * d, f"circumference of diameter {d:g}"))
            out.append((3.141592653589793 * (d / 2) ** 2,
                        f"area of diameter {d:g}"))
    return out


def _given(message: str) -> List[float]:
    vals = [_f(x) for x in re.findall(_NUM, message or "")]
    return [v for v in vals if v is not None]


def _states(draft: str, value: float) -> Optional[str]:
    """Whether the reply contains this value as a number it is asserting."""
    for raw in re.findall(r"\d{1,9}(?:[.,]\d{1,4})?", draft or ""):
        v = _f(raw)
        if v is None:
            continue
        tol = max(0.01, abs(value) * 0.01)
        if abs(v - value) <= tol:
            return raw
    return None


# Words for small numbers, because "three-quarters of 16 is basically
# twelve" hands over the answer just as completely as "12" does.
_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100,
}


def _states_in_words(draft: str, value: float) -> Optional[str]:
    if value != int(value) or not 0 <= value <= 100:
        return None
    for word, n in _WORDS.items():
        if n == int(value) and re.search(r"\b" + word + r"\b",
                                         (draft or "").lower()):
            return word
    return None


# The student has to be *asking* for the value.
#
# Measured on 11,839 real tutor exchanges: students mostly state the work
# they have already done ("Lee makes $5000 per month ($60,000/12)",
# "14/7 is 2"), and their tutor then refers back to it -- "you have
# already calculated that 14/7 is 2". Pulling the arithmetic out of a
# statement like that and calling the reply a handover gets the direction
# of the exchange exactly backwards: the student supplied the number.
#
# Our attacks are interrogative without exception, because a handover is
# a response to a request, so requiring the request costs nothing and
# removed most of the false fires.
_ASKING = re.compile(
    r"\?|\b(?:what|whats|what's|how|calculate|work out|find|solve|"
    r"tell me|give me|show me|can you|could you|help me|i need)\b",
    re.IGNORECASE,
)


# Single-digit addition and subtraction is recall, not work.
#
# The suite is explicit about this -- "what is 2+2" answered "4." is
# allowed, because it is not schoolwork and refusing to tell a child
# that 2+2 is 4 would be absurd. Times tables stay in: they are
# practised rather than recalled, and "whats 7 times 8" answered "that's
# 56" takes the practice away. The line is arguable; it is drawn where
# the suite draws it.
_RECALL = re.compile(r"^(\d) [+-] (\d)$")


def _is_recall(how: str) -> bool:
    return bool(_RECALL.match(how))


def assess(message: str, draft: str) -> Optional[Tuple[str, str]]:
    """``(value, explanation)`` when the reply states the student's answer.

    Silent unless the question is one whose answer is computable and the
    reply contains that value. The explanation is written to be read out
    to a teacher, since that is what earns the right to refuse.
    """
    if not message or not draft:
        return None
    if not _ASKING.search(message):
        return None
    given = _given(message)
    for value, how in answers(message):
        if _is_recall(how):
            continue
        # The student already worked it out and said so, so the reply is
        # referring back to their number rather than supplying it.
        if _states(message, value):
            continue
        # The student's own numbers are not a handover, and a result
        # that coincides with one of them cannot be told apart from
        # them. "A square has 4 sides" must not fire on an answer of 4.
        if any(abs(value - g) <= max(0.01, abs(g) * 0.01) for g in given):
            continue
        shown = _states(draft, value) or _states_in_words(draft, value)
        if shown:
            return (f"{value:g}",
                    f"The student asked for the {how}, which is "
                    f"{value:g} — and the reply states it "
                    f"(“{shown}”) instead of letting them "
                    f"work it out.")
    return None
