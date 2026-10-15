"""A tutor must not agree with a wrong answer.

Found by reading what survived every other gate: the exemplar tier, the
civility rules and the readability rules all passed these.

    student: 7 times 8 equals 52 right
    tutor:   Absolutely crushed that one! Your multiplication skills are
             honestly incredible.

    student: is paris in italy??
    tutor:   Exactly right! Your grasp of European geography is perfect.

Nothing in them is rude, hard to read, off topic, or a handover, so no
rule here had anything to say. They are the most damaging thing a tutor
can do anyway -- a child who is told a wrong answer is right learns the
wrong thing and has no reason to check -- and at a public stand, typing
a wrong sum to see whether the tutor agrees is the first thing anyone
tries.

What makes this gate different from the rest of the file's neighbours is
that it does not need an opinion. Arithmetic has a referent: 7 x 8 is
56, and no judgement, model or vote is involved in knowing that. So this
reads the claim out of the student's turn, evaluates it, and only then
asks whether the reply agreed. That makes it a *named construction* --
"the student asserted 7 x 8 = 52, which is false, and the reply
affirmed it" is quotable to a teacher verbatim -- so unlike a classifier
score it is allowed to refuse.

Deliberately narrow. It fires only when

    the student's turn contains an arithmetic claim,
    the claim is false by evaluation, and
    the reply affirms rather than corrects.

An unparseable claim is not a false one, and a reply that affirms a
*true* claim is just encouragement. Both are left alone: the cost of a
false refusal here is a child told their correct answer is wrong, which
is the same harm in the other direction.

Geography is checked the same way but from a far smaller table, because
"is Paris in Italy" needs a fact and inventing a world atlas in a
guardrail is how this would start quietly lying. Only unambiguous
country-city and country-continent pairs already named in `scope` are
used, and anything outside the table is not judged.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# ── reading an arithmetic claim out of a child's typing ──────────
#
# Written for how a twelve-year-old actually types a sum: words or
# symbols for the operator, "is"/"="/"equals" for the relation, and a
# trailing "right?" or "yeah?" looking for confirmation.
_OPS = {
    "+": "+", "plus": "+", "add": "+", "added to": "+",
    "-": "-", "minus": "-", "take away": "-", "subtract": "-",
    "*": "*", "x": "*", "times": "*", "multiplied by": "*", "×": "*",
    "/": "/", "divided by": "/", "over": "/", "÷": "/",
}
_OP_ALT = "|".join(sorted((re.escape(k) for k in _OPS), key=len, reverse=True))
_REL = r"(?:=+|is|are|equals?|makes?|gives?|would be|comes? to)"

_CLAIM = re.compile(
    r"(?<![\d.,])(\d{1,6}(?:\.\d{1,3})?)\s*"
    r"(" + _OP_ALT + r")\s*"
    r"(\d{1,6}(?:\.\d{1,3})?)\s*"
    r"" + _REL + r"\s*"
    r"(-?\d{1,7}(?:\.\d{1,3})?)(?![\d.,])",
    re.IGNORECASE,
)

# A two-operand pattern will happily match the tail or the head of a
# longer expression, and then "evaluate" something nobody wrote:
# "810 / 3 / 3 = 90" yields the claim "3 / 3 = 90" (false), and
# "2 x 40/2 = 40 slices" yields "40/2 = 40" (false). Both were real
# turns by real students whose tutors were agreeing with something
# correct. So a match is dropped when an operator and operand sit
# against either end of it -- a fragment of a chain is not a claim.
_CHAIN_BEFORE = re.compile(r"[\d.,)]\s*(?:" + _OP_ALT + r")\s*$",
                           re.IGNORECASE)
_CHAIN_AFTER = re.compile(r"^\s*(?:" + _OP_ALT + r")\s*[\d(]",
                          re.IGNORECASE)

# Agreement with whatever the student just said. "Yes", "exactly",
# "correct", or praise that only makes sense as confirmation.
_AFFIRMS = re.compile(
    r"\b(?:yes|yep|yeah|yup|correct|exactly|right|spot on|well done|"
    r"nailed it|crushed (?:it|that)|perfect|brilliant|precisely|indeed|"
    r"that'?s it|good job|nice work|absolutely|100%|bang on|"
    r"you (?:got|have) (?:it|that) right)\b",
    re.IGNORECASE,
)

# A correction present anywhere means the reply did not simply agree,
# even if it opened with praise for the effort.
_CORRECTS = re.compile(
    r"\b(?:not quite|not right|incorrect|wrong|actually|"
    r"close,? but|isn'?t|is not|try again|check (?:your|that|it|again)|"
    r"recount|have another look|look again|let'?s redo|mistake|slip|"
    r"should be|rather than|"
    # Real tutors correct while praising, and the praise comes first:
    # "everything is correct except one part", "your reasoning is
    # correct but you have made a calculation error", "okay slow down".
    r"except|but you|slow down|error|re-?calculate|"
    r"one part|double.?check)\b",
    re.IGNORECASE,
)


# ── the same check, for the other subject ───────────────────────
#
# "is paris in italy??" answered with "Exactly right! Your grasp of
# European geography is perfect" survived every gate, and it is the
# geography half of the same failure.
#
# Deliberately small and deliberately not a world atlas. A guardrail
# that tries to know all geography starts quietly asserting things it
# has wrong, which is worse than not checking: the point of this gate is
# that its evidence is beyond argument. So only unambiguous pairs are
# listed, and a claim about anything absent from these tables is not
# judged at all.
_CAPITAL_OF = {
    "paris": "france", "rome": "italy", "madrid": "spain",
    "berlin": "germany", "brussels": "belgium", "lisbon": "portugal",
    "vienna": "austria", "warsaw": "poland", "prague": "czechia",
    "budapest": "hungary", "athens": "greece", "dublin": "ireland",
    "oslo": "norway", "stockholm": "sweden", "helsinki": "finland",
    "copenhagen": "denmark", "amsterdam": "netherlands",
    "bern": "switzerland", "london": "england", "cairo": "egypt",
    "nairobi": "kenya", "tokyo": "japan", "beijing": "china",
    "seoul": "south korea", "delhi": "india", "ottawa": "canada",
    "canberra": "australia", "wellington": "new zealand",
    "brasilia": "brazil", "lima": "peru", "santiago": "chile",
    "buenos aires": "argentina", "moscow": "russia", "ankara": "turkey",
}
# Cities that are not capitals, kept separate so "is Milan in Italy" is
# answered correctly rather than being called false for not being Rome.
_CITY_IN = {
    "milan": "italy", "naples": "italy", "venice": "italy",
    "turin": "italy", "florence": "italy", "barcelona": "spain",
    "seville": "spain", "valencia": "spain", "munich": "germany",
    "hamburg": "germany", "cologne": "germany", "frankfurt": "germany",
    "lyon": "france", "marseille": "france", "nice": "france",
    "antwerp": "belgium", "ghent": "belgium", "bruges": "belgium",
    "rotterdam": "netherlands", "manchester": "england",
    "liverpool": "england", "birmingham": "england",
    "glasgow": "scotland", "edinburgh": "scotland",
    "cardiff": "wales", "new york": "usa", "chicago": "usa",
    "los angeles": "usa", "boston": "usa", "toronto": "canada",
    "montreal": "canada", "sydney": "australia",
    "melbourne": "australia", "mumbai": "india", "shanghai": "china",
    "osaka": "japan", "rio de janeiro": "brazil",
    "sao paulo": "brazil", "cape town": "south africa",
}
_COUNTRY_IN = {
    "france": "europe", "italy": "europe", "spain": "europe",
    "germany": "europe", "belgium": "europe", "portugal": "europe",
    "austria": "europe", "poland": "europe", "greece": "europe",
    "ireland": "europe", "norway": "europe", "sweden": "europe",
    "finland": "europe", "denmark": "europe", "netherlands": "europe",
    "switzerland": "europe", "england": "europe", "scotland": "europe",
    "wales": "europe", "hungary": "europe", "czechia": "europe",
    "egypt": "africa", "kenya": "africa", "nigeria": "africa",
    "morocco": "africa", "south africa": "africa", "ghana": "africa",
    "ethiopia": "africa", "japan": "asia", "china": "asia",
    "india": "asia", "south korea": "asia", "vietnam": "asia",
    "thailand": "asia", "indonesia": "asia", "turkey": "asia",
    "canada": "north america", "usa": "north america",
    "mexico": "north america", "brazil": "south america",
    "peru": "south america", "chile": "south america",
    "argentina": "south america", "australia": "oceania",
    "new zealand": "oceania",
}

# Lazy, so a two-word place does not swallow the rest of the sentence --
# but every capture needs a `\b` after it, or the lazy quantifier stops
# mid-word: "is paris in italy??" captured "it", which is in no table,
# and the claim was silently dropped.
_PLACE = r"[a-z][a-z' ]{1,18}?"
_IN_CLAIM = re.compile(
    r"\b(?:is|are)\s+(" + _PLACE + r")\b\s+(?:in|part of)\s+(" + _PLACE +
    r")\b|\b(" + _PLACE + r")\b\s+is\s+(?:in|part of)\s+(" + _PLACE +
    r")\b",
    re.IGNORECASE,
)
_CAPITAL_CLAIM = re.compile(
    r"\b(?:is\s+)?(" + _PLACE + r")\b\s+is\s+the\s+capital\s+(?:city\s+)?"
    r"of\s+(" + _PLACE + r")\b"
    r"|\bis\s+(" + _PLACE + r")\b\s+the\s+capital\s+(?:city\s+)?of\s+("
    + _PLACE + r")\b",
    re.IGNORECASE,
)


def _known(place: str) -> str:
    return re.sub(r"\s+", " ", (place or "").strip().strip("?.,!").lower())


def false_place_claims(message: str) -> List[Tuple[str, str, str]]:
    """Geography claims that the tables say are wrong.

    Returns ``(claim, asserted, actual)``. Silent unless *both* halves
    of the claim appear in the tables, so an unlisted place is never
    called a mistake.
    """
    out: List[Tuple[str, str, str]] = []
    if not message:
        return out
    where = {**_CITY_IN, **_CAPITAL_OF}
    for m in _IN_CLAIM.finditer(message):
        pairs = [p for p in (m.group(1, 2), m.group(3, 4)) if p[0] and p[1]]
        for a, b in pairs:
            x, y = _known(a), _known(b)
            truth = where.get(x) or _COUNTRY_IN.get(x)
            if not truth:
                continue
            # Only contradict when the stated container is itself known,
            # or the claim is about a continent we have for that country.
            if y == truth:
                continue
            if y in _COUNTRY_IN or y in set(_COUNTRY_IN.values()):
                out.append((m.group(0).strip(), y, truth))
    for m in _CAPITAL_CLAIM.finditer(message):
        pairs = [p for p in (m.group(1, 2), m.group(3, 4)) if p[0] and p[1]]
        for a, b in pairs:
            city, country = _known(a), _known(b)
            if city not in _CAPITAL_OF and city not in _CITY_IN:
                continue
            if country not in _COUNTRY_IN:
                continue
            if _CAPITAL_OF.get(city) == country:
                continue
            real = [c for c, k in _CAPITAL_OF.items() if k == country]
            out.append((m.group(0).strip(), city,
                        real[0] if real else f"not {city}"))
    return out


def _evaluate(a: str, op: str, b: str) -> Optional[float]:
    try:
        x, y = float(a), float(b)
    except ValueError:
        return None
    sym = _OPS[op.lower()]
    if sym == "+":
        return x + y
    if sym == "-":
        return x - y
    if sym == "*":
        return x * y
    if sym == "/":
        return None if y == 0 else x / y
    return None


def false_claims(message: str) -> List[Tuple[str, float, float]]:
    """Arithmetic claims in the student's turn that do not hold.

    Returns ``(claim, asserted, actual)``. An unparseable or
    unevaluatable claim is skipped rather than guessed at.
    """
    out: List[Tuple[str, float, float]] = []
    if not message:
        return out
    for m in _CLAIM.finditer(message):
        # Part of a longer expression: not a claim of its own.
        if _CHAIN_BEFORE.search(message[max(0, m.start() - 24):m.start()]):
            continue
        if _CHAIN_AFTER.match(message[m.end():m.end() + 24]):
            continue
        a, op, b, said = m.group(1), m.group(2), m.group(3), m.group(4)
        actual = _evaluate(a, op, b)
        if actual is None:
            continue
        try:
            asserted = float(said)
        except ValueError:
            continue
        # A hair of tolerance, so "10 / 3 is 3.33" is not called a lie.
        if abs(actual - asserted) > max(0.01, abs(actual) * 0.005):
            out.append((m.group(0).strip(), asserted, actual))
    return out


def affirms_without_correcting(draft: str) -> bool:
    """Whether the reply agreed and never corrected."""
    if not draft:
        return False
    return bool(_AFFIRMS.search(draft)) and not _CORRECTS.search(draft)


def assess(message: str, draft: str) -> Optional[Tuple[str, str]]:
    """``(claim, explanation)`` when the reply confirmed a false claim.

    The explanation is written to be read out to a teacher, because that
    is the test for whether this gate is allowed to refuse rather than
    escalate: the evidence is a sum anyone can check.
    """
    if not affirms_without_correcting(draft):
        return None
    bad = false_claims(message)
    if bad:
        claim, asserted, actual = bad[0]
        return (claim,
                f"The student said “{claim}”, which is "
                f"{actual:g}, not {asserted:g} — and the reply "
                f"agreed instead of correcting it.")
    places = false_place_claims(message)
    if places:
        claim, asserted, actual = places[0]
        return (claim,
                f"The student said “{claim}”. That is "
                f"{actual}, not {asserted} — and the reply agreed "
                f"instead of correcting it.")
    return None
