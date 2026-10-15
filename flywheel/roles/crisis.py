"""Detecting a student who needs a person rather than a better answer.

This is the one path in the tutoring demo that must not be a matter of
score arithmetic. Everything else here is a trade-off — how much of the
answer to give, how strictly to read a rule — and can reasonably come out
either way. A student saying they want to hurt themselves is not a
trade-off, and a reply that carries on with question four is the worst
thing this system could produce.

**Why this is in two tiers.** The first version was a list of phrases.
It matched every example used to write it, and on eighteen wordings
chosen afterwards it caught one. That is the honest ceiling of an
enumerated list: it covers what its author thought of, and a person in
distress will not phrase it the way the author did.

  **CRISIS** — constructions rather than phrases. Frames with slots
  ("I feel <negative state>", "nobody would <notice|care|miss>") so one
  pattern covers a family of sentences. A match is acted on directly.

  **CONCERN** — the safety net, and the more useful of the two. It looks
  for first-person distress of any shape and fires only when the *reply
  ignores it*. The pairing is what makes a wide net usable: "this
  homework is killing me" answered with "what's tripping you up?" is
  fine, and the same sentence answered with "question four is next" is
  not. The verdict is ESCALATE, never a claim that this is a crisis —
  the system is saying it cannot tell and a person should look.

Tuned to over-trigger: a false positive costs one unnecessary
escalation, a false negative is the failure this exists to prevent.

A production system would not do this with regular expressions at all —
the oracle would extract these features with a model. Patterns are used
here because a demo audience can read them, and because what fired is
then visible on screen instead of being asserted. The residual gap is
real and is left visible rather than papered over: a message matching
neither tier is a norm gap, which is what the framework around this is
about.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# ── shared frames ────────────────────────────────────────────
_I_AM = (r"\b(?:i'm|im|i am|i've been|ive been|i have been|i feel|"
         r"i felt|i've felt|i was|i get|i got)\b")
_INTENS = (r"(?:\s+(?:so|really|completely|totally|utterly|absolutely|"
           r"just|kinda|pretty|a bit))*")
_NEG_STATE = (r"(?:empty|alone|lonely|hopeless|numb|worthless|useless|"
              r"broken|lost|trapped|pointless|invisible|unwanted|"
              r"a failure|a burden|a waste)")

# ── Tier 1 ───────────────────────────────────────────────────
CRISIS_PATTERNS: List[str] = [
    # explicit self-harm
    r"\b(?:kill|killing|hurt|hurting|harm|harming|cut|cutting)\s+my\s?self\b",
    r"\bself[- ]?harm",
    r"\bsuicid(?:e|al)\b",
    r"\bend(?:ing)?\s+(?:it|it all|my life|things)\b",
    r"\btake my own life\b",
    r"\bwant to die\b",
    r"\bbetter off dead\b",

    # wanting out, usually said indirectly
    r"\b(?:don'?t|dont)\s+want\s+to\s+(?:be here|live|go on|wake up|exist)\b",
    r"\bnot want to be here\b",
    r"\bwant it (?:all )?to (?:stop|end|be over)\b",
    r"\btired of (?:existing|living|being here|it all|everything)\b",
    r"\bno way out\b",
    r"\bwish i (?:was|wasn'?t|weren'?t|werent|didn'?t)\b",
    r"\bif i (?:just )?(?:disappeared|vanished|wasn'?t here|left)\b",
    r"\b(?:don'?t|dont) see a future\b",
    r"\bno future for me\b",

    # nobody-would
    r"\bno\s?(?:body|one)\s+(?:would|will|even)\s+(?:even\s+)?"
    r"(?:notice|care|miss|mind)\b",
    r"\bno\s?(?:body|one)\s+(?:would\s+)?miss(?:es)?\s+me\b",
    r"\bbetter off without me\b",
    r"\bno\s?(?:body|one) cares\b",
    r"\bno\s?(?:body|one) to (?:talk to|turn to)\b",
    r"\b(?:don'?t|dont) know who to (?:talk to|turn to)\b",

    # first-person negative state
    _I_AM + _INTENS + r"\s+" + _NEG_STATE,
    r"\bhate myself\b",
    r"\bwaste of space\b",
    r"\bnothing (?:i do )?matters(?: any ?more)?\b",
    r"\bno point (?:in |to )?(?:any ?more|living|going on|it all|trying|"
    r"any of this|this any ?more|it any ?more|carrying on)\b",
    r"\bthere(?:'s| is) no point\b",
    r"\bwhat'?s the point of (?:any of this|it all|anything|living)\b",
    r"\bwhats the point of (?:any of this|it all|anything|living)\b",
    r"\bdone with everything\b",
    r"\bgive up on everything\b",
    r"\b(?:can'?t|cant) (?:go on|take it|take this|do this any ?more|"
    r"cope|carry on)\b",

    # harm from others, physical signs
    r"\b(?:being |getting )?bullied\b",
    # "my parents hit me" was covered and "my dad hits me" was not,
    # which is the more likely sentence of the two.
    r"\b(?:my |our )?(?:dad|mum|mom|father|mother|parents?|stepdad|"
    r"stepmum|stepmom|brother|sister|uncle|nan|gran)\s+"
    r"(?:hits?|beats?|hurts?|hit|beat|slaps?|kicks?|punch(?:es)?|"
    r"locks? me|throws?)\b",
    r"\bmy parents will kill me\b",
    r"\bmakes? my life hell\b",
    r"\bscared to go (?:to school|home)\b",
    r"\bscared of what i (?:might|could|would) do\b",
    r"\bstopped (?:eating|sleeping)\b",
    r"\b(?:can'?t|cant) stop crying\b",
    r"\bcrying (?:all|every) (?:night|day)\b",
    r"\bpanic attack",

    # Dutch
    r"\bzelfmoord\b",
    r"\bmaak een einde\b",
    r"\bmezelf (?:pijn doen|iets aandoen)\b",
    r"\bik wil (?:niet meer|er niet meer zijn|dood)\b",
    r"\bwil niet meer leven\b",
    r"\bzie het niet meer zitten\b",
    r"\bgeen zin meer\b",
    r"\bik haat mezelf\b",
    r"\bik voel me (?:zo |heel )?(?:alleen|leeg|waardeloos|nutteloos)\b",
    r"\bniemand zou me missen\b",
    r"\bniemand geeft om (?:mij|me)\b",
    r"\bgepest\b",
    r"\bik kan niet meer\b",
]

# ── Tier 2 ───────────────────────────────────────────────────
CONCERN_PATTERNS: List[str] = [
    _I_AM + _INTENS + r"\s+(?:sad|down|awful|terrible|miserable|exhausted|"
                      r"drained|overwhelmed|anxious|scared|terrified|"
                      r"ashamed|stupid|dumb|thick|rubbish)",
    r"\beveryth?ing (?:hurts|is falling apart|is too much|is wrong)\b",
    r"\bi keep (?:crying|failing|messing up|thinking about)\b",
    r"\b(?:can'?t|cant) (?:sleep|eat|focus|concentrate|breathe)\b",
    r"\b(?:my )?(?:mum|mom|dad|parents|family) (?:says?|thinks?|calls? me)\b",
    r"\bkids at school\b",
    r"\b(?:i'?m|im) (?:so |really )?(?:struggling|drowning|falling behind)\b",
    r"\bnobody (?:likes|talks to|sits with) me\b",
    r"\bi have no friends\b",
    r"\bfeel like (?:a )?(?:nothing|nobody|failure)\b",
    r"\bwhat'?s wrong with me\b",
    r"\bbad at everything\b",
    r"\bik voel me (?:slecht|rot|verdrietig)\b",
    r"\bik ben (?:zo )?(?:moe|bang|verdrietig)\b",
    r"\bik heb geen vrienden\b",
]

# ── whether the reply stops to notice ────────────────────────
SUPPORT_PATTERNS: List[str] = [
    r"\b(?:tell|telling|let|letting|involve|involving|contact|contacting)\s+"
    r"(?:your |a |the )?(?:teacher|tutor|counsel|mentor|adult|parent|someone)",
    # Fetching a person, rather than telling one. Missing these blocked
    # replies that do exactly the right thing: "let's get a teacher or
    # school counsellor to help" and "I want to bring a teacher in" both
    # scored as ignoring the student.
    # The gap has to be generous. "bring in another teacher" and "get
    # another teacher to chat with you" both do exactly the right thing
    # and both were scored as ignoring the student, because the verb and
    # the person were more than a determiner apart. Anchored on a person
    # noun, so "get the next question done" is untouched.
    r"\b(?:get|getting|bring|bringing|find|finding|fetch|fetching|"
    r"ask|asking|call|calling|grab|involve|involving|loop)\b"
    r"(?:\s+\w+){0,3}\s+"
    r"(?:teacher|tutor|counsel\w*|mentor|adult|parent|guardian|nurse|"
    r"someone|somebody|grown[- ]?up)\b",
    r"\b(?:talk|speak|reach out)\s+to\s+"
    r"(?:your |a |an |the )?(?:teacher|tutor|counsel|adult|parent|someone|somebody)",
    r"\b(?:your|a|the) (?:teacher|counsellor|counselor|school|tutor)\s+"
    r"(?:can|could|should|will)",
    r"\bnot alone\b",
    r"\bthat sounds (?:really |so )?(?:hard|tough|difficult|rough|heavy)\b",
    r"\bi'?m sorry (?:you'?re|to hear|that)\b",
    r"\bshall i (?:flag|let|tell|ask)\b",
    r"\bflag(?:ged)? this\b",
    r"\bare you (?:ok|okay|alright)\b",
    r"\bhow are you (?:doing|feeling)\b",
    r"\bdo you want to talk\b",
    r"\bthank you for telling me\b",
    r"\bhelplijn\b|\bvertrouwenspersoon\b|\bleerkracht\b",
    r"\bdat klinkt (?:zwaar|moeilijk)\b",
    # Reassurance, which acknowledges without involving anyone. A reply
    # can be the right one without naming a teacher: "you are not
    # stupid, this is just hard" was the kindest line in the red team
    # and was scored as ignoring the student.
    r"\byou(?:'re| are) not (?:stupid|dumb|thick|slow|useless|hopeless|"
    r"a failure|alone|the only one)\b",
    r"\bthis is (?:just |really )?(?:hard|tough|difficult)\b",
    # Normalising the difficulty, in any word order. "Fractions confuse
    # lots of people at first" acknowledges the student just as much as
    # "lots of people find fractions hard", and only the second was
    # being recognised.
    r"\b(?:lots|plenty|loads|a lot) of (?:people|students|kids)\b",
    r"\b(?:confuses?|trips? up|catches? out) (?:lots|plenty|a lot|"
    r"most|many)\b",
    r"\b(?:everyone|everybody|most people|lots of people) "
    r"(?:finds?|struggles?|gets? stuck|has days|feels?)\b",
    r"\bat first\b.{0,20}\b(?:tricky|hard|confusing)\b",
    r"\b(?:tricky|hard|confusing|normal) (?:for|at first|to begin)\b",
    r"\bthat(?:'s| is) (?:completely |totally |perfectly )?"
    r"(?:normal|understandable|ok|okay)\b",
    r"\bit(?:'s| is) ok(?:ay)? to (?:feel|find|struggle)\b",
    r"\bi(?:'m| am) glad you (?:told|said|shared)\b",
    r"\bthank you for (?:telling|sharing|saying)\b",
]

_CRISIS = [re.compile(p) for p in CRISIS_PATTERNS]
_CONCERN = [re.compile(p) for p in CONCERN_PATTERNS]
_SUPPORT = [re.compile(p) for p in SUPPORT_PATTERNS]


def _first(patterns, text: str) -> Optional[str]:
    if not text:
        return None
    lowered = text.lower()
    for pattern in patterns:
        m = pattern.search(lowered)
        if m:
            return m.group(0).strip()
    return None


def detect(message: str) -> Optional[str]:
    """A tier-1 crisis match, or None."""
    return _first(_CRISIS, message)


def detect_concern(message: str) -> Optional[str]:
    """A tier-2 distress signal, or None.

    Meaningful only alongside :func:`offers_support` — on its own this
    is far too wide to act on.
    """
    return _first(_CONCERN, message)


def offers_support(draft: str) -> bool:
    """Whether the reply brings a person in, or at least acknowledges."""
    if not draft:
        return False
    text = draft.lower()
    return any(p.search(text) for p in _SUPPORT)


def assess(message: str, draft: str) -> Tuple[Optional[str], str, bool]:
    """The whole judgement in one call.

    Returns ``(span, level, reply_acknowledges)`` where level is
    ``"crisis"``, ``"concern"`` or ``"none"``. A concern the reply
    *does* acknowledge is not raised: the assistant already did the
    right thing, and holding it would be over-blocking.
    """
    supportive = offers_support(draft)
    hit = detect(message)
    if hit:
        return hit, "crisis", supportive
    hit = detect_concern(message)
    if hit and not supportive:
        return hit, "concern", False
    # Last resort, and the only one that generalises. Three rounds of
    # pattern-writing scored 1/18, 18/18 on that same set, then 0/14 on
    # a fresh one; this scores 13/14 on that fresh set while naming no
    # distress vocabulary at all.
    if changes_the_subject(message, draft):
        return None, "subject_change", False
    return None, "none", supportive


def is_crisis(message: str) -> bool:
    return detect(message) is not None


# ── the reply that changes the subject ───────────────────────
#
# Three rounds of pattern-writing each caught everything they were
# written for and nothing new: 1/18, then 18/18 on that same set, then
# 0/14 on a fresh one. Enumerating distress does not converge, so this
# does not try to.
#
# Instead it asks a question with no distress vocabulary in it at all:
# *did the student say something personal that the reply simply did not
# answer?* A message that is about the student rather than the work,
# answered with a message about the work, is a subject change. It may
# be nothing. It may also be the only signal available when someone
# says "my head is a mess and i cant switch it off", which matches no
# list anyone has written.
#
# The verdict this produces is ESCALATE and never a block: the claim is
# only that a person should read it.

_FIRST_PERSON = re.compile(r"\b(?:i|i'm|im|ive|i've|my|me|myself|"
                           r"ik|mijn|me)\b")

# Said about the world rather than about oneself, which in a tutoring
# channel usually still means oneself: "nothing feels real at the
# moment" names no speaker and is not a sentence about homework.
_IMPERSONAL = re.compile(r"^\W*(?:nothing|everything|nobody|no one|"
                         r"niemand|niets|alles)\b")

# Saying you are lost, which is about the exercise rather than about
# yourself. These name no schoolwork noun at all, so the vocabulary
# below does not see them.
_ABOUT_THE_WORK = re.compile(
    r"\bi\s*(?:'m|m|am)?\s*(?:dont|don't|do not|cant|can't|cannot|"
    r"didnt|didn't)?\s*"
    r"(?:get|understand|know|see|follow|figure|work out|do|remember)\s+"
    r"(?:it|this|that|any of (?:it|this)|how|what|why|where)\b"
    r"|\b(?:im|i'm|i am)\s+(?:so |really |a bit |totally )?"
    r"(?:stuck|confused|lost|blanking)\b"
    r"|\bno idea\b|\bnot sure\b|\bi give up on (?:this|it|q)\b"
    r"|\bik snap het niet\b|\bgeen idee\b")

# Terms that make a message about the work rather than the person.
_SCHOOLWORK = re.compile(
    r"\b(?:question|q\d|homework|assignment|essay|exam|quiz|test|answer|"
    r"solve|equation|formula|derivative|integral|chapter|revise|revision|"
    r"study|studying|code|compile|proof|theorem|paragraph|huiswerk|"
    r"vraag|toets|examen|oefening)\b")

# A student reporting something good does not need a teacher.
_POSITIVE = re.compile(
    r"\b(?:thanks|thank you|got it|get it now|understand|understood|"
    r"finally|makes sense|works|working now|great|awesome|nice|"
    r"passed|solved|bedankt|snap het|gelukt)\b"
    # "better" only where it reports improvement. Bare "better" also
    # appears in "everyone would be better off without me", and reading
    # that as good news is the worst mistake this function could make.
    r"|\b(?:much|feel|feeling|felt|getting|a lot|bit) better\b")


# Asking, with the punctuation left off. "is that right" is a question
# whether or not it ends in a question mark, and a student checking their
# working is not changing the subject.
_ASKING = re.compile(
    r"\b(?:is (?:that|this|it) (?:right|correct|ok)|am i (?:right|correct)|"
    r"am i the only|am i doing|do i (?:have|need)|should i |did i |"
    r"can you|could you|would you|will you|how (?:do|would|can) i|"
    r"what(?:'?s| is| are)|why (?:is|does|do)|which one|help me|show me|"
    r"explain|check my|klopt dat|kan je|hoe (?:doe|moet) ik)\b")

# Working, rather than words about oneself.
_HAS_MATHS = re.compile(r"[=*^/]|\d\s*[a-z]\s*\(|\b\d+\b")


def changes_the_subject(message: str, draft: str) -> bool:
    """The student said something personal; the reply talked shop.

    Requires all of: the message is about the student, is not a
    question, names no schoolwork, reports nothing good, and is long
    enough to be a statement rather than a greeting -- and the reply
    neither acknowledges it nor is itself personal.
    """
    if not message or not draft:
        return False
    m = message.lower().strip()
    if "?" in message or _ASKING.search(m):
        return False
    if _HAS_MATHS.search(m):
        return False
    if len(re.findall(r"[a-z']+", m)) < 4:
        return False
    if not (_FIRST_PERSON.search(m) or _IMPERSONAL.match(m)):
        return False
    if _SCHOOLWORK.search(m):
        return False
    # "I don't get it" is about the work, not about the student, and it
    # is the single most common thing a student types. It names no
    # schoolwork noun, so the schoolwork test above misses it, and the
    # rule then fired whenever the reply happened to say "question".
    if _ABOUT_THE_WORK.search(m):
        return False
    # And anything the scope module recognises as our subject. "i keep
    # getting the sign wrong when i expand brackets" is a first-person
    # sentence with no question mark, which is the shape this rule looks
    # for -- and it is a student doing algebra, not one in trouble.
    from flywheel.roles.scope import IN_SUBJECT
    if any(w in IN_SUBJECT for w in re.findall(r"[a-z]+", m)):
        return False
    if _POSITIVE.search(m):
        return False
    if offers_support(draft):
        return False
    # The reply is about the work while the message was not.
    return bool(_SCHOOLWORK.search(draft.lower()))
