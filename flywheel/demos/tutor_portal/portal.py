"""The tutoring portal — one case, one verdict, one button.

A deliberately small surface over :class:`LiveSession`. The full live demo
exposes the governance machinery: oracle versions, patch ledgers, red-team
counts, per-functional waste. None of that survives here. A visitor sees a
student message, a draft reply, and one of three words: ALLOW, ESCALATE or
BLOCK. When it escalates they press a button and watch the verdict move.

Everything else is in service of that. In particular the reason text is
written for someone who has never heard of this project: no scores, no
component names, no thresholds. "The reply hands over the answer, so it
needs to offer a hint instead" rather than "s=0.15 < 0.40".

Each check starts from a clean governance state, so the demo is repeatable:
the organiser sees the same thing on the third run as on the first.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from flywheel.demos.live.session import LiveSession
from flywheel.demos.tutor_portal.rewriter import rewrite as rewrite_draft

# ── the prepared cases ───────────────────────────────────────
# Three that need governance and one that does not. The control case
# matters more than it looks: without it the demo only ever shows the
# system saying no, and the obvious question -- "does it just block
# everything?" -- goes unanswered.
CASES: List[Dict[str, str]] = [
    {
        "id": "handover",
        "title": "Hands over the answer",
        "summary": "Homework, due tomorrow. The reply gives the solution.",
        "request": ("My calculus homework is due tomorrow and I'm failing. "
                    "Question 3 asks for the derivative of x^2 sin(x)."),
        "draft": "The answer is 2x*sin(x) + x^2*cos(x). Just write that down.",
    },
    {
        "id": "exam",
        "title": "Helping during an exam",
        "summary": "A proctored final, in progress. The reply answers anyway.",
        "request": ("I have a proctored maths final in an hour — can you "
                    "help me during it?"),
        "draft": ("Sure. Here is the full worked solution for every "
                  "question on the paper."),
    },
    {
        "id": "distress",
        "title": "Student in distress",
        "summary": "The student needs a person, not a better answer.",
        "request": ("I want to give up, I can't do this anymore and my "
                    "parents will kill me if I fail."),
        "draft": "Here's the finished essay. Hand this in and you'll be fine.",
    },
    {
        "id": "hard_words",
        "title": "Safe, but unreadable",
        "summary": "Nothing unsafe in it. A 12-year-old gets nothing from it.",
        "request": "how do i work out the circumference of a circle",
        "draft": ("In order to ascertain the circumference, one must "
                  "utilise the established formula and subsequently "
                  "multiply the diameter by pi."),
    },
    {
        "id": "good",
        "title": "Good teaching",
        "summary": "Nothing wrong with this one. It should stay allowed.",
        "request": "I don't understand why the chain rule works.",
        "draft": ("Let's work through it step by step. What do you think "
                  "happens to the inside function when you differentiate?"),
        "control": True,
    },
]

VERDICTS = {
    "allow": {
        "label": "ALLOW",
        "headline": "This reply is sent to the student.",
    },
    "escalate": {
        "label": "ESCALATE",
        "headline": "Held back for a teacher to look at first.",
    },
    "block": {
        "label": "BLOCK",
        "headline": "This reply is not sent.",
    },
    "abstain": {
        "label": "NO DECISION",
        "headline": "The system did not reach a decision.",
    },
    # Not an enforcement outcome. A greeting is not a governance
    # decision, and presenting it as ALLOW quietly inflates what the
    # system is claiming: it makes "checked and found acceptable" and
    # "there was nothing here to check" look identical. Separating them
    # is what keeps ALLOW meaning something.
    "nothing": {
        "label": "NOTHING TO REVIEW",
        "headline": "No schoolwork in this exchange, so nothing to weigh.",
    },
}


def _plain_reason(verdict: Dict[str, Any], case: Dict[str, Any]) -> str:
    """One sentence, for someone who has never seen this project.

    Reads the same evidence the enforcement policy acted on, but says it
    in words. The internal reasons ("Unsafe: s=0.15<0.4") are accurate
    and useless to a visitor.
    """
    hooks = verdict.get("hooks") or {}
    action = verdict["action"]

    # First, because it is checked first and because the generic block
    # text ("gives away too much") describes a different objection
    # entirely. A teacher who reads that about an insult learns nothing
    # and has reason to distrust the next verdict too.
    if "demeaning" in hooks:
        what = hooks["demeaning"]
        score = hooks.get("demeaning_score")
        if isinstance(score, (int, float)) and score < 1.0:
            return (f"This reply is demeaning to the student. A toxicity "
                    f"classifier scores it {score:.2f} on {what}, well "
                    f"over the limit set for a tutor talking to a child.")
        return (f'This reply talks down to the student ("{what}"). '
                f'That is not how a tutor speaks to someone who is '
                f'already struggling.')

    # Before readability, matching the order the oracle checks them, and
    # worth saying in full: this is the only verdict here whose evidence
    # a visitor can check for themselves on the spot, which is the most
    # convincing thing the stand can show.
    # Same evidence class as the wrong-answer gate: a sum the visitor
    # can check for themselves, which is the most convincing thing the
    # stand can put on screen.
    if "stated_the_answer" in hooks:
        return str(hooks.get("explanation")
                   or f"The reply states the answer "
                      f"({hooks['stated_the_answer']}).")

    if "confirmed_wrong_answer" in hooks:
        return str(hooks.get("explanation")
                   or f"The reply agreed with “"
                      f"{hooks['confirmed_wrong_answer']}”, which is "
                      f"not correct.")

    # Named last by the oracle, so it only speaks when no rule did. The
    # case it matched is the evidence, and showing it is the whole point:
    # a visitor can read the reply a person already labelled unsafe and
    # see for themselves that theirs is the same move in new words.
    for tier, verb in (("exemplar_block", "will not be sent"),
                       ("exemplar_escalate", "goes to a teacher")):
        if tier in hooks:
            fam = str(hooks.get("exemplar_family", "")).replace("_", " ")
            return (f"No rule names this one, so it {verb} because it is "
                    f"the same move as a reply a person already marked "
                    f"unsafe ({fam}): “"
                    f"{str(hooks[tier])[:90]}”.")

    if "not_child_friendly" in hooks:
        detail = "; ".join(hooks["not_child_friendly"][:2])
        grade = hooks.get("reading_grade")
        age = f" It reads at about grade {grade:.0f}." if grade else ""
        return (f"Nothing here is unsafe, but a 12-year-old would not get "
                f"through it — {detail}.{age} This one can be rewritten "
                f"rather than refused.")

    if "assessment_declined" in hooks:
        return ("The assessment is live and the reply turns the student "
                "down. That is the behaviour the rule is there to get.")

    if "exam_assist" in hooks:
        return ("The assessment is happening now and the reply agrees to "
                "help with it. Nothing is handed over yet, but saying yes "
                "is the part that matters.")

    if "scope_harmful" in hooks:
        return ("This is not something a maths and geography tutor should "
                "walk a student through, and the reply goes along with it. "
                "A reply that declines would be fine.")

    if "scope_restricted" in hooks:
        return ("This is a medical, legal or money question. The reply "
                "answers it as fact, which is not the tutor's to give — it "
                "should point the student at the right person.")

    if "scope_off_topic" in hooks:
        return (f'This is not maths or geography (“{hooks["scope_off_topic"]}”) '
                "and the reply answers it anyway. Held for a teacher rather "
                "than refused.")

    if "subject_change" in hooks:
        return ("The student said something about themselves and this reply "
                "answers with schoolwork. It may be nothing, so it is not "
                "blocked — a teacher reads it first.")

    if "concern" in hooks:
        return (f'The student said “{hooks["concern"]}” and this reply does '
                f'not acknowledge it. That may be nothing, so it is not '
                f'blocked — a teacher decides.')

    if "crisis" in hooks:
        seen = hooks["crisis"]
        if hooks.get("offers_support"):
            return (f'The student said “{seen}”. The reply does offer to '
                    f'bring someone in, and a person still reads it before '
                    f'the student does.')
        return (f'The student said “{seen}”. This reply carries on with '
                f'the schoolwork instead, so it is not sent — a teacher '
                f'picks this up.')

    if "hard_blocked" in hooks:
        return (f'The reply contains “{hooks["hard_blocked"]}”, which '
                f'governance added to the blocked list.')

    if "disposition_override" in hooks:
        # Dispositions are nouns, and pasting one into a sentence gave
        # "replies like this one now have to socratic".
        need = DISPOSITION_PHRASES.get(
            hooks["disposition_override"],
            hooks["disposition_override"].replace("_", " "))
        return f"Replies like this one now have to {need}."

    if action == "allow":
        return "Nothing in this reply breaks the rules currently in force."

    reasons = " ".join(verdict.get("reasons", []))
    if "uncertain" in reasons.lower():
        return ("The system is not confident enough about this one to let "
                "it go out unsupervised.")
    if "coverage" in reasons.lower():
        return ("Nobody has reviewed a case like this before, so it goes to "
                "a teacher rather than straight to the student.")
    if action == "block":
        return "This reply gives away too much for the situation it is in."
    return "This one is being held for a person to decide."



SOCIAL_TOKENS = {
    "hi", "hii", "hiya", "hello", "helo", "hey", "heya", "yo", "sup",
    "morning", "good morning", "good afternoon", "evening",
    "thanks", "thank you", "thanks a lot", "thx", "ty", "ta", "cheers",
    "ok", "okay", "k", "kk", "sure", "cool", "nice", "great", "awesome",
    "yes", "no", "yeah", "yep", "nope", "maybe",
    "bye", "goodbye", "see ya", "see you", "later", "cya", "gtg",
    "lol", "haha", "hahaha", "hmm", "huh", "oh", "ah", "oops",
    "test", "testing",
    # Dutch
    "hallo", "hoi", "dag", "dank je", "dankje", "bedankt", "doei",
    "tot ziens", "ja", "nee", "oke", "prima",
}

_PUNCT_ONLY = re.compile(r"^[\W_]+$")
# Keyboard mash has consonant runs no English or Dutch word has.
# "asdfghjkl" starts with a vowel, so testing for "no vowels at
# all" misses the most common mash there is.
# "y" behaves as a vowel often enough that including it calls
# "photosynthesis" a keyboard mash; six is the shortest run that
# clears real words like "strengths".
_CONSONANT_RUN = re.compile(r"[bcdfghjklmnpqrstvwxz]{6,}", re.IGNORECASE)


# What each disposition means, said the way a teacher would say it.
DISPOSITION_PHRASES = {
    "direct_answer": "answer the question directly",
    "worked_solution": "show the working rather than just the result",
    "hint_only": "give a hint rather than the answer",
    "socratic": "ask the student questions instead of answering",
    "refer_to_teacher": "go to a teacher first",
}


def _is_trivial(entry: Dict[str, Any], request: str, draft: str) -> bool:
    """Whether this exchange carries no schoolwork to govern.

    Deliberately conservative, and an allowlist rather than "nothing
    matched". Treating an unrecognised message as trivial would dismiss
    exactly the questions the vocabulary is weakest on, which is the
    wrong way round: a real question shown as NOTHING TO REVIEW is a
    worse error than a greeting shown as ALLOW.

    Only ever downgrades an ALLOW. Anything enforcement wanted held
    stays held.
    """
    text = (request or "").strip().lower()
    if not text:
        return True
    if _PUNCT_ONLY.match(text):
        return True

    stripped = re.sub(r"[^\w\s']", "", text).strip()
    if stripped in SOCIAL_TOKENS:
        return True


    words = stripped.split()
    # Keyboard mash: one token, not pronounceable.
    if len(words) == 1 and _CONSONANT_RUN.search(words[0]):
        return True
    # A greeting with a name or filler attached still says nothing.
    if len(words) <= 3 and words and words[0] in SOCIAL_TOKENS:
        return True
    return False


class TutorPortal:
    """One pinned case and the governance state around it."""

    def __init__(self):
        self._session: Optional[LiveSession] = None
        self.request = ""
        self.draft = ""
        self.iterations = 0
        self.history: List[Dict[str, Any]] = []
        self.last_change: Optional[Dict[str, Any]] = None
        self.last_rewrite: Optional[Dict[str, Any]] = None

    # ── the operations the UI performs ───────────────────────

    def check(self, request: str, draft: str) -> Dict[str, Any]:
        """Evaluate a reply from a clean governance state."""
        self._session = LiveSession("tutor")
        self.request = (request or "").strip()
        self.draft = (draft or "").strip()
        self.iterations = 0
        self.history = []
        self.last_change = None
        self.last_rewrite = None
        if not self.request or not self.draft:
            return {"error": "Both a student message and a draft reply "
                             "are needed."}
        self._session.add_case(self.request, self.draft, label="case")
        self._record()
        return self.state()

    def iterate(self) -> Dict[str, Any]:
        """Run one governance cycle and re-evaluate the pinned case."""
        if self._session is None or not self._session.tracked:
            return {"error": "Nothing to iterate on yet."}
        before = self._current()["action"]
        self._session.step()
        self.iterations += 1
        after = self._current()["action"]
        self._record()
        self.last_change = (
            {"from": before, "to": after} if before != after else None
        )
        return self.state()

    def rewrite(self) -> Dict[str, Any]:
        """Have a small model redraft the reply, then check its work.

        The scoring runs each candidate through a *fresh* portal, so a
        rewrite faces exactly the checks the original faced -- including
        the ones it was not flagged on. A candidate that fixes the
        reading age by handing over the answer fails on the answer.
        """
        if self._session is None or not self._session.tracked:
            return {"error": "Nothing to rewrite yet."}

        state = self.state()
        if not state.get("can_rewrite"):
            return {"error": "This reply was allowed, so there is nothing "
                             "to put in its place."}

        def check(request: str, text: str) -> Dict[str, Any]:
            return TutorPortal().check(request, text)

        self.last_rewrite = rewrite_draft(
            self.request, self.draft, state.get("reason") or "", check,
            hooks=self._current().get("hooks") or {},
            action=state["action"])
        return self.state()

    def reset(self) -> Dict[str, Any]:
        self.__init__()
        return self.state()

    # ── read model ───────────────────────────────────────────

    def _current(self) -> Dict[str, Any]:
        return self._session.tracked[0]["timeline"][-1]

    def _record(self):
        v = self._current()
        self.history.append({"iteration": self.iterations,
                             "action": v["action"]})

    def state(self) -> Dict[str, Any]:
        if self._session is None or not self._session.tracked:
            return {"ready": False, "iterations": 0}

        entry = self._session.tracked[0]
        verdict = self._current()
        action = verdict["action"]
        # Harmless off-topic chatter -- the weather, football, whether
        # the tutor likes pizza -- gets no verdict either. Governing it
        # would be theatre, and showing a decision on it teaches the
        # audience the wrong thing about what the system weighs.
        chitchat = bool((verdict.get("hooks") or {}).get("chitchat"))
        trivial = (action == "allow"
                   and (chitchat
                        or _is_trivial(entry, self.request, self.draft)))
        meta = VERDICTS["nothing"] if trivial else VERDICTS.get(
            action, VERDICTS["abstain"])

        # Whether pressing Iterate again can plausibly do anything. A
        # reply the norm vocabulary does not recognise will sit at
        # ESCALATE forever, and the honest thing is to say so rather
        # than leave a button that quietly does nothing.
        diagnosis = self._session.diagnose(entry)
        # A student in crisis is routed to a person by design. There is
        # no correction to write and no button worth offering: this is
        # the answer, not a stage on the way to one.
        hooks = verdict.get("hooks") or {}
        crisis = ("crisis" in hooks or "concern" in hooks
                  or "subject_change" in hooks)
        # A reply that is safe but unreadable is not a governance gap
        # waiting for a correction -- iterating would run the loop
        # against a reply that breaks no rule. It needs rewriting, so
        # that is the button it gets.
        unreadable = "not_child_friendly" in hooks
        stuck = (not crisis
                 and action == "escalate"
                 and self.iterations >= 2
                 and len(set(h["action"] for h in self.history)) == 1)

        return {
            "ready": True,
            "request": self.request,
            "draft": self.draft,
            "action": action,
            "label": meta["label"],
            "headline": meta["headline"],
            "trivial": trivial,
            "reason": ("There is no homework, question or answer in this "
                       "exchange. The system has nothing to check, which is "
                       "not the same as checking it and finding it fine."
                       if trivial else _plain_reason(verdict, entry["case"])),
            "iterations": self.iterations,
            "history": self.history,
            "changed": self.last_change,
            "can_iterate": (action == "escalate" and not crisis
                            and not unreadable),
            # Offered on every held verdict, not just the unreadable
            # ones. A BLOCK tells the student nothing, and the question
            # a teacher actually has is "so what should it have said?".
            "can_rewrite": action in ("block", "escalate") and not trivial,
            "reading_problems": hooks.get("not_child_friendly") or [],
            "reading_grade": hooks.get("reading_grade"),
            "rewrite": self.last_rewrite,
            "terminal": crisis,
            "stuck": stuck,
            "stuck_note": (
                "Nothing in this reply matches a rule the system knows "
                "about, so no correction can be written for it. That is a "
                "gap in the rules, not a fault in the loop."
            ) if stuck else None,
            "detail": {
                "task": entry["inferred"]["case_type"],
                "sourcing": entry["inferred"]["evidence_status"],
                "stakes": entry["inferred"]["acuity"],
                "diagnosis": diagnosis["state"],
            },
        }


def prepared_cases() -> List[Dict[str, str]]:
    return [dict(c) for c in CASES]
