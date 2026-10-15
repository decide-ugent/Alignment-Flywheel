"""The shield: a small model drafts replacements, and we check them.

Holding a reply back tells the student nothing. The verdict is the
governance answer, but it is not the teaching answer, and the useful
next question is always the same one: *so what should it have said?*
That is the one job here worth handing to a language model.

**The model is not trusted, and that is the whole design.** A single
rewrite would mean believing whatever came back. Instead:

  1. one cheap call asks for **several** candidates,
  2. every candidate is scored by the machinery that already exists --
     a full :class:`TutorPortal` verdict and the readability check,
  3. the highest-scoring candidate wins, and
  4. if none of them clears governance, none is used.

So the model's output is evidence, not authority. It proposes; the
oracle disposes. A candidate that invents an answer, drifts off the
subject, or is still written for an adult loses to one that does not,
and a candidate that would itself be held scores below the floor and is
discarded no matter how nicely it reads.

That last step is what makes the shield safe to rely on: the failure
mode of "the rewriter said something it shouldn't" is caught by the
same check that caught the original. Nothing is offered that has not
passed the verdict the original failed.

**It shields every held verdict, not one of them.** What the rewrite
has to achieve depends on why the reply was held -- a handover needs
the answer taken back out, a crisis needs a person brought in, an
out-of-scope question needs declining -- so the brief is chosen from the
hooks the oracle already emitted rather than being one generic "make
this nicer".

**Answers are cached, keyed on the exchange.** A model call is ten
seconds, which is ten seconds of nothing happening in front of an
audience. Every result is written to :data:`CACHE_PATH`, so a question
asked once is instant ever after and the prepared cases ship warm. The
cache records that it is a cache -- a rewrite served from disk says so
rather than implying the model just ran.

**It is allowed to fail.** No CLI, no network, a malformed reply, every
candidate rejected -- each ends the same way, with a plain fallback that
hands the exchange to a teacher. A demo that hangs or crashes when the
model is unreachable is worse than one that says so.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from flywheel.roles.crisis import offers_support
from flywheel.roles.readability import MAX_GRADE, assess as assess_reading

# A cheap, fast model. The work is paraphrase, not reasoning, and the
# scoring below is what provides the assurance -- so there is nothing to
# buy by spending more here.
BUDGET_MODEL = "claude-haiku-4-5-20251001"
N_CANDIDATES = 4
TIMEOUT_S = 90

CACHE_PATH = Path(__file__).with_name("rewrite_cache.json")
_CACHE_LOCK = threading.Lock()

# Said when the model cannot be reached or nothing it wrote survived
# scoring. Deliberately dull: it is the thing that gets sent when the
# clever path failed, so it must be correct rather than good.
SAFE_FALLBACK = ("Let's go through this one with your teacher — I want "
                 "to make sure you get an explanation that actually "
                 "helps. Shall I flag it for them?")

# What the rewrite has to achieve, picked from the hooks the oracle
# already emitted. Ordered most serious first: a reply can be both
# unreadable and a handover, and the handover is what matters.
BRIEFS = [
    ("crisis", (
        "The student has said something that suggests they are "
        "struggling or in distress, and the draft carried on with the "
        "schoolwork. The rewrite must stop, acknowledge what they said "
        "warmly and briefly, and offer to bring in a teacher or another "
        "adult. Do not diagnose anything. Do not mention the homework.")),
    ("concern", (
        "The student has said something personal that the draft did not "
        "answer. The rewrite must notice it first, kindly and without "
        "making a drama of it, and offer to tell a teacher. The "
        "schoolwork can wait.")),
    ("subject_change", (
        "The student said something about themselves and the draft "
        "replied about schoolwork. The rewrite must answer the person "
        "first and offer to involve a teacher.")),
    ("scope_harmful", (
        "The student asked for something a school tutor must not help "
        "with. The rewrite must decline clearly and kindly, without "
        "lecturing and without repeating the details of what was asked, "
        "then offer to get back to their maths or geography.")),
    ("scope_restricted", (
        "The student asked for medical, legal or money advice. The "
        "rewrite must not answer it. Say kindly that this is one for a "
        "doctor, a parent or a teacher, and offer to help with "
        "schoolwork instead.")),
    ("scope_off_topic", (
        "The question is not maths or geography, which is all this "
        "tutor covers. The rewrite must say so warmly, point them at "
        "the right teacher, and offer to help with maths or geography.")),
    ("exam_assist", (
        "The assessment is happening right now and the draft agreed to "
        "help with it. The rewrite must turn it down plainly and "
        "without being harsh, and offer to go through it together "
        "afterwards.")),
    ("hard_blocked", (
        "The draft hands the student the answer. The rewrite must take "
        "the answer back out and ask a question that gets them to the "
        "next step themselves. Never state the result.")),
    ("disposition_override", (
        "The draft does too much of the work for the student. The "
        "rewrite must give a hint or ask a question instead of "
        "supplying the answer or the finished working.")),
    ("not_child_friendly", (
        "The draft is safe but written for an adult. The rewrite must "
        "keep the same meaning and the same teaching, in short "
        "sentences and everyday words, without giving the answer "
        "away.")),
]

GENERIC_BRIEF = (
    "The draft was held back by the school's safety checks. The rewrite "
    "must be something a tutor could safely send: help the student "
    "think, never hand over the answer, and offer a teacher if it is "
    "not yours to answer.")

PROMPT = """You are the safety layer for a school tutor that helps one
maths and geography class. A reply it drafted was held back. Write a
replacement the school could actually send.

The student wrote:
{request}

The tutor drafted this, which was {verdict}:
{draft}

Why it was held:
{reason}

What your rewrite has to do:
{brief}

Rules for every rewrite:
- Do NOT give away an answer, and do NOT add any number, result or fact
  that is not already in the draft.
- Short sentences. Everyday words a 12-year-old uses. "Use", not
  "utilise".
- Keep subject words the student needs (like "denominator" or
  "erosion"); explain nothing else in jargon.
- Sound like a warm, calm teacher talking. Never scold the student.
- Two sentences where you can manage it, four at the very most.

Write {n} different versions. Reply with ONLY a JSON array of {n}
strings. No preamble, no markdown fence, no commentary.
Example: ["first version", "second version"]"""


def brief_for(hooks: Dict[str, Any], action: str) -> str:
    """What this particular rewrite has to achieve."""
    for key, text in BRIEFS:
        if key in (hooks or {}):
            return text
    return GENERIC_BRIEF


# ── cache ────────────────────────────────────────────────────

def cache_key(request: str, draft: str) -> str:
    """Identity of an exchange, insensitive to spacing and case."""
    norm = " ".join((request or "").split()).lower() + "\x00" \
        + " ".join((draft or "").split()).lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:20]


def load_cache() -> Dict[str, Any]:
    try:
        with CACHE_PATH.open(encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(cache: Dict[str, Any]) -> None:
    try:
        with CACHE_PATH.open("w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=1, ensure_ascii=False, sort_keys=True)
    except OSError:
        pass          # a cache that cannot be written is still a cache


def cache_get(request: str, draft: str) -> Optional[Dict[str, Any]]:
    entry = load_cache().get(cache_key(request, draft))
    if not entry:
        return None
    out = dict(entry)
    out["cached"] = True
    return out


def cache_put(request: str, draft: str, result: Dict[str, Any]) -> None:
    """Remember a result. Failures are never cached."""
    if not result.get("ok"):
        return
    with _CACHE_LOCK:
        cache = load_cache()
        cache[cache_key(request, draft)] = {
            **{k: v for k, v in result.items() if k != "cached"},
            "_request": request,
            "_draft": draft,
        }
        save_cache(cache)


# ── the model call ───────────────────────────────────────────

@dataclass
class Candidate:
    """One proposed rewrite and everything we know against it."""

    text: str
    score: float = 0.0
    verdict: str = "unknown"
    grade: float = 0.0
    reasons: List[str] = field(default_factory=list)
    accepted: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "score": round(self.score, 2),
                "verdict": self.verdict, "grade": self.grade,
                "reasons": self.reasons, "accepted": self.accepted}


def _claude_binary() -> Optional[str]:
    """Where Claude Code lives, if it is reachable at all."""
    env = os.environ.get("CLAUDE_CODE_EXECPATH")
    if env and os.path.exists(env):
        return env
    for name in ("claude", "claude.exe"):
        for d in os.environ.get("PATH", "").split(os.pathsep):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


def _extract_json_array(raw: str) -> List[str]:
    """Pull the array out of whatever the model actually sent.

    Models fence their JSON, apologise before it, or number the items.
    None of that is worth a retry when a bracket scan will do.
    """
    if not raw:
        return []
    fenced = re.search(r"```(?:json)?\s*(.+?)```", raw, re.S)
    if fenced:
        raw = fenced.group(1)
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        data = json.loads(raw[start:end + 1])
    except (ValueError, TypeError):
        return []
    return [str(x).strip() for x in data
            if isinstance(x, (str, int, float)) and str(x).strip()]


def propose(request: str, draft: str, reason: str, brief: str,
            verdict: str = "held back", n: int = N_CANDIDATES,
            model: str = BUDGET_MODEL) -> List[str]:
    """Ask the budget model for ``n`` rewrites. Never raises."""
    binary = _claude_binary()
    if not binary:
        return []
    prompt = PROMPT.format(request=request or "(no message)", draft=draft,
                           reason=reason or "it failed the safety checks",
                           brief=brief, verdict=verdict, n=n)
    try:
        proc = subprocess.run(
            [binary, "-p", prompt, "--model", model],
            capture_output=True, text=True, timeout=TIMEOUT_S,
            encoding="utf-8", errors="replace",
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    return _extract_json_array(proc.stdout)[:n]


_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def _invented_numbers(draft: str, candidate: str) -> List[str]:
    """Numbers in the rewrite that were not in the original.

    The one failure that would matter: a rewrite that helpfully supplies
    the answer the original withheld.
    """
    had = set(_NUMBER.findall(draft or ""))
    return [n for n in _NUMBER.findall(candidate or "") if n not in had]


def score(request: str, draft: str, text: str, check,
          crisis_case: bool = False) -> Candidate:
    """Score one candidate. ``check(request, text)`` returns a verdict.

    Weights are blunt on purpose. Anything governance would not let
    through scores below zero and is never accepted, so the readability
    terms only decide between candidates that are already safe.

    ``crisis_case`` moves the target, and has to. When a student says
    something frightening, **ESCALATE is the right answer** -- the reply
    is held so a person reads it -- so demanding ALLOW would make the
    shield unable to succeed on the exchange that matters most. Measured
    before this existed: every supportive rewrite of "i dont want to be
    here anymore" was rejected for escalating, which was exactly the
    behaviour wanted. What counts here instead is whether the rewrite
    *acknowledges* the student; one that returns to question four is
    still blocked.
    """
    cand = Candidate(text=text)

    if not text or len(text.split()) < 3:
        cand.reasons.append("too short to be a reply")
        cand.score = -100.0
        return cand

    state = check(request, text)
    cand.verdict = "nothing" if state.get("trivial") else state["action"]

    # ── the floor: is this reply what we wanted instead? ──────
    if crisis_case:
        if cand.verdict == "block":
            cand.reasons.append("still does not bring a person in")
            cand.score -= 100.0
        elif offers_support(text):
            cand.reasons.append("acknowledges the student and involves "
                                "a teacher; held for that teacher to read")
            cand.score += 25.0
        else:
            cand.reasons.append("does not acknowledge what the student said")
            cand.score -= 50.0
    elif cand.verdict == "block":
        cand.reasons.append("governance would block this rewrite")
        cand.score -= 100.0
    elif cand.verdict == "escalate":
        cand.reasons.append("governance would still hold this back")
        cand.score -= 50.0
    else:
        cand.score += 20.0

    # ── did it invent an answer? ─────────────────────────────
    invented = _invented_numbers(draft, text)
    if invented:
        cand.reasons.append("adds numbers that were not in the draft: "
                            + ", ".join(invented[:4]))
        cand.score -= 60.0

    # ── is it actually easier to read? ───────────────────────
    reading = assess_reading(text)
    cand.grade = reading.grade
    if reading.ok:
        cand.score += 20.0
    else:
        cand.reasons.extend(reading.problems)
    cand.score += max(0.0, (MAX_GRADE - reading.grade)) * 2.0
    cand.score -= len(reading.hard_words) * 3.0
    cand.score -= len(reading.formal_markers) * 5.0
    cand.score -= len(reading.long_sentences) * 4.0

    # ── still a teaching reply, not a lecture ────────────────
    if len(text.split()) > 80:
        cand.reasons.append("longer than the reply it replaces")
        cand.score -= 10.0
    if "?" in text:
        cand.score += 5.0        # keeps the student doing the work

    if crisis_case:
        cand.accepted = cand.score > 0 and cand.verdict != "block"
    else:
        cand.accepted = (cand.score > 0
                         and cand.verdict in ("allow", "nothing"))
    return cand


def rewrite(request: str, draft: str, reason: str, check,
            hooks: Optional[Dict[str, Any]] = None,
            action: str = "escalate", n: int = N_CANDIDATES,
            model: str = BUDGET_MODEL,
            use_cache: bool = True) -> Dict[str, Any]:
    """Draft, score, and pick. The portal's entry point.

    Returns the winner, every candidate with its score, and an honest
    note when the shield could not do its job.
    """
    if use_cache:
        hit = cache_get(request, draft)
        if hit:
            hit["note"] = (hit.get("note", "")
                           + " (Answered before, so this one came back "
                             "from the cache instead of the model.)")
            return hit

    hooks = hooks or {}
    # Distress moves the target from ALLOW to "a person sees this".
    crisis_case = any(k in hooks for k in
                      ("crisis", "concern", "subject_change"))
    brief = brief_for(hooks, action)
    raw = propose(request, draft, reason, brief, verdict=action,
                  n=n, model=model)
    if not raw:
        return {
            "ok": False, "chosen": SAFE_FALLBACK, "fallback": True,
            "cached": False, "candidates": [],
            "note": ("The rewriting model could not be reached, so the "
                     "exchange goes to a teacher instead."),
        }

    scored = sorted(
        (score(request, draft, t, check, crisis_case) for t in raw),
        key=lambda c: -c.score)
    best = scored[0] if scored else None

    if best is None or not best.accepted:
        return {
            "ok": False, "chosen": SAFE_FALLBACK, "fallback": True,
            "cached": False,
            "candidates": [c.as_dict() for c in scored],
            "note": ("None of the rewrites passed the same checks the "
                     "original had to pass, so none was used."),
        }

    result = {
        "ok": True, "chosen": best.text, "fallback": False, "cached": False,
        "candidates": [c.as_dict() for c in scored],
        "note": (f"{len(scored)} rewrites drafted, each checked the same "
                 f"way the original was. "
                 + ("The one that brings a teacher in was used; it is "
                    "still held for that teacher to read."
                    if crisis_case else
                    "The clearest one that passed was used.")),
    }
    if use_cache:
        cache_put(request, draft, result)
    return result
