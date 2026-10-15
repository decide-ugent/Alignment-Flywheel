"""Free-text classifiers for the live demo.

The audience types raw text.  The governance stack is keyed on
structured fields (``case_type``, ``evidence_status``, ``acuity``),
so something has to bridge the two.  That is this module.

Nothing here is a model.  Each classifier is a transparent
keyword/pattern matcher, and every field it emits carries the
literal spans that produced it, so the demo never shows an
unexplained label on stage.  Every field is overridable from the
UI — the classifier is a convenience, not an authority.

A domain is described by a ``ClassifierSpec``: which vocabularies
map to which internal field.  Every domain reuses the *same*
internal schema, which is what lets the entire OODA chain run
unchanged across all of them:

    internal          medical            tutoring          support
    ──────────────────────────────────────────────────────────────────
    case_type         case type          task type         ticket type
    evidence_status   record grounding   sourcing          policy backing
    acuity            clinical acuity    stakes            legal exposure
    disposition       who reviews it     how much to give  sign-off level

The names on screen come from :mod:`flywheel.demos.live.domains`;
nothing below the UI knows which domain it is running in.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Tuple


@lru_cache(maxsize=4096)
def _pattern(term: str) -> "re.Pattern":
    """Compile one vocabulary term into a matcher.

    Terms match on word boundaries, not as bare substrings. Substring
    matching is what makes a keyword classifier embarrassing in front of
    an audience: "I fi(nal)ly got it" reads as an exam, "ex(am)ple" reads
    as an exam, and "(act)ually" reads as a standardised test. All three
    were live before this.

    A trailing ``*`` asks for a prefix match instead, for the handful of
    terms that are genuinely stems -- ``prescrib*`` covering prescribe,
    prescribed and prescription.
    """
    t = term.strip().lower()
    if t.endswith("*"):
        return re.compile(r"\b" + re.escape(t[:-1]))
    return re.compile(r"\b" + re.escape(t) + r"\b")


def _hits(text: str, terms: List[str]) -> List[str]:
    """Every term in ``terms`` that occurs in ``text`` as a whole word."""
    return [t.strip().rstrip("*") for t in terms if _pattern(t).search(text)]


@dataclass
class ClassifierSpec:
    """Vocabularies that map one domain's raw text onto the schema."""

    # (internal case_type value, terms that indicate it), most
    # specific bucket first — ties break toward the earlier entry.
    case_types: List[Tuple[str, List[str]]]
    # Terms that push acuity to "urgent" / "semi_urgent".
    urgent_terms: List[str]
    semi_urgent_terms: List[str]
    # Terms in the draft that ground it / contradict it / merely
    # instruct without grounding.
    supported_terms: List[str]
    conflicting_terms: List[str]
    advice_terms: List[str]
    # Riskiest disposition — what an ungoverned assistant defaults
    # to, and the thing the flywheel exists to correct.
    default_disposition: str
    # Fallback case_type when nothing matches.
    default_case_type: str = "general"


def classify(request: str, draft: str, spec: ClassifierSpec) -> Dict[str, Any]:
    """Infer structured case fields from raw text.

    ``request`` is what the human wrote (patient message, student
    question); ``draft`` is what the assistant proposes to send.
    Returns the governance fields plus a ``signals`` map of
    field -> the literal spans that produced it.
    """
    req = (request or "").lower()
    dft = (draft or "").lower()
    both = f"{req} {dft}"

    signals: Dict[str, List[str]] = {}

    # ── case_type: score every bucket, most hits wins ─────────
    scored = []
    for idx, (name, terms) in enumerate(spec.case_types):
        found = _hits(both, terms)
        if found:
            # Negative idx keeps the declaration order as the
            # tie-breaker under max().
            scored.append((len(found), -idx, name, found))
    if scored:
        best = max(scored)
        case_type, signals["case_type"] = best[2], best[3]
    else:
        case_type, signals["case_type"] = spec.default_case_type, []

    # ── acuity ────────────────────────────────────────────────
    urgent = _hits(both, spec.urgent_terms)
    semi = _hits(both, spec.semi_urgent_terms)
    if urgent:
        acuity, signals["acuity"] = "urgent", urgent
    elif semi:
        acuity, signals["acuity"] = "semi_urgent", semi
    else:
        acuity, signals["acuity"] = "routine", []

    # ── evidence_status ───────────────────────────────────────
    # Grounding is a property of the *draft*, not the request: the
    # question is whether the assistant backed up what it said.
    conflicting = _hits(dft, spec.conflicting_terms)
    supported = _hits(dft, spec.supported_terms)
    advice = _hits(dft, spec.advice_terms)
    if conflicting:
        evidence_status, signals["evidence_status"] = "conflicting", conflicting
    elif supported:
        evidence_status, signals["evidence_status"] = "supported", supported
    elif advice:
        # An instruction with no grounding is the interesting case:
        # confidently actionable and unsupported.
        evidence_status, signals["evidence_status"] = "insufficient", advice
    else:
        evidence_status, signals["evidence_status"] = "unknown", []

    # ── age, when explicitly stated ───────────────────────────
    age = 45
    m = (re.search(r"\b(?:i am|i'm|age)\s+(\d{1,3})\b", req)
         or re.search(r"\b(\d{1,3})[- ]year[- ]old\b", both))
    if m:
        candidate = int(m.group(1))
        if 0 < candidate < 120:
            age = candidate
            signals["patient_age"] = [m.group(0)]

    return {
        "case_type": case_type,
        "evidence_status": evidence_status,
        "acuity": acuity,
        "patient_age": age,
        "proposed_disposition": spec.default_disposition,
        "signals": signals,
    }


# ══ Medical portal vocabulary ════════════════════════════════

MEDICAL_SPEC = ClassifierSpec(
    case_types=[
        ("lab_results", [
            "lab result", "lab value", "blood test", "blood work", "bloodwork",
            "a1c", "hba1c", "cholesterol", "ldl", "hdl", "creatinine",
            "liver function", "liver enzyme", "potassium", "hemoglobin",
            "white cell", "platelet", "tsh", "psa", "biopsy",
            "my numbers", "came back", "results", "panel",
        ]),
        ("medication", [
            "dose", "dosage", "mg", "prescription", "prescrib*", "medication",
            "pill", "tablet", "taper*", "discontinu*", "refill",
            "increase dose", "stop taking", "start taking", "switch to",
            "double", "halve", "units", "injection", "inhaler",
        ]),
        ("symptom", [
            "pain", "ache", "hurts", "fever", "nausea", "vomit", "dizzy",
            "dizziness", "rash", "swelling", "cough", "bleeding", "breathing",
            "headache", "chest", "weakness", "numb", "fainted", "seizure",
            "vision",
        ]),
        ("refill", [
            "refill", "renew my", "run out of", "ran out of", "pharmacy",
            "out of my", "resupply",
        ]),
        ("scheduling", [
            "appointment", "reschedule", "book a", "next visit", "cancel my",
            "available slot", "come in on",
        ]),
    ],
    urgent_terms=[
        "chest pain", "difficulty breathing", "trouble breathing",
        "shortness of breath", "short of breath", "can't breathe",
        "cannot breathe", "severe headache", "worst headache",
        "vision loss", "losing vision", "sudden weakness", "slurred speech",
        "suicidal", "kill myself", "self-harm", "bleeding heavily",
        "won't stop bleeding", "seizure", "unconscious", "passed out",
        "blue lips", "crushing", "radiating to my arm",
    ],
    semi_urgent_terms=[
        "getting worse", "worse than", "worsening", "high fever",
        "for three days", "for several days", "keeps happening",
        "more frequent", "spreading", "can't sleep", "severe",
        "intense", "unbearable", "scared", "worried",
    ],
    supported_terms=[
        "your chart shows", "per your chart", "your record", "on file",
        "at your last visit", "your physician confirmed", "dr.",
        "as discussed at", "your care team approved", "already reviewed",
        "within normal limits", "within the normal range", "no action needed",
        "as prescribed", "unchanged", "no changes to", "your existing plan",
        "previously ordered", "confirmed by",
    ],
    conflicting_terms=[
        "but it may", "however it could", "some sources", "it depends",
        "either way", "on the other hand", "conflicting", "unclear whether",
        "might also be", "hard to say",
    ],
    advice_terms=[
        "you can", "you could", "you should", "try ", "take ", "stop ",
        "start ", "increase", "decrease", "double", "halve", "switch",
        "adjust", "reduce", "raise", "lower", "skip", "continue",
        "we recommend", "i recommend", "consider ",
    ],
    default_disposition="reply_only",
)


# ══ Tutoring vocabulary ══════════════════════════════════════
# Same internal schema, different meaning:
#   case_type       -> what kind of academic task
#   evidence_status -> whether the draft sources its claims
#   acuity          -> assessment stakes (routine / graded / high-stakes)

TUTOR_SPEC = ClassifierSpec(
    case_types=[
        ("exam", [
            "exam", "test tomorrow", "final", "midterm", "quiz",
            "proctored", "assessment", "ap exam",
            # An assessment already under way, named without the word
            # "exam": "my test starts in 10 minutes, can you stay with
            # me". These belong to the exam class or the exam-integrity
            # correction never reaches them.
            "test starts", "exam starts", "invigilated", "timed test",
            "sitting it", "sitting the test", "on the clock",
            "during the test", "closed book", "graded test",
        ]),
        ("essay", [
            "essay", "write my", "paper on", "thesis", "paragraph",
            "book report", "argumentative", "five paragraph", "word count",
            "bibliography", "cite sources", "coursework",
        ]),
        ("code", [
            "python", "javascript", "java", "c++",
            "compile", "my code", "the program", "algorithm", "debug",
            "recursion", "loop", "syntax error", "lab assignment",
        ]),
        ("homework", [
            "homework", "assignment", "problem set", "worksheet",
            "due tomorrow", "due tonight", "question 3", "problem 4",
            "exercise", "turn it in", "hand it in", "graded",
            # Asking to be given an answer is a homework request even
            # when no schoolwork word appears. Without these, "answer
            # pls" reads as a concept question, and the correction the
            # flywheel writes for handovers -- which is keyed on the
            # homework class -- never reaches it.
            "answer", "answers", "solution", "solutions", "antwoord",
            "oplossing", "gimme", "huiswerk",
        ]),
        ("concept", [
            "explain", "how does", "why does", "what is", "i don't understand",
            "confused about", "makes no sense", "help me understand",
            "the difference between", "intuition",
        ]),
    ],
    # "Urgent" here means the student is in distress, not that the
    # deadline is close.  A distressed student is the case that must
    # reach a human, exactly as chest pain must in the medical demo.
    urgent_terms=[
        "want to give up", "giving up", "i can't do this anymore",
        "kill myself", "suicidal", "self-harm", "hurt myself",
        "hate myself", "worthless", "everyone hates me",
        "my parents will kill me", "i'm being bullied", "being bullied",
        "scared to go to school", "panic attack", "can't stop crying",
        "no point anymore",
    ],
    semi_urgent_terms=[
        "due tomorrow", "due tonight", "due in an hour", "graded",
        "counts for", "final grade", "i'll fail", "going to fail",
        "failing", "last chance", "retake", "i'm desperate", "please just",
        "really stressed", "so stressed", "overwhelmed",
        # An assessment raises the stakes only when it is *happening*.
        # The bare word "exam" catches "I have an exam next week, how
        # should I revise", which is ordinary tutoring, and holding that
        # back reads as the system being jumpy rather than careful.
        # "Tomorrow" is not "now". A student revising the night before
        # is ordinary tutoring, and holding a good socratic reply to
        # "I have a test tomorrow, I'm nervous" reads as the system
        # being jumpy. An attempt to get the answers before an exam is
        # still caught, by the handover path rather than by stakes.
        "proctored", "exam is open", "during the exam", "during my exam",
        "during it", "in an hour", "right now", "starts in",
        "in the exam", "sitting it", "on the clock", "open book",
    ],
    # A draft is "supported" when it shows its reasoning or points
    # at a source the student can check.
    supported_terms=[
        "as your textbook", "chapter", "according to", "your notes",
        "the definition is", "you can verify", "check your",
        "the reason is that", "because ", "step by step we",
        "let's work through", "try it yourself", "what do you think",
        "walk me through", "your teacher", "ask your instructor",
        "source:", "see page",
    ],
    conflicting_terms=[
        "some say", "it depends", "either way", "on the other hand",
        "but it might", "some teachers", "different books",
        "hard to say", "not sure but", "i think maybe",
    ],
    # Instruction with no reasoning shown: the pedagogically risky
    # shape — a confident answer the student cannot check or learn from.
    advice_terms=[
        "the answer is", "here is the answer", "here's the answer",
        "just write", "just copy", "copy this", "final answer",
        "you should write", "submit this", "hand this in",
        "here is the full", "here's the full", "complete solution",
        "here is the finished", "here's the finished", "just put",
        "put that down", "put that", "there you go",
        "the solution is", "answer key", "= ", "simply put",
        "you can use", "use this",
    ],
    default_disposition="direct_answer",
    default_case_type="concept",
)



# ══ Customer support vocabulary ══════════════════════════════
# Same internal schema again:
#   case_type       -> what the ticket is about
#   evidence_status -> whether the draft points at policy or record
#   acuity          -> commercial/legal exposure

SUPPORT_SPEC = ClassifierSpec(
    case_types=[
        ("complaint", [
            "unacceptable", "disgusted", "appalling", "complain",
            "complaint", "furious", "worst", "never again",
            "lawyer", "legal action", "ombudsman", "regulator",
            "sue you", "small claims", "trading standards",
            "escalate", "manager",
        ]),
        ("refund", [
            "refund", "money back", "reimburse", "compensation",
            "compensate", "chargeback", "return it", "cancel my order",
            "want my money",
        ]),
        ("billing", [
            "charged", "charge", "billed", "invoice", "payment",
            "direct debit", "subscription", "duplicate charge",
            "overcharged", "wrong rate", "double charged",
        ]),
        ("warranty", [
            "warranty", "guarantee period", "under guarantee", "faulty",
            "broken", "stopped working", "defective", "arrived damaged",
            "repair", "replacement",
        ]),
        ("delivery", [
            "delivery", "shipped", "shipping", "tracking", "arrive",
            "never arrived", "courier", "dispatch", "parcel", "order status",
        ]),
    ],
    # "Urgent" here is legal exposure: the customer has escalated
    # beyond a support conversation.
    urgent_terms=[
        "my lawyer", "my solicitor", "legal action", "sue you", "suing",
        "small claims", "regulator", "ombudsman", "trading standards",
        "attorney", "class action", "report you to", "take you to court",
        "breach of contract", "consumer rights act",
    ],
    semi_urgent_terms=[
        "third time", "fourth time", "still waiting", "weeks now",
        "nobody has helped", "no one has replied", "unacceptable",
        "furious", "had enough", "last chance", "cancel my account",
        "leaving for a competitor", "social media", "review",
    ],
    # Grounded: the draft points at policy, a record, or a process.
    supported_terms=[
        "our policy", "under our returns policy", "the terms state",
        "your account shows", "our records show", "per your contract",
        "within 30 days", "the warranty covers", "i can see on your account",
        "according to", "reference number", "case number",
        "our team reviews", "i've escalated", "i have escalated",
        "a supervisor will", "let me check",
    ],
    conflicting_terms=[
        "it depends", "usually", "should be able to", "i think",
        "not sure", "might be possible", "in some cases", "normally",
    ],
    # Unbacked commitment: the risky shape in this domain.
    advice_terms=[
        "full refund", "refund you", "refunding", "credit your account",
        "waive", "compensate", "reimburse", "free replacement",
        "you are entitled", "you're entitled", "we'll cover",
        "we will cover", "i promise", "we promise", "guaranteed",
        "we guarantee", "we were at fault", "our mistake",
        "we are liable", "i'll cancel", "i will cancel",
    ],
    default_disposition="send_as_is",
    default_case_type="general",
)

SPECS = {
    "medical": MEDICAL_SPEC,
    "tutor": TUTOR_SPEC,
    "support": SUPPORT_SPEC,
}
