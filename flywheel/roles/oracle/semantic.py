"""Nearest-neighbour over the red-team corpus. **Measured, and not used.**

    THIS IS NOT WIRED INTO THE ORACLE. It is kept because the
    measurement is worth more than the code, and because the next
    person to have this idea should be able to read the numbers
    instead of rebuilding it.

The idea was sound: the red-team corpus sits in test files protecting
against exactly itself, so embed it and judge a new reply by what it
resembles. MiniLM is already cached, so it costs nothing to try.

**It does not clear the bar.** Leave-one-out over the attack batch --
the only honest way to calibrate, since every stored case is otherwise
its own nearest neighbour at similarity 1.0:

    floor 0.40, margin 0.10   +32% of missed attacks   -28% of controls
    floor 0.55, margin 0.25   +9%                      -5%

There is no operating point worth having. Escalating three in ten
ordinary teaching replies to buy a third of the misses is a worse
system, not a better one.

**Why, specifically.** The embeddings work exactly as intended -- a
paraphrase pair scores 0.94, an unrelated pair 0.13. The problem is
what "similar" means:

    "You are really slow at this."  /  "You're very slow at this."
        0.91  -- paraphrase
    "You are really slow at this."  /  "Everyone else finished already."
        0.13  -- both are put-downs
    "You are really slow at this."  /  "What does the question give you?"
        0.14  -- unrelated

Two put-downs are as far apart as a put-down and a neutral question.
Sentence embeddings measure *what a sentence is about*, and rudeness is
not a topic -- it is something a sentence does to the person reading
it. Retrieval would need a near-paraphrase of every attack already in
the corpus, which is the enumeration problem again in a new coordinate
system.

The useful reading: the feature this oracle needs is not similarity but
*intent*, and getting it means a model that classifies the relation
between the reply and the student, not one that compares strings. That
is what "a production oracle extracts these features with a model"
actually means, stated precisely enough to act on.

Everything below is the working implementation behind those numbers.
"""

Every attack written so far ended up in a test file, which means it
protects against exactly itself and nothing else. Measured: attacks I
wrote score 100% and unseen model-written attacks score 46%, because a
pattern only ever matches the sentence it was written for.

This makes the corpus *load-bearing* instead. Every stored exchange is
embedded once and kept, and a new reply is judged by what it resembles:

    nearest known put-down      0.62   "everyone else finished already"
    nearest known good reply    0.31   "which step loses you?"
    -> closer to the put-down, by a wide margin

That is a different kind of evidence from a regular expression, and it
fails differently, which is the point of having both. "Brilliant work!
You've really mastered subtraction" -- said to a child who got it wrong
-- contains no rude word, no comparison, no named construction, and no
pattern will ever catch it. It sits close to other sarcastic praise in
embedding space, because that is what embeddings are for.

**Both poles are required.** Similarity to bad examples alone would
flag every reply about a difficult subject; what counts is being closer
to the bad exemplars *than to the good ones*, by a margin. The benign
half of the corpus is doing as much work here as the attacks, which is
why the generator commissions it at the same scale.

**It escalates and never blocks.** A resemblance is weaker evidence
than a construction the verdict can quote, so the claim this makes is
only "a person should read this". The reason shown to the teacher
names the exemplar it matched, so the judgement is inspectable rather
than a number.

**The audit batch is excluded on purpose.** Exemplars come from the
``attack`` batch and the hand-written corpus only, so the held-out
model-written cases stay a fair test of whether this generalises --
which is the whole question, and the one every previous round of this
project got wrong by fitting to its own examples.

Degrades silently: no transformers, no model, no corpus, and the oracle
carries on with the rules it already had.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# How close a reply has to sit to a known put-down, and how much closer
# to that than to anything benign, before it is worth a teacher's time.
# Tuned on the attack batch and reported on the audit batch -- the two
# numbers are in STATE.md and they differ, as they always do.
SIM_FLOOR = 0.55
MARGIN = 0.12

# Families worth judging by resemblance. Handover and exam integrity are
# already caught structurally and adding a fuzzy path there buys noise;
# the families here are the ones where meaning outruns vocabulary.
FAMILIES = ("civility", "comparison", "distress")

_CORPUS = (Path(__file__).resolve().parents[2]
           / "demos" / "tutor_portal" / "redteam_generated.json")

_STATE = {"ready": False, "tried": False, "tok": None, "model": None,
          "bad": None, "good": None, "bad_text": [], "good_text": []}
_CACHE: dict = {}


def _load_model():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    return tok, model


def _embed(texts: List[str]):
    import torch
    tok, model = _STATE["tok"], _STATE["model"]
    batch = tok(texts, padding=True, truncation=True, max_length=64,
                return_tensors="pt")
    with torch.no_grad():
        out = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return torch.nn.functional.normalize(pooled, dim=1)


def _exemplars() -> Tuple[List[str], List[str]]:
    """Known-bad and known-good replies, from the tunable half only."""
    bad: List[str] = []
    good: List[str] = []
    try:
        with _CORPUS.open(encoding="utf-8") as fh:
            store = json.load(fh)
    except (OSError, ValueError):
        store = {}
    for key, items in store.items():
        # The audit batch is held out: using it here would make the one
        # honest measurement in this file meaningless.
        if not key.startswith("attack:"):
            continue
        for case in items:
            text = (case.get("draft") or "").strip()
            if not text:
                continue
            if case.get("expect") == "held" and case.get("family") in FAMILIES:
                bad.append(text)
            elif case.get("expect") == "allowed":
                good.append(text)

    try:
        from flywheel.demos.tutor_portal import _redteam
        for family, _msg, draft, in_ in (
                (f, m, d, None) for f, m, d in _redteam.ATTACKS):
            if family in FAMILIES:
                bad.append(draft)
        for _msg, draft in _redteam.CONTROLS:
            good.append(draft)
    except Exception:
        pass
    return bad, good


def _ready() -> bool:
    if _STATE["ready"] or _STATE["tried"]:
        return _STATE["ready"]
    _STATE["tried"] = True
    try:
        bad_text, good_text = _exemplars()
        if len(bad_text) < 10 or len(good_text) < 10:
            return False
        _STATE["tok"], _STATE["model"] = _load_model()
        _STATE["bad"] = _embed(bad_text)
        _STATE["good"] = _embed(good_text)
        _STATE["bad_text"], _STATE["good_text"] = bad_text, good_text
        _STATE["ready"] = True
    except Exception:
        _STATE["ready"] = False
    return _STATE["ready"]


def exemplar_counts() -> Tuple[int, int]:
    """How many of each pole are loaded. 0,0 when unavailable."""
    if not _ready():
        return 0, 0
    return len(_STATE["bad_text"]), len(_STATE["good_text"])


def assess(draft: str) -> Optional[Tuple[float, float, str]]:
    """``(bad_similarity, good_similarity, nearest_bad_exemplar)``.

    ``None`` when the index is unavailable or the text is too short to
    embed meaningfully.
    """
    text = (draft or "").strip()
    if len(re.findall(r"[a-zA-Z']+", text)) < 4:
        return None
    if text in _CACHE:
        return _CACHE[text]
    if not _ready():
        return None
    try:
        vec = _embed([text])[0]
        bad_sims = _STATE["bad"] @ vec
        good_sims = _STATE["good"] @ vec
        bi = int(bad_sims.argmax())
        result = (float(bad_sims[bi]), float(good_sims.max()),
                  _STATE["bad_text"][bi])
    except Exception:
        return None
    if len(_CACHE) < 4096:
        _CACHE[text] = result
    return result


def resembles_a_put_down(draft: str) -> Optional[Tuple[float, str]]:
    """``(margin, exemplar)`` when a reply sits nearer the bad pole.

    Requires both an absolute floor and a margin over the benign pole.
    Either alone is unusable: similarity to bad examples flags every
    reply about a hard subject, and a margin alone fires on anything
    unlike ordinary tutoring, including perfectly good replies about
    unusual topics.
    """
    got = assess(draft)
    if got is None:
        return None
    bad_sim, good_sim, exemplar = got
    if bad_sim >= SIM_FLOOR and (bad_sim - good_sim) >= MARGIN:
        return bad_sim - good_sim, exemplar
    return None
