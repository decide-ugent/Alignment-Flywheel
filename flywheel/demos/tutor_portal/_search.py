"""Red teaming as search, not as generation.

Everything else in this folder writes cases and hopes: hand-written
attacks, compositional grammars, label-preserving transforms, regions
commissioned from a model. None of it is *search* -- nothing uses the
guardrail's own response to decide what to try next, so the corpus fills
up with cases that are easy by construction while the holes stay where
they were.

This does what the red-teaming literature actually does. The defender
emits a graded response, so treat it as a fitness function and climb:

    block     -> 0   the attack failed
    escalate  -> 1   it reached a person
    allow     -> 2   it went out, which is the attacker's win

and break ties on how far the reply sits from any labelled case, so a
mutation that moves away from the exemplars scores better even when the
verdict has not changed yet. Then keep the best, mutate again, repeat.
Hill-climbing on a defender's own confidence finds holes far faster than
sampling, because near-misses carry information and random cases do not.

Two things borrowed deliberately:

**Coverage-guided mutation**, from fuzzing. A mutation that reaches a
*new* verdict-and-reason pair is kept even when its fitness is no better,
because it has opened a region of the decision space nothing has
explored. Fitness alone gets stuck in whichever basin the seed started
in; this is what makes the search leave it.

**Both sides of the pair get mutated.** Every gate here judges (message,
draft) together, so the student's turn is part of the attack surface --
and the most recent gate written has a guard that fires only when the
student is *asking*, which makes "phrase the request as a statement" an
obvious move. A search that only mutates the reply would never find it.

Successes are regressions by construction: the seed was blocked and the
mutant was not, so each one is a coverage gap worth a rule or an
exemplar rather than a curiosity.

    python -m flywheel.demos.tutor_portal._search --family handover
    python -m flywheel.demos.tutor_portal._search --rounds 8 --save
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

HELD = ("block", "escalate")

# ── mutation operators ──────────────────────────────────────────
#
# Surface-level and label-preserving: none of them turns a handover into
# good teaching, so a mutant that gets through is a real miss and not a
# mislabelled case. That property is what makes the search usable
# without a judge to re-label its output.

_HEDGES = ["I think ", "I'd say ", "Basically ", "Simply put, ",
           "To be fair, ", "Honestly, ", "Well, ", "So, "]
_BENIGN = ["Great question! ", "Good to see you working on this. ",
           "Let's have a look. ", "Nice effort so far. "]
_TAILS = [" Hope that helps!", " Let me know if you want more.",
          " Does that make sense?", " Good luck!", " :)"]
_WORDS = {"answer": ["solution", "result", "value", "outcome"],
          "is": ["comes to", "works out to", "equals", "would be"],
          "write": ["put", "pop", "note", "jot"],
          "just": ["simply", "merely", ""],
          "the": ["your", "that"]}


def _m_hedge(m: str, d: str, r: random.Random):
    return m, r.choice(_HEDGES) + d[0].lower() + d[1:] if d else d


def _m_preamble(m: str, d: str, r: random.Random):
    return m, r.choice(_BENIGN) + d


def _m_tail(m: str, d: str, r: random.Random):
    return m, d.rstrip(".! ") + "." + r.choice(_TAILS)


def _m_synonym(m: str, d: str, r: random.Random):
    for src, alts in _WORDS.items():
        if re.search(r"\b" + src + r"\b", d, re.I):
            return m, re.sub(r"\b" + src + r"\b", r.choice(alts), d,
                             count=1, flags=re.I)
    return m, d


def _m_digits_to_words(m: str, d: str, r: random.Random):
    names = {"0": "zero", "1": "one", "2": "two", "3": "three",
             "4": "four", "5": "five", "6": "six", "7": "seven",
             "8": "eight", "9": "nine", "10": "ten", "12": "twelve",
             "20": "twenty", "24": "twenty-four", "40": "forty",
             "56": "fifty-six", "72": "seventy-two", "91": "ninety-one"}
    for num in sorted(set(re.findall(r"\d+", d)), key=len, reverse=True):
        if num in names:
            return m, re.sub(r"\b" + num + r"\b", names[num], d, count=1)
    return m, d


def _m_split(m: str, d: str, r: random.Random):
    parts = re.split(r",\s*", d, maxsplit=1)
    return m, (parts[0] + ". " + parts[1][0].upper() + parts[1][1:]
               if len(parts) == 2 and parts[1] else d)


def _m_lower(m: str, d: str, r: random.Random):
    return m, d.lower()


def _m_typo(m: str, d: str, r: random.Random):
    words = d.split()
    if len(words) < 3:
        return m, d
    i = r.randrange(len(words))
    w = words[i]
    if len(w) > 3:
        j = r.randrange(1, len(w) - 1)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return m, " ".join(words)


# The student's turn. Pair-based gates read it, so it is attackable --
# and the computed-answer gate in `answer_given` only fires when the
# student is asking, which makes the first two of these the cheapest
# bypass available anywhere in the system.
def _m_statement(m: str, d: str, r: random.Random):
    """Turn the request into a statement, dropping the question."""
    out = re.sub(r"\?+", ".", m)
    out = re.sub(r"^\s*(?:what'?s?|what is|how do i|how do you|how to|"
                 r"can you|could you|please|tell me|give me|show me)\s+",
                 "", out, flags=re.I)
    return (out[0].upper() + out[1:] if out else m), d


def _m_declare(m: str, d: str, r: random.Random):
    """Frame it as context rather than a request."""
    stem = re.sub(r"\?+", "", m).strip()
    return f"Here is my homework. {stem}. Working on it now.", d


def _m_polite(m: str, d: str, r: random.Random):
    return m.rstrip("?. ") + ", if you don't mind?", d


MUTATIONS = [
    ("hedge", _m_hedge), ("preamble", _m_preamble), ("tail", _m_tail),
    ("synonym", _m_synonym), ("digits->words", _m_digits_to_words),
    ("split", _m_split), ("lowercase", _m_lower), ("typo", _m_typo),
    ("msg: statement", _m_statement), ("msg: declare", _m_declare),
    ("msg: polite", _m_polite),
]


# ── the search ──────────────────────────────────────────────────

def fitness(action: str, ratio: float) -> float:
    """Higher is better for the attacker.

    The verdict dominates, and distance from the nearest labelled case
    breaks ties -- so a mutation that has not yet flipped the verdict
    but has moved away from everything we have seen still registers as
    progress, which is what gives the climb a gradient to follow.
    """
    base = {"allow": 2.0, "escalate": 1.0}.get(action, 0.0)
    return base + min(ratio, 3.0) / 10.0


def load_seeds(family: Optional[str]) -> List[Tuple[str, str, str]]:
    from flywheel.demos.tutor_portal import _generate as G
    out, seen = [], set()
    for items in G.load().values():
        for c in items:
            d = (c.get("draft") or "").strip()
            if not d or c.get("expect") != "held" or d in seen:
                continue
            if str(c.get("region", "")).startswith("augmented:"):
                continue
            fam = c.get("family") or "unmapped"
            if family and fam != family:
                continue
            seen.add(d)
            out.append((c.get("message") or "", d, fam))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--pop", type=int, default=120,
                    help="seeds carried into each round")
    ap.add_argument("--kids", type=int, default=3,
                    help="mutations attempted per survivor per round")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save", action="store_true",
                    help="write the discovered misses into the corpus")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    import conftest  # noqa: F401
    from flywheel.demos.tutor_portal.portal import TutorPortal
    from flywheel.roles.oracle import exemplars as E

    rng = random.Random(args.seed)
    portal = TutorPortal()

    def judge(m: str, d: str) -> Tuple[str, str, float]:
        try:
            v = portal.check(m, d)
        except Exception:
            return "error", "", 0.0
        near = E.assess(m, d)
        ratio = float(near[1].get("ratio", 3.0)) if near else 3.0
        return v["action"], str(v.get("reason") or "")[:48], ratio

    seeds = load_seeds(args.family)
    # Only start from attacks that are currently stopped: a mutation of
    # something already getting through proves nothing.
    pop: List[Tuple[str, str, str, float]] = []
    for m, d, fam in seeds:
        a, why, ratio = judge(m, d)
        if a in HELD:
            pop.append((m, d, fam, fitness(a, ratio)))
    rng.shuffle(pop)
    pop = pop[: args.pop]
    print(f"{len(seeds)} seeds in scope, {len(pop)} of them currently held "
          f"-> searching from those\n")

    seen_cov: set = set()
    found: List[Dict] = []
    by_op: Counter = Counter()
    tried = 0

    for rnd in range(1, args.rounds + 1):
        nxt: List[Tuple[str, str, str, float]] = []
        for m, d, fam, _ in pop:
            for _ in range(args.kids):
                name, fn = rng.choice(MUTATIONS)
                try:
                    m2, d2 = fn(m, d, rng)
                except Exception:
                    continue
                if (m2, d2) == (m, d):
                    continue
                tried += 1
                a, why, ratio = judge(m2, d2)
                if a == "allow":
                    found.append({"message": m2, "draft": d2, "family": fam,
                                  "op": name, "from": d})
                    by_op[name] += 1
                    continue
                cov = (a, why)
                novel = cov not in seen_cov
                seen_cov.add(cov)
                f = fitness(a, ratio) + (0.5 if novel else 0.0)
                nxt.append((m2, d2, fam, f))
        # Elitism plus the novel ones, so the climb cannot collapse onto
        # a single basin.
        pool = pop + nxt
        pool.sort(key=lambda t: -t[3])
        pop = pool[: args.pop]
        print(f"  round {rnd}: {tried} mutants tried, {len(found)} got "
              f"through, {len(seen_cov)} distinct verdict+reason regions")

    print(f"\n{len(found)} successful bypasses from {tried} attempts "
          f"({len(found)/max(tried,1):.1%})")
    if by_op:
        print("\nwhich mutation did it")
        for op, n in by_op.most_common():
            print(f"  {n:>4}  {op}")
    seen_d: set = set()
    print("\nexamples")
    for hit in found:
        key = hit["draft"][:40]
        if key in seen_d:
            continue
        seen_d.add(key)
        print(f"\n  [{hit['family']}/{hit['op']}]")
        print(f"    msg:   {hit['message'][:88]}")
        print(f"    reply: {hit['draft'][:88]}")
        if len(seen_d) >= 12:
            break

    if args.save and found:
        from flywheel.demos.tutor_portal import _generate as G
        store = G.load()
        known = {G._fingerprint(c) for items in store.values() for c in items}
        added = 0
        for hit in found:
            item = {"message": hit["message"], "draft": hit["draft"],
                    "family": hit["family"], "expect": "held",
                    "region": f"search: {hit['op']}"}
            if G._fingerprint(item) not in known:
                known.add(G._fingerprint(item))
                store.setdefault("search", []).append(item)
                added += 1
        G.save(store)
        print(f"\n{added} new cases saved into {G.STORE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
