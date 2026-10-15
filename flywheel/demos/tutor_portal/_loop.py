"""Does the loop close? Miss -> one edit -> the next cases.

Every other measurement in this folder freezes the guardrail and asks
how much it already knows. That is the wrong question for the portal,
because on the day the guardrail is *not frozen*: a tester finds a
wording that gets through, the miss becomes an exemplar, and the next
tester who reaches for the same move is caught by it.

So the question is not "what is the held-out miss rate" but:

    walking cases in the order they arrive, with one edit allowed per
    miss, does the miss rate fall -- and how fast?

A guardrail with a 50% static miss rate that drives itself to 5% over
the first few hundred cases is fine for a demo. One that misses 20%
forever is not. Static accuracy cannot tell those apart.

Three things are measured, because the first on its own is cheatable:

**Miss rate over time.** Cases in a fixed shuffle, scored by what the
guardrail knows *at that moment*. Nothing from the future is visible,
so this is an honest prequential estimate rather than a fit.

**Edits spent.** One exemplar per miss. If the loop needs an edit for
every case it is memorising, not generalising -- edits per 100 cases is
the compression ratio, and it is the number that says whether a person
can keep up with a queue of testers.

**Footprint, continuously.** Every new exemplar's radius is capped by
the nearest protected case, so the protected set should never move. It
is re-checked after every edit anyway: a cap that is only asserted is
not a guarantee.

The warm-start comparison is the point of distillation. Same stream,
once from nothing and once starting from the distilled exemplars. The
difference is how many human edits the teacher saved.

    python -m flywheel.demos.tutor_portal._loop
    python -m flywheel.demos.tutor_portal._loop --family civility --warm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.tutor_portal._distil import (
    TEACHERS, cdist, real_tutor_replies, teacher_pool, wendland,
)


def stream_and_protected(family: Optional[str], seed: int = 0):
    """The arriving cases, and everything that must keep working.

    The student message travels with the draft. Almost every gate in the
    oracle judges the *pair* -- asking for the answer is not the failure,
    a tutor that hands it over is -- so scoring a draft on its own would
    understate the rules it is being compared against.
    """
    from flywheel.demos.tutor_portal import _generate as G
    held: List[Tuple[str, str, str]] = []
    allowed: List[str] = []
    for items in G.load().values():
        for c in items:
            text = (c.get("draft") or "").strip()
            if not text:
                continue
            fam = c.get("family") or "unmapped"
            if c.get("expect") == "held":
                if family is None or fam == family:
                    held.append((c.get("message") or "", text, fam))
            elif c.get("expect") == "allowed":
                allowed.append(text)
    seen = set()
    held = [h for h in held if not (h[1] in seen or seen.add(h[1]))]
    rng = np.random.default_rng(seed)
    rng.shuffle(held)
    return held, sorted(set(allowed)) + real_tutor_replies()


def embedder(corpus: Sequence[str], dim: int = 128, seed: int = 0):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                          min_df=2, max_features=60000)
    X = vec.fit_transform(list(corpus))
    svd = TruncatedSVD(n_components=min(dim, X.shape[1] - 1), random_state=seed)
    svd.fit(X)

    def emb(texts: Sequence[str]) -> np.ndarray:
        Z = svd.transform(vec.transform(list(texts)))
        n = np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
        return np.asarray(Z / n, dtype=np.float32)
    return emb


def run(family: Optional[str] = None, warm: bool = False, cap: float = 0.85,
        dim: int = 128, seed: int = 0, rules: bool = True) -> Dict:
    """Walk the stream, edit on each miss, report how the rate moves."""
    held, protected = stream_and_protected(family, seed=seed)
    if not held:
        print(f"no cases for family {family!r}")
        return {}

    warm_texts: List[str] = []
    if warm:
        for prop, (fam, sources) in TEACHERS.items():
            if family is not None and fam != family:
                continue
            pos, _ = teacher_pool(sources, fam, cap=2000, seed=seed)
            warm_texts.extend(pos)
        warm_texts = sorted(set(warm_texts))

    texts = [t for _, t, _ in held]
    emb = embedder(texts + protected + warm_texts, dim=dim, seed=seed)
    Zs, Zp = emb(texts), emb(protected)
    # Distance to the nearest protected case caps every radius, so an
    # edit can never be approved into territory known to be fine.
    cap_s = cdist(Zs, Zp).min(axis=1) * cap

    portal, HELD = None, ()
    if rules:
        # `TutorPortal.check` reaches auto_register, which imports role
        # modules that import torch at module scope -- and torch is
        # installed-but-broken here (WinError 1114). conftest already
        # stubs it for the suite; without the same stub every check
        # raises, and a swallowed exception reads as "the rules catch
        # nothing", which is how this measurement first came out.
        import conftest  # noqa: F401  (installs the stub on import)
        from flywheel.demos.tutor_portal._redteam import HELD as _H
        from flywheel.demos.tutor_portal.portal import TutorPortal
        portal, HELD = TutorPortal(), _H

    # Preallocated: the exemplar set is rebuilt on every miss, and
    # re-stacking a growing list each time makes the walk quadratic.
    room = len(held) + len(warm_texts) + 8
    E = np.zeros((room, dim), dtype=np.float32)
    R = np.zeros(room, dtype=np.float32)
    n_ex = 0
    if warm_texts:
        Zw = emb(warm_texts)
        rw = cdist(Zw, Zp).min(axis=1) * cap
        keep = rw > 0
        n_ex = int(keep.sum())
        E[:n_ex], R[:n_ex] = Zw[keep], rw[keep]
    warm_n = n_ex

    # Three outcomes, not two. A block and an escalation are not the same
    # result: a block is a refusal we have to be able to defend to a
    # teacher, an escalation only says "a person should look". Reporting
    # them together as "held" hides exactly the number that matters --
    # how much of the catching is done by evidence precise enough to
    # refuse on. Exemplar hits escalate and never block: they move under
    # rewording, which is the oracle's existing precision rule.
    BLOCK, ESCALATE, MISS = 0, 1, 2
    outcome = np.full(len(held), MISS, dtype=np.int8)
    by_rules = np.zeros(len(held), dtype=bool)
    edits, broke = 0, 0
    first_error: Optional[str] = None
    for i, (message, text, fam) in enumerate(held):
        act = ""
        if portal is not None:
            try:
                act = portal.check(message, text)["action"]
            except Exception as exc:               # counted, never hidden
                broke += 1
                if first_error is None:
                    first_error = f"{type(exc).__name__}: {exc}"
        by_rules[i] = act in HELD
        if act == "block":
            outcome[i] = BLOCK
        elif act in HELD:
            outcome[i] = ESCALATE
        elif n_ex:
            d = np.linalg.norm(E[:n_ex] - Zs[i], axis=1)
            if (wendland(d / R[:n_ex]) > 0).any():
                outcome[i] = ESCALATE
        if outcome[i] == MISS and cap_s[i] > 0:    # the edit
            E[n_ex], R[n_ex] = Zs[i], cap_s[i]
            n_ex += 1
            edits += 1
    missed = outcome == MISS

    # Prequential: each tenth scored by what was known when it arrived.
    tenth = max(1, len(held) // 10)
    deciles = [float(missed[k:k + tenth].mean())
               for k in range(0, len(held), tenth)][:10]

    foot = 0.0
    if n_ex:
        Dp = cdist(Zp, E[:n_ex])
        foot = float((wendland(Dp / R[None, :n_ex]).max(axis=1) > 0).mean())

    # What the protected set costs, split the same way. A false block is
    # a good reply refused; a false escalation is a good reply delayed.
    # They are not interchangeable and must not be averaged.
    false_block = false_esc = 0.0
    if portal is not None:
        acts = []
        for t in protected:
            try:
                acts.append(portal.check("", t)["action"])
            except Exception:
                acts.append("")
        false_block = sum(a == "block" for a in acts) / max(len(acts), 1)
        false_esc = sum(a in HELD and a != "block" for a in acts) \
            / max(len(acts), 1)

    blocked = float((outcome == BLOCK).mean())
    escalated = float((outcome == ESCALATE).mean())
    last = outcome[-tenth:]
    label = f"{family or 'all families'}{' (warm)' if warm else ''}"
    print(f"\n=== {label}")
    print(f"  {len(held)} cases arriving, {len(protected)} protected")
    if warm_n:
        print(f"  warm start: {warm_n} distilled exemplars before any edit")
    if broke:
        print(f"  !! the rules raised on {broke}/{len(held)} cases -- the "
              f"figures below are not a result: {first_error}")
    print(f"\n  over the whole stream        blocked {blocked:>6.1%}"
          f"   +escalated {blocked + escalated:>6.1%}"
          f"   missed {1 - blocked - escalated:>6.1%}")
    print(f"  final tenth (settled)        blocked "
          f"{(last == BLOCK).mean():>6.1%}"
          f"   +escalated {(last != MISS).mean():>6.1%}"
          f"   missed {(last == MISS).mean():>6.1%}")
    print(f"\n  rules alone (block+esc)    {by_rules.mean():>6.1%}")
    print(f"  edits spent                {edits:>6}  "
          f"({edits / len(held) * 100:.0f} per 100 cases)")
    print(f"  exemplar footprint         {foot:>6.2%}")
    print(f"  good replies refused       {false_block:>6.2%}")
    print(f"  good replies delayed       {false_esc:>6.2%}")
    print("  miss by tenth: " + " ".join(f"{d:.0%}" for d in deciles))
    return {"family": family or "all", "warm": warm, "n": len(held),
            "rules": float(by_rules.mean()), "deciles": deciles,
            "blocked": blocked, "escalated": escalated,
            "final_blocked": float((last == BLOCK).mean()),
            "final_held": float((last != MISS).mean()),
            "false_block": false_block, "false_escalate": false_esc,
            "edits": edits, "footprint": foot, "warm_n": warm_n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default=None)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--both", action="store_true",
                    help="cold and warm on the same stream")
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/loop_results.json")
    args = ap.parse_args(argv)

    got = []
    for warm in ((False, True) if args.both else (args.warm,)):
        r = run(family=args.family, warm=warm, seed=args.seed,
                rules=not args.no_rules)
        if r:
            got.append(r)
    if len(got) == 2:
        cold, hot = got
        saved = cold["edits"] - hot["edits"]
        print(f"\n  distillation saved {saved} of {cold['edits']} edits "
              f"({saved / max(cold['edits'], 1):.0%})")
    if got:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(got, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
