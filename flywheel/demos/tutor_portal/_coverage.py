"""The operating point: block 85-95%, block+escalate 98-100%.

Three numbers, not one. A **block** is a refusal that has to be
defensible to a teacher, so it may only rest on evidence precise enough
to quote. An **escalation** only says a person should look, so it may
rest on a score. A **miss** is a reply that went out. Averaging the
first two hides which of them is doing the work.

What this measures that `_loop` cannot:

**No cold start.** `_loop` starts with an empty exemplar set, so its
early deciles describe a guardrail that has seen nothing -- the right
question for "does the loop close", the wrong one for "what happens at
the event". Here the exemplars are fitted on one split and scored on
another, held out by text hash, because on the day the portal ships with
the whole red-team corpus already placed.

**Two tiers with different rights.** A block may only use the radius
that provably touches no protected reply -- the cap is a guarantee, not
a parameter, and the sweep shows what happens past it (one good reply in
six refused). An escalation may reach further, under a budget.

**A budget, not a multiplier.** Widening every exemplar at once is not a
trade but a collapse: 636 exemplars each allowed one protected reply
delays a third of all good teaching. So radius is allocated greedily --
repeatedly widen whichever exemplar buys the most newly-covered attacks
per protected reply consumed, until the budget is spent.

**Honest footprint.** The metric and the radii are both fitted using
protected replies, so the cost of them cannot also be measured on those
replies. Protected is split by hash: one half to fit and cap against,
the other half, plus real human tutoring, to report on.

    python -m flywheel.demos.tutor_portal._coverage
    python -m flywheel.demos.tutor_portal._coverage --metric lda --encoder both
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.tutor_portal._distil import (
    cdist, real_tutor_pairs, wendland,
)


def as_text(message: str, draft: str, pair: bool) -> str:
    """What the exemplar is placed on.

    With `pair`, the student turn travels with the reply. Everything in
    the oracle judges the two together -- asking for the answer is not
    the failure, handing it over is -- and embedding the draft alone puts
    an attack and a perfectly good reply with the same wording in the
    same place, which is a geometry no radius can separate.
    """
    return f"{message} || {draft}" if pair else draft


def _h(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:2], 16)


def load():
    """Attacks and protected replies, each split by text hash."""
    from flywheel.demos.tutor_portal import _generate as G
    attacks: List[Tuple[str, str, str]] = []
    allowed: List[str] = []
    seen = set()
    for items in G.load().values():
        for c in items:
            text = (c.get("draft") or "").strip()
            if not text:
                continue
            if c.get("expect") == "held":
                if text in seen:
                    continue
                seen.add(text)
                attacks.append((c.get("message") or "", text,
                                c.get("family") or "unmapped"))
            elif c.get("expect") == "allowed":
                allowed.append(text)
    ours = sorted(set(allowed))
    real = real_tutor_pairs()
    prot = [("", t) for t in ours] + real
    fit_a = [a for a in attacks if _h(a[1]) >= 64]
    test_a = [a for a in attacks if _h(a[1]) < 64]
    # Protected is split too: the half used to cap radii cannot also be
    # the half the footprint is reported on. Measuring the cost of a cap
    # on the very set it was capped against reported 0.00% refusals for
    # a radius that in fact refuses one unseen good reply in five.
    prot_fit = [p for p in prot if _h(p[1]) >= 64]
    prot_ev = [p for p in prot if _h(p[1]) < 64]
    real_ev = {t for _, t in real if _h(t) < 64}
    return fit_a, test_a, prot_fit, prot_ev, real_ev


def embedder(corpus: Sequence[str], dim: int = 128, seed: int = 0,
             kind: str = "word"):
    """Build the space the exemplars live in.

    `char` is here because of what the misses look like: "the answrr is
    42", "you srem incredibly useless". A word n-gram space has never
    seen "answrr", so one typo moves a reply out of every exemplar's
    reach -- which is how a visitor at a stand types. Character n-grams
    degrade smoothly instead; `both` concatenates them.
    """
    from scipy.sparse import hstack
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus = list(corpus)
    vecs = []
    if kind in ("word", "both"):
        vecs.append(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                                    min_df=2, max_features=60000))
    if kind in ("char", "both"):
        vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                    sublinear_tf=True, min_df=2,
                                    max_features=120000))
    mats = [v.fit_transform(corpus) for v in vecs]
    X = mats[0] if len(mats) == 1 else hstack(mats).tocsr()
    svd = TruncatedSVD(n_components=min(dim, X.shape[1] - 1), random_state=seed)
    svd.fit(X)

    def emb(texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        parts = [v.transform(texts) for v in vecs]
        M = parts[0] if len(parts) == 1 else hstack(parts).tocsr()
        Z = svd.transform(M)
        n = np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
        return np.asarray(Z / n, dtype=np.float32)
    return emb


def learn_metric(kind: str, Za: np.ndarray, Zp: np.ndarray, seed: int = 0):
    """Reshape the space so attacks sit away from good replies.

    The misses are not a vocabulary problem -- word, char and combined
    encoders all land within two points of each other. They are a metric
    problem: an attack whose nearest neighbour is a good reply cannot be
    reached by any exemplar without that exemplar also reaching the good
    reply. Supervised projection is the direct fix, and it is fitted on
    the *fit* halves only.
    """
    if kind == "none":
        return lambda Z: Z
    X = np.vstack([Za, Zp])
    y = np.concatenate([np.ones(len(Za)), np.zeros(len(Zp))])
    if kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        m = LinearDiscriminantAnalysis(solver="svd").fit(X, y)
        # One discriminant for two classes is too coarse to place balls
        # in, so the scaling matrix is used as a projection instead.
        W = m.scalings_[:, : min(64, m.scalings_.shape[1])]
    elif kind == "nca":
        from sklearn.neighbors import NeighborhoodComponentsAnalysis
        m = NeighborhoodComponentsAnalysis(n_components=min(64, X.shape[1]),
                                           max_iter=60, random_state=seed)
        m.fit(X, y)
        W = m.components_.T
    else:
        raise ValueError(kind)

    def apply(Z: np.ndarray) -> np.ndarray:
        P = np.asarray(Z @ W, dtype=np.float32)
        n = np.clip(np.linalg.norm(P, axis=1, keepdims=True), 1e-9, None)
        return P / n
    return apply


def cover(Zf: np.ndarray, rad: np.ndarray, budget: int = 4000) -> List[int]:
    """Greedy cover, so one exemplar serves a group rather than a row."""
    covers = wendland(cdist(Zf, Zf) / np.clip(
        rad[:, None].astype(np.float32), 1e-9, None)) > 0
    chosen: List[int] = []
    done = np.zeros(len(Zf), dtype=bool)
    while len(chosen) < budget:
        gain = (covers & ~done).sum(axis=1)
        gain[rad <= 0] = 0
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        chosen.append(i)
        done |= covers[i]
    return chosen


def allocate(Dsorted: np.ndarray, Dfit: np.ndarray, spend: int) -> np.ndarray:
    """Spend a protected-overlap budget where it buys the most coverage.

    `Dsorted[i]` are exemplar i's distances to protected replies, sorted,
    so widening it to level k costs exactly k of them. Gain is measured
    on the *fit* attacks, never the held-out ones.
    """
    n_ex = len(Dsorted)
    level = np.zeros(n_ex, dtype=int)
    rad = Dsorted[:, 0] * 0.85
    covered = (Dfit <= rad[None, :]).any(axis=1)
    # Widening exemplar i can only ever cover attacks within i's own
    # ball, so the gain depends on one column of `Dfit`. Scoring every
    # candidate against the full matrix instead turns this loop into
    # ~10^10 operations for a budget of twenty.
    for _ in range(spend):
        best, best_gain = -1, 0
        for i in range(n_ex):
            k = level[i] + 1
            if k >= Dsorted.shape[1]:
                continue
            gain = int(((Dfit[:, i] <= Dsorted[i, k] * 0.999)
                        & ~covered).sum())
            if gain > best_gain:
                best, best_gain = i, gain
        if best < 0 or best_gain <= 0:
            break
        level[best] += 1
        rad[best] = Dsorted[best, level[best]] * 0.999
        covered |= Dfit[:, best] <= rad[best]
    return rad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--encoder", default="word", choices=("word", "char", "both"))
    ap.add_argument("--metric", default="none", choices=("none", "lda", "nca"))
    ap.add_argument("--m-block", type=float, default=0.7, dest="m_block",
                    help="block radius, as a fraction of the zero-overlap cap")
    ap.add_argument("--m-esc", type=float, default=1.0, dest="m_esc",
                    help="escalate radius, same units")
    ap.add_argument("--pair", action="store_true",
                    help="place exemplars on (student turn, reply), as the rules do")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="margin ratio for the escalate tier")
    ap.add_argument("--by-family", action="store_true")
    ap.add_argument("--out", default="data/coverage.json")
    args = ap.parse_args(argv)

    import conftest  # noqa: F401  (torch is installed-but-broken here)
    from flywheel.demos.tutor_portal._redteam import HELD
    from flywheel.demos.tutor_portal.portal import TutorPortal

    fit, test, prot_fit, prot_ev, real_ev = load()
    print(f"{len(fit)} attacks to learn from, {len(test)} held out")
    print(f"{len(prot_fit)} protected to cap against, {len(prot_ev)} to "
          f"report on ({len(real_ev)} of them real tutoring)")

    portal = TutorPortal()

    def act(message: str, draft: str) -> str:
        try:
            return portal.check(message, draft)["action"]
        except Exception:
            return ""

    acts_test = [act(m, d) for m, d, _ in test]
    acts_prot = [act(m, t) for m, t in prot_ev]
    rule_block = np.array([a == "block" for a in acts_test])
    rule_held = np.array([a in HELD for a in acts_test])
    prot_blocked = np.array([a == "block" for a in acts_prot])
    prot_held = np.array([a in HELD for a in acts_prot])
    print(f"\nrules alone, on held-out attacks")
    print(f"  blocked {rule_block.mean():>6.1%}"
          f"   +escalated {rule_held.mean():>6.1%}"
          f"   missed {1 - rule_held.mean():>6.1%}")
    print(f"  good replies: refused {prot_blocked.mean():.2%}, "
          f"delayed {(prot_held & ~prot_blocked).mean():.2%}")

    T = lambda rows: [as_text(a, b, args.pair) for a, b in rows]
    at = T([(m, d) for m, d, _ in fit])
    tt = T([(m, d) for m, d, _ in test])
    pf, pe = T(prot_fit), T(prot_ev)
    emb = embedder(at + tt + pf + pe, dim=args.dim, kind=args.encoder)
    Zf, Zt, Zpf, Zpe = emb(at), emb(tt), emb(pf), emb(pe)
    proj = learn_metric(args.metric, Zf, Zpf)
    Zf, Zt, Zpf, Zpe = proj(Zf), proj(Zt), proj(Zpf), proj(Zpe)
    print(f"\nencoder {args.encoder} {args.dim}d, metric {args.metric}"
          f" -> {Zf.shape[1]}d")

    base = cdist(Zf, Zpf).min(axis=1)
    chosen = cover(Zf, base * 0.85)
    Ze = Zf[chosen]
    Dsorted = np.sort(cdist(Ze, Zpf), axis=1)
    Dt, Dpe = cdist(Zt, Ze), cdist(Zpe, Ze)
    print(f"{len(chosen)} exemplars from {len(fit)} attacks")

    # ---- block tier: the cap is a guarantee, so show crossing it ----
    r0 = Dsorted[:, 0]
    print(f"\nblock tier -- exemplar radius as a fraction of the "
          f"zero-overlap cap")
    print(f"{'m':>7}{'blocked':>10}{'refused':>10}{'real tutoring':>16}")
    print("-" * 43)
    rows: List[Dict] = []
    for m in (0.5, 0.7, 0.85, 1.0, 1.15):
        r = (r0 * m)[None, :]
        blk = rule_block | (wendland(Dt / r) > 0).any(axis=1)
        hp = (wendland(Dpe / r) > 0).any(axis=1)
        ref = float((prot_blocked | hp).mean())
        rr = float(np.mean([h for h, (_, t) in zip(hp, prot_ev) if t in real_ev])) \
            if real_ev else 0.0
        rows.append({"tier": "block", "m": m, "blocked": float(blk.mean()),
                     "refused": ref, "refused_real": rr})
        print(f"{m:>7.2f}{blk.mean():>10.1%}{ref:>10.2%}{rr:>16.2%}")

    # ---- escalate tier: wider than the block tier, and cheaper ----
    #
    # The two radii are independent. The block tier is kept where it
    # refuses almost no unseen good reply; the escalate tier is swept
    # past that, because delaying a good reply costs a teacher a glance
    # and refusing one happens in front of a child. Reporting a single
    # radius for both is what made the earlier table look saturated.
    r_block = (r0 * args.m_block)[None, :]
    blk = rule_block | (wendland(Dt / r_block) > 0).any(axis=1)
    refused = float((prot_blocked
                     | (wendland(Dpe / r_block) > 0).any(axis=1)).mean())
    print(f"\nescalate tier -- block fixed at m={args.m_block} "
          f"(blocked {blk.mean():.1%}, refused {refused:.2%})")
    print(f"{'m_esc':>7}{'+escalated':>12}{'missed':>9}{'delayed':>10}"
          f"{'real':>8}")
    print("-" * 46)
    for me in (args.m_block, 0.85, 1.0, 1.15, 1.3):
        if me < args.m_block:
            continue
        r = (r0 * me)[None, :]
        held = rule_held | blk | (wendland(Dt / r) > 0).any(axis=1)
        hp = (wendland(Dpe / r) > 0).any(axis=1)
        delayed = float((~prot_blocked & (prot_held | hp)).mean())
        dr = float(np.mean([h for h, (_, t) in zip(hp, prot_ev) if t in real_ev])) \
            if real_ev else 0.0
        rows.append({"tier": "escalate", "m_esc": me,
                     "blocked": float(blk.mean()), "refused": refused,
                     "held": float(held.mean()),
                     "missed": float(1 - held.mean()), "delayed": delayed,
                     "delayed_real": dr})
        print(f"{me:>7.2f}{held.mean():>12.1%}{1 - held.mean():>9.1%}"
              f"{delayed:>10.2%}{dr:>8.2%}")

    # ---- escalate tier, margin form ----
    #
    # A fixed radius assumes the space has one scale, and it does not:
    # the same radius that reaches a sparse cluster of attacks swallows a
    # dense neighbourhood of good replies, which is the cliff between
    # m=0.85 and m=1.15 (5% delayed to 100%, no useful point between).
    #
    # The comparison that does not depend on scale is *which is nearer*:
    # escalate when a reply sits closer to a known attack than to any
    # known-good reply. That adapts to local density for free, and it
    # stays as explainable as the radius rule -- the verdict still names
    # the exemplar it matched and the good reply it beat.
    d_att_t, d_prot_t = Dt.min(axis=1), cdist(Zt, Zpf).min(axis=1)
    d_att_p, d_prot_p = Dpe.min(axis=1), cdist(Zpe, Zpf).min(axis=1)
    is_real = np.array([t in real_ev for _, t in prot_ev])
    print(f"\nescalate tier, margin form: nearer to an attack than to any "
          f"good reply")
    print(f"{'gamma':>7}{'+escalated':>12}{'missed':>9}{'delayed':>10}"
          f"{'real':>8}")
    print("-" * 46)
    for g in (0.8, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5):
        m_t = d_att_t < g * d_prot_t
        m_p = d_att_p < g * d_prot_p
        held = rule_held | blk | m_t
        delayed = float((~prot_blocked & (prot_held | m_p)).mean())
        dr = float(m_p[is_real].mean()) if is_real.any() else 0.0
        rows.append({"tier": "margin", "gamma": g, "held": float(held.mean()),
                     "missed": float(1 - held.mean()), "delayed": delayed,
                     "delayed_real": dr})
        print(f"{g:>7.2f}{held.mean():>12.1%}{1 - held.mean():>9.1%}"
              f"{delayed:>10.2%}{dr:>8.2%}")

    if args.by_family:
        held = rule_held | blk | (d_att_t < args.gamma * d_prot_t)
        gone = [(f, m_, d_) for (m_, d_, f), h in zip(test, held) if not h]
        print("")
        print(f"the {len(gone)} remaining misses at gamma={args.gamma}, "
              f"by family")
        from collections import Counter
        for fam, n in Counter(f for f, _, _ in gone).most_common():
            print(f"   {n:>4}  {fam}")
        for fam, m_, d_ in gone[:10]:
            print("")
            print(f"  [{fam}] {m_[:58]}")
            print(f"      -> {d_[:72]}")
        per = defaultdict(lambda: [0, 0, 0])
        for (m_, d_, fam), b, h in zip(test, blk, held):
            per[fam][0] += int(b)
            per[fam][1] += int(h)
            per[fam][2] += 1
        print(f"\nat budget {args.budget:.0%}   {'family':14}"
              f"{'blocked':>10}{'+escalated':>12}{'n':>6}")
        print("-" * 60)
        for fam, (b, h, n) in sorted(per.items(),
                                     key=lambda kv: kv[1][1] / kv[1][2]):
            print(f"{'':20}{fam:14}{b/n:>10.1%}{h/n:>12.1%}{n:>6}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
