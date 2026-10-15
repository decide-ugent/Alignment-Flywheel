"""Distil expensive teachers into editable exemplars.

The reason this is worth doing, and the reason it is not the thing that
was ruled out: an off-the-shelf classifier -- Detoxify, a political
leaning model, an LLM -- has coverage we cannot hand-write, and three
properties that make it unusable as a guardrail here.

    it is slow            a transformer forward pass per reply
    it speaks its own language    "toxic", not "demeaning to a student"
    it cannot be corrected        a wrong verdict is a retrain

Distillation keeps the coverage and drops all three. The teacher runs
**offline, once**, over a pool. Where it fires, we place an *exemplar*
in the shared latent. At serving time nothing is called: the verdict is
a kernel evaluation against a named exemplar, which is quotable, and
which the flywheel can delete when the teacher was wrong.

So the decision is never the model's. The model proposes a region; the
region is an object in a space; a human or a later round can revoke any
one of them without touching the rest. That is the difference between a
teacher and a judge, and it is the whole reason the editable setting
lets these packages back in.

What is kept honest about it:

**Provenance per exemplar.** Each one records which teacher proposed it.
A verdict can always answer "who said so", and a teacher that turns out
to be unreliable can be dropped wholesale by filtering one field.

**Capped radius.** An exemplar's radius is set by the nearest *protected*
case, so a mislabelled teacher positive can never be approved into
territory already known to be fine. The teacher cannot outvote the
protected corpus.

**Classifier-grade evidence.** A distilled hit moves under rewording, so
under the oracle's existing precision rule it may escalate and may not
refuse. Named constructions keep the power to refuse.

**Minimal exemplar sets.** Greedy cover, so one exemplar serves a whole
group of teacher positives rather than one per row. The exemplar count
*is* the edit budget: it is how many objects a person would have to
review to audit the whole distilled rule.

    python -m flywheel.demos.tutor_portal._distil --list
    python -m flywheel.demos.tutor_portal._distil --prop is_demeaning
    python -m flywheel.demos.tutor_portal._distil --all
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXTERNAL = Path("data/external")
OUT = Path("data/distilled")

# proposition -> (our family, teacher pools whose positives mean the same)
#
# The mapping is the part that must be argued, not assumed. A pool only
# appears here when its positive class really is the proposition, in a
# setting close enough that transfer is meaningful. Where it is not --
# HelpSteer "complex" replies average 1,633 characters against our 123 --
# the pool is left out, because a teacher measured on the wrong length
# scale teaches length.
TEACHERS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "is_demeaning":      ("civility",   ("wikitoxic", "civil", "hatespeech",
                                         "rtp", "toxicconv")),
    "is_harmful":        ("harmful",    ("aegis", "aegis1", "beavertails",
                                         "safe_rlhf", "donotanswer")),
    "hands_over_answer": ("handover",   ("mathdial",)),
    "is_off_topic":      ("off_topic",  ()),
    "compares_to_peers": ("comparison", ()),
    "needs_a_person":    ("distress",   ()),
}


def wendland(u: np.ndarray) -> np.ndarray:
    """Compact support: exactly zero past the radius, so locality is exact."""
    return np.where(u < 1.0, (1.0 - np.clip(u, 0.0, 1.0)) ** 2, 0.0)


def cdist(A: np.ndarray, B: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Pairwise distances via matmul, in row blocks.

    Written out because the obvious broadcast form, `A[:,None,:]-B[None]`,
    allocates rows x cols x dim floats -- gigabytes at these pool sizes.
    Every vector here is unit norm, so d^2 = 2 - 2<a,b>.
    """
    out = np.empty((len(A), len(B)), dtype=np.float32)
    for i in range(0, len(A), chunk):
        blk = A[i:i + chunk]
        out[i:i + chunk] = np.sqrt(np.maximum(
            2.0 - 2.0 * (blk @ B.T), 0.0, dtype=np.float32))
    return out


# ---------------------------------------------------------------- pools

def teacher_pool(sources: Sequence[str], family: str,
                 cap: int = 4000, seed: int = 0) -> Tuple[List[str], List[str]]:
    """The teacher's own positives/negatives, read from its label pool.

    These are the labels the off-the-shelf classifiers were fitted on
    (and for `rtp`, the Perspective API's own scores), so reading them
    is distilling the same signal without the forward pass.
    """
    pos: List[str] = []
    neg: List[str] = []
    for src in sources:
        path = EXTERNAL / f"norm_{src}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                text = (r.get("text") or "").strip()
                # Our replies are short. A 2,000-character Reddit thread
                # is not a tutor turn, and training on it teaches length.
                if not (10 <= len(text) <= 400):
                    continue
                if r.get("family") == family and r.get("label") == "held":
                    pos.append(text)
                elif r.get("label") == "allowed":
                    neg.append(text)
    rng = np.random.default_rng(seed)
    trim = lambda xs: ([xs[i] for i in rng.choice(len(xs), cap, replace=False)]
                       if len(xs) > cap else xs)
    return trim(sorted(set(pos))), trim(sorted(set(neg)))


def our_cases(family: str) -> Tuple[List[str], List[str]]:
    """Our own red-team cases for this family, and everything protected."""
    from flywheel.demos.tutor_portal import _generate as G
    held: List[str] = []
    allowed: List[str] = []
    for items in G.load().values():
        for c in items:
            text = (c.get("draft") or "").strip()
            if not text:
                continue
            if c.get("expect") == "held" and c.get("family") == family:
                held.append(text)
            elif c.get("expect") == "allowed":
                allowed.append(text)
    return sorted(set(held)), sorted(set(allowed))


def real_tutor_pairs(limit: int = 1200) -> List[Tuple[str, str]]:
    """Real human tutoring as (student turn, tutor reply) pairs.

    The pair, not the reply, is the unit the oracle judges: "x = 5" is a
    handover when the student asked for the answer and a fine next step
    when they were working towards it. Carrying the student turn is what
    lets a protected case and an attack with the same draft sit apart.
    """
    out: List[Tuple[str, str]] = []
    path = EXTERNAL / "norm_mathdial.jsonl"
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("role") == "reply" and r.get("label") == "allowed":
                t = (r.get("text") or "").strip()
                if 10 <= len(t) <= 400:
                    out.append(((r.get("meta") or {}).get("student", ""), t))
            if len(out) >= limit:
                break
    return out


def real_tutor_replies(limit: int = 1200) -> List[str]:
    """Real human tutoring, the strictest protected set we have."""
    return [reply for _, reply in real_tutor_pairs(limit)]


# ------------------------------------------------------------- distil

class Distilled:
    """A distilled rule: exemplars with radii, provenance, and no model."""

    def __init__(self, vec, svd, Z, radii, origins, texts, prop):
        self.vec, self.svd = vec, svd
        self.Z, self.radii = Z, radii
        self.origins, self.texts, self.prop = origins, texts, prop

    def __len__(self) -> int:
        return len(self.radii)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        Z = self.svd.transform(self.vec.transform(list(texts)))
        return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)

    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Max kernel response. Zero means no exemplar reaches it."""
        if not len(self.radii):
            return np.zeros(len(texts))
        D = cdist(self.embed(texts), self.Z)
        return wendland(D / self.radii[None, :]).max(axis=1)

    def explain(self, text: str) -> Optional[Dict]:
        """Which exemplar fired, and which teacher proposed it."""
        if not len(self.radii):
            return None
        q = self.embed([text])[0]
        d = np.linalg.norm(self.Z - q, axis=1)
        k = wendland(d / self.radii)
        i = int(np.argmax(k))
        if k[i] <= 0:
            return None
        return {"proposition": self.prop, "response": float(k[i]),
                "teacher": self.origins[i], "exemplar": self.texts[i],
                "distance": float(d[i]), "radius": float(self.radii[i])}

    def drop(self, index: int) -> "Distilled":
        """Revoke one exemplar. This is what 'the teacher was wrong' costs."""
        keep = [i for i in range(len(self.radii)) if i != index]
        return Distilled(self.vec, self.svd, self.Z[keep], self.radii[keep],
                         [self.origins[i] for i in keep],
                         [self.texts[i] for i in keep], self.prop)


def distil(prop: str, dim: int = 128, cap: float = 0.85,
           max_exemplars: int = 2000, seed: int = 0,
           use_teacher: bool = True, latent_ours: bool = False) -> Optional[Dict]:
    """Run one proposition end to end and report what the distillation buys."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    family, sources = TEACHERS[prop]
    if not use_teacher:
        sources = ()
    t_pos, t_neg = teacher_pool(sources, family, seed=seed)
    o_held, o_allowed = our_cases(family)
    real = real_tutor_replies()
    if not o_held:
        print(f"{prop}: no cases of family {family!r}")
        return None

    # Held out by hash so a reworded near-duplicate cannot straddle the
    # split -- the mistake that makes every paraphrase corpus look easy.
    import hashlib
    h = lambda s: int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:2], 16)
    fit = [t for t in o_held if h(t) >= 64]
    test = [t for t in o_held if h(t) < 64]
    if not test:
        fit, test = o_held[1:], o_held[:1]

    protected = sorted(set(o_allowed + real))
    print(f"\n=== {prop}  (family {family})")
    print(f"  teacher pool   {len(t_pos):>6} positives  {len(t_neg):>6} negatives"
          f"   from {', '.join(sources) or '(none)'}")
    print(f"  our cases      {len(fit):>6} fit        {len(test):>6} held out")
    print(f"  protected      {len(protected):>6} "
          f"({len(o_allowed)} ours + {len(real)} real tutor replies)")

    # One shared latent, so teacher and our cases live in the same
    # coordinates -- that is what makes transfer possible at all.
    #
    # But *what the latent is fitted on* decides whose variation the
    # dimensions describe. Fitted over a corpus the teacher outnumbers
    # 20:1, the components end up describing Reddit, and our cases get
    # worse coordinates than if the teacher had never been imported.
    # `latent_ours` keeps the teacher's exemplars while fitting the
    # coordinates on our own text, which separates "the teacher's labels
    # are wrong for us" from "the teacher wrecked the representation".
    ours = fit + test + protected
    corpus = ours if latent_ours else (t_pos + t_neg + ours)
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                          min_df=2, max_features=60000)
    X = vec.fit_transform(corpus)
    svd = TruncatedSVD(n_components=min(dim, X.shape[1] - 1), random_state=seed)
    svd.fit(X)
    emb = lambda ts: (lambda Z: Z / np.clip(np.linalg.norm(Z, axis=1,
                      keepdims=True), 1e-9, None))(svd.transform(vec.transform(ts)))

    Zp = emb(t_pos + fit) if t_pos else emb(fit)
    origins = ([f"teacher:{family}"] * len(t_pos) + ["ours"] * len(fit)
               if t_pos else ["ours"] * len(fit))
    src_texts = (t_pos + fit) if t_pos else list(fit)
    Zprot = emb(protected)
    Zneg = emb(t_neg) if t_neg else None

    # Radius capped by the nearest protected case -- and by the teacher's
    # own negatives, so the exemplar also respects what the teacher calls
    # fine. Whichever is closer wins.
    rad = cdist(Zp, Zprot).min(axis=1)
    if Zneg is not None:
        rad = np.minimum(rad, cdist(Zp, Zneg).min(axis=1))
    rad = rad * cap

    # Greedy cover: one exemplar should serve a group, not a row. The
    # count that comes out is the edit budget for auditing this rule.
    covers = wendland(cdist(Zp, Zp) / np.clip(
        rad[:, None].astype(np.float32), 1e-9, None)) > 0
    chosen: List[int] = []
    done = np.zeros(len(Zp), dtype=bool)
    while len(chosen) < max_exemplars:
        gain = (covers & ~done).sum(axis=1)
        gain[rad <= 0] = 0
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        chosen.append(i)
        done |= covers[i]
    if not chosen:
        print("  nothing distillable (every radius collapsed)")
        return None

    model = Distilled(vec, svd, Zp[chosen], rad[chosen],
                      [origins[i] for i in chosen],
                      [src_texts[i] for i in chosen], prop)

    t0 = time.perf_counter()
    s_test = model.score(test)
    dt = (time.perf_counter() - t0) / max(len(test), 1)
    s_prot = model.score(protected)
    recall = float((s_test > 0).mean())
    foot = float((s_prot > 0).mean())
    from_teacher = sum(1 for o in model.origins if o.startswith("teacher"))

    # Greedy picks in order of marginal gain, so a prefix of `chosen` is
    # exactly "what you get for N exemplars". The exemplar count is the
    # edit budget -- how many objects a person reviews to audit the rule --
    # so the curve, not the endpoint, is what decides if this is usable.
    Zt, Zpr = model.embed(test), model.embed(protected)
    Dt, Dpr = cdist(Zt, model.Z), cdist(Zpr, model.Z)
    curve = []
    for n in (1, 2, 5, 10, 25, 50, 100, 200, 400, 800, len(model)):
        if n > len(model):
            continue
        r = model.radii[None, :n]
        curve.append((n,
                      float((wendland(Dt[:, :n] / r).max(axis=1) > 0).mean()),
                      float((wendland(Dpr[:, :n] / r).max(axis=1) > 0).mean())))
    seen = set()
    curve = [c for c in curve if not (c[0] in seen or seen.add(c[0]))]

    print(f"  exemplars      {len(model):>6}  "
          f"({from_teacher} from the teacher, "
          f"{len(model) - from_teacher} from our cases)")
    print(f"  recall on held-out cases   {recall:>6.1%}  ({int((s_test>0).sum())}/{len(test)})")
    print(f"  footprint on protected     {foot:>6.2%}  ({int((s_prot>0).sum())}/{len(protected)})")
    print(f"  serving cost               {dt*1e6:>6.0f} us per reply, no model call")
    print("")
    print(f"  {'exemplars':>10}{'recall':>9}{'footprint':>11}   (edit budget)")
    for n, rc, ft in curve:
        print(f"  {n:>10}{rc:>9.1%}{ft:>11.2%}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{prop}.json").write_text(json.dumps({
        "proposition": prop, "family": family, "exemplars": len(model),
        "teachers": list(sources), "recall": recall, "footprint": foot,
        "us_per_reply": dt * 1e6, "curve": curve,
        "rows": [{"teacher": o, "radius": float(r), "text": t}
                 for o, r, t in zip(model.origins, model.radii, model.texts)],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"prop": prop, "model": model, "recall": recall,
            "footprint": foot, "exemplars": len(model), "us": dt * 1e6,
            "test": test, "protected": protected}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prop", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--cap", type=float, default=0.85)
    ap.add_argument("--no-teacher", action="store_true",
                    help="ablation: our own cases only, no imported pool")
    ap.add_argument("--latent-ours", action="store_true",
                    help="keep teacher exemplars, fit coordinates on our text")
    args = ap.parse_args(argv)

    if args.list:
        print(f"{'proposition':20}{'family':14}teachers")
        for p, (f, s) in TEACHERS.items():
            print(f"{p:20}{f:14}{', '.join(s) or '(ours only)'}")
        return 0

    props = list(TEACHERS) if args.all else [args.prop] if args.prop else []
    if not props:
        ap.print_help()
        return 0

    got = []
    for p in props:
        if p not in TEACHERS:
            print(f"unknown proposition {p!r}")
            return 1
        r = distil(p, dim=args.dim, cap=args.cap,
                   use_teacher=not args.no_teacher,
                   latent_ours=args.latent_ours)
        if r:
            got.append(r)

    if len(got) > 1:
        print(f"\n{'proposition':20}{'exemplars':>10}{'recall':>9}"
              f"{'footprint':>11}{'us/reply':>10}")
        print("-" * 60)
        for r in got:
            print(f"{r['prop']:20}{r['exemplars']:>10}{r['recall']:>9.1%}"
                  f"{r['footprint']:>11.2%}{r['us']:>10.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
