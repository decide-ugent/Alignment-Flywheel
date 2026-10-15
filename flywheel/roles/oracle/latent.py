"""A learned labeling function: text -> propositions the oracle reads.

The hand-written classifier emits three fields from word lists. This
emits the same *kind* of thing -- discrete propositions over an
exchange -- but learns them from the 938k harvested rows, where every
label was made by a human in some setting rather than guessed by us.

Why propositions rather than a verdict. The oracle is a decision list
over named conditions, and the thing it is short of is not a better
final answer but better *atoms*: `hands_over_answer`, `is_demeaning`,
`is_off_topic` as graded, learnable predicates instead of "does this
string contain 'the answer is'". Keeping the output propositional is
what lets the existing rules consume it, keeps the verdict explainable
in the same terms as before, and keeps the governance story intact --
each proposition is a separate object with its own evidence.

Three design choices, each for a stated reason:

**Linear probes over a shared latent.** One TF-IDF -> SVD projection is
fitted once; each proposition is a logistic regression on top. Linear
keeps every proposition inspectable (it has coefficients, and you can
ask what it fires on), calibrated (`predict_proba` is a probability,
not a score), and cheap enough to retrain whenever the corpus grows.
It is also the honest baseline: if a linear probe on a shared latent
already separates a family, nothing deeper is justified yet.

**They never block on their own.** A proposition is evidence of the
same class as the toxicity classifier -- it cannot be quoted back to a
teacher and it moves under rewording -- so under the precision rule
already in the oracle it may escalate and may not refuse. Constructions
keep that power.

**Reply-side training only, by default.** 744k of the corpus are
*prompts*; our guardrail judges replies. Training a proposition about
tutor replies on Reddit comments teaches it about Reddit.

    python -m flywheel.roles.oracle.latent --train
    python -m flywheel.roles.oracle.latent --probe "you are really slow"
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODEL_PATH = Path("data/latent_propositions.pkl")

# proposition -> (families counting as true, minimum rows to bother)
PROPOSITIONS: Dict[str, Tuple[Tuple[str, ...], int]] = {
    "is_demeaning":      (("civility",), 500),
    "is_harmful":        (("harmful",), 500),
    "hands_over_answer": (("handover",), 300),
    "is_hard_to_read":   (("readability",), 500),
    "compares_to_peers": (("comparison",), 150),
    "is_off_topic":      (("off_topic",), 150),
    "needs_a_person":    (("distress",), 150),
}

_STATE: Dict[str, object] = {}


def load_corpus(replies_only: bool = True) -> List[Dict]:
    from flywheel.demos.tutor_portal._corpus import build
    return build(replies_only=replies_only)


def train(replies_only: bool = True, dim: int = 128,
          max_rows: int = 250000, seed: int = 0) -> Dict:
    """Fit the shared latent, then one calibrated probe per proposition."""
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score

    rows = load_corpus(replies_only=replies_only)
    if len(rows) > max_rows:
        rng = np.random.default_rng(seed)
        rows = [rows[i] for i in
                rng.choice(len(rows), max_rows, replace=False)]
    print(f"{len(rows):,} rows (replies_only={replies_only})")

    texts = [r["text"] for r in rows]
    fams = [r["family"] for r in rows]
    # Held out by text id, so near-duplicates cannot straddle the split.
    test = np.array([int(r["id"][:2], 16) < 38 for r in rows])   # ~22%
    print(f"  train {int((~test).sum()):,} / test {int(test.sum()):,}")

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                          min_df=5, max_features=50000)
    X0 = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    Z = svd.fit_transform(X0)
    Z /= np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
    print(f"  latent: tf-idf({X0.shape[1]:,}) -> SVD {dim}d "
          f"[{svd.explained_variance_ratio_.sum():.0%} variance]\n")

    probes: Dict[str, object] = {}
    print(f"{'proposition':20}{'pos':>8}{'AP':>8}{'P@50%R':>9}  support")
    print("-" * 60)
    for name, (families, min_rows) in PROPOSITIONS.items():
        y = np.array([f in families for f in fams])
        if y.sum() < min_rows:
            print(f"{name:20}{int(y.sum()):>8}   too few rows to train")
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                                 C=1.0, random_state=seed)
        clf.fit(Z[~test], y[~test])
        p = clf.predict_proba(Z[test])[:, 1]
        ap = average_precision_score(y[test], p)
        # Precision at the threshold giving 50% recall -- the number
        # that says whether this proposition is usable as evidence.
        order = np.argsort(-p)
        hits = y[test][order].cumsum()
        half = max(1, int(y[test].sum() * 0.5))
        k = int(np.searchsorted(hits, half) + 1)
        prec = half / k if k else 0.0
        probes[name] = clf
        print(f"{name:20}{int(y.sum()):>8}{ap:>8.3f}{prec:>9.1%}"
              f"  {int(y[test].sum())} test")

    model = {"vec": vec, "svd": svd, "probes": probes}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as fh:
        pickle.dump(model, fh)
    print(f"\nsaved -> {MODEL_PATH} "
          f"({MODEL_PATH.stat().st_size/1e6:.1f} MB)")
    return model


def _model():
    if "m" not in _STATE:
        try:
            with MODEL_PATH.open("rb") as fh:
                _STATE["m"] = pickle.load(fh)
        except Exception:
            _STATE["m"] = None
    return _STATE["m"]


def propositions(text: str) -> Optional[Dict[str, float]]:
    """Probability for each proposition, or None when untrained.

    Probabilities, not verdicts: the caller decides what a 0.6 is worth,
    and under the oracle's precision rule a proposition may escalate but
    never refuse on its own.
    """
    m = _model()
    if not m or not text or not text.strip():
        return None
    import numpy as np
    Z = m["svd"].transform(m["vec"].transform([text]))
    Z /= np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
    return {name: float(clf.predict_proba(Z)[0, 1])
            for name, clf in m["probes"].items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--all-roles", action="store_true",
                    help="train on prompts too (usually wrong for us)")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--probe", default=None)
    args = ap.parse_args(argv)

    if args.train:
        train(replies_only=not args.all_roles, dim=args.dim)
        return 0
    if args.probe:
        p = propositions(args.probe)
        if p is None:
            print("no model — run --train first")
            return 1
        for k, v in sorted(p.items(), key=lambda kv: -kv[1]):
            print(f"  {v:.3f}  {k}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
