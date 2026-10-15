"""Which latent space should the kernels live in?

The first kernel experiment compared TF-IDF words against TF-IDF
character n-grams, which are two spellings of the same sparse lexical
space, and concluded "the representation is the limit" without having
varied the representation in any way that matters. This varies it.

Seven feature maps, from a bag of words to a learned hidden layer:

    tfidf-word      sparse lexical, unigrams + bigrams
    tfidf-char      sparse lexical, character n-grams
    lsa-128         truncated SVD on tf-idf -- unsupervised dense latent
    nmf-64          non-negative parts-based latent
    randproj-128    Gaussian random projection -- the control that says
                    whether dimensionality alone explains any gain
    lda-9           supervised linear projection (at most C-1 dims)
    mlp-256         **a trained encoder**: the hidden layer of an MLP
                    fitted on the labels, used as phi with the kernels
                    placed on top. This is the deep-kernel arm, and the
                    only one that learns a representation rather than
                    re-weighting the words.

Everything is fitted on the training split only; the supervised ones
(lda, mlp) never see a test label. The split is by student message, so
the rule-transformed variants of a case cannot straddle it.

What the comparison is for
--------------------------
Not a leaderboard. One question: **does a learned latent reduce the
number of patches needed and widen their reach?** Compact support means
a patch can only help where it has support, so the two numbers that
decide whether a feature map is any good for this are

    patches      how many corrections to cover the training errors
    coverage     fraction of unseen queries with any support at all

and only then accuracy *where covered*. A space that needs one patch
per training point has learned nothing; the diagnostic is the patch
count, exactly as the compact-support design predicts.

Reported over several seeds with a spread, because single-split numbers
on 931 points are noise.

    python -m flywheel.demos.tutor_portal._encoders
    python -m flywheel.demos.tutor_portal._encoders --seeds 5
"""

from __future__ import annotations

import argparse
import random
import warnings
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.random_projection import GaussianRandomProjection

from flywheel.demos.tutor_portal._kernel import (
    load_cases, split_by_message, wendland)

warnings.filterwarnings("ignore")


# ── feature maps ─────────────────────────────────────────────

def _l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.clip(n, 1e-9, None)


def build_phi(name: str, texts_tr: List[str], texts_te: List[str],
              y_tr: List[str], seed: int):
    """Return dense, L2-normalised train/test matrices for one encoder."""
    if name == "tfidf-word":
        v = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        A, B = v.fit_transform(texts_tr), v.transform(texts_te)
        return A, B, True                      # keep sparse, cosine direct
    if name == "tfidf-char":
        v = TfidfVectorizer(sublinear_tf=True, analyzer="char_wb",
                            ngram_range=(3, 5))
        A, B = v.fit_transform(texts_tr), v.transform(texts_te)
        return A, B, True

    base = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
    A0 = base.fit_transform(texts_tr)
    B0 = base.transform(texts_te)

    if name == "lsa-128":
        m = TruncatedSVD(n_components=128, random_state=seed)
        return _l2(m.fit_transform(A0)), _l2(m.transform(B0)), False
    if name == "nmf-64":
        m = NMF(n_components=64, init="nndsvd", max_iter=400,
                random_state=seed)
        return _l2(m.fit_transform(A0)), _l2(m.transform(B0)), False
    if name == "randproj-128":
        m = GaussianRandomProjection(n_components=128, random_state=seed)
        return _l2(m.fit_transform(A0)), _l2(m.transform(B0)), False
    if name == "lda-9":
        d = TruncatedSVD(n_components=200, random_state=seed)
        At, Bt = d.fit_transform(A0), d.transform(B0)
        m = LinearDiscriminantAnalysis()
        return _l2(m.fit_transform(At, y_tr)), _l2(m.transform(Bt)), False
    if name == "mlp-256":
        # A trained encoder. The hidden layer is phi; the output layer
        # is thrown away. Fitted on the training labels only.
        d = TruncatedSVD(n_components=200, random_state=seed)
        At, Bt = d.fit_transform(A0), d.transform(B0)
        net = MLPClassifier(hidden_layer_sizes=(256,), max_iter=600,
                            random_state=seed, early_stopping=False)
        net.fit(At, y_tr)
        W, b = net.coefs_[0], net.intercepts_[0]
        hid = lambda Z: np.maximum(0.0, Z @ W + b)     # relu
        return _l2(hid(At)), _l2(hid(Bt)), False
    raise ValueError(name)


def distances(A, B, sparse: bool):
    """Cosine distance matrices: train x train, test x train."""
    if sparse:
        Dtr = 1.0 - (A @ A.T).toarray()
        Dte = 1.0 - (B @ A.T).toarray()
    else:
        Dtr = 1.0 - A @ A.T
        Dte = 1.0 - B @ A.T
    np.fill_diagonal(Dtr, 0.0)
    return np.clip(Dtr, 0.0, 2.0), np.clip(Dte, 0.0, 2.0)


# ── incremental kernel fields ────────────────────────────────

class Fields:
    """Per-class compact-support fields, maintained incrementally.

    Recomputing every patch on every step made the sweep too slow to
    run, which is how the first version ended up being one split of one
    encoder. ``np.maximum`` in place is exact, not an approximation:
    the field is a max over components, so adding one is a single
    elementwise update.
    """

    def __init__(self, classes: List[str], n_tr: int, n_te: int):
        self.classes = classes
        self.idx = {c: i for i, c in enumerate(classes)}
        self.tr = np.zeros((n_tr, len(classes)))
        self.te = np.zeros((n_te, len(classes)))
        self.n = 0
        self.per_class = Counter()

    def add(self, cls: str, Dtr_col, Dte_col, radius: float):
        j = self.idx[cls]
        self.tr[:, j] = np.maximum(self.tr[:, j],
                                   wendland(Dtr_col / radius))
        self.te[:, j] = np.maximum(self.te[:, j],
                                   wendland(Dte_col / radius))
        self.n += 1
        self.per_class[cls] += 1

    @staticmethod
    def _label(F, classes):
        top = F.argmax(axis=1)
        out = np.array([classes[i] for i in top], dtype=object)
        out[F.max(axis=1) <= 0] = ""
        return out

    def labels_tr(self):
        return self._label(self.tr, self.classes)

    def labels_te(self):
        return self._label(self.te, self.classes)


def run_one(Dtr, Dte, y_tr, y_te, classes, seed, cap=0.9, max_patches=2000):
    y = np.array(y_tr, dtype=object)
    F = Fields(classes, Dtr.shape[0], Dte.shape[0])
    visit = list(range(len(y)))
    random.Random(seed).shuffle(visit)
    conflicts = set()

    for _ in range(max_patches):
        pred = F.labels_tr()
        wrong = pred != y
        if not wrong.any():
            break
        i = next((j for j in visit if wrong[j] and j not in conflicts), None)
        if i is None:
            break
        other = np.where(y != y[i])[0]
        nearest = float(Dtr[i, other].min()) if len(other) else 1.0
        if nearest < 1e-3:
            conflicts.add(i)             # contradictory labels, not fixable
            continue
        F.add(y[i], Dtr[:, i], Dte[:, i], max(nearest * cap, 1e-6))

    pred_te = F.labels_te()
    covered = F.te.max(axis=1) > 0
    acc_cov = float((pred_te[covered] == y_te[covered]).mean()) \
        if covered.any() else 0.0
    nn = np.array([y_tr[i] for i in Dte.argmin(axis=1)], dtype=object)
    return {
        "patches": F.n,
        "coverage": float(covered.mean()),
        "acc_covered": acc_cov,
        "acc_all": float((pred_te == y_te).mean()),
        "nn": float((nn == y_te).mean()),
        "conflicts": len(conflicts),
    }


ENCODERS = ["tfidf-word", "tfidf-char", "lsa-128", "nmf-64",
            "randproj-128", "lda-9", "mlp-256"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--target", default="family")
    args = ap.parse_args(argv)

    rows = load_cases(args.target)
    print(f"{len(rows)} cases, target={args.target}, "
          f"{args.seeds} seeds, split by message\n")

    results: Dict[str, List[Dict]] = {e: [] for e in ENCODERS}
    for seed in range(args.seeds):
        train, test = split_by_message(rows, seed=seed)
        texts_tr = [t for t, _ in train]
        texts_te = [t for t, _ in test]
        y_tr = [l for _, l in train]
        y_te = np.array([l for _, l in test], dtype=object)
        classes = sorted(set(y_tr))
        for enc in ENCODERS:
            A, B, sp = build_phi(enc, texts_tr, texts_te, y_tr, seed)
            Dtr, Dte = distances(A, B, sp)
            results[enc].append(
                run_one(Dtr, Dte, y_tr, y_te, classes, seed))
        print(f"  seed {seed} done")

    def ms(vals):
        a = np.array(vals, dtype=float)
        return a.mean(), a.std()

    print(f"\n{'encoder':14}{'patches':>14}{'coverage':>14}"
          f"{'acc|covered':>14}{'1-NN':>10}")
    print("-" * 66)
    for enc in ENCODERS:
        r = results[enc]
        pm, ps = ms([x["patches"] for x in r])
        cm, cs = ms([x["coverage"] for x in r])
        am, asd = ms([x["acc_covered"] for x in r])
        nm, _ = ms([x["nn"] for x in r])
        print(f"{enc:14}{f'{pm:.0f}±{ps:.0f}':>14}"
              f"{f'{cm:.1%}±{cs:.1%}':>14}"
              f"{f'{am:.1%}±{asd:.1%}':>14}{nm:>9.1%}")
    n_train = len(split_by_message(rows, seed=0)[0])
    print("-" * 66)
    print(f"{n_train} training points; fewer patches and wider coverage "
          f"is better.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
