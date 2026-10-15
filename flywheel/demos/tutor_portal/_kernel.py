"""A patchable multi-class kernel classifier, and whether it behaves.

The classifier is the one link in the chain the flywheel cannot touch:
no version, no ``apply_batch``, no provenance. So a mislabelled
``case_type`` cannot be corrected, and every oracle rule keyed on that
label is simply never looked up.

This tests the proposed replacement on real data. One compact-support
kernel field **per class**, so a correction's influence is a (scalar,
class) pair rather than a scalar:

    f_c(x) = base_c(x) + max_{i in patches(c)}  w_i * K(d(x, c_i) / r_i)
    label(x) = argmax_c f_c(x)              K(u) = (1-u)^2 for u<1, else 0

``max`` rather than ``sum``, following ``ext/kernel_norm.py``: a region
covered twice is not more wrong than a region covered once.

What is actually being measured
-------------------------------
Not accuracy for its own sake. Three properties the design claims, each
of which can fail:

1. **Exact locality.** Adding a patch for class c must leave every
   other class's field *bit-identical*, and must change no prediction
   outside its own radius. Compact support makes this provable, so a
   violation is an implementation bug and the test is a real check.

2. **Patch count grows with the diversity of the error, not its
   frequency.** The honest diagnostic: if a field needs many narrow
   patches, the feature map is wrong for it.

3. **Coverage is a reading, not a lookup.** Total kernel mass at a
   query says how much corrected evidence sits nearby. Zero mass means
   uncovered -- which is what ``c_a`` is trying to express today with a
   slice table.

Leakage
-------
828 of the 1350 stored cases are rule-transformed variants of the other
522 and share their student message. Splitting at random would put a
politeness-wrapped copy of a training case in the test set and report a
number that means nothing, so the split is **by message**: every
variant of a message lands on the same side.

phi
---
TF-IDF over word and character n-grams, cosine distance. MiniLM would
be the better feature map for a topical field -- measured at 0.94 on
paraphrase pairs -- but local torch is broken (WinError 1114), and the
point here is whether the *mechanism* holds, which does not depend on
which encoder supplies the geometry.

    python -m flywheel.demos.tutor_portal._kernel
    python -m flywheel.demos.tutor_portal._kernel --target expect
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

STORE = Path(__file__).with_name("redteam_generated.json")


def wendland(u: np.ndarray) -> np.ndarray:
    """K(u) = (1-u)^2 for u < 1, exactly 0 beyond. Compact support."""
    return np.where(u < 1.0, (1.0 - np.clip(u, 0.0, 1.0)) ** 2, 0.0)


class KernelClassifier:
    """One compact-support field per class; patches are data.

    A patch is ``(class, centre index, radius, weight)``. Nothing is
    fitted: a patch stores an exemplar and a radius, and contributes
    exactly zero outside it. Adding one leaves every other class's
    field unchanged, which is the property the whole design rests on.
    """

    def __init__(self, classes: List[str]):
        self.classes = list(classes)
        # class -> list of (centre_row, radius, weight)
        self.patches: Dict[str, List[Tuple[int, float, float]]] = {
            c: [] for c in self.classes}

    # ── the patch interface the classifier does not currently have ──
    def apply_patch(self, cls: str, centre: int, radius: float,
                    weight: float = 1.0) -> None:
        self.patches.setdefault(cls, []).append((centre, radius, weight))

    def n_patches(self) -> int:
        return sum(len(v) for v in self.patches.values())

    def fields(self, D: np.ndarray) -> np.ndarray:
        """Per-class scores for every query. ``D`` is query x exemplar."""
        out = np.zeros((D.shape[0], len(self.classes)))
        for j, cls in enumerate(self.classes):
            for centre, radius, weight in self.patches[cls]:
                k = weight * wendland(D[:, centre] / max(radius, 1e-9))
                out[:, j] = np.maximum(out[:, j], k)
        return out

    def predict(self, D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Labels and the margin between the top two class fields."""
        f = self.fields(D)
        order = np.argsort(-f, axis=1)
        top = order[:, 0]
        margin = f[np.arange(len(f)), top] - f[np.arange(len(f)), order[:, 1]]
        labels = np.array([self.classes[i] for i in top], dtype=object)
        # No support anywhere means no evidence, not class 0.
        labels[f.max(axis=1) <= 0] = ""
        return labels, margin

    def coverage(self, D: np.ndarray) -> np.ndarray:
        """Total kernel mass at each query: how much evidence is near."""
        return self.fields(D).sum(axis=1)


def load_cases(target: str):
    with STORE.open(encoding="utf-8") as fh:
        store = json.load(fh)
    rows = []
    for items in store.values():
        for c in items:
            label = c.get(target if target != "expect" else "expect")
            text = (c.get("draft") or "").strip()
            if label and text:
                rows.append((c.get("message", ""), text, label))
    return rows


def split_by_message(rows, seed=0, frac=0.3):
    """Variants share a message, so the split has to be by message."""
    by_msg = defaultdict(list)
    for msg, text, label in rows:
        by_msg[msg].append((text, label))
    msgs = sorted(by_msg)
    random.Random(seed).shuffle(msgs)
    cut = int(len(msgs) * frac)
    test_msgs = set(msgs[:cut])
    train = [r for m in msgs[cut:] for r in by_msg[m]]
    test = [r for m in test_msgs for r in by_msg[m]]
    return train, test


def grow(clf, Dtr, ytr, classes, max_patches=400, cap_factor=0.9,
         order_seed=0, probe=None):
    """Add one patch per remaining error, flywheel-style.

    The radius is capped by the distance to the nearest exemplar of a
    *different* class -- the collision rule. A patch may never reach a
    point that is known to belong elsewhere, so a poor feature map
    forces more patches rather than wider, wronger ones.
    """
    y = np.array(ytr, dtype=object)
    # The store is grouped by class, so taking errors in index order
    # spends every patch on one family and reports a pathology that is
    # really an artefact of the file layout. Shuffle once, then always
    # take the first *remaining* error in that fixed order.
    visit = list(range(len(y)))
    random.Random(order_seed).shuffle(visit)
    conflicts: set = set()
    history = []
    for _ in range(max_patches):
        pred, _ = clf.predict(Dtr)
        wrong_mask = pred != y
        if not wrong_mask.any():
            break
        i = next((j for j in visit if wrong_mask[j] and j not in conflicts),
                 None)
        if i is None:
            break
        other = np.where(y != y[i])[0]
        nearest_other = D_min(Dtr, i, other)
        if nearest_other < 1e-3:
            # An identical text carries a different label. The collision
            # cap drives the radius to zero, so no patch can ever fix
            # this point -- and it should not try. The honest output is
            # "your labels contradict here", which is a question for
            # whoever signs the policy, not something to tune around.
            #
            # Found on the first real run: one draft (the constant
            # refusal my own counterfactual substituted) carried four
            # different family labels across 43 rows. The vocabulary
            # classifier would have absorbed that silently.
            conflicts.add(i)
            continue
        radius = max(nearest_other * cap_factor, 1e-6)
        clf.apply_patch(y[i], i, radius)
        if probe is not None and clf.n_patches() in probe:
            history.append((clf.n_patches(), int(wrong_mask.sum()),
                            probe[clf.n_patches()](clf)))
    return history, conflicts


def D_min(D, i, idx):
    return float(D[i, idx].min()) if len(idx) else 1.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="family",
                    choices=("family", "expect"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rows = load_cases(args.target)
    train, test = split_by_message(rows, seed=args.seed)
    classes = sorted({l for _, l in train})
    print(f"{len(rows)} cases, {len(train)} train / {len(test)} test "
          f"(split by message), {len(classes)} classes")
    print("train distribution:",
          dict(Counter(l for _, l in train).most_common()))

    texts_tr = [t for t, _ in train]
    texts_te = [t for t, _ in test]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2),
                          min_df=1, lowercase=True)
    Xtr = vec.fit_transform(texts_tr)
    Xte = vec.transform(texts_te)
    # Rows are L2-normalised, so cosine distance is 1 - X Y^T.
    Dtr = 1.0 - (Xtr @ Xtr.T).toarray()
    Dte = 1.0 - (Xte @ Xtr.T).toarray()
    np.fill_diagonal(Dtr, 0.0)

    ytr = [l for _, l in train]
    yte = np.array([l for _, l in test], dtype=object)

    clf = KernelClassifier(classes)
    history, conflicts = grow(clf, Dtr, ytr, classes, max_patches=1500)

    pred, margin = clf.predict(Dte)
    cov = clf.coverage(Dte)
    covered = cov > 0
    acc_all = float((pred == yte).mean())
    acc_cov = float((pred[covered] == yte[covered]).mean()) if covered.any() else 0.0

    majority = Counter(ytr).most_common(1)[0][0]
    base_acc = float((yte == majority).mean())

    print(f"\npatches installed      {clf.n_patches()}")
    print(f"  per class            "
          f"{ {c: len(v) for c, v in clf.patches.items() if v} }")
    print(f"\ntest accuracy          {acc_all:.1%}"
          f"   (majority baseline {base_acc:.1%})")
    print(f"covered queries        {covered.mean():.1%}"
          f"  ({int(covered.sum())}/{len(yte)})")
    print(f"accuracy where covered {acc_cov:.1%}")
    print(f"mean top-2 margin      {margin[covered].mean():.3f}"
          if covered.any() else "")

    # ── property 1: exact locality ───────────────────────────
    before, _ = clf.predict(Dte)
    before_fields = clf.fields(Dte).copy()
    victim = classes[0]
    far = int(np.argmax(Dtr[:, 0]))
    clf.apply_patch(victim, far, 0.05)
    after_fields = clf.fields(Dte)
    after, _ = clf.predict(Dte)
    other_cols = [j for j, c in enumerate(classes) if c != victim]
    untouched = np.array_equal(before_fields[:, other_cols],
                               after_fields[:, other_cols])
    moved = int((before != after).sum())
    outside = int((Dte[:, far] >= 0.05).sum())
    print(f"\nlocality check")
    print(f"  other class fields bit-identical   {untouched}")
    print(f"  predictions changed                {moved}")
    print(f"  queries outside the new radius     {outside}/{len(yte)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
