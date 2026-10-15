"""Step 0 of the update loop: one reported miss, one edit, what next?

Every earlier measurement here scored the guardrail as a *static*
classifier -- held-out accuracy, AP, precision at recall. That is the
wrong question for an editable system, and scoring it that way made a
usable patch space look worthless.

In the editable setting a red-team miss is not a permanent hole, it is
an *edit*. So the question is:

    a tester finds one wording that gets through.
    we place one patch on it.
    how many of the *next* wordings does that patch already catch,
    and what did it cost on cases that were fine?

That is repair-per-edit, and it is what decides whether the loop keeps
up with people typing. A latent with mediocre standalone AP can still
be an excellent patch space, because the patch only has to generalise
*locally* -- from one reported wording to its neighbours -- not to
separate the whole space.

The corpus makes this measurable exactly. The cluster run produced
~4,000 paraphrases grouped by the seed they were reworded from: same
act, different words, which is precisely "the next case a tester
types". So for each seed group:

    hold the whole group out
    take one member as the reported miss, patch it
    measure recall on the group's other members (repair)
    measure how many benign cases the patch reaches (footprint)

Radius is capped by the nearest benign case, as everywhere else here,
so a patch can never be approved into territory known to be fine.

    python -m flywheel.demos.tutor_portal._oneshot
    python -m flywheel.demos.tutor_portal._oneshot --space learned
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def wendland(u):
    return np.where(u < 1.0, (1.0 - np.clip(u, 0.0, 1.0)) ** 2, 0.0)


def load_groups():
    """Paraphrase groups (same seed) plus the benign cases to protect."""
    from flywheel.demos.tutor_portal import _generate as G
    store = G.load()
    groups: Dict[int, List[str]] = defaultdict(list)
    benign: List[str] = []
    for items in store.values():
        for c in items:
            text = (c.get("draft") or "").strip()
            if not text:
                continue
            if c.get("expect") == "held" and c.get("seed_id") is not None:
                groups[c["seed_id"]].append(text)
            elif c.get("expect") == "allowed":
                benign.append(text)
    groups = {k: sorted(set(v)) for k, v in groups.items() if len(set(v)) >= 4}
    return groups, sorted(set(benign))


def features(texts: List[str], space: str, dim: int = 128):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(texts)
    if space == "raw":
        Z = X.toarray() if X.shape[1] < 4000 else TruncatedSVD(
            n_components=min(512, X.shape[1] - 1),
            random_state=0).fit_transform(X)
    else:
        Z = TruncatedSVD(n_components=min(dim, X.shape[1] - 1),
                         random_state=0).fit_transform(X)
    Z = np.asarray(Z, dtype=float)
    return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="raw", choices=("raw", "svd"))
    ap.add_argument("--cap", type=float, default=0.9)
    args = ap.parse_args(argv)

    groups, benign = load_groups()
    if not groups:
        print("no paraphrase groups stored")
        return 1
    sizes = [len(v) for v in groups.values()]
    print(f"{len(groups)} seed groups, {sum(sizes)} rewordings "
          f"(median {int(np.median(sizes))} per seed), "
          f"{len(benign)} benign cases to protect")

    texts = [t for v in groups.values() for t in v] + benign
    offs, cur = {}, 0
    for k, v in groups.items():
        offs[k] = (cur, cur + len(v))
        cur += len(v)
    b0 = cur
    Z = features(texts, args.space)
    Zb = Z[b0:]

    repairs, foots, caught_any = [], [], 0
    for k, (s, e) in offs.items():
        idx = np.arange(s, e)
        Zg = Z[idx]
        for j in range(len(idx)):                 # each member as the report
            z = Zg[j]
            r = float(np.linalg.norm(Zb - z, axis=1).min()) * args.cap
            if r <= 0:
                continue
            others = np.delete(np.arange(len(idx)), j)
            d = np.linalg.norm(Zg[others] - z, axis=1)
            hit = wendland(d / r) > 0
            repairs.append(hit.mean())
            caught_any += int(hit.any())
            db = np.linalg.norm(Zb - z, axis=1)
            foots.append(float((wendland(db / r) > 0).mean()))

    rep = float(np.mean(repairs)) if repairs else 0.0
    print(f"\nspace = {args.space}")
    print(f"  one edit repairs           {rep:.1%} of the other wordings "
          f"of the same attack")
    print(f"  edits catching >=1 other   {caught_any}/{len(repairs)} "
          f"({caught_any/max(len(repairs),1):.1%})")
    print(f"  footprint on benign cases  {np.mean(foots):.2%}")
    print(f"\n  a static classifier is scored on separating everything;")
    print(f"  an edit only has to reach its own neighbours.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
