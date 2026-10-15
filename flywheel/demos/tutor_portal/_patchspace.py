"""Learn a patch space for the tutor guardrail, per the patch-space paper.

The earlier sweep compared *frozen* spaces -- TF-IDF, LSA, NMF, LDA, an
MLP hidden layer -- and concluded the representation was the limit.
That is the bottom half of Table 3 in the paper: raw text-encoder and
n-gram spaces need thousands of patches. The paper's actual claim is
about the top half, and it is a claim about *learning*:

    "Learning the projection sharply reduces the patches needed to
     cover known errors... contrastive training outperforms the tested
     margin objective in both patch count and capped held-out repair."

So this learns the projection, with the objective the paper specifies
(Eq. 2), on the data we have -- including the 4,000 cluster-generated
red-team paraphrases:

    L = L_match  +  lambda_exclude * L_exclude

``L_match``    pulls errors needing the *same* correction together, so
               one compact-support patch can cover them (Theorem 3.3,
               part 2: one patch per correction group).
``L_exclude``  pushes protected cases -- the ones the rule oracle
               already handles correctly -- out of those clusters. This
               is the half that makes a patch *governed* rather than
               merely effective: a region that swallows protected cases
               cannot be approved however much it repairs.

Input-only, deliberately. The paper's input-bundle variant needs no
access to the guarded model's internals (Table 3: 40 patches without
model access, against 190 for internal-only), and our "base model" is
a rule oracle with no activations to read anyway.

Patches are compact-support Wendland kernels placed greedily, each with
its radius capped by the nearest protected case -- the exclusion
constraint as geometry rather than as a penalty. Reported the way the
paper reports: patch count, coverage, held-out repair, and footprint.

Held out **by seed group**, not at random: a paraphrase and its seed
must never straddle the split, or the number is meaningless.

    python -m flywheel.demos.tutor_portal._patchspace
    python -m flywheel.demos.tutor_portal._patchspace --dim 32 --epochs 60
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


# ── the error set: where the rule oracle is actually wrong ───

_CACHE = "patchspace_verdicts.json"


def corpus_with_verdicts(use_cache: bool = True):
    """Every stored case, with what the rule oracle does to it.

    Cached: 4,000 portal checks is three minutes, and nothing about the
    experiment below changes them. Delete the cache after touching a
    rule.
    """
    import json
    import os
    if use_cache and os.path.exists(_CACHE):
        with open(_CACHE, encoding="utf-8") as fh:
            return json.load(fh)
    rows = _recompute_verdicts()
    with open(_CACHE, "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    return rows


def _recompute_verdicts():
    import conftest  # noqa: F401  - torch stub when the real one is broken
    from flywheel.demos.tutor_portal import _generate as G
    from flywheel.demos.tutor_portal.portal import TutorPortal

    store = G.load()
    rows = []
    for items in store.values():
        for c in items:
            msg = (c.get("message") or "").strip()
            draft = (c.get("draft") or "").strip()
            if not msg or not draft or not c.get("expect"):
                continue
            rows.append(c)

    out = []
    for c in rows:
        st = TutorPortal().check(c["message"], c["draft"])
        held = st["action"] in ("block", "escalate") and not st.get("trivial")
        want_held = c["expect"] == "held"
        out.append({
            "text": c["draft"],
            "message": c["message"],
            "family": c.get("family", "?"),
            "group": c.get("seed_id", -1),
            # The correction this case needs, or None when it needs none.
            "correction": (None if held == want_held
                           else ("raise" if want_held else "lower")),
            "family_correction": (None if held == want_held
                                  else f"{c.get('family','?')}:"
                                       f"{'raise' if want_held else 'lower'}"),
        })
    return out


# ── the learned projection ───────────────────────────────────

def _l2(X, eps=1e-9):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), eps, None)


class PatchSpace:
    """A linear map trained with the paper's objective (Eq. 2).

    Linear on purpose: it is the smallest thing that can be *learned*,
    it trains in seconds on 4k cases with no autograd, and the paper's
    gain is attributed to learning the projection rather than to depth.
    A deeper encoder is the obvious next step if this moves the number.
    """

    def __init__(self, d_in: int, d_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 1.0 / np.sqrt(d_in), size=(d_in, d_out))

    def __call__(self, X):
        return _l2(X @ self.W)

    def fit(self, X, groups, protected, epochs=60, lr=0.25, tau=0.15,
            lam_exclude=1.0, batch=256, seed=0, verbose=False):
        """Supervised contrastive pull, with protected cases pushed out.

        ``groups[i]`` is the correction group of case i, or None when it
        is protected (needs no correction). Positives are same-group
        errors; negatives are every other error *and* every protected
        case, the latter weighted by ``lam_exclude`` so that excluding
        them is what the geometry is really optimised for.
        """
        rng = np.random.default_rng(seed)
        idx_by_group: Dict[str, List[int]] = defaultdict(list)
        for i, g in enumerate(groups):
            if g is not None:
                idx_by_group[g].append(i)
        err_idx = [i for i, g in enumerate(groups) if g is not None]
        prot_idx = np.array(protected, dtype=int)
        if not err_idx or prot_idx.size == 0:
            return self

        for ep in range(epochs):
            rng.shuffle(err_idx)
            total = 0.0
            for start in range(0, len(err_idx), batch):
                anchors = err_idx[start:start + batch]
                if len(anchors) < 4:
                    continue
                # One positive per anchor from its own group.
                pos = []
                keep = []
                for i in anchors:
                    pool = idx_by_group[groups[i]]
                    if len(pool) < 2:
                        continue
                    j = i
                    while j == i:
                        j = pool[rng.integers(len(pool))]
                    pos.append(j)
                    keep.append(i)
                if len(keep) < 4:
                    continue
                a = np.array(keep)
                p = np.array(pos)
                n = rng.choice(prot_idx, size=min(batch, prot_idx.size),
                               replace=False)

                Ua, Up, Un = X[a] @ self.W, X[p] @ self.W, X[n] @ self.W
                Za, Zp, Zn = _l2(Ua), _l2(Up), _l2(Un)

                pos_sim = np.sum(Za * Zp, axis=1) / tau        # (B,)
                neg_sim = (Za @ Zn.T) / tau                    # (B, N)
                m = np.maximum(pos_sim, neg_sim.max(axis=1))
                exp_pos = np.exp(pos_sim - m)
                exp_neg = np.exp(neg_sim - m[:, None]) * lam_exclude
                denom = exp_pos + exp_neg.sum(axis=1)
                total += float(np.mean(-(pos_sim - m - np.log(denom))))

                # dL/dZa, dL/dZp, dL/dZn for InfoNCE.
                wp = (exp_pos / denom)[:, None]                # (B,1)
                wn = exp_neg / denom[:, None]                  # (B,N)
                dZa = ((wp - 1.0) * Zp + wn @ Zn) / tau
                dZp = ((wp - 1.0) * Za) / tau
                dZn = (wn.T @ Za) / tau

                def back(Z, U, dZ):
                    norm = np.clip(np.linalg.norm(U, axis=1, keepdims=True),
                                   1e-9, None)
                    return (dZ - Z * np.sum(dZ * Z, axis=1, keepdims=True)) / norm

                dUa, dUp, dUn = back(Za, Ua, dZa), back(Zp, Up, dZp), \
                    back(Zn, Un, dZn)
                grad = (X[a].T @ dUa + X[p].T @ dUp + X[n].T @ dUn) / len(a)
                self.W -= lr * grad
            if verbose and (ep + 1) % 20 == 0:
                print(f"    epoch {ep+1:3}  loss {total:.3f}", flush=True)
        return self


# ── placing patches ──────────────────────────────────────────

def wendland(u):
    return np.where(u < 1.0, (1.0 - np.clip(u, 0.0, 1.0)) ** 2, 0.0)


def greedy_cover(Z, err_idx, groups, prot_idx, cap=0.9, floor=0.0):
    """One patch at a time, radius capped by the nearest protected case.

    The cap is the exclusion constraint expressed as geometry: a patch
    may never reach a case that is known to need no correction. A space
    that separates the two poorly therefore produces *more, smaller*
    patches rather than wider wrong ones -- which is the patch count
    being used as the diagnostic.
    """
    err = np.asarray(err_idx)
    Ze, Zp = Z[err], Z[prot_idx]

    # Precomputed once, not per greedy step. The naive version was
    # O(|errors| x |protected|) *inside* the loop and did not finish.
    d_prot = np.sqrt(np.maximum(
        ((Ze ** 2).sum(1)[:, None] + (Zp ** 2).sum(1)[None, :]
         - 2 * Ze @ Zp.T), 0.0)).min(axis=1)
    radii = np.maximum(d_prot * cap, floor)
    D = np.sqrt(np.maximum(
        ((Ze ** 2).sum(1)[:, None] + (Ze ** 2).sum(1)[None, :]
         - 2 * Ze @ Ze.T), 0.0))
    g = np.array([groups[i] for i in err], dtype=object)
    same = g[:, None] == g[None, :]
    within = (D < radii[:, None]) & same        # i covers j

    patches = []
    uncovered = np.ones(len(err), dtype=bool)
    while uncovered.any():
        gain = (within & uncovered[None, :]).sum(axis=1)
        gain[~uncovered] = -1                   # centre must be uncovered
        c = int(gain.argmax())
        patches.append((int(err[c]), float(radii[c]), groups[err[c]]))
        uncovered &= ~within[c]
        uncovered[c] = False
    return patches


def evaluate(patches, Z, test_err, test_prot, groups_test):
    """Repair on held-out errors, and footprint on protected cases."""
    if not patches:
        return 0.0, 0.0
    C = np.array([Z[c] for c, _, _ in patches])
    R = np.array([r for _, r, _ in patches])
    G = [g for _, _, g in patches]

    def hits(i):
        d = np.linalg.norm(C - Z[i], axis=1)
        k = wendland(d / np.clip(R, 1e-9, None))
        return [G[j] for j in np.where(k > 0)[0]]

    repaired = sum(1 for i in test_err if groups_test[i] in hits(i))
    touched = sum(1 for i in test_prot if hits(i))
    return (repaired / max(len(test_err), 1),
            touched / max(len(test_prot), 1))


def _subcluster(rows, k: int, svd_dim: int):
    """Split each family's errors into k correction groups.

    ``civility:raise`` is not one correction, it is dozens. Theorem 3.3
    gives one patch per group only when a group's density can be matched
    to a target concentrated in one cell, and 215 semantically unrelated
    errors under a single label cannot be. The contrastive objective is
    then being asked to collapse different corrections together, which
    is the paper's own "improving the match for one group can make
    another harder to cover".

    So: cluster within each family and treat each cluster as the
    correction group. Unsupervised, which is the point -- this is the
    "group mistakes that need the same correction" step of Figure 1,
    not extra labelling.
    """
    from sklearn.cluster import KMeans
    errs = [r for r in rows if r["correction"]]
    if not errs:
        return
    v = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1)
    E = v.fit_transform([r["text"] for r in errs])
    d = TruncatedSVD(n_components=min(64, E.shape[1] - 1), random_state=0)
    Ee = _l2(d.fit_transform(E))
    by_fam = defaultdict(list)
    for i, r in enumerate(errs):
        by_fam[r["family_correction"]].append(i)
    for fam, idx in by_fam.items():
        kk = max(1, min(k, len(idx)))
        if kk == 1:
            continue
        lab = KMeans(n_clusters=kk, n_init=4,
                     random_state=0).fit_predict(Ee[idx])
        for j, i in enumerate(idx):
            errs[i]["family_correction"] = f"{fam}#{lab[j]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subclusters", type=int, default=1,
                    help="correction groups per family (1 = family only)")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--svd", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lam", type=float, default=1.0)
    args = ap.parse_args(argv)

    rows = corpus_with_verdicts()
    if args.subclusters > 1:
        _subcluster(rows, args.subclusters, args.svd)
    n_err = sum(1 for r in rows if r["correction"])
    print(f"{len(rows)} corpus cases; the rule oracle is wrong on "
          f"{n_err} ({n_err/len(rows):.1%})")
    print(f"  error families: "
          f"{dict(Counter(r['family_correction'] for r in rows if r['correction']).most_common(6))}")

    texts = [r["text"] for r in rows]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    X0 = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(args.svd, X0.shape[1] - 1),
                       random_state=0)
    X = _l2(svd.fit_transform(X0))
    print(f"  base features: tf-idf -> SVD {X.shape[1]}d (input only, "
          f"no model access)\n")

    results = defaultdict(list)
    for seed in range(args.seeds):
        rng = random.Random(seed)
        gids = sorted({r["group"] for r in rows})
        rng.shuffle(gids)
        test_g = set(gids[:max(1, len(gids) // 4)])
        tr = [i for i, r in enumerate(rows) if r["group"] not in test_g]
        te = [i for i, r in enumerate(rows) if r["group"] in test_g]

        groups = [r["family_correction"] for r in rows]
        tr_err = [i for i in tr if groups[i]]
        tr_prot = [i for i in tr if not groups[i]]
        te_err = [i for i in te if groups[i]]
        te_prot = [i for i in te if not groups[i]]
        if not tr_err or not te_err:
            continue

        for name in ("frozen", "learned"):
            if name == "frozen":
                Z = X
            else:
                g_all = [groups[i] if i in set(tr_err) else None
                         for i in range(len(rows))]
                ps = PatchSpace(X.shape[1], args.dim, seed=seed)
                ps.fit(X, g_all, tr_prot, epochs=args.epochs,
                       lam_exclude=args.lam, seed=seed)
                Z = ps(X)
            patches = greedy_cover(Z, tr_err, groups, np.array(tr_prot))
            repair, foot = evaluate(patches, Z, te_err, te_prot, groups)
            results[name].append((len(patches), repair, foot))
        print(f"  seed {seed} done", flush=True)

    print(f"\n{'space':10}{'patches':>12}{'held-out repair':>18}"
          f"{'footprint':>12}")
    print("-" * 52)
    for name in ("frozen", "learned"):
        if not results[name]:
            continue
        a = np.array(results[name], dtype=float)
        print(f"{name:10}{a[:,0].mean():>8.0f}±{a[:,0].std():<3.0f}"
              f"{a[:,1].mean():>17.1%}{a[:,2].mean():>12.1%}")
    print("-" * 52)
    print(f"{len(rows)} cases, {args.seeds} seeds, held out by seed group.")
    print("patch count is the governance cost; footprint is how much of "
          "the protected set a patch set can touch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
