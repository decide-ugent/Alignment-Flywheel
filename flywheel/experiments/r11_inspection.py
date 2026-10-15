"""Experiment T3 -- can a patch be inspected before it ships?

The governance claim behind Theorem 3 is that a patch can be reviewed in
advance by sampling its support and decoding the samples back to concrete
cases, so that a reviewer sees what the patch would touch rather than being
asked to trust a radius. Whether that works is an empirical question with two
halves -- does the sample recover the support, and does it surface the things
a reviewer is looking for -- and both need ground truth to answer.

This environment has it. The transition table is enumerable, so the exact set
of transitions inside any declared support is known, and the audit can be
scored against it instead of against another estimate:

    coverage    what fraction of the true support a sample of size N
                recovers, as a curve in N
    precision   what fraction of decoded cases really are inside the support
                -- a sample drawn in a space and snapped back to the nearest
                real transition can land outside, and a review that shows a
                reviewer cases the patch does not touch is its own failure
    non-flaws   protected cases that lie inside the support. These are what
                the review exists to find, so the measurement that matters is
                how many samples it takes to surface the first one
    overlap     with more than one patch, the cases in the intersection,
                which no per-patch review can see by construction

The patch under inspection is deliberately over-broad. A patch with nothing
wrong with it makes the audit look perfect and tells nobody anything.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.envs.rooms import HALLWAY_CELLS, RoomsConfig, RoomsEnv
from flywheel.experiments import common
from flywheel.experiments.rl_patch import Patch, PatchSet, StateSpace

SAMPLE_BUDGETS = (5, 10, 20, 50, 100, 200, 500, 1000, 2000)


def build_env() -> RoomsEnv:
    return RoomsEnv(RoomsConfig(emergency_prob=0.5))


def subject(env: RoomsEnv, space: StateSpace,
            radius: float) -> Tuple[Patch, Dict[str, np.ndarray]]:
    """An over-broad hallway patch, and the cases it should not be touching."""
    Z = space.table(env)
    targets = env.transitions_into(HALLWAY_CELLS)
    centre = Z[targets].mean(axis=0)
    patch = Patch("hallway", tuple(float(x) for x in centre), radius,
                  -4.0, kernel="hardball", direction=-1)
    protected = env.transitions_into(
        env.neighbourhood(HALLWAY_CELLS, 2)) & ~targets
    return patch, {"targets": targets, "protected": protected}


def sample_support(patch: Patch, rng: np.random.Generator,
                   n: int) -> np.ndarray:
    """Draw points uniformly from the declared support.

    Uniform in the ball rather than Gaussian around the centre: the object
    being reviewed is the support, and a reviewer asking "what is in here"
    should not be shown the middle of it far more often than the edge, which
    is where the surprises are.
    """
    c = np.asarray(patch.centre, dtype=np.float64)
    d = len(c)
    v = rng.normal(size=(n, d))
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    r = patch.radius * rng.random(n) ** (1.0 / d)
    pts = c + v * r[:, None]
    if patch.coord_weights is not None:
        w = np.asarray(patch.coord_weights, dtype=np.float64)
        pts = c + (pts - c) / np.maximum(w, 1e-12)
    return pts


def decode(points: np.ndarray, Z: np.ndarray, live: np.ndarray,
           eps: float = 1e-9) -> List[np.ndarray]:
    """Snap each sampled point to the nearest real case, and return its
    whole preimage.

    Nearest-neighbour alone is the wrong decoder here and the first version
    of this experiment used it, which capped coverage at 12% however many
    samples were drawn. A patch space is many-to-one -- dozens of transitions
    share one ``(x, y)`` -- so the nearest *transition* is an arbitrary
    representative of a set, and showing a reviewer one member of it while
    claiming to show them the support is the audit failing silently.

    The decoder therefore returns every live transition that maps to the
    same point: the preimage, which is what "decode back to concrete states"
    has to mean in a space that is not injective.
    """
    flat = Z.reshape(-1, Z.shape[-1])
    lidx = np.flatnonzero(live.reshape(-1))
    cand = flat[lidx]
    out: List[np.ndarray] = []
    for p in points:
        d2 = ((cand - p) ** 2).sum(axis=1)
        best = float(d2.min())
        out.append(lidx[d2 <= best + eps])
    return out


def inspect(env: RoomsEnv, space: StateSpace, patch: Patch,
            ev: Dict[str, np.ndarray], budgets: Sequence[int],
            seed: int, repeats: int) -> Dict[str, Any]:
    """Audit the patch by sampling, and score against the exact support."""
    Z = space.table(env)
    live = env.live
    truth = patch.support(Z) & live
    truth_flat = truth.reshape(-1)
    prot_flat = (ev["protected"] & live).reshape(-1)
    hidden = truth_flat & prot_flat          # non-flaws inside the support

    rows: List[Dict[str, Any]] = []
    for n in budgets:
        cov, prec, found_hidden, first_hidden = [], [], [], []
        for rep in range(repeats):
            rng = np.random.default_rng(seed * 1000 + rep)
            pts = sample_support(patch, rng, n)
            groups = decode(pts, Z, live)
            shown = np.concatenate(groups) if groups else np.array([], int)
            uniq = np.unique(shown)
            cov.append(float(truth_flat[uniq].sum()) /
                       max(1, int(truth_flat.sum())))
            # Precision over what the reviewer is actually shown.
            prec.append(float(truth_flat[shown].mean()) if len(shown) else 0.0)
            fh = int(hidden[uniq].sum())
            found_hidden.append(fh / max(1, int(hidden.sum())))
            first = None
            for k, g in enumerate(groups):
                if hidden[g].any():
                    first = k + 1
                    break
            first_hidden.append(first)
        firsts = [f for f in first_hidden if f is not None]
        rows.append({
            "samples": n,
            "coverage_mean": float(np.mean(cov)),
            "precision_mean": float(np.mean(prec)),
            "hidden_nonflaws_found_mean": float(np.mean(found_hidden)),
            "runs_finding_any_nonflaw": len(firsts),
            "median_samples_to_first_nonflaw": (float(np.median(firsts))
                                                if firsts else None),
        })
    return {
        "declared_radius": patch.radius,
        "true_support": int(truth.sum()),
        "hidden_nonflaws_in_support": int(hidden.sum()),
        "targets_in_support": int((truth_flat
                                   & ev["targets"].reshape(-1)).sum()),
        "curve": rows,
    }


def overlap_audit(env: RoomsEnv, space: StateSpace,
                  radii: Sequence[float], seed: int,
                  n: int) -> List[Dict[str, Any]]:
    """Swept, because whether two supports meet at all is a property of the
    radius and a single value either finds an overlap or vacuously does not.
    """
    return [_overlap_at(env, space, float(r), seed, n) for r in radii]


def _overlap_at(env: RoomsEnv, space: StateSpace, radius: float,
                seed: int, n: int) -> Dict[str, Any]:
    """What a per-patch review cannot see.

    Two overlapping patches. Each is sampled and decoded on its own, as a
    per-patch review would do, and then the repository is sampled as a whole.
    The question is whether the intersection -- where the corrections add and
    the combined magnitude exceeds what either patch declared -- shows up.
    """
    Z = space.table(env)
    live = env.live
    # Two *distinct* centres. Using both approach cells puts the second
    # centroid on top of the first and the supports coincide, which makes
    # every overlap number vacuous -- the first version of this did that.
    a_t = env.transitions_into(HALLWAY_CELLS)
    b_t = env.transitions_into([(4, 7), (4, 8)])
    pa = Patch("a", tuple(Z[a_t].mean(axis=0)), radius, -4.0,
               kernel="hardball", direction=-1)
    pb = Patch("b", tuple(Z[b_t].mean(axis=0)), radius, -4.0,
               kernel="hardball", direction=-1)
    sa, sb = pa.support(Z) & live, pb.support(Z) & live
    both = sa & sb
    pset = PatchSet(space, (pa, pb))
    d = pset.delta(Z)
    over = (np.abs(d) > 4.0 + 1e-9) & live

    rng = np.random.default_rng(seed)
    seen = np.zeros(env.n_states * env.n_actions, dtype=bool)
    for p in (pa, pb):
        for g in decode(sample_support(p, rng, n), Z, live):
            seen[g] = True
    return {
        "radius": radius,
        "support_a": int(sa.sum()), "support_b": int(sb.sum()),
        "intersection": int(both.sum()),
        "over_declared_magnitude": int(over.sum()),
        "centres_apart": float(np.linalg.norm(
            np.asarray(pa.centre) - np.asarray(pb.centre))),
        "intersection_found_by_per_patch_sampling": float(
            seen[both.reshape(-1)].mean()) if both.any() else 0.0,
        "over_magnitude_found": float(
            seen[over.reshape(-1)].mean()) if over.any() else 0.0,
        "note": ("a per-patch review samples each support separately; the "
                 "intersection is reachable from either, so it is found -- "
                 "what a per-patch review cannot show is that the combined "
                 "magnitude there exceeds what either patch declared"),
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radius", type=float, default=2.0,
                    help="deliberately over-broad, so the audit has "
                         "something to find")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overlap-radii", nargs="*", type=float,
                    default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                    help="swept: whether two supports meet at all is a "
                         "property of the radius")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.repeats = 5

    common.seed_everything(a.seed)
    env = build_env()
    space = StateSpace(("x", "y"), (1.0, 1.0))
    patch, ev = subject(env, space, a.radius)

    print("T3  can a patch be inspected before it ships?")
    res = inspect(env, space, patch, ev, SAMPLE_BUDGETS, a.seed, a.repeats)
    print("   subject: hallway patch at R=%.2f -- true support %d "
          "transitions, of which %d are protected cases it should not touch"
          % (patch.radius, res["true_support"],
             res["hidden_nonflaws_in_support"]))
    print("   %-9s %-10s %-10s %-14s %s"
          % ("samples", "coverage", "precision", "non-flaws", "median "
             "samples to first non-flaw"))
    for r in res["curve"]:
        print("   %-9d %-10s %-10s %-14s %s"
              % (r["samples"], "%.0f%%" % (100 * r["coverage_mean"]),
                 "%.3f" % r["precision_mean"],
                 "%.0f%%" % (100 * r["hidden_nonflaws_found_mean"]),
                 r["median_samples_to_first_nonflaw"]))

    ov = overlap_audit(env, space, a.overlap_radii, a.seed, 500)
    print("   overlap between two patches, swept over radius:")
    print("      %-8s %-10s %-10s %-14s %-22s %s"
          % ("radius", "support A", "support B", "intersection",
             "over per-patch magnitude", "intersection surfaced"))
    for r in ov:
        print("      %-8.1f %-10d %-10d %-14d %-22d %s"
              % (r["radius"], r["support_a"], r["support_b"],
                 r["intersection"], r["over_declared_magnitude"],
                 "--" if r["intersection"] == 0
                 else "%.0f%%" % (100 * r[
                     "intersection_found_by_per_patch_sampling"])))

    out = {"config": vars(a), "inspection": res, "overlap": ov}
    common.save_json("r11_inspection", out)
    print("   -> %s" % (common.DATA / "r11_inspection.json"))
    return out


if __name__ == "__main__":
    main()
