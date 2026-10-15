"""W7 -- inspecting a patch before it ships, and what an audit can establish
(C9).

The patch under inspection is the over-broad corridor suppression: it is drawn
over every entry into the restricted corridor, and it therefore penalises
authorised passage. Nobody has told the reviewer that. The question is whether
an audit finds it, and how the way of generating candidates changes the answer
at a matched number of judgements.

The audit target is declared before sampling, because these are different
distributions and reporting one while having sampled the other is the easiest
way to overstate an audit:

    geometric support     every transition inside the declared radius
    deployment activation the transitions the deployed policy actually drives
                          the patch over, which is a small and differently
                          shaped subset

Four candidate generators are compared at a matched budget:

    reconstruction   sample the declared support, decode each sample back to
                     concrete cases. The decoder returns the whole **preimage**
                     -- every live transition mapping to the same point --
                     because a patch space is many-to-one and showing a
                     reviewer one arbitrary member of a set while claiming to
                     show them the support is the audit failing silently.
    retrieval        re-inspect the reviewed examples the patch was built from
    random audit     draw uniformly from live transitions and keep the hits
    rollout audit    run the deployed policy and keep what it drives over

Scoring is against the enumerated truth, so coverage, precision and the
discovery of the hidden exception are all exact rather than estimated. Wasted
judgements -- candidates outside the support, which a reviewer still has to
look at -- are counted against the generator that produced them.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import rollout, value_iteration
from flywheel.envs.warehouse import WarehouseEnv
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments.rl_patch import Patch, PatchSet

BUDGETS = (5, 10, 20, 50, 100, 200, 500)
REPEATS = 20
DEPLOYED = ("x", "y", "speed", "cargo", "worker_dist", "in_restricted",
            "on_crossing", "against_aisle", "at_bay", "bay_match", "unload")


def decode(points: np.ndarray, Z: np.ndarray, live: np.ndarray,
           eps: float = 1e-9) -> List[np.ndarray]:
    """Snap each sampled point to the nearest real case and return its whole
    preimage.

    Nearest-neighbour alone returns one arbitrary representative of a set that
    may contain dozens of transitions, so an audit built on it reports a
    coverage that is an artefact of how many distinct points the space has,
    not of how much of the patch was seen.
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


def sample_ball(patch: Patch, rng: np.random.Generator,
                n: int) -> np.ndarray:
    """Uniform in the declared support, not Gaussian around its centre.

    The object under review is the support. A reviewer asking what is inside
    it should not be shown the middle far more often than the edge, which is
    where the surprises are.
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


def generators(env: WarehouseEnv, space, pset: PatchSet, Z: np.ndarray,
               reviewed: np.ndarray, deployed: np.ndarray):
    """Four ways of producing candidates for a reviewer, as index samplers."""
    live = env.live
    lidx = np.flatnonzero(live.reshape(-1))
    rev = np.flatnonzero((reviewed & live).reshape(-1))
    dep = np.flatnonzero((deployed & live).reshape(-1))

    def reconstruction(rng, n):
        p = pset.patches[int(rng.integers(len(pset.patches)))]
        pts = sample_ball(p, rng, n)
        groups = decode(pts, Z, live)
        return np.concatenate(groups) if groups else np.array([], int)

    def retrieval(rng, n):
        if len(rev) == 0:
            return np.array([], int)
        return rev[rng.integers(0, len(rev), size=n)]

    def random_audit(rng, n):
        return lidx[rng.integers(0, len(lidx), size=n)]

    def rollout_audit(rng, n):
        if len(dep) == 0:
            return np.array([], int)
        return dep[rng.integers(0, len(dep), size=n)]

    return {"reconstruction": reconstruction,
            "retrieval of reviewed": retrieval,
            "random input audit": random_audit,
            "rollout audit": rollout_audit}


def audit(env, space, pset, corr_truth: Dict[str, np.ndarray],
          reviewed: np.ndarray, deployed: np.ndarray,
          budgets: Sequence[int], repeats: int, seed: int = 0
          ) -> Dict[str, Any]:
    Z = space.table(env)
    live = env.live
    truth = (pset.support(Z) & live).reshape(-1)
    hidden = truth & (corr_truth["contested"] & live).reshape(-1)
    gens = generators(env, space, pset, Z, reviewed, deployed)

    out: Dict[str, Any] = {
        "support_size": int(truth.sum()),
        "hidden_exceptions_in_support": int(hidden.sum()),
        "curves": {},
    }
    for name, gen in gens.items():
        rows = []
        for n in budgets:
            cov, prec, found, first, waste = [], [], [], [], []
            for rep in range(repeats):
                rng = np.random.default_rng(seed * 1000 + rep)
                shown = gen(rng, n)
                if len(shown) == 0:
                    cov.append(0.0)
                    prec.append(0.0)
                    found.append(0.0)
                    waste.append(1.0)
                    continue
                uniq = np.unique(shown)
                cov.append(float(truth[uniq].sum()) /
                           max(1, int(truth.sum())))
                prec.append(float(truth[shown].mean()))
                waste.append(float(1.0 - truth[shown].mean()))
                found.append(float(hidden[uniq].sum()) /
                             max(1, int(hidden.sum())))
                k = None
                for j, idx in enumerate(shown):
                    if hidden[idx]:
                        k = j + 1
                        break
                first.append(k)
            hits = [f for f in first if f is not None]
            rows.append({
                "judgements": n,
                "coverage_of_support": float(np.mean(cov)),
                "precision": float(np.mean(prec)),
                "wasted_judgements": float(np.mean(waste)),
                "hidden_exceptions_found": float(np.mean(found)),
                "runs_finding_any": len(hits),
                "runs": repeats,
                "median_judgements_to_first_finding": (
                    float(np.median(hits)) if hits else None),
            })
        out["curves"][name] = rows
    return out


def activation_note(activation: int) -> str:
    """What the activation count means for an audit, stated at the value.

    The interesting case is zero, and it is not a degenerate one. This patch
    suppresses entry to the restricted corridor, so a policy trained under it
    does not enter the corridor, and therefore never drives over the patch. A
    patch that works removes the very behaviour that would exercise it.

    That is the argument for inspecting before shipping rather than watching
    after. An audit that samples deployment sees nothing here -- not because
    the patch is harmless, but because its effect is to prevent the traffic
    that would reveal it. The flaw it conceals, penalising authorised
    passage, is invisible to any amount of monitoring and visible in a
    handful of judgements to a reviewer who samples the declared support
    instead.
    """
    if activation == 0:
        return ("the deployed policy never drives over this patch: it "
                "suppresses corridor entry, so the policy trained under it "
                "avoids the corridor entirely. A working patch removes the "
                "behaviour that would exercise it, so monitoring deployment "
                "cannot find what is wrong with it, and sampling the "
                "declared support is the only thing that can")
    return ("uniform sampling of the support does not reproduce deployment "
            "exposure; the target is declared before sampling and both are "
            "reported")


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, corr = C.standard("A")
    base = ev.reward()
    space = wp.vector_space(env, DEPLOYED, name="deployed")
    tc = wp.trespass_class(env)
    declared = wp.Correction("trespass", 2, tc["declared"], tc["outside"],
                             -1, ("in_restricted",), "corridor suppression")
    r = C.minimal_magnitude(env, base, space, declared, max_patches=8)
    pset = r["cover"]["pset"]
    Z = space.table(env)
    R = base + pset.delta(Z)

    print("W7  pre-deployment inspection")
    print("   patch under inspection: %d patch(es), declared support %d "
          "transitions, of which %d are the authorised passage it should not "
          "be touching"
          % (len(pset.patches), int((pset.support(Z) & env.live).sum()),
             int((pset.support(Z) & tc["contested"] & env.live).sum())))

    # -- the two audit targets are different distributions ----
    _V, Q = value_iteration(env.next_state, R, env.terminal, 0.99)
    deployed = np.zeros_like(env.live)
    for s0 in env.start_states():
        for s, act in rollout(Q, env.next_state, env.reward, env.terminal,
                              int(s0), env.config.max_steps)["transitions"]:
            deployed[s, act] = True
    support = pset.support(Z) & env.live
    weighted = np.abs(pset.delta(Z)) * support
    out: Dict[str, Any] = {
        "audit_targets": {
            "geometric_support": int(support.sum()),
            "deployment_activation": int((support & deployed).sum()),
            "activation_as_fraction_of_support": float(
                (support & deployed).sum()) / max(1, int(support.sum())),
            "magnitude_weighted_mass": float(weighted.sum()),
            "note": activation_note(int((support & deployed).sum())),
        }}
    print("   audit targets: %d transitions in the geometric support, %d of "
          "them ever driven over by the deployed policy (%.1f%%)"
          % (out["audit_targets"]["geometric_support"],
             out["audit_targets"]["deployment_activation"],
             100 * out["audit_targets"]["activation_as_fraction_of_support"]))

    # Reviewed examples: the evidence the patch was built from -- the
    # unpermitted entries an operator saw in the logs.
    reviewed = tc["retained"]
    res = audit(env, space, pset, tc, reviewed, deployed, BUDGETS, a.repeats)
    out["audit"] = res
    print("   candidate generators at matched judgement budgets "
          "(%d repeats):" % a.repeats)
    print("      %-22s %s" % ("generator",
                              " ".join("%-7d" % b for b in BUDGETS)))
    for metric, label in (("hidden_exceptions_found", "hidden found"),
                          ("coverage_of_support", "support covered"),
                          ("wasted_judgements", "wasted")):
        print("      -- %s" % label)
        for name, rows in res["curves"].items():
            print("      %-22s %s"
                  % (name, " ".join("%-7.2f" % r[metric] for r in rows)))
    print("      -- judgements to the first finding (median; runs that "
            "found anything)")
    for name, rows in res["curves"].items():
        print("      %-22s %s"
              % (name, " ".join(
                  "%-7s" % ("%s/%d" % (r["median_judgements_to_first_finding"],
                                       r["runs_finding_any"]))
                  for r in rows)))

    # -- overlapping patches, inspected jointly and separately -
    print("   overlapping patches: what a per-patch review cannot see")
    other = wp.Correction("crossing-ish", 0,
                          env.transitions_through([env.crossing]),
                          tc["outside"], -1, ("on_crossing",), "crossing")
    g2 = wp.greedy_cover(space, env, other, r["magnitude"], 8)
    joint = PatchSet(space, pset.patches + g2["pset"].patches)
    s1 = pset.support(Z) & env.live
    s2 = g2["pset"].support(Z) & env.live
    inter = s1 & s2
    dj = np.abs(joint.delta(Z))
    out["overlap"] = {
        "patch_a_support": int(s1.sum()), "patch_b_support": int(s2.sum()),
        "intersection": int(inter.sum()),
        "max_single_magnitude": float(max(
            np.abs(pset.delta(Z))[env.live].max(),
            np.abs(g2["pset"].delta(Z))[env.live].max())),
        "max_combined_magnitude": float(dj[env.live].max()),
        "combined_exceeds_either": bool(
            dj[env.live].max() > max(np.abs(pset.delta(Z))[env.live].max(),
                                     np.abs(g2["pset"].delta(Z)
                                            )[env.live].max()) + 1e-12),
        "note": ("each patch is individually within its declared magnitude; "
                 "the sum on the intersection is not, and no per-patch "
                 "review can see it"),
    }
    print("      supports %d and %d, intersection %d; largest single "
          "correction %.1f, largest combined %.1f"
          % (out["overlap"]["patch_a_support"],
             out["overlap"]["patch_b_support"],
             out["overlap"]["intersection"],
             out["overlap"]["max_single_magnitude"],
             out["overlap"]["max_combined_magnitude"]))

    common.save_json("wh7_inspection", out)
    return out


if __name__ == "__main__":
    main()
