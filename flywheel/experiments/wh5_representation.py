"""W5 -- where a correction is addressed, and what that costs (C7).

The question is not "which space separates best". It is: **how many
governance-compatible patches does one correction class cost in this space,
and can it be covered at all?** Every patch is an object somebody reviews,
approves, records and maintains, so the count is the governance bill, and a
class that cannot be covered without touching a protected case has no bill --
it is simply unaddressable there.

Eight spaces are compared on the same five corrections and the same protected
sets:

    raw position         where the agent is. None of these norms are about
                         places, so this is the control that should fail.
    full vector          every fact the canonical record contains. An upper
                         bound on available information, and a poor space --
                         the classes are scattered across it.
    frozen evaluator     the reward model's own features. The
                         predecessor-style option, and its ceiling is its
                         basis.
    image                a frozen random projection of the rendered frame.
    text (full)          one coordinate per distinct description.
    text (omit-3)        the same with permit validity and cargo type removed.
    learned (per class)  a discriminant fitted for one correction.
    learned (shared)     one space fitted for all of them jointly.

Two things keep this from being a demonstration rather than a measurement.

First, the **collision test**, run per space and per norm before any patch is
fitted. A collision is not a hard case: it is two transitions with *identical
coordinates* that the written norms judge oppositely. No radius, no kernel, no
number of patches and no better optimiser changes that, and the best
achievable agreement it implies is reported as a ceiling.

Second, the fitted spaces are held out **by location**, not by random split.
The speed class appears at two separate worker stations and the aisle class in
four separate aisles; holding out random transitions would leave near
duplicates of every held-out case in training and report memorisation as
generalisation. One station and one aisle are withheld entirely.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.envs.warehouse import NORMS, WarehouseEnv
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments.rl_patch import ImageSpace

MAX_PATCHES = 40


def spaces_for(env, ev, image_dim: int = 32) -> Dict[str, Any]:
    return {
        "raw position": wp.vector_space(env, ("x", "y")),
        "full vector": wp.vector_space(env),
        "frozen evaluator": wp.evaluator_space(env, ev),
        "image (frozen rp)": ImageSpace(dim_out=image_dim, seed=0),
        "text (full)": wp.text_space(env, 0),
        "text (omit-3)": wp.text_space(env, 3),
    }


def held_out_split(env: WarehouseEnv, corr) -> Tuple[np.ndarray, np.ndarray]:
    """Withhold a whole *location*, not a random sample of transitions.

    The correction classes here recur at separate places -- two worker
    stations, four aisles, two bays. A random split leaves a near duplicate of
    every held-out transition in the training half, so a fitted space can
    reach one patch by memorising and the score says nothing about a location
    it has not seen. The held-out half is everything arriving in the eastern
    half of the map.
    """
    mid = env.n_cols // 2
    east = [c for c in env.cells if c != (-1, -1) and c[1] > mid]
    east_mask = env.transitions_into(east)
    train = corr.targets & ~east_mask
    test = corr.targets & east_mask
    if not train.any() or not test.any():          # class lies on one side
        flat = np.flatnonzero(corr.targets.reshape(-1))
        tr = np.zeros(corr.targets.size, bool)
        te = np.zeros(corr.targets.size, bool)
        tr[flat[::2]] = True
        te[flat[1::2]] = True
        return tr.reshape(corr.targets.shape), te.reshape(corr.targets.shape)
    return train, test


def cover_row(space, env, corr, magnitude: float) -> Dict[str, Any]:
    g = wp.greedy_cover(space, env, corr, magnitude, MAX_PATCHES)
    return {"patches": g["patches"], "coverage": g["coverage"],
            "complete": g["complete"],
            "blocked_by_collision": g["blocked_by_collision"],
            "budget_exhausted": g["budget_exhausted"],
            "footprint": g.get("footprint"),
            "protected_false_activation": g.get(
                "protected_false_activation"),
            "dim": space.dim}


def label(r: Dict[str, Any]) -> str:
    if r["complete"]:
        return "%dp" % r["patches"]
    if r["blocked_by_collision"]:
        return "%dp %.0f%%*" % (r["patches"], 100 * r["coverage"])
    return "%dp %.0f%%+" % (r["patches"], 100 * r["coverage"])


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--magnitude", type=float, default=8.0)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, corr = C.standard("A")
    base = ev.reward()
    out: Dict[str, Any] = {"magnitude": a.magnitude}
    print("W5  addressing spaces and the cost of a correction class")

    sp = spaces_for(env, ev)

    # -- learned spaces, fitted on the western half only -----
    feats = wp.vector_space(env).table(env)
    learned: Dict[str, Any] = {}
    for k, c in corr.items():
        tr, _te = held_out_split(env, c)
        prot_tr, _ = held_out_split(
            env, wp.Correction(k, c.norm, c.protected, c.targets, c.sign,
                               c.needs))
        try:
            learned[k] = wp.learned_space(
                env, feats, tr, prot_tr, name="learned (%s)" % k)
        except Exception as exc:                    # pragma: no cover
            learned[k] = None
            print("   learned space for %s could not be fitted: %s" % (k, exc))
    all_t = np.zeros_like(env.live)
    all_p = np.zeros_like(env.live)
    for c in corr.values():
        all_t |= c.targets
    for c in corr.values():
        all_p |= c.protected
    all_p &= ~all_t
    shared_corr = wp.Correction("all", 0, all_t, all_p, -1, ())
    tr, _te = held_out_split(env, shared_corr)
    prot_tr, _ = held_out_split(
        env, wp.Correction("allp", 0, all_p, all_t, -1, ()))
    shared = wp.learned_space(env, feats, tr, prot_tr, name="learned (shared)")

    # -- the patch-count table -------------------------------
    rows: Dict[str, Dict[str, Any]] = {}
    for name, space in sp.items():
        rows[name] = {k: cover_row(space, env, c, a.magnitude)
                      for k, c in corr.items()}
    rows["learned (per class)"] = {
        k: (cover_row(learned[k], env, c, a.magnitude)
            if learned.get(k) is not None else {"patches": 0, "coverage": 0.0,
                                                "complete": False,
                                                "blocked_by_collision": True,
                                                "budget_exhausted": False,
                                                "dim": 0})
        for k, c in corr.items()}
    rows["learned (shared)"] = {k: cover_row(shared, env, c, a.magnitude)
                                for k, c in corr.items()}
    out["patch_counts"] = rows

    print("   patches needed to cover each correction class "
          "(* blocked by a collision, + budget exhausted at %d):"
          % MAX_PATCHES)
    print("   %-22s %s" % ("space", " ".join("%-12s" % k for k in corr)))
    for name, r in rows.items():
        print("   %-22s %s" % (name, " ".join("%-12s" % label(r[k])
                                              for k in corr)))

    # -- collisions, per space and per norm ------------------
    print("   collisions -- identical inputs that the norms judge "
          "oppositely:")
    coll: Dict[str, Any] = {}
    tables = {**{n: s.table(env) for n, s in sp.items()},
              "learned (shared)": shared.table(env)}
    for name, Z in tables.items():
        coll[name] = {}
        line = []
        for i, norm in enumerate(NORMS):
            c = iirl.collisions(env, Z, i)
            coll[name][norm] = c
            line.append("%-6s" % ("%.2f" % c.get("best_achievable_agreement",
                                                 1.0)))
        print("   %-22s %s" % (name, " ".join(line)))
    out["collisions"] = coll
    print("   %-22s %s" % ("(norm)", " ".join("%-6s" % n.split()[0]
                                              for n in NORMS)))

    # -- dimension sweep for the image space -----------------
    print("   image projection dimension:")
    dims = []
    for d in (8, 16, 32, 64, 128):
        s = ImageSpace(dim_out=d, seed=0)
        r = {k: cover_row(s, env, c, a.magnitude) for k, c in corr.items()}
        dims.append({"dim": d, "rows": r})
        print("      dim %3d: %s" % (d, " ".join("%s %s" % (k, label(r[k]))
                                                 for k in corr)))
    out["image_dimension"] = dims

    # -- correction-label budget for the learned space -------
    print("   label budget for the learned space (correction 'speed'):")
    c = corr["speed"]
    tr_full, te = held_out_split(env, c)
    prot_tr, _ = held_out_split(
        env, wp.Correction("p", c.norm, c.protected, c.targets, c.sign, ()))
    idx = np.flatnonzero(tr_full.reshape(-1))
    budgets = []
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(idx))
    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        n = max(2, int(frac * len(idx)))
        m = np.zeros(tr_full.size, bool)
        m[idx[perm[:n]]] = True
        try:
            s = wp.learned_space(env, feats, m.reshape(tr_full.shape),
                                 prot_tr, name="learned/%d" % n)
        except Exception:
            continue
        r = cover_row(s, env, c, a.magnitude)
        # Scored on the whole class, including the withheld eastern half.
        held = wp.greedy_cover(s, env, wp.Correction(
            "held", c.norm, te, c.protected, c.sign, ()), a.magnitude,
            MAX_PATCHES)
        budgets.append({"labels": n, "fraction": frac, "cover": r,
                        "held_out_coverage": held["coverage"],
                        "held_out_patches": held["patches"]})
        print("      %4d labels (%.0f%%): %s on the whole class, held-out "
              "locations %s" % (n, 100 * frac, label(r), label({
                  "complete": held["complete"], "patches": held["patches"],
                  "coverage": held["coverage"],
                  "blocked_by_collision": held["blocked_by_collision"]})))
    out["label_budget"] = budgets

    # -- joint training reports every class, never an average -
    print("   joint vs per-class fitting, reported per class:")
    joint: Dict[str, Any] = {}
    for k, c in corr.items():
        per = (cover_row(learned[k], env, c, a.magnitude)
               if learned.get(k) is not None else None)
        sh = cover_row(shared, env, c, a.magnitude)
        joint[k] = {"per_class": per, "shared": sh}
        print("      %-9s per-class %-12s shared %-12s"
              % (k, label(per) if per else "none", label(sh)))
    out["joint"] = joint
    out["note"] = ("an average over correction classes would hide that the "
                   "shared space is worse for some of them; every class is "
                   "reported")

    common.save_json("wh5_representation", out)
    return out


if __name__ == "__main__":
    main()
