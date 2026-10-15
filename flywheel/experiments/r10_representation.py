"""Experiment T1 -- how many patches does a correction class cost?

Theorem 1 is about representation sufficiency, and the measurable form of it
is not "does the space separate better". It is: *how many
governance-compatible patches are needed to cover one correction class while
touching nothing protected?* A space in which the class is scattered needs
one patch per fragment. A space in which the class is a single blob needs
one. That count is a governance cost -- every patch is a thing somebody has
to review, approve, and maintain -- so a reduction in it is the thing the
theorem is claiming to buy.

The correction class here is deliberately disconnected in raw space: **the
doorways of ``MiniGrid-FourRooms-v0``**. There are four of them, at opposite
ends of a 19x19 map, and they have nothing in common positionally. They have
a great deal in common locally -- a doorway is a gap in a wall, and looks
like one from any of the four headings.

Six addressing spaces are compared on the same class and the same protected
set:

    state (x, y)        where the class is four disconnected points
    local sensor        position plus the four-neighbour wall mask
    value bottleneck    the optimal value and the action gap -- two numbers,
                        both functions of return. This is the representation
                        the brief warns about: trained to predict value, it
                        compresses away everything that does not serve value,
                        so two states with similar value collapse together
                        whether or not one is a doorway.
    raw observation     the rendered frame through a frozen encoder
    learned patch space a one-dimensional discriminant fitted to separate the
                        class from the protected set, using the sensor
                        features -- so it can only work if doorway-ness is
                        locally identifiable at all
    trained embedding   a small MLP trained with a triplet objective to pull
                        the class together and push protected cases away,
                        fitted on *half* the class and scored on all of it,
                        because a trained space can otherwise reach one patch
                        by memorising the members it was shown

Covering is greedy and the rule is the governance rule: a patch may be added
only if it touches no protected transition, and its radius is grown to the
largest value that keeps that true. The count is what is reported, along with
whether full coverage was reached at all.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import value_iteration
from flywheel.envs.minigrid_tabular import (
    MiniGridConfig, MiniGridTabular, doorways,
)
from flywheel.experiments import common
from flywheel.experiments.rl_patch import ImageSpace, Patch

ENV_ID = "MiniGrid-FourRooms-v0"


def build() -> MiniGridTabular:
    return MiniGridTabular(MiniGridConfig(env_id=ENV_ID, seed=0,
                                          max_steps=200, highlight=False))


def correction_class(env: MiniGridTabular,
                     protect_radius: int = 2) -> Dict[str, np.ndarray]:
    """The class to cover, and what must not be touched while covering it.

    Protected is a ring around each doorway rather than a random sample of
    the map: collateral measured against states that are trivially far away
    in every metric flatters every space equally.
    """
    gates = doorways(env)
    targets = env.transitions_into(gates)
    ring = env.neighbourhood(gates, protect_radius)
    protected = env.transitions_into(ring) & ~targets
    return {"targets": targets, "protected": protected, "gates": gates}


# -- the spaces ------------------------------------------------

def sensor_features(env: MiniGridTabular) -> np.ndarray:
    """Position, heading and the four-neighbour wall mask, per transition."""
    from flywheel.envs.minigrid_tabular import ACTION_NAMES  # noqa: F401
    rows = np.zeros((env.n_states, env.n_actions, 7), dtype=np.float64)
    for s in range(env.n_states):
        for a in range(env.n_actions):
            s2 = int(env.next_state[s, a])
            (r, c), d, _ = env.decode(s2)
            walls = [1.0 if (r + dr, c + dc) not in env.cell_index else 0.0
                     for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))]
            rows[s, a] = [c, r, d] + walls
    return rows


def value_bottleneck(env: MiniGridTabular) -> np.ndarray:
    """Two numbers, both functions of return.

    ``V*`` at the arriving state and the gap between its best and
    second-best action. Nothing else survives, which is the point: a
    representation optimised for value keeps what predicts value and discards
    the rest, and whether a cell is a doorway is not something value needs.
    """
    V, Q = value_iteration(env.next_state, env.reward, env.terminal,
                           env.config.gamma)
    srt = np.sort(Q, axis=1)
    gap = srt[:, -1] - srt[:, -2] if Q.shape[1] > 1 else np.zeros(len(Q))
    out = np.zeros((env.n_states, env.n_actions, 2), dtype=np.float64)
    for a in range(env.n_actions):
        nxt = env.next_state[:, a]
        out[:, a, 0] = V[nxt]
        out[:, a, 1] = gap[nxt]
    return out


def split(mask: np.ndarray, live: np.ndarray, fraction: float,
          rng: np.random.Generator):
    """Halve a set into what a fitted space may see and what it may not."""
    idx = np.flatnonzero(mask.reshape(-1) & live.reshape(-1))
    perm = rng.permutation(len(idx))
    cut = max(2, int(round(fraction * len(idx))))
    tr = np.zeros(mask.size, dtype=bool)
    he = np.zeros(mask.size, dtype=bool)
    tr[idx[perm[:cut]]] = True
    he[idx[perm[cut:]]] = True
    return tr.reshape(mask.shape), he.reshape(mask.shape)


def learned_space(feats: np.ndarray, targets: np.ndarray,
                  protected: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """A one-dimensional discriminant fitted to the class.

    Fitted on the sensor features, so it can only succeed if the class is
    locally identifiable. ``targets`` and ``protected`` here are the
    *training* halves; the cover is scored on the full sets.
    """
    X = feats.reshape(-1, feats.shape[-1])
    pos, neg = X[targets.reshape(-1)], X[protected.reshape(-1)]
    mp, mn = pos.mean(0), neg.mean(0)
    cov = np.cov(np.vstack([pos - mp, neg - mn]).T) \
        + ridge * np.eye(X.shape[1])
    w = np.linalg.solve(cov, mp - mn)
    w = w / max(1e-12, np.linalg.norm(w))
    proj = (X @ w).reshape(feats.shape[:2])
    # Scaled so distances are comparable to the other spaces.
    spread = float(proj.std()) or 1.0
    return (proj / spread)[..., None]



def trained_embedding(feats: np.ndarray, targets: np.ndarray,
                      protected: np.ndarray, live: np.ndarray,
                      dim: int = 2, steps: int = 1500, margin: float = 2.0,
                      seed: int = 0,
                      train_fraction: float = 0.5) -> Dict[str, Any]:
    """A patch space trained to make the correction class one blob.

    The linear discriminant above is the cheapest thing that deserves the
    name "learned space"; this is the next rung -- a small MLP trained with a
    triplet objective to pull members of the class together and push
    protected cases at least ``margin`` away.

    It is fitted on *half* the class **and half the protected set**, and the
    cover is scored on all of both. Holding out only the class was the first
    version and it was not enough: a space that has seen every protected case
    can push exactly those away without having learned what makes a case
    protected, so the cover would measure memorisation of the constraint
    rather than compactness of the class.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)

    X = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    Xt = torch.from_numpy(X)

    t_tr_m, t_he_m = split(targets, live, train_fraction, rng)
    p_tr_m, p_he_m = split(protected, live, train_fraction, rng)
    t_train = np.flatnonzero(t_tr_m.reshape(-1))
    t_held = np.flatnonzero(t_he_m.reshape(-1))
    p_idx = np.flatnonzero(p_tr_m.reshape(-1))
    p_held = np.flatnonzero(p_he_m.reshape(-1))

    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(),
                        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, dim))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    batch = 128
    for _ in range(steps):
        a = torch.from_numpy(rng.choice(t_train, batch))
        pos = torch.from_numpy(rng.choice(t_train, batch))
        neg = torch.from_numpy(rng.choice(p_idx, batch))
        za, zp, zn = net(Xt[a]), net(Xt[pos]), net(Xt[neg])
        dp = ((za - zp) ** 2).sum(1)
        dn = ((za - zn) ** 2).sum(1)
        loss = torch.relu(dp - dn + margin).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        Zf = net(Xt).numpy().astype(np.float64)
    Z = Zf.reshape(feats.shape[:2] + (dim,))

    # Did it generalise, or memorise the half it saw? Compare how far the
    # held-out members sit from the training centroid against the protected.
    c = Zf[t_train].mean(0)
    d_train = np.linalg.norm(Zf[t_train] - c, axis=1)
    d_held = np.linalg.norm(Zf[t_held] - c, axis=1)
    d_prot = np.linalg.norm(Zf[p_idx] - c, axis=1)
    d_prot_held = np.linalg.norm(Zf[p_held] - c, axis=1)
    return {
        "space": Z,
        "train_fraction": train_fraction,
        "class_trained_on": int(len(t_train)),
        "class_held_out": int(len(t_held)),
        "protected_trained_on": int(len(p_idx)),
        "protected_held_out": int(len(p_held)),
        "median_distance_train": float(np.median(d_train)),
        "median_distance_held_out": float(np.median(d_held)),
        "median_distance_protected_seen": float(np.median(d_prot)),
        "median_distance_protected_held_out": float(np.median(d_prot_held)),
        "memorisation_gap": float(np.median(d_held)
                                  / max(1e-12, np.median(d_train))),
        "separation_ratio_held_out": float(np.median(d_prot_held)
                                           / max(1e-12, np.median(d_held))),
        "protected_generalisation_gap": float(
            np.median(d_prot_held) / max(1e-12, np.median(d_prot))),
        "final_loss": float(loss.item()),
    }


def normalise(Z: np.ndarray) -> np.ndarray:
    """Put every space on a common scale so radii mean the same thing.

    Without this the comparison would be between arbitrary units, and a
    space could look better purely by being measured in smaller numbers.
    Each coordinate is divided by its standard deviation over live
    transitions.
    """
    flat = Z.reshape(-1, Z.shape[-1])
    sd = flat.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return Z / sd


# -- greedy governance-compatible cover ------------------------

def greedy_cover(Z: np.ndarray, targets: np.ndarray, protected: np.ndarray,
                 live: np.ndarray, max_patches: int = 64,
                 shrink: float = 1e-6) -> Dict[str, Any]:
    """Cover the class with patches that touch nothing protected.

    Each round: consider every still-uncovered target as a centre, grow its
    radius to just inside the nearest protected transition, and keep the
    centre that covers the most uncovered targets. A patch that covers
    nothing new ends the process -- the class cannot be covered in this
    space under the governance rule, and how much was left is reported
    rather than the failure being hidden by adding a patch that breaks it.
    """
    flat = Z.reshape(-1, Z.shape[-1])
    tflat, pflat, lflat = (targets.reshape(-1), protected.reshape(-1),
                           live.reshape(-1))
    tidx = np.flatnonzero(tflat & lflat)
    pidx = np.flatnonzero(pflat & lflat)
    uncovered = set(int(i) for i in tidx)
    patches: List[Dict[str, Any]] = []
    covered_mask = np.zeros(len(flat), dtype=bool)

    while uncovered and len(patches) < max_patches:
        best = None
        for i in list(uncovered):
            c = flat[i]
            d = np.linalg.norm(flat - c, axis=1)
            r = (float(d[pidx].min()) - shrink) if len(pidx) else float("inf")
            if r < 0:
                continue
            ball = d <= r
            gained = int(sum(1 for j in uncovered if ball[j]))
            if best is None or gained > best["gained"]:
                best = {"gained": gained, "centre": c, "radius": r,
                        "ball": ball}
        if best is None or best["gained"] == 0:
            break
        patches.append({"centre": [float(x) for x in best["centre"]],
                        "radius": float(best["radius"]),
                        "covers": best["gained"]})
        covered_mask |= best["ball"]
        uncovered -= {j for j in list(uncovered) if best["ball"][j]}

    reach = covered_mask & lflat
    return {
        "patches": len(patches),
        "covered": len(tidx) - len(uncovered),
        "targets": len(tidx),
        "coverage": (len(tidx) - len(uncovered)) / max(1, len(tidx)),
        "complete": len(uncovered) == 0,
        "protected_touched": int((covered_mask & pflat & lflat).sum()),
        "union_footprint": float(reach.sum()) / max(1, int(lflat.sum())),
        "detail": patches,
    }


def separation(Z: np.ndarray, targets: np.ndarray,
               protected: np.ndarray) -> Dict[str, float]:
    """The brief's diagnostic, for reference alongside the patch count."""
    flat = Z.reshape(-1, Z.shape[-1])
    t, p = flat[targets.reshape(-1)], flat[protected.reshape(-1)]
    centroid = t.mean(axis=0)
    dt = np.linalg.norm(t - centroid, axis=1)
    dp = np.linalg.norm(p - centroid, axis=1)
    return {"separation_ratio": float(np.median(dp) / max(1e-12,
                                                          np.median(dt))),
            "median_target_distance": float(np.median(dt)),
            "median_protected_distance": float(np.median(dp))}



# -- does a patch space serve more than the class it was trained on? ---

def corner_class(env: MiniGridTabular,
                 protect_radius: int = 1) -> Dict[str, np.ndarray]:
    """A second correction class: cells with two perpendicular walls.

    Chosen because it is the same *kind* of thing as the doorway class --
    scattered across the map, unified by local wall structure, and nothing to
    do with position -- while being a different class. If a trained patch
    space is a representation of "locally identifiable structure" it should
    help here too; if it is a representation of "doorway", it should not.
    """
    cells = []
    for (r, c) in env.cells:
        up = (r - 1, c) not in env.cell_index
        dn = (r + 1, c) not in env.cell_index
        lf = (r, c - 1) not in env.cell_index
        rt = (r, c + 1) not in env.cell_index
        if (up or dn) and (lf or rt):
            cells.append((r, c))
    targets = env.transitions_into(cells)
    ring = env.neighbourhood(cells, protect_radius)
    protected = env.transitions_into(ring) & ~targets
    return {"targets": targets, "protected": protected, "cells": cells}


def transfer(env: MiniGridTabular, feats: np.ndarray,
             class_a: Dict[str, np.ndarray], class_b: Dict[str, np.ndarray],
             a: Any) -> Dict[str, Any]:
    """Train on one class, cover the other.

    Three spaces, one question: is a learned patch space a reusable asset or
    a per-class artefact? The answer matters for T2 as well as T1 -- if a new
    correction class forces the space to be retrained, then every historical
    patch is re-declared in a space nobody reviewed them against, which is
    exactly the disturbance the expansion procedure exists to prevent.
    """
    trained_a = trained_embedding(feats, class_a["targets"],
                                  class_a["protected"], env.live,
                                  steps=a.train_steps,
                                  train_fraction=a.train_fraction)
    trained_b = trained_embedding(feats, class_b["targets"],
                                  class_b["protected"], env.live,
                                  steps=a.train_steps,
                                  train_fraction=a.train_fraction, seed=1)
    both_t = class_a["targets"] | class_b["targets"]
    both_p = (class_a["protected"] | class_b["protected"]) & ~both_t
    trained_joint = trained_embedding(feats, both_t, both_p, env.live,
                                      steps=a.train_steps,
                                      train_fraction=a.train_fraction,
                                      seed=2)

    spaces = {
        "state (x, y)": normalise(feats[..., :2]),
        "trained on doorways": normalise(trained_a.pop("space")),
        "trained on corners": normalise(trained_b.pop("space")),
        "trained on both": normalise(trained_joint.pop("space")),
    }
    out: Dict[str, Any] = {
        "class_b_cells": [list(c) for c in class_b["cells"]],
        "class_b_targets": int(class_b["targets"].sum()),
        "class_b_protected": int(class_b["protected"].sum()),
        "covers": {},
    }
    print("   transfer: a second class of %d cells (%d target transitions)"
          % (len(class_b["cells"]), class_b["targets"].sum()))
    print("      %-22s %-16s %s" % ("space", "patches for doorways",
                                    "patches for corners"))
    for name, Z in spaces.items():
        ca = greedy_cover(Z, class_a["targets"], class_a["protected"],
                          env.live, a.max_patches)
        cb = greedy_cover(Z, class_b["targets"], class_b["protected"],
                          env.live, a.max_patches)
        out["covers"][name] = {"doorways": ca, "corners": cb}
        print("      %-22s %-16s %s"
              % (name,
                 "%d%s" % (ca["patches"],
                           "" if ca["complete"] else " (%.0f%%)"
                           % (100 * ca["coverage"])),
                 "%d%s" % (cb["patches"],
                           "" if cb["complete"] else " (%.0f%%)"
                           % (100 * cb["coverage"]))))
    out["diagnostics"] = {"doorways": trained_a, "corners": trained_b,
                          "both": trained_joint}

    # A new class forces a retrain; a retrain has no safe carry-over.
    rc = retraining_cost(env, spaces, class_a, "trained on doorways",
                         "trained on both", a.max_patches)
    out["retraining_cost"] = rc
    print("      retraining the space for the second class re-declares the "
          "first class's %d patches: %d of %d live memberships move "
          "(%.1f%%), and %d protected transitions land inside a patch that "
          "did not contain them"
          % (rc["patches_refitted"], rc["memberships_moved"],
             rc["of_live_transitions"], 100 * rc["fraction_moved"],
             rc["protected_newly_inside"]))
    return out



def retraining_cost(env: MiniGridTabular, spaces: Dict[str, np.ndarray],
                    class_a: Dict[str, np.ndarray],
                    old: str, new: str,
                    max_patches: int) -> Dict[str, Any]:
    """What retraining the patch space does to patches already approved.

    This is where T1 and T2 meet, and the meeting is not comfortable.
    Experiment T2 shows that *appending* a coordinate can be made safe: the
    old coordinates survive, so an existing patch can be lifted by declaring
    it indifferent to the new one, and its support is then unchanged
    exactly. **Retraining has no such move.** Every coordinate changes, so an
    old patch's centre is a point in a space that no longer exists and there
    is nothing to be indifferent to.

    The only thing a maintainer can do is re-fit each patch to its own
    evidence in the new space. That is what is measured here: cover the class
    in the old space, take the cases each patch actually covered, re-fit a
    ball around exactly those cases in the new space, and count how many
    memberships moved. Any movement is a case whose treatment changed without
    anyone proposing a change to it.
    """
    Zo, Zn = spaces[old], spaces[new]
    cover = greedy_cover(Zo, class_a["targets"], class_a["protected"],
                         env.live, max_patches)
    fo, fn = Zo.reshape(-1, Zo.shape[-1]), Zn.reshape(-1, Zn.shape[-1])
    live = env.live.reshape(-1)
    prot = class_a["protected"].reshape(-1) & live

    moved = same = 0
    newly_protected = 0
    for spec in cover["detail"]:
        c = np.asarray(spec["centre"], dtype=np.float64)
        before = (np.linalg.norm(fo - c, axis=1) <= spec["radius"]) & live
        members = np.flatnonzero(before)
        if len(members) == 0:
            continue
        # Re-fit to exactly the cases this patch covered.
        cn = fn[members].mean(axis=0)
        rn = float(np.linalg.norm(fn[members] - cn, axis=1).max())
        after = (np.linalg.norm(fn - cn, axis=1) <= rn + 1e-9) & live
        moved += int((before != after).sum())
        same += int((before & after).sum())
        newly_protected += int((after & ~before & prot).sum())

    return {
        "old_space": old, "new_space": new,
        "patches_refitted": len(cover["detail"]),
        "memberships_moved": moved,
        "memberships_unchanged": same,
        "of_live_transitions": int(live.sum()),
        "fraction_moved": moved / max(1, int(live.sum())),
        "protected_newly_inside": newly_protected,
        "note": ("appending a coordinate has a safe carry-over -- declare "
                 "the old patch indifferent to it -- and retraining has "
                 "none, because no coordinate survives to be indifferent "
                 "to"),
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protect-radius", type=int, default=2)
    ap.add_argument("--max-patches", type=int, default=64)
    ap.add_argument("--train-steps", type=int, default=1500)
    ap.add_argument("--train-fraction", type=float, default=0.5,
                    help="share of the class the trained space may see; the "
                         "cover is scored on all of it")
    ap.add_argument("--no-trained", action="store_true")
    ap.add_argument("--no-transfer", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)

    common.seed_everything(0)
    env = build()
    cc = correction_class(env, a.protect_radius)
    print("T1  how many patches does a correction class cost?")
    print("   %s: correction class = %d doorways, %d target transitions, "
          "%d protected, %d live"
          % (ENV_ID, len(cc["gates"]), cc["targets"].sum(),
             cc["protected"].sum(), env.live.sum()))
    print("   doorways at %s -- disconnected in position by construction"
          % (cc["gates"],))

    feats = sensor_features(env)
    # Both fitted spaces see only half of each set; every space is scored on
    # the full class and the full protected set.
    srng = np.random.default_rng(0)
    t_tr, _ = split(cc["targets"], env.live, a.train_fraction, srng)
    p_tr, _ = split(cc["protected"], env.live, a.train_fraction, srng)
    spaces = {
        "state (x, y)": normalise(feats[..., :2]),
        "local sensor": normalise(feats),
        "value bottleneck": normalise(value_bottleneck(env)),
        "learned patch space": normalise(
            learned_space(feats, t_tr, p_tr)),
        "raw observation": normalise(ImageSpace().table(env)),
    }
    trained = None
    if not a.no_trained:
        trained = trained_embedding(feats, cc["targets"], cc["protected"],
                                    env.live, steps=a.train_steps,
                                    train_fraction=a.train_fraction)
        spaces["trained embedding"] = normalise(trained.pop("space"))

    out: Dict[str, Any] = {"config": vars(a), "env_id": ENV_ID,
                           "gates": [list(g) for g in cc["gates"]],
                           "targets": int(cc["targets"].sum()),
                           "protected": int(cc["protected"].sum()),
                           "live": int(env.live.sum()), "spaces": {}}
    print("   %-22s %-9s %-9s %-10s %-10s %s"
          % ("space", "dim", "patches", "coverage", "footprint",
             "separation"))
    for name, Z in spaces.items():
        cov = greedy_cover(Z, cc["targets"], cc["protected"], env.live,
                           a.max_patches)
        sep = separation(Z, cc["targets"], cc["protected"])
        out["spaces"][name] = {"dim": int(Z.shape[-1]), "cover": cov,
                               "separation": sep}
        print("   %-22s %-9d %-9s %-10s %-10.4f %.3f"
              % (name, Z.shape[-1],
                 "%d%s" % (cov["patches"], "" if cov["complete"] else "+"),
                 "%.0f%%" % (100 * cov["coverage"]),
                 cov["union_footprint"], sep["separation_ratio"]))
    print("   (a '+' means the cover stopped early: the class cannot be "
          "fully covered in that space without touching protected "
          "transitions)")
    if trained is not None:
        out["trained_embedding"] = trained
        print("   trained embedding: fitted on %d/%d class members and "
              "%d/%d protected, scored on all of both"
              % (trained["class_trained_on"],
                 trained["class_trained_on"] + trained["class_held_out"],
                 trained["protected_trained_on"],
                 trained["protected_trained_on"]
                 + trained["protected_held_out"]))
        print("      held-out class members sit %.2fx as far from the "
              "training centroid as the training ones; held-out protected "
              "%.2fx as far as the protected it saw; separation on held-out "
              "%.1fx" % (trained["memorisation_gap"],
                         trained["protected_generalisation_gap"],
                         trained["separation_ratio_held_out"]))

    if not a.no_transfer:
        cb = corner_class(env)
        out["transfer"] = transfer(env, feats, cc, cb, a)

    common.save_json("r10_representation", out)
    print("   -> %s" % (common.DATA / "r10_representation.json"))
    return out


if __name__ == "__main__":
    main()
