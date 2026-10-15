"""Experiment T2 -- safe expansion of the patch space, constructively.

Experiment C already showed that adding a coordinate removes a contextual
objection at no cost to repair. It did so by *handing* the patch space a
perfectly separating coordinate, which is the hypothesis Theorem 2 needs
rather than a test of it. This experiment runs the full constructive
procedure instead, on a repository rather than on one patch:

    1. start from a repository of patches that have already been reviewed
       and accepted;
    2. introduce new contested cases that no review has seen;
    3. append exactly one coordinate;
    4. anchor every previously reviewed case at the neutral value of that
       coordinate, so nothing already accepted moves because of it;
    5. lift the existing patches so that they initially ignore it;
    6. re-declare only the contested patch against it.

Step 4 is the part that makes the expansion safe and the part that is easy
to skip. A coordinate that assigns non-neutral values to cases already
reviewed silently re-opens those reviews: their membership in every patch in
the repository can change without anyone proposing a change. Step 5 is the
same idea on the other side -- an old patch that has not been re-declared
must behave as though the coordinate does not exist.

Manual and learned expansion are compared on the same procedure. The manual
coordinate reads the context bit off the state. The learned one is fitted
from features on a *subset* of the contested cases and evaluated on the rest,
so it can fail to generalise, which is the failure the classifier study could
not expose because it assigned the coordinate to every case including the
held-out ones.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.envs.rooms import HALLWAY_CELLS, DETOUR_CELLS, RoomsConfig, RoomsEnv
from flywheel.experiments import common
from flywheel.experiments.rl_patch import (
    Patch, PatchSet, StateSpace, carry_over, membership_changes,
)

MAGNITUDE = -4.0
#: Weight on the appended coordinate. Anything above the support radius
#: pushes a non-neutral case outside the ball; twice the radius is the rule
#: Experiment C used and leaves no argument about the margin.
LAMBDA = 2.0


def build_env() -> RoomsEnv:
    return RoomsEnv(RoomsConfig(emergency_prob=0.5))


# -- the repository before anything is contested --------------

def repository(env: RoomsEnv, space: StateSpace,
               margin: float = 0.0) -> Tuple[PatchSet, str]:
    """Three patches, reviewed and accepted, one of which will be objected to.

    The other two exist because Theorem 2 is about a *repository*: the
    question is not only whether the contested patch can be fixed but whether
    fixing it disturbs anything else that was already approved.
    """
    Z = space.table(env)
    hall = env.transitions_into(HALLWAY_CELLS)
    det = env.transitions_into(DETOUR_CELLS)
    right = env.transitions_into([(r, c) for r in (5, 6, 7) for c in (7, 8)])
    patches = []
    for pid, mask, mag in (("hallway", hall, MAGNITUDE),
                           ("detour", det, -1.0),
                           ("right-room", right, -1.5)):
        centre = Z[mask].mean(axis=0)
        # The radius is set to the evidence it must cover, plus a margin.
        # With no margin the farthest evidence sits exactly on the boundary,
        # which makes the patch maximally sensitive to anything appended to
        # the space later -- an interaction the margin sweep reports.
        radius = float(np.sqrt(((Z[mask] - centre) ** 2).sum(-1)).max())
        radius *= (1.0 + margin)
        patches.append(Patch(pid, tuple(float(x) for x in centre), radius,
                             mag, kernel="hardball", direction=-1))
    return PatchSet(space, tuple(patches)), "hallway"


def evidence(env: RoomsEnv, probe_fraction: float,
             seed: int) -> Dict[str, np.ndarray]:
    """What was reviewed, what is now contested, and what was held back.

    ``reviewed`` is everything the original approval looked at: routine
    traversals. ``contested`` is the new objection: the same traversals under
    the emergency context, which no review has seen. Only part of the
    contested set is available to build the expansion from -- the rest is
    held out, because an expansion that only excludes the cases it was shown
    is an enumeration wearing a coordinate's clothes.
    """
    hall = env.transitions_into(HALLWAY_CELLS)
    reviewed = env.transitions_into(HALLWAY_CELLS, emergency=0)
    contested = env.transitions_into(HALLWAY_CELLS, emergency=1)

    idx = np.argwhere(contested)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    cut = max(1, int(round(probe_fraction * len(idx))))
    train = np.zeros_like(contested)
    for s, a in idx[:cut]:
        train[s, a] = True
    held = contested & ~train

    # Everything the repository already touches, other than the contested
    # set: these are the cases that must not move.
    other = env.live & ~hall
    return {"reviewed": reviewed, "contested": contested,
            "contested_train": train, "contested_held_out": held,
            "untouched": other}


# -- the appended coordinate ----------------------------------

def manual_coordinate(env: RoomsEnv, ev: Dict[str, np.ndarray]) -> np.ndarray:
    """Read the context off the state, anchored at neutral for the reviewed.

    Note what this *is not*: it is not "1 for contested, 0 for reviewed"
    assigned case by case. It is the emergency bit, which happens to be 0 on
    every reviewed case and 1 on every contested one. That distinction
    matters because the bit also takes a value on cases in neither set, and
    those values are what can disturb the rest of the repository.
    """
    from flywheel.envs.rooms import FIDX
    return env.phi[:, :, FIDX["emergency"]].astype(np.float64)


def learned_coordinate(env: RoomsEnv, ev: Dict[str, np.ndarray],
                       ridge: float = 1e-3) -> Dict[str, Any]:
    """Fit the coordinate from features, on part of the contested set only.

    A ridge-regularised linear discriminant between the contested training
    cases and the reviewed ones, over the raw transition features, squashed
    to [0, 1] so it has the same scale as the manual coordinate. Everything
    else -- the held-out contested cases, and every case in neither set --
    is scored by the fitted rule rather than assigned.
    """
    phi = env.phi.reshape(-1, env.phi.shape[-1])
    pos = phi[ev["contested_train"].reshape(-1)]
    neg = phi[ev["reviewed"].reshape(-1)]
    mp, mn = pos.mean(0), neg.mean(0)
    cov = np.cov(np.vstack([pos - mp, neg - mn]).T) \
        + ridge * np.eye(phi.shape[1])
    w = np.linalg.solve(cov, mp - mn)
    n = np.linalg.norm(w)
    if n > 0:
        w = w / n
    mid = 0.5 * (mp + mn) @ w
    margin = abs((mp - mn) @ w) / 2.0
    gain = 6.0 / max(margin, 1e-9)
    c = 1.0 / (1.0 + np.exp(-(gain * (phi @ w - mid))))
    return {"coordinate": c.reshape(env.phi.shape[:2]),
            "direction": w.tolist(), "gain": float(gain),
            "midpoint": float(mid)}


def anchor_coordinate(coord: np.ndarray,
                      reviewed: np.ndarray) -> np.ndarray:
    """Force every previously reviewed case to exactly the neutral value.

    This is step 4 of the procedure, as an operation rather than as a wish.
    A fitted coordinate lands *near* zero on the cases it was trained to call
    negative, not at zero, and "near" is not good enough: a patch whose
    radius was set to its own evidence has cases sitting exactly on the
    boundary, and an offset of 0.0025 is enough to drop them.

    The shift is the largest value the coordinate takes on any reviewed case,
    subtracted and clipped at zero, then rescaled so a fully contested case
    still reads 1. Nothing about the contested side is fitted here -- the
    anchor is defined entirely by the cases already approved, which is what
    makes it a review-preserving operation rather than another fit.
    """
    q = float(coord[reviewed].max()) if reviewed.any() else 0.0
    out = np.clip(coord - q, 0.0, None)
    denom = max(1e-12, 1.0 - q)
    return out / denom


def anchor_check(coord: np.ndarray, ev: Dict[str, np.ndarray],
                 tol: float = 1e-6) -> Dict[str, Any]:
    """Is every previously reviewed case actually at the neutral value?

    If not, the expansion has moved cases nobody proposed to move, and any
    later claim that historical memberships are unchanged is about the
    bookkeeping rather than about the patches.
    """
    rev = coord[ev["reviewed"]]
    unt = coord[ev["untouched"]]
    return {
        "reviewed_max_abs": float(np.abs(rev).max()) if rev.size else 0.0,
        "reviewed_anchored": bool(rev.size and np.all(np.abs(rev) <= tol)),
        "untouched_max_abs": float(np.abs(unt).max()) if unt.size else 0.0,
        "untouched_non_neutral": int((np.abs(unt) > tol).sum()),
        "untouched_total": int(unt.size),
    }


# -- the expansion itself -------------------------------------

def expand(env: RoomsEnv, space: StateSpace, pset: PatchSet,
           contested_id: str, coord: np.ndarray, ev: Dict[str, np.ndarray],
           lam: float, lift: str) -> Dict[str, Any]:
    """Append the coordinate, lift the old patches, re-declare the contested.

    ``lift`` is the carry-over policy for patches nobody is proposing to
    change: ``indifferent`` gives them zero weight on the new coordinate,
    ``zero`` leaves them to be judged against it at the neutral value.
    """
    Z = space.table(env)
    Zx = np.concatenate([Z, (lam * coord)[..., None]], axis=-1)
    old_dim, new_dim = Z.shape[-1], Zx.shape[-1]

    before = pset.delta(Z)
    lifted: List[Patch] = []
    for p in pset.patches:
        if p.patch_id == contested_id:
            # Re-declared: the centre gains the neutral value of the new
            # coordinate, and the coordinate counts.
            ctr = np.zeros(new_dim)
            ctr[:old_dim] = np.asarray(p.centre)
            lifted.append(Patch(p.patch_id, tuple(ctr), p.radius,
                                p.magnitude, kernel=p.kernel,
                                kappa=p.kappa, direction=p.direction,
                                note="re-declared in the expanded space"))
        else:
            lifted.append(carry_over(p, old_dim, new_dim, lift))
    after_set = PatchSet(space, tuple(lifted))
    after = after_set.delta(Zx)

    def mass(m, arr):
        return float(np.abs(arr)[m].sum())

    rep_before = mass(ev["reviewed"], before)
    rep_after = mass(ev["reviewed"], after)
    con_before = mass(ev["contested"], before)
    con_after = mass(ev["contested"], after)
    held_before = mass(ev["contested_held_out"], before)
    held_after = mass(ev["contested_held_out"], after)

    # Did anything the repository already touched move?
    others = [p for p in pset.patches if p.patch_id != contested_id]
    inv = {mode: membership_changes(
        space, _Expanded(Zx), env, others, mode, env.live)
        for mode in ("indifferent", "zero")}

    moved = int(((np.abs(after - before) > 1e-12) & ev["untouched"]).sum())
    return {
        "lift": lift,
        "retained_repair": (rep_after / rep_before) if rep_before else 0.0,
        "newly_excluded_mass": con_before - con_after,
        "newly_excluded_fraction": ((con_before - con_after) / con_before
                                    if con_before else 0.0),
        "held_out_excluded_fraction": ((held_before - held_after)
                                       / held_before if held_before else 0.0),
        "residual_on_contested": float(
            (after[ev["contested"]] != 0).mean()),
        "residual_on_held_out": float(
            (after[ev["contested_held_out"]] != 0).mean()
            if ev["contested_held_out"].any() else 0.0),
        "untouched_transitions_moved": moved,
        "historical_memberships": inv,
    }


class _Expanded:
    """A space that simply serves an already-computed table."""

    name = "expanded"

    def __init__(self, table: np.ndarray):
        self._t = table

    def table(self, env) -> np.ndarray:
        return self._t

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": int(self._t.shape[-1])}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-fraction", type=float, default=0.5,
                    help="share of the contested set the expansion may be "
                         "built from; the rest is held out")
    ap.add_argument("--lambda-weight", type=float, default=LAMBDA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radius-margin", type=float, default=0.0,
                    help="slack on each patch radius beyond its evidence; 0 "
                         "puts the farthest evidence exactly on the boundary")
    ap.add_argument("--margin-sweep", nargs="*", type=float,
                    default=[0.0, 0.01, 0.05, 0.2])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)

    common.seed_everything(a.seed)
    env = build_env()
    space = StateSpace(("x", "y"), (1.0, 1.0))
    pset, contested_id = repository(env, space, a.radius_margin)
    ev = evidence(env, a.probe_fraction, a.seed)

    print("T2  constructive expansion of the patch space")
    print("   repository: %s" % [p.patch_id for p in pset.patches])
    print("   reviewed %d | contested %d (built from %d, held out %d) | "
          "untouched %d"
          % (ev["reviewed"].sum(), ev["contested"].sum(),
             ev["contested_train"].sum(), ev["contested_held_out"].sum(),
             ev["untouched"].sum()))

    coords = {"manual": manual_coordinate(env, ev)}
    learned = learned_coordinate(env, ev)
    coords["learned (unanchored)"] = learned["coordinate"]
    coords["learned (anchored)"] = anchor_coordinate(learned["coordinate"],
                                                     ev["reviewed"])

    out: Dict[str, Any] = {"config": vars(a), "lambda": a.lambda_weight,
                           "repository": pset.to_dict(),
                           "contested_patch": contested_id,
                           "evidence": {k: int(v.sum())
                                        for k, v in ev.items()},
                           "learned_probe": {k: v for k, v in learned.items()
                                             if k != "coordinate"},
                           "anchoring": {}, "expansions": {}}

    for name, coord in coords.items():
        anc = anchor_check(coord, ev)
        out["anchoring"][name] = anc
        print("   [%s] reviewed cases anchored at neutral: %s (max |c| = "
              "%.3g) | cases in neither set given a non-neutral value: "
              "%d/%d" % (name, anc["reviewed_anchored"],
                         anc["reviewed_max_abs"],
                         anc["untouched_non_neutral"],
                         anc["untouched_total"]))
        for lift in ("indifferent", "zero"):
            r = expand(env, space, pset, contested_id, coord, ev,
                       a.lambda_weight, lift)
            out["expansions"]["%s/%s" % (name, lift)] = r
            hm = r["historical_memberships"][lift]
            print("      lift=%-12s retained repair %.3f | newly excluded "
                  "%.0f%% | held-out excluded %.0f%% | residual on held-out "
                  "%.3f | historical memberships moved %d/%d | untouched "
                  "transitions moved %d"
                  % (lift, r["retained_repair"],
                     100 * r["newly_excluded_fraction"],
                     100 * r["held_out_excluded_fraction"],
                     r["residual_on_held_out"], hm["changed"], hm["of"],
                     r["untouched_transitions_moved"]))

    # How much of the unanchored coordinate's damage is the missing anchor,
    # and how much is a patch declared with no slack on its radius?
    print("   radius-margin sweep, learned coordinate without anchoring "
          "(retained repair):")
    out["margin_sweep"] = []
    for m in a.margin_sweep:
        ps2, cid2 = repository(env, space, m)
        r = expand(env, space, ps2, cid2, learned["coordinate"], ev,
                   a.lambda_weight, "indifferent")
        out["margin_sweep"].append({"radius_margin": m,
                                    "retained_repair": r["retained_repair"],
                                    "held_out_excluded_fraction":
                                        r["held_out_excluded_fraction"]})
        print("      margin %-5s retained repair %.3f | held-out excluded "
              "%.0f%%" % (m, r["retained_repair"],
                          100 * r["held_out_excluded_fraction"]))

    common.save_json("r9_expansion", out)
    print("   -> %s" % (common.DATA / "r9_expansion.json"))
    return out


if __name__ == "__main__":
    main()
