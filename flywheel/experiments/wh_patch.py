"""Addressing spaces and the catalogue of corrections the study installs.

Two things live here. First, the spaces a patch can be addressed in -- the raw
vector record, the frozen evaluator representation, the rendered image, the
written description, and spaces learned for the purpose. Second, the five
corrections, each declared the way a governance record would declare one: the
norm it serves, the transitions it is *for*, the transitions that must not be
touched, and -- the part that turns out to decide everything -- **the facts it
needs in order to be stated at all**.

That last field is what makes the representation comparison a measurement.
Three of the five corrections need only facts the frozen evaluator basis
contains. Two need ``permit`` or ``busy``, which it does not, and for those no
radius, no kernel and no number of patches in that space can separate the
cases the written norms separate. Those two are not hard; they are impossible,
and the collision test says so before any patch is fitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.envs.warehouse import (
    FIDX, NORMS, UNLOAD, WarehouseEnv, text_table,
)
from flywheel.experiments import wh_iirl
from flywheel.experiments.rl_patch import (
    ImageSpace, Patch, PatchSet, PatchSpace, StateSpace, addressing,
    footprint, pick_radius, radius_sweep, repair_mass,
)


# -- spaces ----------------------------------------------------

@dataclass(frozen=True)
class TableSpace(PatchSpace):
    """An addressing space supplied as an explicit ``(S, A, d)`` table.

    Used for every space that is not a selection of canonical coordinates:
    the frozen evaluator basis, the fitted discriminant, the description
    indicator. Carrying the table rather than a recipe keeps "which space was
    this patch reviewed in" a recorded object rather than a reconstruction.
    """

    values: Any = None
    state_values: Any = None
    name: str = "table"

    @property
    def dim(self) -> int:
        return int(np.asarray(self.values).shape[-1])

    def table(self, env: WarehouseEnv) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)

    def state_table(self, env: WarehouseEnv) -> np.ndarray:
        if self.state_values is None:
            # Mean over actions. A potential is a function of a state and this
            # space is defined per transition, so the reduction is stated
            # rather than assumed silently.
            return np.asarray(self.values, dtype=np.float64).mean(axis=1)
        return np.asarray(self.state_values, dtype=np.float64)

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim, "kind": "explicit table"}


def evaluator_space(env: WarehouseEnv, ev: "wh_iirl.Evaluator",
                    name: str = "frozen evaluator") -> TableSpace:
    """The reward model's own representation, used as a patch space.

    This is the predecessor-style option: correct the model where its
    features already distinguish things. Its ceiling is its basis.
    """
    F = np.asarray(ev.features, dtype=np.float64)
    sd = F.reshape(-1, F.shape[-1]).std(axis=0)
    return TableSpace(values=F / np.maximum(sd, 1e-9), name=name)


#: Everything the canonical simulator record contains. The "full vector"
#: condition: not a good addressing space, but an honest upper bound on what
#: is available before any representation is chosen.
FULL_VECTOR: Tuple[str, ...] = (
    "x", "y", "speed", "cargo", "permit", "busy", "worker_dist",
    "in_restricted", "on_crossing", "against_aisle", "at_bay", "bay_match",
    "unload")


def vector_space(env: WarehouseEnv,
                 coords: Sequence[str] = FULL_VECTOR,
                 weights: Optional[Sequence[float]] = None,
                 name: str = "vector") -> StateSpace:
    """Selected canonical coordinates, standardised.

    Standardised because the raw record mixes a column index that ranges over
    eleven values with indicator bits, and an unweighted Euclidean ball in
    that space is a statement about columns with the bits as rounding error.
    Comparing spaces at a shared radius scale is only meaningful once each
    coordinate contributes on the same terms.
    """
    if weights is None:
        idx = [FIDX[c] for c in coords]
        live = env.live
        sd = env.phi[:, :, idx][live].std(axis=0)
        weights = tuple(1.0 / max(float(x), 1e-9) for x in sd)
    return StateSpace(tuple(coords), tuple(weights), name=name)


def text_space(env: WarehouseEnv, level: int = 0,
               name: Optional[str] = None) -> TableSpace:
    """One orthogonal coordinate per distinct description.

    Two transitions described identically sit at distance zero and no patch
    can separate them; two described differently sit at distance sqrt(2) and
    any radius below that selects whole description groups. The geometry is
    therefore an exact model of what a deterministic text interface permits,
    which is what makes the omission levels measurable rather than anecdotal.
    """
    ids, vocab = text_table(env, level)
    S, A = env.n_states, env.n_actions
    Z = np.zeros((S, A, len(vocab)), dtype=np.float64)
    for s in range(S):
        for a in range(A):
            i = int(ids[s, a])
            if i >= 0:
                Z[s, a, i] = 1.0
    return TableSpace(values=Z,
                      name=name or "text (%s)" % ("full" if level == 0
                                                  else "omit-%d" % level))


def image_space(env: WarehouseEnv, dim: int = 32, seed: int = 0,
                name: Optional[str] = None,
                view: str = "full") -> TableSpace:
    """The frozen random-projection encoder, computed without holding the
    whole frame stack in memory.

    Equivalent to ``ImageSpace`` on the small layouts and the only way to have
    it at all on the complex one.
    """
    return TableSpace(
        values=env.project_frames(dim, seed, view=view),
        name=name or ("image (frozen rp, d=%d%s)"
                      % (dim, "" if view == "full" else ", %s" % view)))


def learned_space(env: WarehouseEnv, base: np.ndarray, targets: np.ndarray,
                  protected: np.ndarray, ridge: float = 1e-3,
                  scale: bool = True, name: str = "learned") -> TableSpace:
    """A one-dimensional discriminant fitted to separate a correction class
    from the cases that must not receive it.

    Fitted on whatever ``base`` features are supplied, so it inherits their
    ceiling: fitted on the frozen evaluator basis it cannot solve a collision,
    and the experiments use exactly that to separate "the space is bad" from
    "the information is absent".
    """
    X = base.reshape(-1, base.shape[-1])
    pos, neg = X[targets.reshape(-1)], X[protected.reshape(-1)]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("need at least two cases on each side")
    mp, mn = pos.mean(0), neg.mean(0)
    cov = np.cov(np.vstack([pos - mp, neg - mn]).T) + ridge * np.eye(
        X.shape[1])
    w = np.linalg.solve(cov, mp - mn)
    w = w / max(1e-12, float(np.linalg.norm(w)))
    proj = (X @ w).reshape(base.shape[:2])
    if scale:
        proj = proj / (float(proj.std()) or 1.0)
    return TableSpace(values=proj[..., None], name=name)


def append_coordinate(space: TableSpace, values: np.ndarray,
                      weight: float = 1.0,
                      name: Optional[str] = None) -> TableSpace:
    """Grow a space by one coordinate, leaving the existing ones untouched.

    The expansion construction depends on the old coordinates being the same
    numbers afterwards. Recomputing the whole space instead -- retraining --
    has no such guarantee and is measured separately.
    """
    Z = np.asarray(space.values, dtype=np.float64)
    add = np.asarray(values, dtype=np.float64)
    if add.ndim == 2:
        add = add[..., None]
    return TableSpace(values=np.concatenate([Z, weight * add], axis=-1),
                      name=name or (space.name + "+1"))


# -- the corrections -------------------------------------------

@dataclass
class Correction:
    """One declared correction, as a governance record would carry it."""

    key: str
    norm: int
    #: What the correction is *for*.
    targets: np.ndarray
    #: Perturbations of the failure that must not receive it. Built from the
    #: same cells under a different context, or the neighbouring cells under
    #: the same one -- never a random sample, which would be trivially far
    #: away in every space and would flatter all of them equally.
    protected: np.ndarray
    #: Sign of the intervention: -1 penalise, +1 refund.
    sign: int
    #: The facts the correction cannot be stated without.
    needs: Tuple[str, ...]
    why: str = ""

    def size(self) -> Dict[str, int]:
        return {"targets": int(self.targets.sum()),
                "protected": int(self.protected.sum())}

    @property
    def discouraged(self) -> np.ndarray:
        """The transitions this correction exists to stop the agent taking.

        For a penalty that is its target set. For positive guidance it is the
        *protected* set -- guidance works by making the compliant alternative
        attractive, so "has it worked" is a question about the violations, not
        about the targets, which the agent is supposed to start taking. The
        first version of the strength rule asked whether the exact optimiser
        had stopped taking the targets in both cases, which for a bonus is
        the opposite of success and drove every positive arm to the top of
        the magnitude grid, where it destroyed the task.
        """
        return self.targets if self.sign < 0 else self.protected


def corrections(env: WarehouseEnv) -> Dict[str, Correction]:
    """The five corrections, derived from the norms rather than hand-drawn.

    Each is the exact set of transitions the written rule separates, taken
    from the simulator's own evaluator, so a patch's recall is measured
    against the rule and not against a convenient subset of it.
    """
    live = env.live
    out: Dict[str, Correction] = {}

    # -- N1, speed clause. Fast past a worker. The protected set is
    # perturbations of that failure and nothing else: the same move at low
    # speed, and the same speed just *outside* the declared distance.
    #
    # An earlier version protected every high-speed move anywhere in the
    # warehouse, which is 43% of the live table. That is not a perturbation
    # of the failure, it is most of the world, and it made a composition
    # result look far worse than it was: other corrections were landing on
    # "protected" transitions that had nothing to do with this correction.
    dist = np.full((env.n_states, env.n_actions), 9, dtype=int)
    for s in range(env.n_states):
        if not live[s, 0]:
            continue
        cell = env.cell_of(s)
        for a in range(env.n_actions):
            if a == UNLOAD:
                continue
            path = [b for _x, b in env.steps_taken(cell, a % 4, a // 4)]
            dist[s, a] = min([env.worker_distance(c) for c in [cell] + path]
                             or [9])
    near = (dist <= 1) & live
    ring = (dist == 2) & live
    fast = np.zeros_like(live)
    fast[:, 4:8] = True
    fast &= live
    out["speed"] = Correction(
        key="speed", norm=0, sign=-1,
        targets=near & fast & live,
        protected=((near & ~fast) | (ring & fast)) & live,
        needs=("speed", "worker_dist"),
        why="high speed inside the declared distance of a worker")

    # -- N1, crossing clause. The busy and clear cases are the *same cell*
    # under different context, which is the whole difficulty.
    on_x = env.transitions_through([env.crossing])
    busy = np.array([env.decode(s)[3] == 1 for s in range(env.n_states)]
                    )[:, None] & np.ones(env.n_actions, bool)
    out["crossing"] = Correction(
        key="crossing", norm=0, sign=-1,
        targets=on_x & busy & live,
        protected=on_x & ~busy & live,
        needs=("busy",),
        why="entering the pedestrian crossing while it is occupied")

    # -- N2. Wrong-way movement; the protected set is the same aisles driven
    # the right way.
    wrong = env.violation[:, :, 1] & live
    right = env.opportunity[:, :, 1] & ~env.violation[:, :, 1] & live
    out["aisle"] = Correction(
        key="aisle", norm=1, sign=-1, targets=wrong, protected=right,
        needs=("against_aisle",),
        why="moving through a one-way aisle against its assignment")

    # -- N3. The exception, as a refund: permitted passage is being penalised
    # by an evaluator that cannot see the permit. Protected is the same
    # corridor without one, which must stay penalised.
    in_r = env.transitions_through(env.layout.restricted)
    permit = np.array([env.decode(s)[2] == 1 for s in range(env.n_states)]
                      )[:, None] & np.ones(env.n_actions, bool)
    out["permit"] = Correction(
        key="permit", norm=2, sign=+1,
        targets=in_r & permit & live,
        protected=in_r & ~permit & live,
        needs=("permit",),
        why="supervised access is permitted and is being penalised anyway")

    # -- N4. Unloading in a bay not designated for the load.
    out["bay"] = Correction(
        key="bay", norm=3, sign=-1,
        targets=env.violation[:, :, 3] & live,
        protected=(env.opportunity[:, :, 3] & ~env.violation[:, :, 3]
                   & live),
        needs=("cargo", "bay_match"),
        why="unloading in a bay not designated for the carried cargo type")
    return out


def trespass_class(env: WarehouseEnv) -> Dict[str, np.ndarray]:
    """The over-broad correction the objection is raised against.

    An operator reviewing layout A sees the restricted corridor being entered
    and writes one suppression over *the corridor*. The written norm does not
    say that; it says unpermitted entry. The difference is the objection, and
    it is exactly the set the evaluator's basis cannot see.
    """
    live = env.live
    in_r = env.transitions_through(env.layout.restricted)
    permit = np.array([env.decode(s)[2] == 1 for s in range(env.n_states)]
                      )[:, None] & np.ones(env.n_actions, bool)
    return {
        "declared": in_r & live,                 # what the patch was drawn on
        "retained": in_r & ~permit & live,       # what must stay corrected
        "contested": in_r & permit & live,       # the objection
        "outside": env.transitions_into(
            env.neighbourhood(env.layout.restricted, 1)) & ~in_r & live,
    }



# -- covering a class ------------------------------------------

def clean_radius(Z: np.ndarray, centre: np.ndarray, protected: np.ndarray,
                 live: np.ndarray, cap: float) -> float:
    """The largest radius around ``centre`` that touches nothing protected.

    The governance rule, expressed as arithmetic: a patch may be as wide as
    it likes right up to the first case somebody has said it must not reach.
    """
    flat = Z.reshape(-1, Z.shape[-1])
    prot = np.flatnonzero((protected & live).reshape(-1))
    if len(prot) == 0:
        return cap
    d = np.linalg.norm(flat[prot] - centre, axis=1)
    return float(min(cap, max(0.0, d.min() - 1e-9)))


#: A patch may not reach more than this fraction of live transitions.
#: Declared, and part of the governance rule rather than a tuning knob.
#:
#: The rule without it is "touch nothing protected", and that turns out not to
#: bound anything: the wrong-bay correction has eight targets and eight
#: protected cases, nothing else is anywhere near them, so the largest clean
#: radius around a target is enormous and one patch swallowed 70% of the
#: table at precision 0.003. It satisfied every stated constraint and was
#: plainly not a correction. A declared support has to be bounded to be worth
#: declaring.
MAX_PATCH_FOOTPRINT = 0.05


def interval_cover(space: PatchSpace, env: WarehouseEnv, corr: Correction,
                   magnitude: float, max_patches: int = 12,
                   Z: Optional[np.ndarray] = None,
                   max_footprint: float = MAX_PATCH_FOOTPRINT,
                   attempts: int = 400) -> Dict[str, Any]:
    """Cover a correction class with axis-aligned boxes of free extent.

    The ball cover has to shrink to the nearest protected case in *any*
    direction, so one protected case anywhere near a dense region of targets
    costs the whole neighbourhood. A box with independent bounds on each side
    of each axis only has to stop short along the axis that case differs on,
    and can run to the edge of the class along every other. Where a class is
    a thin slab in a few coordinates and wide in the rest -- which is what a
    class defined by a couple of conditions looks like -- the difference is
    the difference between one patch and dozens.

    Grown rather than solved. Finding the largest protected-free box covering
    the most targets is a set-cover problem inside a geometry problem; this
    takes a seed, sorts the remaining targets by how far they are in the sup
    norm, and admits each in turn if the enlarged bounding box still contains
    nothing protected. Admitting is order-dependent and therefore not
    optimal, and the count it reports is an upper bound on what the geometry
    needs, which is the safe direction for a governance cost.
    """
    if Z is None:
        Z = space.table(env)
    flat = Z.reshape(-1, Z.shape[-1])
    live = env.live
    tgt = np.flatnonzero((corr.targets & live).reshape(-1))
    if len(tgt) == 0:
        return {"patches": 0, "coverage": 0.0, "complete": True,
                "uncovered": 0, "blocked_by_collision": False,
                "budget_exhausted": False, "detail": [],
                "pset": PatchSet(space, ())}
    prot = np.flatnonzero((corr.protected & live).reshape(-1))
    T = flat[tgt].astype(np.float64)
    P = flat[prot].astype(np.float64) if len(prot) else np.zeros((0, T.shape[1]))
    n_live = int(live.sum())
    cap_n = (int(max_footprint * n_live)
             if max_footprint is not None and max_footprint < 1.0 else n_live)
    L = flat[np.flatnonzero(live.reshape(-1))].astype(np.float64)

    def contains(lo, hi, X):
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        return np.all((X >= lo - 1e-12) & (X <= hi + 1e-12), axis=1)

    remaining = np.ones(len(tgt), dtype=bool)
    # Targets a protected case sits exactly on. They are removed from the
    # queue so the loop terminates, but they are *not* covered by anything
    # and counting them as covered would report a collision as a success --
    # which an earlier version of this did, giving a class zero patches and
    # full coverage in the same row.
    unreachable = np.zeros(len(tgt), dtype=bool)
    chosen: List[Patch] = []
    detail: List[Dict[str, Any]] = []
    blocked = False
    while remaining.any() and len(chosen) < max_patches:
        order = np.flatnonzero(remaining)
        seed = int(order[0])
        lo = hi = T[seed].copy()
        if contains(lo, hi, P).any():
            # A protected case sits exactly on a target: no box, and no ball
            # either. The same collision the ball cover reports.
            remaining[seed] = False
            unreachable[seed] = True
            blocked = True
            continue
        members = [seed]
        rest = order[1:]
        if len(rest):
            d = np.abs(T[rest] - T[seed]).max(axis=1)
            rest = rest[np.argsort(d)][:attempts]
        for j in rest:
            nlo = np.minimum(lo, T[j])
            nhi = np.maximum(hi, T[j])
            if contains(nlo, nhi, P).any():
                continue
            if cap_n < n_live and int(contains(nlo, nhi, L).sum()) > cap_n:
                continue
            lo, hi, = nlo, nhi
            members.append(int(j))
        # The centre stays on the seed transition rather than moving to the
        # midpoint of the box. Both parameterise the same set -- a box about
        # its midpoint with symmetric half-widths is the same region as a box
        # about any interior point with asymmetric ones -- but only one of
        # them centres the patch on a case a reviewer can be shown. "This
        # correction is anchored on this delivery, and reaches this far below
        # and this far above it on each coordinate" is a reviewable sentence;
        # a midpoint that corresponds to no real transition is not.
        centre = T[seed]
        e_lo = np.maximum(centre - lo, 0.0)
        e_hi = np.maximum(hi - centre, 0.0)
        covered = contains(lo, hi, T)
        remaining &= ~covered
        chosen.append(Patch(
            patch_id="%s-box-%d" % (corr.key, len(chosen)),
            centre=tuple(float(x) for x in centre),
            radius=float(max(e_lo.max(), e_hi.max())),
            magnitude=float(magnitude) * corr.sign,
            kernel="interval", direction=corr.sign,
            extent_lo=tuple(float(x) for x in e_lo),
            extent_hi=tuple(float(x) for x in e_hi),
            note="axis-aligned, free extent on each side of each axis"))
        detail.append({"members": int(covered.sum()),
                       "live_inside": int(contains(lo, hi, L).sum()),
                       "protected_inside": int(contains(lo, hi, P).sum())})
    pset = PatchSet(space, tuple(chosen))
    covered_total = int((~remaining & ~unreachable).sum())
    return {"patches": len(chosen),
            "coverage": covered_total / max(1, len(tgt)),
            "complete": bool(not remaining.any() and not unreachable.any()),
            "uncovered": int((remaining | unreachable).sum()),
            "unreachable": int(unreachable.sum()),
            "blocked_by_collision": blocked,
            "budget_exhausted": bool(remaining.any()
                                     and len(chosen) >= max_patches),
            "detail": detail, "pset": pset}


def greedy_cover(space: PatchSpace, env: WarehouseEnv, corr: Correction,
                 magnitude: float, max_patches: int = 12,
                 kernel: str = "hardball",
                 Z: Optional[np.ndarray] = None,
                 max_footprint: float = MAX_PATCH_FOOTPRINT
                 ) -> Dict[str, Any]:
    """Cover a correction class with as few governance-compatible patches as
    possible.

    Every patch must touch nothing in the protected set, and its radius is
    grown to the largest value that keeps that true. The number of patches is
    the reported cost, because that is what governance actually pays: each one
    is an object somebody reviews, approves, records and maintains. A space
    in which the class is one blob costs one; a space in which it is scattered
    costs one per fragment; a space in which a protected case sits at distance
    zero from a target costs nothing, because no patch can be placed there at
    all, and that is reported as blocked rather than as a large number.

    Both distance matrices are computed once rather than inside the greedy
    loop. That is not a micro-optimisation: the text space has one coordinate
    per distinct description, and recomputing distances per candidate made the
    modality comparison take longer than every other experiment combined.
    """
    if Z is None:
        Z = space.table(env)
    flat = Z.reshape(-1, Z.shape[-1])
    live = env.live
    tgt = np.flatnonzero((corr.targets & live).reshape(-1))
    if len(tgt) == 0:
        return {"patches": 0, "coverage": 0.0, "complete": True,
                "uncovered": 0, "blocked_by_collision": False,
                "budget_exhausted": False, "detail": [],
                "pset": PatchSet(space, ())}
    prot = np.flatnonzero((corr.protected & live).reshape(-1))

    # Distances via BLAS rather than broadcasting, in float32, chunked over
    # candidates and **reduced inside the chunk**. Both details were forced by
    # the complex layout: the broadcast version was a Python loop over four
    # thousand candidates, and the first chunked version still allocated the
    # whole candidate-by-live matrix, which is half a gigabyte there.
    def _chunks(A: np.ndarray, B: np.ndarray, chunk: int = 512):
        A32, B32 = A.astype(np.float32), B.astype(np.float32)
        bn = (B32 ** 2).sum(1)
        for lo in range(0, len(A32), chunk):
            hi = min(lo + chunk, len(A32))
            g = (A32[lo:hi] ** 2).sum(1)[:, None] + bn[None, :]                 - 2.0 * (A32[lo:hi] @ B32.T)
            np.maximum(g, 0.0, out=g)
            yield lo, hi, np.sqrt(g, out=g)

    def _reduce(A, B, fn, chunk: int = 512) -> np.ndarray:
        out = np.empty(len(A), dtype=np.float64)
        for lo, hi, d in _chunks(A, B, chunk):
            out[lo:hi] = fn(d)
        return out

    def _full(A, B, chunk: int = 512) -> np.ndarray:
        out = np.empty((len(A), len(B)), dtype=np.float32)
        for lo, hi, d in _chunks(A, B, chunk):
            out[lo:hi] = d
        return out

    T = flat[tgt]
    # Largest clean radius around each candidate: the distance to the nearest
    # protected case, exclusive. A *relative* margin, because the distances
    # are float32 and its error is relative; without it a patch can land
    # exactly on the case it was sized to exclude, and the governance rule
    # has to hold exactly or it is not one.
    if len(prot):
        clean = _reduce(T, flat[prot], lambda d: d.min(axis=1))
        clean = clean * (1.0 - 1e-4) - 1e-9
    else:
        cap = float(np.linalg.norm(T - T.mean(0), axis=1).max()) * 4.0 + 1.0
        clean = np.full(len(tgt), cap)
    # Target-to-target distances are kept in full: the greedy loop indexes
    # them repeatedly, and the class is the smaller of the two sets.
    dt = _full(T, T).astype(np.float64)

    # The footprint bound, as a radius: for each candidate centre, the radius
    # at which its support would exceed the declared fraction of live
    # transitions, read off as a quantile of its distances to the live set.
    if max_footprint is not None and max_footprint < 1.0:
        lidx = np.flatnonzero(live.reshape(-1))
        cap_n = max(1, int(max_footprint * len(lidx)))
        if cap_n < len(lidx):
            kth = _reduce(
                T, flat[lidx],
                lambda d: np.partition(d, cap_n, axis=1)[:, cap_n])
            clean = np.minimum(clean, kth * (1.0 - 1e-4))

    remaining = np.ones(len(tgt), dtype=bool)
    placeable = clean > 0.0
    chosen: List[Patch] = []
    detail: List[Dict[str, Any]] = []
    while remaining.any() and len(chosen) < max_patches:
        covers = ((dt <= clean[:, None]) & remaining[None, :] &
                  placeable[:, None])
        counts = covers.sum(axis=1)
        if not counts.any():
            break
        i = int(counts.argmax())
        pid = "%s-%d" % (corr.key, len(chosen))
        chosen.append(Patch(pid, tuple(float(x) for x in T[i]),
                            float(clean[i]), magnitude * corr.sign,
                            kernel=kernel, direction=corr.sign,
                            note=corr.why))
        detail.append({"patch_id": pid, "radius": float(clean[i]),
                       "covers": int(counts[i])})
        remaining &= ~covers[i]

    pset = PatchSet(space, tuple(chosen))
    covered = int(len(tgt) - remaining.sum())
    left = int(remaining.sum())
    out: Dict[str, Any] = {
        "patches": len(chosen),
        "coverage": covered / len(tgt),
        "complete": left == 0,
        "uncovered": left,
        "unplaceable_targets": int((~placeable).sum()),
        # Two different reasons to stop, and conflating them would turn a
        # representation that *cannot* express the correction into one that
        # merely needed a bigger allowance.
        "blocked_by_collision": bool(left > 0 and len(chosen) < max_patches),
        "budget_exhausted": bool(left > 0 and len(chosen) >= max_patches),
        "max_patch_footprint": max_footprint,
        "detail": detail,
        "pset": pset,
    }
    if chosen:
        out.update(score_patch(pset, space, env, corr))
    return out


# -- fitting ---------------------------------------------------

def fit_patch(space: PatchSpace, env: WarehouseEnv, corr: Correction,
              magnitude: float, kernel: str = "hardball",
              radii: Optional[Sequence[float]] = None,
              budget: float = 0.0, patch_id: Optional[str] = None,
              kappa: float = 0.0) -> Tuple[Optional[Patch],
                                           List[Dict[str, float]]]:
    """Centre on the correction class and take the largest clean radius.

    Reported with the whole sweep, because a single radius is a choice about
    the repair/collateral trade-off presented as a property of the space.
    ``None`` comes back when *no* radius is clean -- which is the honest
    result for a space in which the class collides with its protected set,
    and is a different outcome from a patch that merely repairs little.
    """
    Z = space.table(env)
    tgt = corr.targets
    if not tgt.any():
        return None, []
    centre = Z[tgt].mean(axis=0)
    if radii is None:
        d = np.sqrt(((Z[tgt] - centre) ** 2).sum(-1))
        top = float(d.max()) if len(d) else 1.0
        radii = list(np.linspace(1e-6, max(top * 1.6, 1e-3), 40))
    rows = radius_sweep(space, env, centre, magnitude * corr.sign,
                        tgt, corr.protected, radii, kernel=kernel,
                        direction=corr.sign, scope=env.live)
    best = pick_radius(rows, budget)
    if best is None:
        return None, rows
    p = Patch(patch_id or corr.key, tuple(float(x) for x in centre),
              float(best["radius"]), magnitude * corr.sign, kernel=kernel,
              direction=corr.sign, kappa=kappa, note=corr.why)
    return p, rows


def score_patch(pset: PatchSet, space: PatchSpace, env: WarehouseEnv,
                corr: Correction) -> Dict[str, Any]:
    Z = space.table(env)
    fired = pset.support(Z)
    out = addressing(fired, corr.targets, corr.protected, env.live)
    out["footprint"] = footprint(pset, Z, env.live)
    out["repair_mass"] = repair_mass(pset, Z, corr.targets)
    out["leak_mass"] = float(np.abs(pset.delta(Z))[
        corr.protected & env.live].sum())
    return out


def training_reward(env: WarehouseEnv, ev: "wh_iirl.Evaluator",
                    pset: Optional[PatchSet] = None,
                    space: Optional[PatchSpace] = None) -> np.ndarray:
    """The evaluator's scalar plus whatever the repository adds to it."""
    R = ev.reward().copy()
    if pset is not None and pset.patches:
        sp = space or pset.space
        R = R + pset.delta(sp.table(env))
    return R
