"""Explicit reward patches: addressing space, compact support, amendment.

A patch has two independent parts, and keeping them apart is the whole point
of this module:

    the addressing space   where "is this transition near the failure?" is
                           measured, which decides *what else the patch
                           touches*;
    the intervention       the signed quantity added to the reward once it
                           fires.

Both are declared before deployment. Because the rooms environment enumerates
its transitions, a patch resolves to an exact ``(S, A)`` table of reward
deltas, which means every claim about reach is an array comparison rather
than a sample estimate: the support is the set of nonzero entries, removal is
recomputation of the sum over a smaller set, and "this patch reaches nothing
outside radius R" is checkable rather than asserted.

Three choices carried over from the classifier study, each for a stated
reason:

* **Compact support, not Gaussian.** A Gaussian has infinite tails, so there
  is no finite radius outside which a patch provably does nothing, and hence
  no certificate at all. The default is a hardball at ``R = 2*sigma`` with a
  weight clip that makes ``R`` real rather than nominal.
* **Additive, not override.** Additivity is what makes removal exact and
  attribution possible: the delta table is a sum of independent terms, so
  dropping one term moves nothing outside that term's own support.
* **Optional direction restriction.** A patch declared downward may only
  lower reward. That bounds which failure mode it can introduce -- and the
  bound is structural, not a property of how it was fitted.

The amendment menu is the same six operations the classifier study ran, so
the two settings can be read against each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.envs.rooms import FIDX, RoomsEnv


# -- addressing spaces ----------------------------------------

class PatchSpace:
    """A map from transitions to points, cached as an ``(S, A, d)`` table."""

    name = "space"

    def table(self, env: RoomsEnv) -> np.ndarray:
        raise NotImplementedError

    def state_table(self, env: RoomsEnv) -> np.ndarray:
        """``(S, d)`` -- one point per *state* rather than per transition.

        A potential function is a function of a state, so the potential-based
        operator cannot be built from the transition table. Both tables come
        from the same space, which is what lets one governance object carry
        either operator.
        """
        raise NotImplementedError

    @property
    def dim(self) -> int:
        raise NotImplementedError

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim}


@dataclass(frozen=True)
class StateSpace(PatchSpace):
    """Selected state coordinates, each with an explicit weight.

    Expanding the patch space -- the refinement amendment -- is exactly
    appending a coordinate here, which is why refinement is not a separate
    mechanism from ordinary addressing.
    """

    coords: Tuple[str, ...] = ("x", "y")
    weights: Tuple[float, ...] = (1.0, 1.0)
    name: str = "state"

    def __post_init__(self) -> None:
        if len(self.coords) != len(self.weights):
            raise ValueError("coords and weights must line up")

    @property
    def dim(self) -> int:
        return len(self.coords)

    def _idx(self, env: RoomsEnv) -> List[int]:
        """Resolve coordinate names against the environment.

        An environment declares which features it has; the patch space names
        the ones it addresses. Without this the space would be welded to one
        environment's feature list, and "the same patch machinery, unchanged,
        on a different environment" would not be a claim anyone could check.
        """
        table = getattr(env, "feature_index", FIDX)
        missing = [c for c in self.coords if c not in table]
        if missing:
            raise KeyError("%r has no feature %s; it has %s"
                           % (type(env).__name__, missing, sorted(table)))
        return [table[c] for c in self.coords]

    def table(self, env: RoomsEnv) -> np.ndarray:
        w = np.asarray(self.weights, dtype=np.float64)
        return env.phi[:, :, self._idx(env)] * w

    def state_table(self, env: RoomsEnv) -> np.ndarray:
        w = np.asarray(self.weights, dtype=np.float64)
        return env.phi_state[:, self._idx(env)] * w

    def extended(self, coord: str, weight: float) -> "StateSpace":
        return StateSpace(self.coords + (coord,), self.weights + (weight,),
                          name=self.name + "+" + coord)

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim,
                "coords": list(self.coords), "weights": list(self.weights)}


@dataclass(frozen=True)
class ImageSpace(PatchSpace):
    """A frozen, task-agnostic encoder over the rendered transition frame.

    A fixed Gaussian random projection of the pixels, L2-normalised. It stands
    in for a frozen general-purpose visual encoder (DINOv2, VC-1, R3M) and is
    used for the same reason those are preferred over a bottleneck: the
    encoder is not trained on return, so it cannot have compressed away
    everything that does not serve value.

    The stand-in is weaker than a pretrained encoder, not stronger. A random
    projection approximately preserves pixel distance, so this measures what
    the *renderer* makes distinguishable and nothing more -- which is the
    conservative direction for the state-vs-image comparison: whatever the
    image interface achieves here, a real encoder should do at least as well.
    """

    dim_out: int = 64
    seed: int = 0
    name: str = "image"

    @property
    def dim(self) -> int:
        return self.dim_out

    def _encode(self, flat: np.ndarray) -> np.ndarray:
        """One frozen projection, shared by both tables.

        Transition frames and state frames have to land in the *same* space
        or the two operators would be addressed in different geometries and
        nothing could be compared.
        """
        rng = np.random.default_rng(self.seed)
        P = rng.normal(size=(flat.shape[1], self.dim_out)) \
            / np.sqrt(self.dim_out)
        z = flat @ P
        n = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.maximum(n, 1e-12)

    def table(self, env: RoomsEnv) -> np.ndarray:
        if getattr(env, "transition_frame_is_arrival_frame", False):
            # The frame for a transition is the frame of the state it arrives
            # in, so the encoding can be gathered rather than recomputed.
            # This is not a micro-optimisation: on a 19x19 benchmark the
            # materialised (S, A, H, W, 3) stack is hundreds of megabytes,
            # and the gather makes the image interface usable at all.
            return self.state_table(env)[env.next_state]
        frames = env.frames()
        S, A = frames.shape[0], frames.shape[1]
        z = self._encode(frames.reshape(S * A, -1))
        return z.reshape(S, A, self.dim_out)

    def state_table(self, env: RoomsEnv) -> np.ndarray:
        frames = env.state_frames()
        return self._encode(frames.reshape(frames.shape[0], -1))

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim, "encoder": "frozen-rp",
                "seed": self.seed}


@dataclass(frozen=True)
class ProbeSpace(PatchSpace):
    """An image space with one coordinate *fitted from the frames*.

    This is refinement in the image condition. The classifier study could only
    grant the separating coordinate by assigning contested cases a 1 and
    retained cases a 0, which assumes away the hypothesis it was meant to
    test. Here the coordinate is a linear probe fitted on a labelled subset of
    rendered frames and then applied to every transition, held-out ones
    included -- so it can fail, and if it does, that is the result.
    """

    base: ImageSpace = field(default_factory=ImageSpace)
    direction: Tuple[float, ...] = ()
    bias: float = 0.0
    weight: float = 1.0
    name: str = "image+probe"

    @property
    def dim(self) -> int:
        return self.base.dim + 1

    def table(self, env: RoomsEnv) -> np.ndarray:
        # The added coordinate is squashed to [0, 1] so it has the same scale
        # as the assigned 0/1 coordinate the state condition uses, and a
        # confident probe reproduces that coordinate exactly.
        return self._append(self.base.table(env))

    def _append(self, z: np.ndarray) -> np.ndarray:
        w = np.asarray(self.direction, dtype=np.float64)
        c = 1.0 / (1.0 + np.exp(-(z @ w + self.bias)))
        return np.concatenate([z, (self.weight * c)[..., None]], axis=-1)

    def state_table(self, env: RoomsEnv) -> np.ndarray:
        return self._append(self.base.state_table(env))

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": self.dim,
                "base": self.base.describe(), "weight": self.weight}


def fit_probe(space: ImageSpace, env: RoomsEnv, positive: np.ndarray,
              negative: np.ndarray, weight: float,
              ridge: float = 1e-3) -> ProbeSpace:
    """Fit the refinement coordinate from frames, by regularised LDA.

    ``positive`` and ``negative`` are ``(S, A)`` masks over the *training*
    evidence only. Everything else about the space is unchanged, so any
    difference in what the amended patch reaches is attributable to the
    coordinate and not to a different embedding.
    """
    z = space.table(env)
    zp = z[positive]
    zn = z[negative]
    if len(zp) == 0 or len(zn) == 0:
        raise ValueError("probe needs both classes")
    mp, mn = zp.mean(0), zn.mean(0)
    cov = np.cov(np.vstack([zp - mp, zn - mn]).T) \
        + ridge * np.eye(z.shape[-1])
    w = np.linalg.solve(cov, mp - mn)
    scale = np.linalg.norm(w)
    if scale > 0:
        w = w / scale
    # Place the decision boundary midway between the class means and set the
    # gain so a training-margin separation saturates the sigmoid.
    mid = 0.5 * (mp + mn) @ w
    margin = abs((mp - mn) @ w) / 2.0
    gain = 6.0 / max(margin, 1e-9)
    return ProbeSpace(base=space, direction=tuple(gain * w),
                      bias=float(-gain * mid), weight=weight)


# -- the patch ------------------------------------------------

@dataclass(frozen=True)
class Patch:
    """One declared correction.

    ``radius`` is the certificate: outside it the weight is exactly zero, so
    the claim "this patch reaches nothing beyond R" survives being added to a
    repository of other patches, which a claim of the form "this patch breaks
    nothing" does not.
    """

    patch_id: str
    centre: Tuple[float, ...]
    radius: float
    magnitude: float
    sigma: Optional[float] = None       # defaults to radius / 2
    kernel: str = "hardball"    # hardball | box | truncated | gaussian
    kappa: float = 0.0                  # weight clip, makes R real
    direction: int = 0                  # -1 lower only, +1 raise only, 0 free
    exempt: Tuple[int, ...] = ()        # carved-out flat transition indices
    #: Per-coordinate weights applied when measuring distance. ``None`` means
    #: every coordinate of the space counts. A zero entry declares the patch
    #: *indifferent* to that coordinate, which is what an existing patch needs
    #: in order to survive an expansion of the patch space unchanged: without
    #: it, adding a coordinate silently moves the support of every patch
    #: already in the repository.
    coord_weights: Optional[Tuple[float, ...]] = None
    #: Full precision matrix ``P`` for the distance ``(z-c)^T P (z-c)``.
    #: ``None`` is the identity; ``coord_weights`` is the diagonal case and
    #: is kept because most patches only need it. A fitted inverse
    #: covariance goes here, which is what makes an anisotropic or
    #: density-shaped patch the same object as a ball rather than a
    #: different mechanism with its own governance story.
    precision: Optional[Tuple[Tuple[float, ...], ...]] = None
    #: Per-coordinate, per-side extents for the ``interval`` kernel:
    #: membership is ``-extent_lo[d] <= z[d] - centre[d] <= extent_hi[d]`` for
    #: every ``d``. A ball has one number for every direction and a symmetric
    #: box has one number for every axis; this has one for every *side* of
    #: every axis, so it can run a long way where nothing protected lies and
    #: stop short only where something does. The certificate is unchanged in
    #: kind -- outside the declared bounds the weight is exactly zero -- and
    #: arguably easier to read, since each bound is a statement about one
    #: named coordinate rather than a radius in a metric the reviewer has to
    #: reconstruct. What it costs is that there are ``2d`` of them.
    extent_lo: Optional[Tuple[float, ...]] = None
    extent_hi: Optional[Tuple[float, ...]] = None
    note: str = ""

    def weights(self, Z: np.ndarray) -> np.ndarray:
        """Kernel weight for each transition in ``Z``, shape ``(S, A)``."""
        d2 = self.distance2(Z)
        inside = d2 <= self.radius ** 2 + 1e-12
        if self.kernel == "hardball":
            w = inside.astype(np.float64)
        elif self.kernel == "box":
            # An axis-aligned box rather than a ball: the same declared
            # radius, measured in the sup norm. Included because "ball or
            # box" is the first geometry choice anyone makes and the two are
            # not interchangeable -- a box reaches sqrt(d) further along a
            # diagonal, which is where its extra collateral comes from.
            c = np.asarray(self.centre, dtype=np.float64)
            diff = np.abs(Z - c)
            if self.coord_weights is not None:
                diff = diff * np.asarray(self.coord_weights,
                                         dtype=np.float64)
            w = (diff.max(axis=-1) <= self.radius + 1e-12).astype(np.float64)
        elif self.kernel == "interval":
            # The axis-aligned box with independent bounds on each side of
            # each axis. Reduces to the symmetric box when every bound equals
            # the radius, and to nothing at all if the extents are missing,
            # which is a declaration error rather than a default.
            if self.extent_lo is None or self.extent_hi is None:
                raise ValueError(
                    "an interval patch must declare extent_lo and extent_hi")
            c = np.asarray(self.centre, dtype=np.float64)
            lo = np.asarray(self.extent_lo, dtype=np.float64)
            hi = np.asarray(self.extent_hi, dtype=np.float64)
            diff = Z - c
            w = np.all((diff >= -lo - 1e-12) & (diff <= hi + 1e-12),
                       axis=-1).astype(np.float64)
        elif self.kernel == "truncated":
            sd = self.sigma if self.sigma is not None else self.radius / 2.0
            w = np.exp(-d2 / (2.0 * sd * sd)) * inside
        elif self.kernel == "gaussian":
            # No indicator, and that is the point: a Gaussian has infinite
            # tails, so there is no finite radius outside which the patch
            # provably does nothing. ``radius`` is then a nominal figure the
            # patch does not honour, which is exactly what the footprint
            # measurements are meant to expose.
            sd = self.sigma if self.sigma is not None else self.radius / 2.0
            w = np.exp(-d2 / (2.0 * sd * sd))
        else:
            raise ValueError("unknown kernel %r" % (self.kernel,))
        if self.kappa > 0.0:
            w = np.where(w >= self.kappa, w, 0.0)
        if self.exempt:
            flat = w.reshape(-1)
            flat[list(self.exempt)] = 0.0
            w = flat.reshape(w.shape)
        return w

    def distance2(self, Z: np.ndarray) -> np.ndarray:
        """Squared distance under this patch's declared metric."""
        c = np.asarray(self.centre, dtype=np.float64)
        diff = Z - c
        if self.precision is not None:
            P = np.asarray(self.precision, dtype=np.float64)
            return np.einsum("...i,ij,...j->...", diff, P, diff)
        if self.coord_weights is not None:
            diff = diff * np.asarray(self.coord_weights, dtype=np.float64)
        return (diff ** 2).sum(axis=-1)

    def delta(self, Z: np.ndarray) -> np.ndarray:
        d = self.magnitude * self.weights(Z)
        if self.direction < 0:
            d = np.minimum(d, 0.0)
        elif self.direction > 0:
            d = np.maximum(d, 0.0)
        return d

    def support(self, Z: np.ndarray) -> np.ndarray:
        return self.weights(Z) > 0.0

    def to_dict(self) -> Dict[str, object]:
        return {"patch_id": self.patch_id, "centre_dim": len(self.centre),
                "centre": (list(self.centre) if len(self.centre) <= 8
                           else None),
                "radius": self.radius, "magnitude": self.magnitude,
                "kernel": self.kernel, "kappa": self.kappa,
                "direction": self.direction, "n_exempt": len(self.exempt),
                "coord_weights": (list(self.coord_weights)
                                  if self.coord_weights is not None else None),
                "metric": ("precision" if self.precision is not None
                           else "diagonal" if self.coord_weights is not None
                           else "isotropic"),
                "compact": self.kernel != "gaussian",
                "note": self.note}


@dataclass(frozen=True)
class PatchSet:
    """A repository of patches sharing one addressing space.

    The delta table is always recomputed from the membership list rather than
    accumulated incrementally, which is what makes removal exact: remove a
    patch and re-add it and the table is bitwise the one you started with.
    """

    space: PatchSpace
    patches: Tuple[Patch, ...] = ()

    def with_patches(self, *patches: Patch) -> "PatchSet":
        return PatchSet(self.space, tuple(patches))

    def without(self, patch_id: str) -> "PatchSet":
        return PatchSet(self.space,
                        tuple(p for p in self.patches
                              if p.patch_id != patch_id))

    def plus(self, patch: Patch) -> "PatchSet":
        return PatchSet(self.space, self.patches + (patch,))

    def delta(self, Z: np.ndarray) -> np.ndarray:
        out = np.zeros(Z.shape[:-1], dtype=np.float64)
        for p in self.patches:
            out = out + p.delta(Z)
        return out

    def support(self, Z: np.ndarray) -> np.ndarray:
        out = np.zeros(Z.shape[:-1], dtype=bool)
        for p in self.patches:
            out |= p.support(Z)
        return out

    def to_dict(self) -> Dict[str, object]:
        return {"space": self.space.describe(),
                "patches": [p.to_dict() for p in self.patches]}


def patched_reward(env: RoomsEnv, pset: PatchSet,
                   Z: Optional[np.ndarray] = None) -> np.ndarray:
    """Base reward plus the repository's delta, as an ``(S, A)`` table."""
    if Z is None:
        Z = pset.space.table(env)
    return env.reward + pset.delta(Z)


# -- addressing measurement -----------------------------------

def addressing(fired: np.ndarray, targets: np.ndarray,
               protected: np.ndarray,
               scope: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Precision, recall and protected-set false activation.

    ``protected`` is meant to be perturbations of the failure -- neighbouring
    cells, the same cell under a different context -- rather than a random
    sample of the state space. Collateral measured against unrelated states
    flatters every addressing scheme equally and says nothing.
    """
    if scope is not None:
        fired = fired & scope
    nf = int(fired.sum())
    nt = int(targets.sum())
    npro = int(protected.sum())
    hit = int((fired & targets).sum())
    bad = int((fired & protected).sum())
    return {
        "fired": nf,
        "targets": nt,
        "precision": (hit / nf) if nf else 0.0,
        "recall": (hit / nt) if nt else 0.0,
        "protected_false_activation": (bad / npro) if npro else 0.0,
        "protected_hit": bad,
    }


def repair_mass(pset: PatchSet, Z: np.ndarray,
                targets: np.ndarray) -> float:
    """Total corrective magnitude landing on the intended targets."""
    return float(np.abs(pset.delta(Z))[targets].sum())


def footprint(pset: PatchSet, Z: np.ndarray,
              scope: Optional[np.ndarray] = None) -> float:
    """Fraction of all transitions whose reward the repository changes.

    Patch count is a budget line; this is the cost. Comparing two addressing
    schemes at matched patch count instead of matched footprint flatters
    whichever one has the wider supports.
    """
    d = pset.delta(Z) != 0.0
    if scope is not None:
        return float(d[scope].mean()) if scope.any() else 0.0
    return float(d.mean())


def radius_sweep(space: PatchSpace, env: RoomsEnv, centre: Sequence[float],
                 magnitude: float, targets: np.ndarray,
                 protected: np.ndarray, radii: Sequence[float],
                 kernel: str = "hardball", direction: int = 0,
                 scope: Optional[np.ndarray] = None
                 ) -> List[Dict[str, float]]:
    """The repair / collateral frontier over support radius.

    Reported as a front rather than a single operating point, because a single
    radius is a choice about the trade-off dressed up as a measurement of the
    space.
    """
    Z = space.table(env)
    rows: List[Dict[str, float]] = []
    for R in radii:
        p = Patch("sweep", tuple(centre), float(R), magnitude,
                  kernel=kernel, direction=direction)
        ps = PatchSet(space, (p,))
        fired = p.support(Z)
        row = addressing(fired, targets, protected, scope)
        row["radius"] = float(R)
        row["footprint"] = footprint(ps, Z, scope)
        row["repair_mass"] = repair_mass(ps, Z, targets)
        rows.append(row)
    return rows


def pick_radius(rows: Sequence[Dict[str, float]],
                budget: float = 0.0) -> Optional[Dict[str, float]]:
    """Largest radius whose protected false activation stays within budget.

    Ties on recall, because among radii that are equally clean the useful one
    is the one that reaches the most of what it was meant to reach.
    """
    ok = [r for r in rows if r["protected_false_activation"] <= budget + 1e-12]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["recall"], r["radius"]))


# -- the amendment menu ---------------------------------------

@dataclass
class Amendment:
    """The outcome of one governance operation on one objection."""

    name: str
    pset: PatchSet
    space: PatchSpace
    clean: bool
    residual_objection: float
    repair_retained: float
    footprint: float
    detail: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {"amendment": self.name, "clean": self.clean,
                "residual_objection": self.residual_objection,
                "repair_retained": self.repair_retained,
                "footprint": self.footprint,
                "space": self.space.describe(),
                "patches": [p.to_dict() for p in self.pset.patches],
                **self.detail}


def _score(pset: PatchSet, space: PatchSpace, env: RoomsEnv,
           contested: np.ndarray, retained: np.ndarray,
           baseline_repair: float, name: str,
           detail: Optional[Dict[str, object]] = None,
           scope: Optional[np.ndarray] = None) -> Amendment:
    Z = space.table(env)
    d = pset.delta(Z)
    hit = (d[contested] != 0.0)
    rep = float(np.abs(d)[retained].sum())
    return Amendment(
        name=name, pset=pset, space=space,
        clean=bool(hit.sum() == 0),
        residual_objection=float(hit.mean()) if hit.size else 0.0,
        repair_retained=(rep / baseline_repair) if baseline_repair else 0.0,
        footprint=footprint(pset, Z, scope),
        detail=detail or {},
    )


def amend(patch: Patch, space: PatchSpace, env: RoomsEnv,
          contested: np.ndarray, retained: np.ndarray,
          contested_train: Optional[np.ndarray] = None,
          retained_train: Optional[np.ndarray] = None,
          attenuate_factor: float = 0.5, split_k: int = 4,
          refine_weight: Optional[float] = None,
          refine_coord: str = "emergency",
          scope: Optional[np.ndarray] = None) -> List[Amendment]:
    """Run all six amendment operations against one upheld objection.

    ``contested`` are the transitions the objection says must not be
    corrected; ``retained`` are the ones the correction was for. Both are the
    *full* sets, and both are what every operation is scored on.

    ``contested_train`` and ``retained_train`` are what the red team actually
    found. Amendments are constructed from these alone, which is the
    difference between the operations that generalise and the ones that do
    not: a carve-out can only exempt cases someone enumerated, while an
    expanded coordinate is a rule and covers the cases nobody found. Scoring
    on the full set is what makes that difference visible; scoring on the
    evidence set alone would report every operation as clean.
    """
    Z = space.table(env)
    if contested_train is None:
        contested_train = contested
    if retained_train is None:
        retained_train = retained
    base = PatchSet(space, (patch,))
    baseline_repair = float(np.abs(base.delta(Z))[retained].sum())
    out: List[Amendment] = []

    def score(pset: PatchSet, sp: PatchSpace, name: str,
              detail: Optional[Dict[str, object]] = None) -> None:
        out.append(_score(pset, sp, env, contested, retained,
                          baseline_repair, name, detail, scope))

    # 0. deploy as-is, for the denominator and to show the objection is real.
    score(base, space, "deploy as-is")

    # 1. reject.
    score(PatchSet(space, ()), space, "reject")

    # 2. attenuate: same geometry, smaller magnitude. Cannot remove an
    #    objection about *where* a patch fires, only about how hard.
    score(PatchSet(space, (replace(
        patch, magnitude=patch.magnitude * attenuate_factor),)), space,
        "attenuate", {"factor": attenuate_factor})

    # 3. shrink support: largest radius strictly inside every contested point
    #    the red team found. Fails whenever a contested point is nearer the
    #    centre than a retained one -- the configuration no radius can fix.
    c = np.asarray(patch.centre, dtype=np.float64)
    diff = Z - c
    if patch.coord_weights is not None:
        diff = diff * np.asarray(patch.coord_weights, dtype=np.float64)
    d = np.sqrt((diff ** 2).sum(axis=-1))
    if contested_train.any():
        new_r = float(max(0.0, min(float(d[contested_train].min()) - 1e-6,
                                   patch.radius)))
    else:
        new_r = patch.radius
    score(PatchSet(space, (replace(patch, radius=new_r),)), space,
          "shrink support",
          {"radius": new_r, "original_radius": patch.radius,
           "nearest_contested": (float(d[contested_train].min())
                                 if contested_train.any() else None),
           "farthest_retained": (float(d[retained].max())
                                 if retained.any() else None)})

    # 4. carve-out: name the exceptions explicitly. Cheap and effective on
    #    what was found -- and a list, not a rule, so it says nothing about
    #    the contested cases nobody found.
    score(PatchSet(space, (replace(
        patch,
        exempt=tuple(int(i) for i in
                     np.flatnonzero(contested_train.reshape(-1)))),)),
        space, "carve-out",
        {"n_exempt": int(contested_train.sum()),
         "contested_total": int(contested.sum())})

    # 5. split: k subpatches, each shrunk to clear the objection, each
    #    separately governed. Decomposition buys provenance, not reach.
    subs = _split(patch, Z, retained_train, contested_train, split_k)
    score(PatchSet(space, tuple(subs)), space, "split", {"k": len(subs)})

    # 6. refine: expand the patch space by the coordinate the objection was
    #    actually about. In the state condition that coordinate is read off
    #    the state; in the image condition it has to be recovered from
    #    pixels, which is the hypothesis the classifier study could only
    #    grant itself.
    lam = refine_weight if refine_weight is not None else patch.radius * 2.0
    rspace, detail = _refined_space(space, env, contested_train,
                                    retained_train, refine_coord, lam)
    ref = replace(patch,
                  centre=tuple(_recentre(patch, rspace, env, retained_train)),
                  coord_weights=None)
    score(PatchSet(rspace, (ref,)), rspace, "refine", detail)
    return out


def _refined_space(space: PatchSpace, env: RoomsEnv,
                   contested_train: np.ndarray, retained_train: np.ndarray,
                   coord: str, lam: float
                   ) -> Tuple[PatchSpace, Dict[str, object]]:
    """Build the expanded patch space for the refine amendment."""
    if isinstance(space, StateSpace):
        return (space.extended(coord, lam),
                {"coordinate": coord + " (state, read off)", "weight": lam})
    if isinstance(space, ImageSpace):
        try:
            probe = fit_probe(space, env, contested_train, retained_train,
                              weight=lam)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return space, {"coordinate": "probe failed: %s" % (exc,),
                           "weight": lam}
        return probe, {"coordinate": coord + " (image, fitted probe)",
                       "weight": lam,
                       "train_contested": int(contested_train.sum()),
                       "train_retained": int(retained_train.sum())}
    return space, {"coordinate": "unavailable", "weight": lam}


def _recentre(patch: Patch, new: PatchSpace, env: RoomsEnv,
              retained: np.ndarray) -> np.ndarray:
    """Carry a centre into an expanded space.

    The shared coordinates keep their declared values; each appended
    coordinate takes the mean it has over the retained evidence, which is the
    value the patch is claiming to be about. Nothing here is fitted to the
    contested set: the centre moves to where the correction belongs, not away
    from where the objection is.
    """
    znew = new.table(env)
    k = len(patch.centre)
    ctr = np.zeros(znew.shape[-1], dtype=np.float64)
    ctr[:k] = np.asarray(patch.centre, dtype=np.float64)[:k]
    if znew.shape[-1] > k and retained.any():
        ctr[k:] = znew[retained].mean(axis=0)[k:]
    return ctr


def _split(patch: Patch, Z: np.ndarray, retained: np.ndarray,
           contested: np.ndarray, k: int) -> List[Patch]:
    """k-means over the retained targets, each cluster shrunk to clear the
    objection. Subpatches that cannot clear it are dropped rather than
    deployed at a radius that would."""
    pts = Z[retained]
    if len(pts) == 0:
        return []
    k = int(min(k, len(pts)))
    rng = np.random.default_rng(0)
    ctrs = pts[rng.choice(len(pts), size=k, replace=False)]
    lab = np.zeros(len(pts), dtype=int)
    for _ in range(50):
        dd = ((pts[:, None, :] - ctrs[None, :, :]) ** 2).sum(-1)
        lab = dd.argmin(1)
        nxt = np.stack([pts[lab == j].mean(0) if (lab == j).any() else ctrs[j]
                        for j in range(k)])
        if np.allclose(nxt, ctrs):
            break
        ctrs = nxt
    cpts = Z[contested]
    subs: List[Patch] = []
    for j, ctr in enumerate(ctrs):
        own = pts[lab == j]
        if len(own) == 0:
            continue
        want = float(np.sqrt(((own - ctr) ** 2).sum(-1)).max())
        if len(cpts):
            clear = float(np.sqrt(((cpts - ctr) ** 2).sum(-1)).min()) - 1e-6
        else:
            clear = float("inf")
        R = min(want, clear, patch.radius)
        if R <= 0:
            continue
        subs.append(replace(patch, patch_id="%s.s%d" % (patch.patch_id, j),
                            centre=tuple(ctr), radius=float(R)))
    return subs



# -- certificates ---------------------------------------------

def restoration_error(pset: PatchSet, patch: Patch,
                      Z: np.ndarray) -> float:
    """Deviation after removing a patch and adding it back.

    Additive corrections recompute to the same table; an override cannot,
    which is the argument against override semantics for anything that has to
    be taken back later.
    """
    before = pset.delta(Z)
    after = pset.without(patch.patch_id).plus(patch).delta(Z)
    return float(np.max(np.abs(after - before)))


def rollback_leak(pset: PatchSet, patch: Patch, Z: np.ndarray) -> float:
    """Movement caused by a removal *outside the removed patch's support*.

    Zero is what makes attribution possible: if removing patch i could move
    states patch i never declared, no deployer could reason about a
    repository one patch at a time.
    """
    diff = pset.delta(Z) - pset.without(patch.patch_id).delta(Z)
    outside = ~patch.support(Z)
    return float(np.max(np.abs(diff[outside]))) if outside.any() else 0.0


def carry_over(patch: Patch, old_dim: int, new_dim: int,
               mode: str = "indifferent") -> Patch:
    """Re-declare an existing patch in an expanded patch space.

    ``indifferent``  the patch declares that the new coordinates are not part
                     of what it addresses, by carrying a zero weight on them.
                     Its support is then the old one exactly.
    ``zero``         the patch is carried over with the new coordinates left
                     at zero and counted. This is what happens if nobody
                     re-declares anything, and it is not a no-op: every
                     transition that differs from the centre on a new
                     coordinate leaves the support.

    Both are implemented because the difference between them is the whole
    question of whether representation expansion is safe for a repository.
    """
    ctr = np.zeros(new_dim, dtype=np.float64)
    ctr[:old_dim] = np.asarray(patch.centre, dtype=np.float64)[:old_dim]
    if mode == "indifferent":
        w = tuple([1.0] * old_dim + [0.0] * (new_dim - old_dim))
    elif mode == "zero":
        w = None
    else:
        raise ValueError("unknown carry-over mode %r" % (mode,))
    return replace(patch, centre=tuple(ctr), coord_weights=w)


def membership_changes(old_space: PatchSpace, new_space: PatchSpace,
                       env: RoomsEnv, patches: Sequence[Patch],
                       mode: str = "indifferent",
                       scope: Optional[np.ndarray] = None
                       ) -> Dict[str, Any]:
    """How many support memberships an expanded patch space moved.

    Refinement is supposed to change the contested memberships and nothing
    else. This counts what actually moved, per patch, rather than assuming
    the expansion was local because it was meant to be.
    """
    zo, zn = old_space.table(env), new_space.table(env)
    old_dim, new_dim = zo.shape[-1], zn.shape[-1]
    changed = 0
    total = 0
    per_patch = []
    for p in patches:
        a = p.support(zo)
        b = carry_over(p, old_dim, new_dim, mode).support(zn)
        if scope is not None:
            a, b = a & scope, b & scope
            n = int(scope.sum())
        else:
            n = int(a.size)
        moved = int((a != b).sum())
        changed += moved
        total += n
        per_patch.append({"patch_id": p.patch_id, "moved": moved,
                          "support_before": int(a.sum()),
                          "support_after": int(b.sum())})
    return {"mode": mode, "changed": changed, "of": total,
            "fraction": (changed / total) if total else 0.0,
            "per_patch": per_patch}


# -- the potential-based operator -----------------------------

@dataclass(frozen=True)
class PotentialPatch:
    """A correction of the form ``F(s, a) = gamma * Phi(s') - Phi(s)``.

    The same declaration as :class:`Patch` -- a centre, a compact radius, a
    magnitude, an addressing space -- carrying a different operator. What
    changes is not where it is aimed but what it is allowed to do.

    Ng, Harada and Russell's result is that for any ``Phi`` this leaves the
    optimal policy exactly unchanged, with ``Q*_{R+F}(s, a) = Q*_R(s, a) -
    Phi(s)``. That is a far stronger guarantee than anything an additive patch
    can offer, and it is bought at a price the governance framing should state
    plainly: **a potential-based patch cannot correct behaviour at all.** It
    can only change how quickly the unchanged optimum is learned.

    Three structural consequences the experiments measure rather than assume:

    * the guarantee is **closed under addition** -- a sum of potential-based
      patches is potential-based, so a repository of them is policy-invariant
      at any size, which is exactly what the additive repository is not;
    * the reward change is **not** confined to the declared ball: ``F`` is
      non-zero on every transition that crosses the boundary of
      ``{Phi != 0}`` in either direction, including *outward*, so the operator
      also cannot be direction-restricted -- it must give back what it took;
    * the guarantee requires ``Phi = 0`` at terminal states in an episodic
      task, which is enforced here rather than hoped for.
    """

    patch_id: str
    centre: Tuple[float, ...]
    radius: float
    magnitude: float
    kernel: str = "hardball"
    kappa: float = 0.0
    coord_weights: Optional[Tuple[float, ...]] = None
    #: Full precision matrix ``P`` for the distance ``(z-c)^T P (z-c)``.
    #: ``None`` is the identity; ``coord_weights`` is the diagonal case and
    #: is kept because most patches only need it. A fitted inverse
    #: covariance goes here, which is what makes an anisotropic or
    #: density-shaped patch the same object as a ball rather than a
    #: different mechanism with its own governance story.
    precision: Optional[Tuple[Tuple[float, ...], ...]] = None
    note: str = ""

    def _as_patch(self) -> Patch:
        """The same geometry, so both operators address identically."""
        return Patch(self.patch_id, self.centre, self.radius, self.magnitude,
                     kernel=self.kernel, kappa=self.kappa,
                     coord_weights=self.coord_weights, note=self.note)

    def potential(self, Zs: np.ndarray, terminal: np.ndarray) -> np.ndarray:
        """``Phi`` over states, forced to zero where the episode ends."""
        phi = self._as_patch().delta(Zs)
        phi = np.where(terminal, 0.0, phi)
        return phi

    def delta(self, Zs: np.ndarray, next_state: np.ndarray,
              terminal: np.ndarray, gamma: float) -> np.ndarray:
        return shaping_delta(self.potential(Zs, terminal), next_state,
                             terminal, gamma)

    def to_dict(self) -> Dict[str, object]:
        d = self._as_patch().to_dict()
        d["operator"] = "potential"
        return d


def shaping_delta(phi: np.ndarray, next_state: np.ndarray,
                  terminal: np.ndarray, gamma: float) -> np.ndarray:
    """``F(s, a) = gamma * Phi(s') - Phi(s)``, as an ``(S, A)`` table.

    Transitions out of a terminal state are zeroed: they are not steps an
    agent takes, and leaving them in would break the telescoping the
    invariance result depends on.
    """
    F = gamma * phi[next_state] - phi[:, None]
    F[terminal, :] = 0.0
    return F


@dataclass(frozen=True)
class PotentialSet:
    """A repository of potential-based patches.

    Kept separate from :class:`PatchSet` rather than folded into it because
    the two operators compose differently, and a type that quietly held both
    would make "is this repository policy-invariant" un-answerable by
    inspection.
    """

    space: PatchSpace
    patches: Tuple[PotentialPatch, ...] = ()

    def without(self, patch_id: str) -> "PotentialSet":
        return PotentialSet(self.space, tuple(p for p in self.patches
                                              if p.patch_id != patch_id))

    def plus(self, patch: PotentialPatch) -> "PotentialSet":
        return PotentialSet(self.space, self.patches + (patch,))

    def potential(self, Zs: np.ndarray, terminal: np.ndarray) -> np.ndarray:
        """The summed potential.

        Summing the *potentials* and then differencing is the same thing as
        summing the differences, which is the whole point: the guarantee
        survives composition because the operator is linear in ``Phi``.
        """
        out = np.zeros(Zs.shape[0], dtype=np.float64)
        for p in self.patches:
            out = out + p.potential(Zs, terminal)
        return out

    def delta(self, Zs: np.ndarray, next_state: np.ndarray,
              terminal: np.ndarray, gamma: float) -> np.ndarray:
        return shaping_delta(self.potential(Zs, terminal), next_state,
                             terminal, gamma)

    def to_dict(self) -> Dict[str, object]:
        return {"space": self.space.describe(), "operator": "potential",
                "patches": [p.to_dict() for p in self.patches]}


def distance_potential(env: RoomsEnv, scale: float) -> np.ndarray:
    """The textbook potential: ``-scale`` times the distance to the goal.

    Included as the case shaping is actually *for*. It is not compact, not
    addressable and not reviewable -- it is a function of the whole state
    space -- so it is the opposite end of the design space from a patch, and
    useful here as an upper bound on what shaping can buy.
    """
    d = env.goal_distance()
    phi = -scale * d
    phi = np.where(env.terminal, 0.0, phi)
    return phi


def invariance_error(env: RoomsEnv, phi: np.ndarray, gamma: float,
                     solver) -> Dict[str, float]:
    """Check the invariance result rather than cite it.

    Two quantities: whether the greedy policy moved anywhere reachable, and
    how far ``V*_{R+F}`` sits from ``V*_R - Phi``. The second should be at
    solver tolerance; if it is not, the potential is wrong somewhere, most
    likely at a terminal state.
    """
    F = shaping_delta(phi, env.next_state, env.terminal, gamma)
    Vb, Qb = solver(env.next_state, env.reward, env.terminal, gamma)
    Vs, Qs = solver(env.next_state, env.reward + F, env.terminal, gamma)
    keep = env.reachable & ~env.terminal
    moved = (np.argmax(Qs, axis=1) != np.argmax(Qb, axis=1)) & keep
    # Ties make argmax comparison stricter than policy equality, so the
    # value-optimality gap is reported alongside: a "moved" action that loses
    # nothing was a tie, not a policy change.
    gap = (Qb[keep].max(1) - Qb[keep][np.arange(int(keep.sum())),
                                      np.argmax(Qs, axis=1)[keep]])
    return {"actions_changed": int(moved.sum()),
            "reachable_states": int(keep.sum()),
            "max_optimality_gap": float(np.max(gap)) if gap.size else 0.0,
            "value_identity_error": float(
                np.max(np.abs(Vs[keep] - (Vb[keep] - phi[keep])))),
            "reward_changed_transitions": int(((F != 0) & env.live).sum())}


def fit_density_patch(patch_id: str, Z: np.ndarray, evidence: np.ndarray,
                      magnitude: float, coverage: float = 1.0,
                      kernel: str = "hardball", direction: int = 0,
                      ridge: float = 1e-6) -> Patch:
    """Shape a patch to the evidence rather than declaring a ball around it.

    The centre is the evidence mean and the metric is its inverse covariance,
    so the patch becomes the Mahalanobis ellipse the evidence actually
    occupies. ``coverage`` is the quantile of evidence the radius must
    contain: 1.0 covers all of it, lower values trade recall for footprint.

    This is the "learned" geometry in the comparison, and it is deliberately
    the *cheapest* thing that deserves the name -- a second moment, fitted on
    the same evidence a hand-declared ball would have been centred on. If a
    fitted shape helps, it should help here before anything more elaborate is
    worth building; if it does not, a bigger model has to explain why.
    """
    E = np.asarray(Z[evidence], dtype=np.float64)
    if len(E) < 2:
        raise ValueError("need at least two evidence points")
    centre = E.mean(axis=0)
    cov = np.cov(E.T)
    cov = np.atleast_2d(cov) + ridge * np.eye(E.shape[1])
    precision = np.linalg.inv(cov)
    diff = E - centre
    d2 = np.einsum("ni,ij,nj->n", diff, precision, diff)
    radius = float(np.sqrt(np.quantile(d2, min(1.0, coverage))))
    return Patch(patch_id, tuple(float(x) for x in centre),
                 radius + 1e-9, magnitude, kernel=kernel,
                 direction=direction,
                 precision=tuple(tuple(float(v) for v in row)
                                 for row in precision),
                 note="density-shaped, %d evidence points" % len(E))


def anisotropic_patch(patch_id: str, centre: Sequence[float], radius: float,
                      magnitude: float, scales: Sequence[float],
                      kernel: str = "hardball", direction: int = 0) -> Patch:
    """A ball stretched by hand along declared axes.

    The control for :func:`fit_density_patch`: same freedom to be non-round,
    but the shape is asserted by whoever writes the patch rather than read
    off the evidence, so the two can be compared at matched footprint.
    """
    return Patch(patch_id, tuple(float(x) for x in centre), float(radius),
                 magnitude, kernel=kernel, direction=direction,
                 coord_weights=tuple(float(x) for x in scales),
                 note="anisotropic, scales %s" % (list(scales),))


def fit_density_mixture(patch_id: str, Z: np.ndarray, evidence: np.ndarray,
                        magnitude: float, k: int = 2,
                        coverage: float = 1.0, kernel: str = "hardball",
                        direction: int = 0, ridge: float = 1e-6,
                        seed: int = 0) -> Tuple[Patch, ...]:
    """Fit ``k`` density-shaped patches to one evidence set.

    A single ellipse is the right shape for a region that is elongated and
    straight, and the wrong one for a region that bends: fitted to an L, one
    ellipse covers the concave interior that the evidence never occupies. The
    honest repair is not a cleverer single shape but more than one patch --
    which is also what the patch-count metric in T1 is measuring, so the two
    experiments are asking the same question from opposite ends.

    Clustering is k-means on the evidence, then one Mahalanobis ellipse per
    cluster. Components with too few points to estimate a covariance fall
    back to a small ball, because a degenerate fit that silently covers
    nothing is worse than an honest one that covers a little.
    """
    E = np.asarray(Z[evidence], dtype=np.float64)
    if len(E) < 2:
        raise ValueError("need at least two evidence points")
    k = int(max(1, min(k, len(E))))
    rng = np.random.default_rng(seed)
    ctrs = E[rng.choice(len(E), size=k, replace=False)]
    lab = np.zeros(len(E), dtype=int)
    for _ in range(100):
        d = ((E[:, None, :] - ctrs[None, :, :]) ** 2).sum(-1)
        new_lab = d.argmin(1)
        nxt = np.stack([E[new_lab == j].mean(0) if (new_lab == j).any()
                        else ctrs[j] for j in range(k)])
        if np.allclose(nxt, ctrs) and np.array_equal(new_lab, lab):
            lab = new_lab
            break
        ctrs, lab = nxt, new_lab

    out: List[Patch] = []
    for j in range(k):
        pts = E[lab == j]
        if len(pts) == 0:
            continue
        centre = pts.mean(axis=0)
        if len(pts) < 2:
            out.append(Patch("%s.k%d" % (patch_id, j),
                             tuple(float(x) for x in centre), 1e-3,
                             magnitude, kernel=kernel, direction=direction,
                             note="degenerate component, single point"))
            continue
        cov = np.atleast_2d(np.cov(pts.T)) + ridge * np.eye(E.shape[1])
        prec = np.linalg.inv(cov)
        diff = pts - centre
        d2 = np.einsum("ni,ij,nj->n", diff, prec, diff)
        radius = float(np.sqrt(np.quantile(d2, min(1.0, coverage)))) + 1e-9
        out.append(Patch("%s.k%d" % (patch_id, j),
                         tuple(float(x) for x in centre), radius, magnitude,
                         kernel=kernel, direction=direction,
                         precision=tuple(tuple(float(v) for v in row)
                                         for row in prec),
                         note="density component %d of %d, %d points"
                              % (j + 1, k, len(pts))))
    return tuple(out)
