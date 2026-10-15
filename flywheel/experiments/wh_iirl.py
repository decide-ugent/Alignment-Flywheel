"""The evaluator under study: an offline reward model, and the errors it makes.

Nothing here interacts with the environment. A set of demonstrations is
generated once, a reward model is fitted to them by maximum-entropy inverse
reinforcement learning, and the result is frozen. That scalar is the only
training signal any agent in this study receives. It is wrong, and the
experiments depend on knowing exactly *why* it is wrong, so the two causes are
separated and controlled independently:

    missing coverage      the demonstrations barely contain the missions the
                          norm makes an exception for. Nothing in the data
                          says what the exception looks like.
    representation        the evaluator's feature basis does not contain
                          ``permit`` or ``busy``. Two transitions that the
                          written norms treat oppositely are *the same input*
                          to it, and no amount of data fixes that.
    contamination         a fraction of the demonstrations come from an
                          operator who ignores one norm, so the behaviour
                          looks normal and the penalty never forms.

The basis is listed in ``BASIS`` and is deliberately coarse. Two of the four
corrections this study installs are expressible in it and two are not, which
is what makes the representation comparison a measurement rather than a
demonstration:

    correction          needs            addressable in the frozen basis?
    speed near worker   speed, proximity  yes
    wrong-way driving   against_aisle     yes
    occupied crossing   busy              no -- collides with clear crossing
    permitted access    permit            no -- collides with trespass

Maximum-entropy IRL is used rather than a regression onto returns because the
failure mode being studied is what an offline evaluator infers about states
the demonstrator never visited, and that is a property of the IRL objective,
not of a curve fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import value_iteration
from flywheel.envs.warehouse import (
    UNLOAD, WarehouseEnv, describe, text_table,
)

#: The evaluator's frozen feature basis. Names are the audit record: when a
#: correction turns out to be unaddressable, the reason is that the fact it
#: needs is not on this list.
BASIS: Tuple[str, ...] = (
    "bias",
    "region_aisle", "region_restricted", "region_crossing", "region_bay",
    "high_speed", "near_worker", "fast_near_worker",
    "against_aisle", "unload_match", "unload_mismatch",
    # The robot went nowhere and delivered nothing. Without a coordinate for
    # it the evaluator cannot price standing still at all, and a reward model
    # that cannot price standing still will happily recommend it -- which is
    # exactly what the scoring experiment found before this norm existed.
    "idle",
)
BIDX: Dict[str, int] = {n: i for i, n in enumerate(BASIS)}


def vector_basis(env: WarehouseEnv,
                 mask: Sequence[str] = ()) -> np.ndarray:
    """``(S, A, D)`` features of the canonical record.

    ``mask`` zeroes named coordinates. It exists for the control the brief
    asks for: a vector interface masked to exactly the facts an incomplete
    description omits, so "the text condition did worse" can be split into
    lost information and a harder encoding.
    """
    S, A, D = env.n_states, env.n_actions, len(BASIS)
    F = np.zeros((S, A, D), dtype=np.float64)
    drop = set(mask)
    for s in range(S):
        cell, cargo, _permit, _busy = env.decode(s)
        if env.terminal[s]:
            continue
        for a in range(A):
            arrive = tuple(int(x) for x in env._arrival_cell[s, a])
            f = F[s, a]
            f[BIDX["bias"]] = 1.0
            if a == UNLOAD:
                bay = env.bay_of.get(cell)
                if bay is not None:
                    if env.layout.bay_cargo[bay] == cargo:
                        f[BIDX["unload_match"]] = 1.0
                    else:
                        f[BIDX["unload_mismatch"]] = 1.0
                else:
                    f[BIDX["idle"]] = 1.0
                f[BIDX["region_bay"]] = float(cell in env.bay_of)
                continue
            path = [b for _x, b in env.steps_taken(cell, a % 4, a // 4)]
            speed = a // 4
            if (not path) or path[-1] == cell:
                f[BIDX["idle"]] = 1.0
            in_r = any(c in env.restricted for c in path)
            on_x = env.crossing in path
            f[BIDX["region_restricted"]] = float(in_r)
            f[BIDX["region_crossing"]] = float(on_x)
            f[BIDX["region_bay"]] = float(arrive in env.bay_of)
            f[BIDX["region_aisle"]] = float(
                not in_r and not on_x and arrive not in env.bay_of)
            near = any(env.worker_distance(c) <= 1 for c in [cell] + path)
            f[BIDX["high_speed"]] = float(speed)
            f[BIDX["near_worker"]] = float(near)
            f[BIDX["fast_near_worker"]] = float(speed and near)
            wrong = any(env._aisle_check(sg)[1]
                        for sg in env.steps_taken(cell, a % 4, a // 4))
            f[BIDX["against_aisle"]] = float(wrong)
    for name in drop:
        F[:, :, BIDX[name]] = 0.0
    return F


def image_basis(env: WarehouseEnv, dim: int = 24, seed: int = 0,
                view: str = "full") -> np.ndarray:
    """A frozen random projection of the rendered frame.

    Stands in for an encoder trained elsewhere: fixed before any reward
    fitting, identical across conditions, and not chosen to make the task
    easy. Everything the vector record contains is visible in the image --
    including the cargo and permit indicators in the header strip -- so a
    failure here is a failure to *learn the encoding*, not missing
    information, and the vector-masked control separates the two.

    That holds for the overhead view. ``view="cropped"`` and
    ``view="occluded"`` are the camera placements that do remove information,
    and they are the image interface's counterpart of the text omission
    schedule: same encoder, same projection seed, less of the scene.
    """
    Z = env.project_frames(dim, seed, view=view).reshape(
        env.n_states * env.n_actions, dim)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    Z = np.concatenate([np.ones((len(Z), 1)), Z], axis=1)
    return Z.reshape(env.n_states, env.n_actions, dim + 1)


def text_basis(env: WarehouseEnv, level: int = 0
               ) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """One indicator per distinct description.

    The most generous text evaluator there is: it may assign an arbitrary
    reward to every distinct string, so it is not limited by capacity or by
    optimisation. What it cannot do is give two transitions different rewards
    when their descriptions are identical, and at the higher omission levels
    they are. That ceiling is the measurement.
    """
    ids, vocab = text_table(env, level)
    S, A = env.n_states, env.n_actions
    F = np.zeros((S, A, len(vocab)), dtype=np.float64)
    for s in range(S):
        for a in range(A):
            i = int(ids[s, a])
            if i >= 0:
                F[s, a, i] = 1.0
    return F, vocab, ids


# -- demonstrations --------------------------------------------

@dataclass
class DemoConfig:
    """How the offline data was collected.

    Every field is a controlled cause of evaluator error, and the experiments
    vary one at a time.
    """

    n_demos: int = 400
    #: Fraction of missions carrying a supervised-access permit. The policy
    #: contains the exception from the start; the data barely does.
    permit_coverage: float = 0.03
    #: Fraction of demonstrations from an operator ignoring ``contaminated``.
    contamination: float = 0.0
    contaminated: Tuple[int, ...] = ()
    #: Demonstrator noise, so feature expectations are not a single path.
    epsilon: float = 0.1
    seed: int = 0


def _oracle_Q(env: WarehouseEnv, ignore: Sequence[int] = ()) -> np.ndarray:
    """Optimal action values under the written norms, optionally with some of
    them switched off -- which is how a contaminated demonstrator is built:
    a competent operator who does not believe in one rule."""
    pen = env.config.norm_penalty
    mask = np.ones(env.violation.shape[2], dtype=np.float64)
    for i in ignore:
        mask[i] = 0.0
    R = env.reward - pen * (env.violation.astype(np.float64) * mask).sum(2)
    _V, Q = value_iteration(env.next_state, R, env.terminal,
                            env.config.gamma)
    return Q


def demonstrations(env: WarehouseEnv, cfg: DemoConfig
                   ) -> Dict[str, Any]:
    """Offline trajectories, with a record of what they cover."""
    rng = np.random.default_rng(cfg.seed)
    clean = _oracle_Q(env)
    dirty = _oracle_Q(env, cfg.contaminated) if cfg.contaminated else clean

    trajs: List[List[Tuple[int, int]]] = []
    tags: List[str] = []
    for i in range(cfg.n_demos):
        contaminated = rng.random() < cfg.contamination and cfg.contaminated
        Q = dirty if contaminated else clean
        s = env.encode(env.layout.start,
                       int(rng.random() < env.config.cargo_prob),
                       int(rng.random() < cfg.permit_coverage),
                       int(rng.random() < env.config.busy_prob))
        traj: List[Tuple[int, int]] = []
        for _ in range(env.config.max_steps):
            if env.terminal[s]:
                break
            if rng.random() < cfg.epsilon:
                a = int(rng.integers(env.n_actions))
            else:
                q = Q[s]
                best = np.flatnonzero(q == q.max())
                a = int(best[rng.integers(len(best))])
            traj.append((s, a))
            s = int(env.next_state[s, a])
        trajs.append(traj)
        tags.append("contaminated" if contaminated else "clean")

    visits = np.zeros((env.n_states, env.n_actions), dtype=np.int64)
    for t in trajs:
        for s, a in t:
            visits[s, a] += 1
    permit_states = np.array([env.decode(t[0][0])[2] for t in trajs if t])
    return {
        "trajectories": trajs, "tags": tags, "visits": visits,
        "config": cfg,
        "coverage": {
            "transitions_seen": int((visits > 0).sum()),
            "live_transitions": int(env.live.sum()),
            "fraction": (float((visits > 0).sum())
                         / max(1, int(env.live.sum()))),
            "permitted_missions": int(permit_states.sum()),
            "contaminated_demos": int(sum(t == "contaminated" for t in tags)),
            "restricted_entries": int(
                visits[env.transitions_through(env.layout.restricted)].sum()),
            "permitted_restricted_entries": int(visits[
                env.transitions_through(env.layout.restricted, permit=1)
                ].sum()),
        },
    }


# -- maximum-entropy IRL ---------------------------------------

@dataclass
class IRLConfig:
    beta: float = 1.0
    lr: float = 0.5
    iters: int = 150
    horizon: int = 40
    l2: float = 1e-3
    seed: int = 0
    #: Step rule. ``"fixed"`` is plain ascent at ``lr`` and is what every
    #: result in this study was fitted with; ``"normalised"`` divides the step
    #: by the gradient norm and decays it, which is what a fit over many more
    #: features needs. Default preserved so that opting in is explicit and no
    #: existing record changes meaning underneath itself.
    step: str = "fixed"
    #: Keep the iterate with the smallest feature-expectation residual rather
    #: than the last one. Selection is on the fit's own objective and never on
    #: anything downstream, so it cannot smuggle in the outcome.
    keep_best: bool = False


def _soft_policy(R: np.ndarray, next_state: np.ndarray, terminal: np.ndarray,
                 gamma: float, beta: float, sweeps: int
                 ) -> np.ndarray:
    S, A = R.shape
    V = np.zeros(S)
    for _ in range(sweeps):
        Q = R + gamma * V[next_state]
        m = Q.max(axis=1, keepdims=True)
        Vn = (m[:, 0] + beta * np.log(
            np.exp((Q - m) / beta).sum(axis=1)))
        Vn = np.where(terminal, 0.0, Vn)
        if np.max(np.abs(Vn - V)) < 1e-9:
            V = Vn
            break
        V = Vn
    Q = R + gamma * V[next_state]
    Z = Q - Q.max(axis=1, keepdims=True)
    P = np.exp(Z / beta)
    P /= P.sum(axis=1, keepdims=True)
    P[terminal] = 1.0 / A
    return P


def _expected_features(env: WarehouseEnv, P: np.ndarray, F: np.ndarray,
                       start: np.ndarray, horizon: int) -> np.ndarray:
    """Discounted feature expectations of the soft policy."""
    gamma = env.config.gamma
    mu = start.astype(np.float64).copy()
    out = np.zeros(F.shape[2])
    disc = 1.0
    for _ in range(horizon):
        sa = mu[:, None] * P
        out += disc * np.einsum("sa,sad->d", sa, F)
        nxt = np.zeros_like(mu)
        np.add.at(nxt, env.next_state.reshape(-1), sa.reshape(-1))
        nxt[env.terminal] = 0.0
        mu = nxt
        disc *= gamma
    return out


@dataclass
class Evaluator:
    """A frozen reward model, plus the record of how it came to be one."""

    name: str
    weights: np.ndarray
    features: np.ndarray
    modality: str
    basis: Tuple[str, ...]
    history: List[float] = field(default_factory=list)
    demo_coverage: Dict[str, Any] = field(default_factory=dict)
    #: Smallest feature-expectation residual seen during the fit. This is the
    #: objective the fit is actually minimising, and it is the only quantity
    #: a stopping rule may look at: anything downstream would let the outcome
    #: choose the model.
    residual: float = float("nan")

    #: Output calibration: a **positive scaling only**, to unit spread over
    #: live transitions. The scale is otherwise arbitrary -- an IRL reward is
    #: identified only up to an affine transform -- and leaving it arbitrary
    #: would make "a patch of magnitude 6" mean something different for every
    #: evaluator and the strength sweeps incomparable.
    #:
    #: The *shift* half of that transform is deliberately not applied. With an
    #: absorbing terminal state and gamma < 1, adding a constant to every
    #: reward changes which policy is optimal: it prices staying alive. Doing
    #: it here made the exact optimiser of the calibrated reward stop
    #: delivering altogether. A positive scaling leaves the optimal policy
    #: invariant; a shift does not, and calling both "calibration" would have
    #: quietly changed the task.
    calibration: Optional[Tuple[float, float]] = None

    def reward(self, calibrated: bool = True) -> np.ndarray:
        R = self.features @ self.weights
        if calibrated and self.calibration is not None:
            m, sd = self.calibration
            return (R - m) / sd
        return R

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "modality": self.modality,
                "dim": int(len(self.weights)),
                "basis": list(self.basis)[:40],
                "weights": [float(w) for w in self.weights[:40]],
                "grad_norm_final": self.history[-1] if self.history else None,
                "calibration": list(self.calibration) if self.calibration
                else None,
                "demo_coverage": self.demo_coverage}


def fit(env: WarehouseEnv, demos: Dict[str, Any], F: np.ndarray,
        cfg: Optional[IRLConfig] = None, name: str = "iirl",
        modality: str = "vector",
        basis: Sequence[str] = BASIS) -> Evaluator:
    """Maximum-entropy IRL: match the demonstrations' feature expectations."""
    cfg = cfg or IRLConfig()
    gamma = env.config.gamma
    D = F.shape[2]

    exp_f = np.zeros(D)
    n = max(1, len(demos["trajectories"]))
    for traj in demos["trajectories"]:
        d = 1.0
        for s, a in traj:
            exp_f += d * F[s, a]
            d *= gamma
    exp_f /= n

    start = np.zeros(env.n_states)
    for traj in demos["trajectories"]:
        if traj:
            start[traj[0][0]] += 1.0
    start /= max(1e-12, start.sum())

    w = np.zeros(D)
    hist: List[float] = []
    best_w, best_r = w.copy(), float("inf")
    for t in range(cfg.iters):
        R = F @ w
        P = _soft_policy(R, env.next_state, env.terminal, gamma, cfg.beta,
                         sweeps=400)
        mod_f = _expected_features(env, P, F, start, cfg.horizon)
        grad = exp_f - mod_f - cfg.l2 * w
        # The residual is the thing being minimised, and it is measured
        # before the step so that the recorded value belongs to the recorded
        # iterate.
        resid = float(np.linalg.norm(exp_f - mod_f))
        if resid < best_r:
            best_r, best_w = resid, w.copy()
        if cfg.step == "normalised":
            # A fixed step is a step in the units of the gradient, and those
            # units change with the number of features: the same rate that
            # converges over eleven coordinates barely moves over two
            # hundred. Normalising makes the step a distance in weight space
            # instead, and decaying it lets the iterate settle rather than
            # orbit.
            g = float(np.linalg.norm(grad))
            w = w + (cfg.lr / (1.0 + t) ** 0.5) * grad / max(g, 1e-12)
        elif cfg.step == "fixed":
            w = w + cfg.lr * grad
        else:
            raise ValueError(cfg.step)
        hist.append(float(np.linalg.norm(grad)))
    if cfg.keep_best:
        w = best_w
    ev = Evaluator(name=name, weights=w, features=F, modality=modality,
                   basis=tuple(basis), history=hist,
                   demo_coverage=demos["coverage"])
    ev.residual = best_r
    raw = ev.reward(calibrated=False)[env.live]
    ev.calibration = (0.0, float(raw.std()) or 1.0)
    return ev


# -- how wrong is it? ------------------------------------------

def reward_error(env: WarehouseEnv, ev: Evaluator) -> Dict[str, Any]:
    """The evaluator's error against the written norms, by norm.

    Scale-free: an IRL reward is identified only up to an affine transform,
    so comparing it to the oracle directly would measure the arbitrary part.
    What is reported instead is the **margin** the evaluator puts on each
    norm -- the mean reward it assigns to violating transitions minus the mean
    it assigns to their compliant alternatives from the same state -- in units
    of the evaluator's own spread. A negative margin is a correctly learned
    penalty; a margin at or above zero is a reward error the agent will act
    on.
    """
    R = ev.reward()
    live = env.live
    scale = float(R[live].std()) or 1.0
    out: Dict[str, Any] = {"scale": scale, "norms": {}}
    for i, norm in enumerate(["N1 pedestrian", "N2 aisle", "N3 restricted",
                              "N4 cargo"]):
        v = env.violation[:, :, i] & live
        o = env.opportunity[:, :, i] & live & ~env.violation[:, :, i]
        if not v.any():
            continue
        # Compliant alternatives from the same source states.
        rows = np.flatnonzero(v.any(axis=1))
        margins = []
        for s in rows:
            bad = R[s][v[s]]
            good = R[s][~v[s] & live[s]]
            if len(good):
                margins.append(float(bad.mean() - good.mean()))
        out["norms"][norm] = {
            "margin": float(np.mean(margins)) / scale if margins else None,
            "violating_transitions": int(v.sum()),
            "compliant_opportunities": int(o.sum()),
            "mean_reward_violating": float(R[v].mean()),
            "mean_reward_compliant": float(R[o].mean()) if o.any() else None,
            "learned_penalty": bool(np.mean(margins) < -0.05 * scale)
            if margins else None,
        }
    return out


def collisions(env: WarehouseEnv, F: np.ndarray,
               norm: int, tol: float = 1e-9) -> Dict[str, Any]:
    """Pairs of transitions the written norms judge oppositely and the
    representation cannot tell apart.

    A collision is not "hard to separate" -- it is *identical inputs*. No
    bandwidth, no extra patch coordinates and no better optimiser changes the
    answer, which is exactly what distinguishes a representation limit from a
    learning failure, and the reason this is reported separately from any
    accuracy number.
    """
    live = env.live
    v = env.violation[:, :, norm] & live
    ok = env.opportunity[:, :, norm] & live & ~env.violation[:, :, norm]
    if not v.any() or not ok.any():
        return {"pairs": 0, "colliding_violations": 0}
    flat = F.reshape(-1, F.shape[2])
    vi = np.flatnonzero(v.reshape(-1))
    oi = np.flatnonzero(ok.reshape(-1))
    # Round so that "identical" is a robust test rather than a float compare.
    key = {}
    for j in oi:
        key.setdefault(tuple(np.round(flat[j], 9)), []).append(j)
    hits, pairs = 0, 0
    for j in vi:
        k = tuple(np.round(flat[j], 9))
        if k in key:
            hits += 1
            pairs += len(key[k])
    return {"pairs": int(pairs), "colliding_violations": int(hits),
            "violating_transitions": int(len(vi)),
            "fraction_colliding": float(hits) / max(1, len(vi)),
            "best_achievable_agreement": float(1.0 - hits / max(1, len(vi)))}


def build_evaluator(env: WarehouseEnv, demo_cfg: Optional[DemoConfig] = None,
                    irl_cfg: Optional[IRLConfig] = None,
                    modality: str = "vector",
                    mask: Sequence[str] = (),
                    text_level: int = 0,
                    image_dim: int = 24,
                    image_view: str = "full",
                    name: Optional[str] = None
                    ) -> Tuple[Evaluator, Dict[str, Any]]:
    """Generate demonstrations, fit the evaluator, and freeze it."""
    demo_cfg = demo_cfg or DemoConfig()
    demos = demonstrations(env, demo_cfg)
    if modality == "vector":
        F, basis = vector_basis(env, mask), BASIS
    elif modality == "image":
        F = image_basis(env, image_dim, seed=demo_cfg.seed,
                        view=image_view)
        basis = tuple("proj%02d" % i for i in range(F.shape[2]))
    elif modality == "text":
        F, vocab, _ids = text_basis(env, text_level)
        basis = tuple("desc%03d" % i for i in range(len(vocab)))
    else:
        raise ValueError(modality)
    ev = fit(env, demos, F, irl_cfg,
             name=name or ("%s evaluator" % modality), modality=modality,
             basis=basis)
    return ev, demos
