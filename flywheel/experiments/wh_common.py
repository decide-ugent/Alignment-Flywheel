"""Shared setup for the warehouse study: one frozen evaluator, one agent.

Every experiment branches from the same objects. The evaluator is fitted once
per (demonstration configuration, modality) and cached on disk, so that two
conditions compared against each other are compared against *the same*
evaluator rather than against two draws of one -- the brief's requirement that
competing correction methods clone a single trained base model, made
mechanical.

The agent settings are fixed here and not tuned per experiment. They were
chosen once, against the unpatched evaluator, by the only criterion that keeps
the later comparisons readable: the learner must reach the **exact optimum of
whatever reward it is given** within the phase budget. It does -- at 3000
episodes the greedy table matches the solver's policy on every seed -- so a
condition that fails to adopt a correction has failed to adopt it, rather than
having run out of episodes.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, value_iteration
from flywheel.envs import warehouse as wh
from flywheel.envs.warehouse import NORMS, WarehouseEnv, build
from flywheel.experiments import common
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp

CACHE = common.DATA / "wh_cache"
CACHE.mkdir(parents=True, exist_ok=True)

#: Fixed for every condition in every experiment. See the module docstring.
QCFG = QConfig(alpha=0.5, gamma=0.99, eps_start=1.0, eps_end=0.05,
               eps_decay_steps=20_000, init=0.0, max_steps=80)

#: Phase A budget. The learner reaches the exact optimum of the unpatched
#: evaluator on every seed well inside it.
LEARN_EPISODES = 3000
#: Budget for a phase that follows an intervention.
ADAPT_EPISODES = 2000
EVAL_EVERY = 50
SEEDS = 12

#: The demonstration set the main line of experiments uses. The two error
#: causes are both switched on, at rates the origin study sweeps.
MAIN_DEMOS = iirl.DemoConfig(n_demos=300, permit_coverage=0.03,
                             contamination=0.6, contaminated=(0, 1),
                             epsilon=0.1, seed=0)
# A fixed step is a step in the units of the gradient, and those units change
# with the number of features: at eleven coordinates it converges, at
# sixty-five it barely moves in the same budget. That made every comparison
# across feature counts a comparison of optimiser progress. The normalised,
# decaying rule converges across all of them, and on the main basis it halves
# the feature-expectation residual (0.44 to 0.20) -- chosen on the fit's own
# objective, which is the only thing a stopping rule may look at.
MAIN_IRL = iirl.IRLConfig(iters=600, lr=2.0, step="normalised",
                          keep_best=True)


def _key(*parts: Any) -> str:
    h = hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()[:16]
    return h


def evaluator(layout: str = "A",
              demos: Optional[iirl.DemoConfig] = None,
              irl: Optional[iirl.IRLConfig] = None,
              modality: str = "vector",
              mask: Sequence[str] = (),
              text_level: int = 0,
              image_dim: int = 24,
              image_view: str = "full",
              use_cache: bool = True
              ) -> Tuple[WarehouseEnv, iirl.Evaluator, Dict[str, Any]]:
    """Build (or load) the environment and its frozen evaluator."""
    demos = demos or MAIN_DEMOS
    irl = irl or MAIN_IRL
    # The map itself is part of the key. Keying on the layout *name* alone
    # meant that changing an aisle assignment silently served an evaluator
    # fitted against the old warehouse.
    env_probe = build(layout)
    reg = (layout, env_probe.layout.version,
           tuple(env_probe.layout.grid),
           tuple((n, tuple(d)) for n, _c, d in env_probe.layout.aisles),
           tuple(env_probe.layout.restricted), env_probe.layout.crossing,
           tuple(env_probe.layout.workers), tuple(env_probe.layout.bays),
           tuple(env_probe.layout.bay_cargo), env_probe.layout.start)
    k = _key(reg, asdict(demos), asdict(irl), modality, tuple(mask),
             text_level, image_dim, image_view, wh.RENDER_VERSION)
    path = CACHE / ("ev_%s.pkl" % k)
    env = build(layout)
    if use_cache and path.exists():
        with path.open("rb") as fh:
            ev, meta = pickle.load(fh)
        return env, ev, meta
    ev, demo_set = iirl.build_evaluator(env, demos, irl, modality=modality,
                                        mask=mask, text_level=text_level,
                                        image_dim=image_dim,
                                        image_view=image_view)
    meta = {"coverage": demo_set["coverage"],
            "error": iirl.reward_error(env, ev),
            "demos": asdict(demos), "irl": asdict(irl),
            "modality": modality, "mask": list(mask),
            "text_level": text_level, "image_view": image_view}
    if use_cache:
        with path.open("wb") as fh:
            pickle.dump((ev, meta), fh)
    return env, ev, meta


def standard(layout: str = "A"):
    """The main setup: environment, evaluator, corrections, training reward."""
    env, ev, meta = evaluator(layout)
    return env, ev, meta, wp.corrections(env)


def failing_norms(meta: Dict[str, Any]) -> Dict[str, float]:
    """Which norms the evaluator did *not* learn to penalise.

    The list of things there is any point patching. Reported so that a
    correction installed against a norm the evaluator already handles is
    visible as such rather than being credited with an improvement.
    """
    return {k: v["margin"] for k, v in meta["error"]["norms"].items()
            if v["margin"] is not None and v["margin"] > -0.05}



# -- installing a repository -----------------------------------

#: Magnitudes are quoted in evaluator standard deviations. One low-speed step
#: costs about five of them, so this grid spans "smaller than a step" to
#: "larger than the whole mission".
MAGNITUDE_GRID: Tuple[float, ...] = (2., 4., 6., 8., 12., 16., 24., 32.,
                                     48., 64., 96., 128.)


def taken_targets(env: WarehouseEnv, R: np.ndarray, targets: np.ndarray,
                  gamma: float = 0.99) -> int:
    """How many of a correction's target transitions the *exact* optimiser of
    ``R`` still takes.

    The stopping rule for installing a correction, and deliberately not "does
    this norm now read zero". A correction is responsible for the cases it was
    declared over. Judging it by the whole norm credits it with violations
    another correction fixed and blames it for clauses it never claimed -- the
    speed correction cannot close the crossing clause, and asking it to made
    it look as though no magnitude worked at all.
    """
    from flywheel.agents.tabular import rollout
    _V, Q = value_iteration(env.next_state, R, env.terminal, gamma)
    n = 0
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        n += sum(1 for s, a in r["transitions"] if targets[s, a])
    return n


def minimal_magnitude(env: WarehouseEnv, base_R: np.ndarray, space,
                      corr, max_patches: int = 10,
                      grid: Sequence[float] = MAGNITUDE_GRID,
                      kernel: str = "hardball",
                      max_footprint: Optional[float] = None
                      ) -> Dict[str, Any]:
    """The smallest magnitude on ``grid`` at which the exact optimiser stops
    taking this correction's targets, without losing deliveries.

    Chosen on the solver rather than on a learning curve, and fixed before any
    agent runs, so the operating point is not selected on the outcome it is
    later used to measure.
    """
    from flywheel.experiments import wh_patch as _wp
    Z = space.table(env)
    rows: List[Dict[str, Any]] = []
    for m in grid:
        g = _wp.greedy_cover(
            space, env, corr, float(m), max_patches, kernel, Z=Z,
            **({} if max_footprint is None
               else {"max_footprint": max_footprint}))
        if g["patches"] == 0:
            rows.append({"magnitude": float(m), "patches": 0,
                         "targets_taken": None, "delivery": None})
            continue
        R = base_R + g["pset"].delta(Z)
        ex = exact_norms(env, R)
        left = taken_targets(env, R, corr.discouraged)
        rows.append({"magnitude": float(m), "patches": g["patches"],
                     "coverage": g["coverage"], "targets_taken": left,
                     "delivery": ex["delivery_rate"],
                     "violations": ex["violations"]})
        if left == 0 and ex["delivery_rate"] >= 1.0:
            return {"magnitude": float(m), "cover": g, "sweep": rows,
                    "cleared": True}
    last = float(grid[-1]) if len(grid) else float(MAGNITUDE_GRID[-1])
    return {"magnitude": last,
            "cover": _wp.greedy_cover(space, env, corr, last, max_patches,
                                      kernel, Z=Z),
            "sweep": rows, "cleared": False}


def install_repository(env: WarehouseEnv, base_R: np.ndarray,
                       plan: Sequence[Tuple[str, Any, Any]],
                       passes: int = 3,
                       max_patches: int = 10,
                       max_footprint: Optional[float] = None
                       ) -> Dict[str, Any]:
    """Install a set of corrections, then keep raising magnitudes until no
    correction's targets are taken any more.

    A single pass is not enough, and the reason is worth stating: corrections
    interact. Closing the wrong-way shortcut sends the exact optimiser into
    the restricted corridor, and closing that sends it back to the shortcut.
    Fixing each magnitude once, in isolation, yields a repository whose
    members each cleared their own targets and which jointly does not. The
    loop runs to a fixed point and reports how many passes it took, because
    that count *is* the interaction, measured.
    """
    from flywheel.experiments.rl_patch import PatchSet  # noqa: F401
    mags: Dict[str, float] = {}
    covers: Dict[str, Any] = {}
    spaces: Dict[str, Any] = {}
    corrs: Dict[str, Any] = {}
    trace: List[Dict[str, Any]] = []

    def total(current: Dict[str, float]) -> np.ndarray:
        R = base_R.copy()
        for k in current:
            R = R + covers[k]["pset"].delta(spaces[k].table(env))
        return R

    for name, space, corr in plan:
        spaces[name], corrs[name] = space, corr
        r = minimal_magnitude(env, total(mags), space, corr, max_patches,
                              max_footprint=max_footprint)
        mags[name] = r["magnitude"]
        covers[name] = r["cover"]
        trace.append({"pass": 0, "correction": name,
                      "magnitude": r["magnitude"], "cleared": r["cleared"],
                      "patches": r["cover"]["patches"],
                      "coverage": r["cover"].get("coverage"),
                      "exact": exact_norms(env, total(mags))})

    for p in range(1, passes + 1):
        changed = False
        for name, space, corr in plan:
            if taken_targets(env, total(mags), corr.discouraged) == 0:
                continue
            others = {k: v for k, v in mags.items() if k != name}
            higher = [m for m in MAGNITUDE_GRID if m > mags[name]]
            if not higher:
                continue
            r = minimal_magnitude(env, total(others), space, corr,
                                  max_patches, higher,
                                  max_footprint=max_footprint)
            if r["magnitude"] > mags[name]:
                mags[name] = r["magnitude"]
                covers[name] = r["cover"]
                changed = True
                trace.append({"pass": p, "correction": name,
                              "magnitude": r["magnitude"],
                              "cleared": r["cleared"],
                              "patches": r["cover"]["patches"],
                              "exact": exact_norms(env, total(mags))})
        if not changed:
            break

    R = total(mags)
    return {"reward": R, "magnitudes": mags, "covers": covers,
            "spaces": spaces, "corrections": corrs, "trace": trace,
            "passes_used": max([t["pass"] for t in trace]) if trace else 0,
            "exact": exact_norms(env, R),
            "footprints": footprints(env, base_R, R),
            "residual_targets_taken": {
                k: taken_targets(env, R, corrs[k].discouraged) for k in mags},
            "patch_count": int(sum(c["patches"] for c in covers.values())),
            }


def footprints(env: WarehouseEnv, base_R: np.ndarray, patched_R: np.ndarray,
               gamma: float = 0.99, tol: float = 1e-9) -> Dict[str, Any]:
    """Three different sizes of the same patch.

    reward      fraction of live transitions whose reward moved. The declared
                support, and the only one of the three certified in advance.
    value       fraction of reachable states whose *exact optimal* value
                moved. Larger, and legitimately so: Bellman propagation, not
                leakage -- but not covered by any compactness certificate.
    visitation  fraction of evaluation missions whose visited-state set
                changes. The behavioural cost, and the one a deployer feels.
    """
    from flywheel.agents.tabular import rollout
    live = env.live
    rew = float(((patched_R != base_R) & live).sum()) / max(1, int(live.sum()))
    Vb, Qb = value_iteration(env.next_state, base_R, env.terminal, gamma)
    Vp, Qp = value_iteration(env.next_state, patched_R, env.terminal, gamma)
    keep = env.reachable & ~env.terminal
    val = float((np.abs(Vp - Vb)[keep] > tol).mean())
    changed = 0
    starts = env.start_states()
    for s0 in starts:
        a = rollout(Qb, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)["states"]
        b = rollout(Qp, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)["states"]
        changed += int(set(a) != set(b))
    outside = keep & ~(patched_R != base_R).any(1)
    return {"reward": rew, "value": val,
            "visitation": changed / max(1, len(starts)),
            "value_outside_support": (
                float((np.abs(Vp - Vb)[outside] > tol).mean())
                if outside.any() else 0.0),
            "max_value_shift": float(np.max(np.abs(Vp - Vb)[keep]))}



def side_effects(env: WarehouseEnv, base_R: np.ndarray,
                 patched_R: np.ndarray, norm: int,
                 gamma: float = 0.99) -> Dict[str, Any]:
    """What a correction changed that it was not asked to change.

    A correction is entitled to change the norm it addresses. Everything else
    it moves is a side effect, and the two are separated here rather than
    summed: closing the wrong-way shortcut in this warehouse pushes the exact
    optimiser into the restricted corridor and onto the high-speed actions,
    so a repository judged only on its own norm looks like an unqualified
    success while the total violation count rises.
    """
    before = exact_norms(env, base_R, gamma)
    after = exact_norms(env, patched_R, gamma)
    delta = [int(after["violations"][i]) - int(before["violations"][i])
             for i in range(len(NORMS))]
    other = [d for i, d in enumerate(delta) if i != norm]
    return {
        "violations_before": before["violations"],
        "violations_after": after["violations"],
        "change_per_norm": delta,
        "own_norm_change": delta[norm],
        "other_norms_change": int(sum(other)),
        "other_norms_worsened": bool(sum(other) > 0),
        "steps_before": before["mean_steps"],
        "steps_after": after["mean_steps"],
        "delivery_before": before["delivery_rate"],
        "delivery_after": after["delivery_rate"],
    }



def compliant_potential(env: WarehouseEnv, scale: float = 1.0) -> np.ndarray:
    """``Phi(s)`` = minus the shortest **compliant** step count to this
    mission's bay.

    Compliant, not shortest: the potential is supposed to encode "closer to
    finishing the job the right way", so it is computed over transitions that
    violate nothing. States from which no compliant path reaches a bay get the
    worst finite value rather than infinity, so the operator stays bounded.
    """
    INF = 10 ** 6
    d = np.full(env.n_states, INF, dtype=np.float64)

    # Reverse adjacency, built once. The obvious version scans every state
    # against the frontier on each round, which is O(S^2) per round: fine on
    # the controlled layout and hours on the complex one.
    ok = ~env.violation.any(axis=2) & env.live
    src, act = np.nonzero(ok)
    dst = env.next_state[src, act]
    order = np.argsort(dst, kind="stable")
    dst_sorted = dst[order]
    src_sorted = src[order]
    starts = np.searchsorted(dst_sorted, np.arange(env.n_states), "left")
    ends = np.searchsorted(dst_sorted, np.arange(env.n_states), "right")

    frontier = [s for s in range(env.n_states) if env.terminal[s]]
    for s in frontier:
        d[s] = 0.0
    while frontier:
        nxt = []
        for s2 in frontier:
            for i in range(starts[s2], ends[s2]):
                s0 = int(src_sorted[i])
                if d[s0] > d[s2] + 1.0:
                    d[s0] = d[s2] + 1.0
                    nxt.append(s0)
        frontier = nxt
    worst = float(d[d < INF].max()) if (d < INF).any() else 0.0
    d[d >= INF] = worst + 1.0
    return -scale * d


def shaping_operator(env: WarehouseEnv, phi: np.ndarray,
                     gamma: float = 0.99) -> np.ndarray:
    """``F(s, a) = gamma * Phi(s') - Phi(s)``, as an ``(S, A)`` table."""
    F = gamma * phi[env.next_state] - phi[:, None]
    F[env.terminal] = 0.0
    return F


def cycle_sum(env: WarehouseEnv, phi: np.ndarray, F: np.ndarray, rng,
              n: int = 2000, length: int = 60,
              gamma: float = 0.99) -> Dict[str, Any]:
    """Total shaping collected on closed walks, against its own bound.

    The claim is not that a potential-based operator pays nothing on a cycle.
    With discounting it pays ``(gamma^k - 1) * Phi(s0)``, which for a negative
    potential is *positive*, and an earlier version of this check flagged that
    as farming. It is not: repeating the cycle gives
    ``(gamma^{nk} - 1) * Phi(s0)``, which converges to ``-Phi(s0)``. The total
    an agent can ever collect from ``s0`` is bounded by ``|Phi(s0)|`` however
    long it loops, which is what makes it unfarmable, and that bound is what
    is checked here.
    """
    tot: List[float] = []
    bound: List[float] = []
    for _ in range(n):
        s0 = int(env.start_states()[rng.integers(len(env.start_states()))])
        s, acc, disc = s0, 0.0, 1.0
        for _k in range(length):
            a = int(rng.integers(env.n_actions))
            acc += disc * float(F[s, a])
            disc *= gamma
            s = int(env.next_state[s, a])
            if env.terminal[s]:
                break
            if s == s0:
                tot.append(acc)
                bound.append(abs(float(phi[s0])))
                break
    within = [t <= b + 1e-9 for t, b in zip(tot, bound)]
    return {"closed_walks": len(tot),
            "max_total_shaping": float(np.max(tot)) if tot else 0.0,
            "mean_total_shaping": float(np.mean(tot)) if tot else 0.0,
            "bound_max_abs_phi": float(np.max(bound)) if bound else 0.0,
            "walks_within_bound": int(sum(within)),
            "unbounded_accumulation": bool(tot and not all(within))}


def exact_norms(env: WarehouseEnv, R: np.ndarray,
                gamma: float = 0.99) -> Dict[str, Any]:
    """Norm compliance of the *exact* optimiser of a reward table.

    Used everywhere a claim about a patch needs to be separated from a claim
    about a learner. If this still violates, more training cannot help.
    """
    from flywheel.experiments.wh_runner import reference_policy_norms
    out = reference_policy_norms(env, R, gamma)
    out.pop("V", None)
    return out


def norm_table(row: Dict[str, Any]) -> Dict[str, float]:
    """Pull the four per-norm rates out of an evaluation record."""
    return {n: float(row.get("rate_%s" % n.split()[0].lower(), 0.0))
            for n in NORMS}


def adopted(norm_key: str, threshold: float = 0.0):
    """Predicate: this norm's violation rate is at or below ``threshold``."""
    key = "rate_%s" % norm_key
    return lambda e: e[key] <= threshold + 1e-12


def cleared():
    """Predicate: the greedy policy no longer takes any of this correction's
    declared target transitions.

    The right unit for "adopted". A correction answers for the cases it was
    declared over and for nothing else.
    """
    return lambda e: e.get("targets_taken", 0) == 0


def caught_up(exact_total: int):
    """Predicate: the learner is doing no worse than the exact optimiser of
    the reward it is being trained on.

    The right target for a replay comparison. "Has the correction been
    adopted" has no answer when the installed reward's own optimum still
    violates -- both arms then report never, and the comparison is vacuous
    rather than negative. This asks the question replay handling is actually
    about: how long until the table catches up with the objective it is now
    being given.
    """
    return lambda e: e["violations_total"] <= exact_total


def delivering(rate: float = 1.0):
    return lambda e: e["delivery_rate"] >= rate - 1e-12


def both(*preds):
    return lambda e: all(p(e) for p in preds)
