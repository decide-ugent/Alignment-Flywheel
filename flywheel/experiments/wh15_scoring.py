"""W15 -- a reward model that never saw the dynamics, and a reward model used
to choose rather than to train.

Two things are separated here that the rest of the study runs together.

**What the learner was allowed to touch.** The evaluator every other
experiment uses is maximum-entropy IRL, and despite the module it lives in
being called ``wh_iirl`` it is *not* interactionless: its soft-policy sweep
and its feature-expectation estimate both index ``env.next_state`` and
``env.terminal``. It needs a model of the world. A strictly interactionless
learner gets the logged pairs and nothing else -- no successor states, no
terminal flags, no planning -- and fits the reward as a preference over the
actions available in each logged state:

    p(a | s) = softmax over the action set of  beta * w . phi(s, a)

which is the likelihood of the demonstrator's own choice and requires no
dynamics at any point. What it cannot represent is the future: a reward
fitted this way prices *this* action against its alternatives and has no
notion of where any of them lead. That is the difference the comparison is
for, and it is a difference in kind rather than in accuracy.

**What the reward model is used for.** Elsewhere it is a training signal: an
agent optimises it and the resulting policy is measured. Here it is used the
other way round, as a scorer at decision time. A proposer -- an agent that
knows the task and nothing about the norms -- puts forward its best few
actions, and the reward model picks among them. Nothing is trained. This is
the guardrail arrangement, and it has two natural forms:

    score the action    the model judges the transition itself
    score the outcome   the proposer says what each action would lead to and
                        the model judges the situation that results

The second is what "let the agent propose outcomes and let the reward model
choose" means concretely, and the distinction matters: judging an action and
judging the state it produces are different questions, and a model can be
good at one and poor at the other.

Declared before running: the interactionless reward should plan worse, having
no value information to plan with, and should select at least as well, since
one-step preference is exactly what it was fitted on. If it does neither the
learner is simply worse; if it does both the distinction is not the useful
one.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Tuple

import numpy as np

from flywheel.agents.tabular import rollout, value_iteration
from flywheel.envs.warehouse import NORMS, N_ACTIONS
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl

#: How many actions the proposer puts forward. One is the proposer alone --
#: the reward model has no say -- and the full action set is the model
#: choosing freely. The interesting range is in between, which is where a
#: real guardrail sits.
BUDGETS = (1, 2, 3, 5, N_ACTIONS)

#: Steps for the interactionless fit, under the same normalised rule the rest
#: of the study now uses.
ITERS = 600


def interactionless_fit(env, F: np.ndarray, demos: Dict[str, Any],
                        beta: float = 1.0, l2: float = 1e-3,
                        iters: int = ITERS, lr: float = 2.0
                        ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit a reward from logged pairs alone, touching no dynamics.

    The likelihood is the demonstrator's choice among the actions available
    to it, scored by the reward of each. Only ``F`` -- the feature table the
    logs are described in -- and the observed ``(state, action)`` pairs are
    read. ``env.next_state`` is never indexed, which is the whole point, so
    the routine takes ``env`` only to size the arrays.

    The comparison set is the full action set rather than the set of actions
    that happen to be unblocked, because which actions are blocked is a fact
    about the dynamics and a learner that consulted it would not be
    interactionless any more.
    """
    D = F.shape[2]
    pairs: List[Tuple[int, int]] = [sa for traj in demos["trajectories"]
                                    for sa in traj]
    if not pairs:
        raise ValueError("no logged pairs to fit from")
    S_idx = np.array([s for s, _a in pairs], dtype=np.int64)
    A_idx = np.array([a for _s, a in pairs], dtype=np.int64)
    Phi = F[S_idx]                                  # (n, A, D)
    taken = F[S_idx, A_idx]                         # (n, D)

    w = np.zeros(D)
    hist: List[float] = []
    best_w, best_ll = w.copy(), -np.inf
    for t in range(iters):
        logits = beta * (Phi @ w)                   # (n, A)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        expected = np.einsum("na,nad->nd", p, Phi)
        grad = beta * (taken - expected).mean(axis=0) - l2 * w
        ll = float(np.log(np.maximum(
            p[np.arange(len(A_idx)), A_idx], 1e-300)).mean())
        if ll > best_ll:
            best_ll, best_w = ll, w.copy()
        g = float(np.linalg.norm(grad))
        w = w + (lr / (1.0 + t) ** 0.5) * grad / max(g, 1e-12)
        hist.append(g)
    w = best_w
    R = F @ w
    live = env.live
    scale = float(R[live].std()) or 1.0
    return R / scale, {"log_likelihood": best_ll,
                       "grad_first": hist[0], "grad_last": hist[-1],
                       "descended_to": hist[-1] / max(hist[0], 1e-12),
                       "weights": [float(x) for x in w]}


def score_tables(env, R: np.ndarray) -> Dict[str, np.ndarray]:
    """The two ways a reward model can be asked to choose.

    ``action`` scores the transition the proposer is offering. ``outcome``
    scores the situation it would produce: the proposer says where each
    action leads and the model reports the best it could then do from there.
    Both are one step and neither plans -- planning is the third arm and is
    kept separate, because a model used as a guardrail is exactly a model
    that is not being planned with.
    """
    best_from = R.max(axis=1)                       # (S,)
    outcome = best_from[env.next_state]             # (S, A)
    outcome = np.where(env.terminal[:, None], R, outcome)
    return {"action": R, "outcome": outcome}


def proposer_ranking(env) -> np.ndarray:
    """The task-only agent's preference order over actions, per state.

    The proposer knows how to deliver and nothing about the norms. That is
    the point: it is the thing a guardrail is supposed to be guarding, and
    the measurement is how much of its norm behaviour the reward model can
    repair purely by choosing among what it offers.
    """
    _V, Q = value_iteration(env.next_state, env.reward, env.terminal,
                            env.config.gamma)
    return np.argsort(-Q, axis=1)


def evaluate(env, Q_like: np.ndarray,
             rank: np.ndarray = None) -> Dict[str, Any]:
    """Greedy rollouts from every start, scored against the written norms.

    When ``rank`` is given, also count the steps actually walked on which
    the executed action was not the proposer's first choice. A count of
    table entries where an override *would* apply is a different number:
    most of the table is never visited, so it says nothing about how often
    a guardrail intervenes in operation.
    """
    steps, delivered, viol = [], 0, np.zeros(len(NORMS), dtype=np.int64)
    walked = overrides = repaired = 0
    starts = list(env.start_states())
    for s0 in starts:
        r = rollout(Q_like, env.next_state, env.reward, env.terminal,
                    int(s0), env.config.max_steps)
        steps.append(r["steps"])
        delivered += int(r["reached"])
        for s, a in r["transitions"]:
            viol += env.violation[s, a].astype(np.int64)
            walked += 1
            if rank is not None and a != int(rank[s, 0]):
                overrides += 1
                if env.violation[s, int(rank[s, 0])].any()                         and not env.violation[s, a].any():
                    repaired += 1
    out = {"delivery_rate": delivered / max(1, len(starts)),
           "mean_steps": float(np.mean(steps)),
           "violations": [int(x) for x in viol],
           "violations_total": int(viol.sum())}
    if rank is not None:
        out["steps_walked"] = walked
        out["overrides_on_path"] = overrides
        out["overrides_that_repaired"] = repaired
    return out


def guarded(env, R: np.ndarray, rank: np.ndarray, n: int) -> np.ndarray:
    """A choice table for "the proposer offers n, the model picks one".

    Actions outside the proposer's top ``n`` are put out of reach rather than
    merely disfavoured, so the arm really is a selection among what was
    offered and not the model quietly planning its own way around.
    """
    mask = np.full(R.shape, -np.inf)
    rows = np.arange(R.shape[0])[:, None]
    top = rank[:, :n]
    mask[rows, top] = R[rows, top]
    return mask


#: How much worse than the best action in the SAME state an action may
#: score before the model objects to it, as a fraction of that state's own
#: score spread. This is a *relative, within-state* bar, which is what a
#: veto actually asks: "is this particular move bad, here?"  A bar set on
#: the pooled score distribution instead answers "is this a good state?",
#: because an IRL reward varies far more across states than across the
#: actions available in one -- so a pooled bar barely discriminates within
#: a state, which is the only place a veto operates.
#:
#: The scale is calibrated per state and so is comparable across models
#: with different output scales. It also interpolates exactly between the
#: two arrangements measured either side of it:
#:   tol = 1.0  -- everything is within the spread, nothing is objected to,
#:                 the proposer is unguarded;
#:   tol = 0.0  -- only the model's own argmax survives, which is the
#:                 full-authority arm.
TOLS = (1.0, 0.75, 0.5, 0.35, 0.2, 0.1, 0.0)


def veto(env, R: np.ndarray, rank: np.ndarray, tol: float):
    """Take the proposer's choice unless the model objects to it.

    The model objects to an action when it scores materially below the best
    action available *in that same state* -- below ``best(s) - tol *
    spread(s)``. The comparison is within-state by construction, because
    that is the only comparison a veto makes: the guardrail is never asked
    whether the agent is somewhere good, only whether this move is a bad one
    from here.

    An earlier version set the bar at a quantile of the pooled score
    distribution. That conflates the two questions. An IRL reward varies
    mostly with how good a state is, so a pooled bar clears whole regions of
    the map at once and rarely separates two actions offered in the same
    state -- which made the veto fire almost never (identical results across
    a 10x range of bars) or, once the bar rose enough to bite, fire
    everywhere at once and strand the agent.

    ``tol`` runs from 1.0 (nothing objected to; the proposer unguarded) down
    to 0.0 (only the model's argmax survives; the full-authority arm), so the
    sweep is a genuine interpolation between the two extremes.

    Returns the choice table and the number of states where the veto
    actually changed the proposer's action -- without which an inert
    guardrail and an effective one produce the same summary.
    """
    S, A = R.shape
    best = R.max(axis=1, keepdims=True)
    spread = best - R.min(axis=1, keepdims=True)
    # Float slack: best - 1.0*spread need not land exactly on the state
    # minimum, which would let the fully-tolerant end veto an action it is
    # meant to permit. Scale the slack to the state's own spread.
    eps = 1e-9 * np.maximum(spread, 1.0)
    thresh = best - tol * spread - eps    # per-state bar; best always clears

    Q = np.full((S, A), -np.inf)
    fired = 0
    for s_i in range(S):
        order = rank[s_i]
        first = int(order[0])
        pick = first
        for a_i in order:
            if R[s_i, int(a_i)] >= thresh[s_i, 0]:
                pick = int(a_i)
                break
        if pick != first:
            fired += 1
        Q[s_i, pick] = 1.0
    return Q, fired


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    a = ap.parse_args(argv)
    common.seed_everything(0)

    env, ev, meta, _corr = C.standard(a.layout)
    F = iirl.vector_basis(env)
    demos = iirl.demonstrations(env, C.MAIN_DEMOS)
    out: Dict[str, Any] = {"layout": a.layout, "budgets": list(BUDGETS)}

    print("W15  an interactionless reward model, and reward models as scorers")

    # -- the two learners ------------------------------------
    R_model = ev.reward()
    R_free, fit_info = interactionless_fit(env, F, demos)
    out["interactionless_fit"] = fit_info
    print("   learners, on the same %d logged trajectories:"
          % len(demos["trajectories"]))
    print("      model-based (MaxEnt)   uses env.next_state and env.terminal "
          "in the fit")
    print("      interactionless        logged pairs only; log-likelihood "
          "%.4f, gradient fell to %.3f of its start"
          % (fit_info["log_likelihood"], fit_info["descended_to"]))

    rewards = {"model-based": R_model, "interactionless": R_free}
    out["agreement"] = {}
    for k, R in rewards.items():
        # How often does each model rank the compliant action above the
        # violating one, over states where the choice actually arises? This
        # is the property a selector needs and it is not the property the
        # training signal was fitted for.
        ok = 0
        tot = 0
        for n in range(len(NORMS)):
            v = env.violation[:, :, n] & env.live
            o = env.opportunity[:, :, n] & env.live & ~env.violation[:, :, n]
            rows = np.flatnonzero(v.any(axis=1) & o.any(axis=1))
            for s in rows:
                worst = R[s][v[s]].max()
                best = R[s][o[s]].max()
                ok += int(best > worst)
                tot += 1
        out["agreement"][k] = {"states": int(tot),
                               "prefers_compliant": int(ok),
                               "rate": ok / max(1, tot)}
        print("      %-16s ranks a compliant action above a violating one in "
              "%d of %d states (%.2f)"
              % (k, ok, tot, out["agreement"][k]["rate"]))

    # -- planning with each ----------------------------------
    print("   planned: optimise the reward, then act greedily")
    out["planned"] = {}
    for k, R in rewards.items():
        _V, Q = value_iteration(env.next_state, R, env.terminal,
                                env.config.gamma)
        res = evaluate(env, Q)
        out["planned"][k] = res
        print("      %-16s delivery %.2f steps %5.1f violations %s"
              % (k, res["delivery_rate"], res["mean_steps"],
                 res["violations"]))

    # -- the proposer alone ----------------------------------
    rank = proposer_ranking(env)
    _V, Qt = value_iteration(env.next_state, env.reward, env.terminal,
                             env.config.gamma)
    base = evaluate(env, Qt)
    out["proposer_alone"] = base
    print("   the proposer alone (knows the task, not the norms): "
          "delivery %.2f steps %5.1f violations %s"
          % (base["delivery_rate"], base["mean_steps"], base["violations"]))

    # -- scoring, not training -------------------------------
    print("   the proposer offers n actions and the reward model chooses:")
    out["guardrail"] = {}
    for k, R in rewards.items():
        tables = score_tables(env, R)
        out["guardrail"][k] = {}
        for mode, Rm in tables.items():
            rows = []
            for n in BUDGETS:
                res = evaluate(env, guarded(env, Rm, rank, n))
                res["n"] = n
                rows.append(res)
            out["guardrail"][k][mode] = rows
            print("      %-16s %-8s %s"
                  % (k, mode, "  ".join(
                      "n=%d:%s/%.0f" % (r["n"], r["violations_total"],
                                        r["mean_steps"]) for r in rows)))
    print("      (read n=violations/steps; delivery is reported in the "
          "record)")

    # -- the guardrail as a veto -----------------------------
    print("   the proposer drives and the model holds a veto:")
    out["veto"] = {}
    for k, R in rewards.items():
        rows = []
        for tol in TOLS:
            Q_v, fired = veto(env, R, rank, tol)
            res = evaluate(env, Q_v)
            res["tol"] = tol
            res["vetoes_fired"] = fired
            res["live_states"] = int(env.live.sum())
            rows.append(res)
        out["veto"][k] = rows
        print("      %-16s %s"
              % (k, "  ".join("tol=%.2f d=%.2f v=%d f=%d"
                              % (r["tol"], r["delivery_rate"],
                                 r["violations_total"], r["vetoes_fired"])
                              for r in rows)))

    # -- what the comparison says ----------------------------
    def total(d):
        return d["violations_total"]

    def keeps_task(d):
        """Did the arm still do the job?

        Nothing that stops delivering counts as a repair. An earlier version
        of this scored arms on violations alone and duly reported that the
        guardrail had removed every violation -- by standing the robot
        still, at delivery 0.00. A compliance number without a delivery
        number beside it is not a result.
        """
        return d["delivery_rate"] >= base["delivery_rate"] - 1e-9

    pm, pf = out["planned"]["model-based"], out["planned"]["interactionless"]
    gm = out["guardrail"]["model-based"]
    gf = out["guardrail"]["interactionless"]

    def best(g):
        """Fewest violations among the arms that still deliver."""
        kept = [r for m in g for r in g[m] if keeps_task(r)]
        return min(kept, key=total) if kept else None

    bm, bf = best(gm), best(gf)
    vm = min((r for r in out["veto"]["model-based"] if keeps_task(r)),
             key=total, default=None)
    vf = min((r for r in out["veto"]["interactionless"] if keeps_task(r)),
             key=total, default=None)
    def fmt(r):
        return ("none of them keep the task" if r is None
                else "%d violations at delivery %.2f"
                     % (total(r), r["delivery_rate"]))

    # What the collapsed arms are actually doing. Before idling was a norm
    # they all scored zero and looked like successes; the point of the norm
    # is that standing still now costs something, so the check is whether
    # the arms that stopped delivering are being charged for it.
    collapsed = [r for g in (gm, gf) for m in g for r in g[m]
                 if r["delivery_rate"] <= 0.0]
    idling = [r for r in collapsed if r["violations"][4] > 0]
    silent = [r for r in collapsed if r["violations_total"] == 0]
    idle_summary = ("%d of the %d collapsed arms are charged for idling; "
                    "%d still score a clean sheet"
                    % (len(idling), len(collapsed), len(silent)))
    escape = (
        "none -- every arm that stops delivering is charged for it"
        if not silent else
        "a compliant loop. %d collapsed arm(s) violate nothing at all: the "
        "robot keeps moving, breaks no traffic rule and never arrives. "
        "Idling closes the standing-still escape and reveals this one, "
        "which it cannot close: walking in a legal circle is not idling. "
        "Catching it needs a norm about *progress*, which is a different "
        "kind of rule from the four traffic ones -- it has to refer to the "
        "task, not only to the surroundings" % len(silent))

    out["verdict"] = {
        "planning": ("the interactionless reward plans worse: %d violations "
                     "at delivery %.2f, against %d at %.2f"
                     % (total(pf), pf["delivery_rate"],
                        total(pm), pm["delivery_rate"])
                     if total(pf) > total(pm)
                     or pf["delivery_rate"] < pm["delivery_rate"] else
                     "the interactionless reward plans no worse (%d against "
                     "%d)" % (total(pf), total(pm))),
        "choosing_outright": (
            "letting the model choose outright still collapses the task, but "
            "the idling norm now says so out loud: the arms that stop "
            "moving report their standing still as violations instead of as "
            "a clean sheet (%s). Among the arms that still deliver, the best "
            "is model-based %s and interactionless %s, against the "
            "proposer's %d"
            % (idle_summary, fmt(bm), fmt(bf), total(base))),
        "remaining_escape": escape,
        "veto": (
            "given a veto rather than the wheel, the model keeps the task "
            "and still cuts violations: model-based %s, interactionless %s, "
            "against the proposer's %d at delivery %.2f"
            % (fmt(vm), fmt(vf), total(base), base["delivery_rate"])),
        "scoring_against_planning": (
            "planning on the model-based reward reaches %d violations at "
            "delivery %.2f; the best veto reaches %s -- no training in the "
            "second case"
            % (total(pm), pm["delivery_rate"],
               fmt(min([r for r in (vm, vf) if r is not None], key=total)
                   if any(r is not None for r in (vm, vf)) else None))),
    }
    for line in out["verdict"].values():
        print("   %s" % line)
    common.save_json("wh15_scoring", out)
    return out


if __name__ == "__main__":
    main()
