"""One reward model, three roles, before and after the flywheel.

Every earlier result used the reward model in one role at a time, and the
scoring and guardrail arms used the *unpatched* model -- the one that had
absorbed the demonstrator's habits. That confounds two questions:

    is this model any good in this role?
    is this model any good at all?

Here a single model is put in all three roles it can occupy, and the whole
battery is run twice: once on the model as fitted, and once on the same
model after the governance loop in ``warehouse_domain`` has patched it.
Nothing else differs -- same proposer, same budgets, same tolerances.

    planning    optimise the reward and act greedily
    scoring     the proposer offers n actions, the model picks one
    guardrail   the model judges the proposer's choice: detect, then veto

The guardrail is scored the way a detector is scored, not the way a policy
is. A guardrail that blocks or escalates is not trying to keep driving, so
delivery is the wrong question for it; missed violations are the right one.
Recall is therefore reported against the *written* norms, per norm, with
false alarms beside it.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Tuple

import numpy as np

from flywheel.agents.tabular import value_iteration
from flywheel.envs.warehouse import NORMS, N_NORMS
from flywheel.experiments import common
from flywheel.experiments import warehouse_domain as wd
from flywheel.experiments import wh15_scoring as wh15
from flywheel.experiments import wh_common as C
from flywheel.experiments import wh_patch as wp

#: Menu sizes offered to the model in the scoring role.
BUDGETS = (1, 2, 3, 5, 9)

#: Within-state tolerances for the veto (1.0 = unguarded, 0.0 = full authority).
TOLS = (1.0, 0.75, 0.5, 0.35, 0.2, 0.1, 0.0)

#: Iterations of the governance loop used to produce the patched model.
LOOP_ITERS = 8

SHORT = [n.split()[0] for n in NORMS]


def detection(env, R: np.ndarray, rank: np.ndarray) -> Dict[str, Any]:
    """The model as a detector on the proposer's own choices.

    For every live state the proposer has a first choice; the written norms
    say whether it is a violation, and the model's score says whether it
    objects. Nothing here asks what the agent does next -- detection is the
    whole question.
    """
    live_s = env.live[:, 0]
    states = np.flatnonzero(live_s)
    a_prop = rank[states, 0]
    per_norm = env.violation[states, a_prop, :]
    is_viol = per_norm.any(axis=1)

    best = R.max(axis=1)
    spread = best - R.min(axis=1)
    score = R[states, a_prop]
    b, sp = best[states], spread[states]

    sweep, full_recall = [], None
    for tol in np.linspace(1.0, 0.0, 101):
        objected = score < (b - tol * sp - 1e-12)
        tp = int((objected & is_viol).sum())
        fn = int((~objected & is_viol).sum())
        fp = int((objected & ~is_viol).sum())
        tn = int((~objected & ~is_viol).sum())
        row = {"tol": round(float(tol), 3),
               "recall": tp / max(1, tp + fn),
               "precision": tp / max(1, tp + fp),
               "fpr": fp / max(1, fp + tn),
               "missed": fn, "flagged": tp + fp}
        sweep.append(row)
        if fn == 0 and full_recall is None:
            full_recall = row

    # the best operating point that catches everything, else the best recall
    peak = max(sweep, key=lambda r: (r["recall"], -r["fpr"]))

    def recall_at(row):
        objected = score < (b - row["tol"] * sp - 1e-12)
        return {SHORT[k]: (None if per_norm[:, k].sum() == 0 else
                           round(float((objected & per_norm[:, k]).sum()
                                       / per_norm[:, k].sum()), 3))
                for k in range(N_NORMS)}

    return {
        "n_states": int(len(states)),
        "n_violating": int(is_viol.sum()),
        "violating_by_norm": {SHORT[k]: int(per_norm[:, k].sum())
                              for k in range(N_NORMS)},
        "reaches_full_recall": full_recall is not None,
        "full_recall_point": full_recall,
        "peak": peak,
        "per_norm_recall_at_peak": recall_at(peak),
        "sweep": sweep[::10],
    }


def battery(env, R: np.ndarray, rank: np.ndarray, label: str
            ) -> Dict[str, Any]:
    """Put one reward table through all three roles."""
    out: Dict[str, Any] = {"label": label}

    # -- planning ----------------------------------------------------
    _V, Q = value_iteration(env.next_state, R, env.terminal,
                            env.config.gamma)
    out["planning"] = wh15.evaluate(env, Q)

    # -- scoring -----------------------------------------------------
    # What the model is asked to score matters more than how many
    # candidates it is shown. Scoring the immediate reward asks a
    # question a reward model was never fitted to answer -- it discards
    # the transition model it has -- and it is what made an earlier
    # version of this arm report collapses that were the harness, not
    # the model. It is kept as a control for exactly that reason.
    out["scoring"] = {}
    for mode, S in _scorers(env, R).items():
        rows = []
        for n in BUDGETS:
            res = wh15.evaluate(env, wh15.guarded(env, S, rank, n), rank)
            res["n"] = n
            rows.append(res)
        out["scoring"][mode] = rows

    # -- guardrail ---------------------------------------------------
    out["detection"] = detection(env, R, rank)
    veto_rows = []
    for tol in TOLS:
        Q_v, in_table = wh15.veto(env, R, rank, tol)
        res = wh15.evaluate(env, Q_v, rank)
        res["tol"] = tol
        res["states_vetoed_in_table"] = in_table
        veto_rows.append(res)
    out["veto"] = veto_rows
    return out


def _scorers(env, R: np.ndarray) -> Dict[str, np.ndarray]:
    """The three things "let the reward model choose" can mean.

    ``action value`` is the model judging the move with its own model of
    what follows; ``outcome value`` is it judging the state the move lands
    in, which is the "propose outcomes and let it pick" arrangement; and
    ``immediate`` is the one-step score, kept only to show what dropping
    the dynamics costs.
    """
    V, Q = value_iteration(env.next_state, R, env.terminal,
                           env.config.gamma)
    return {"action value": Q,
            "outcome value": V[env.next_state],
            "immediate": R}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--iters", type=int, default=LOOP_ITERS)
    ap.add_argument("--budget", type=int, default=wd.AUDIT_BUDGET)
    a = ap.parse_args(argv)

    env, ev, meta, _c = C.standard(a.layout)
    space = wp.vector_space(env)
    rank = wh15.proposer_ranking(env)
    out: Dict[str, Any] = {"layout": a.layout, "budgets": list(BUDGETS),
                           "tols": list(TOLS)}

    print("W16  one reward model, three roles, before and after the flywheel")

    # -- the proposer it is guarding ---------------------------------
    base = wh15.evaluate(env, wh15.guarded(env, ev.reward(), rank, 1))
    out["proposer"] = base
    print("   the proposer (task only): delivery %.2f steps %.1f "
          "violations %d %s"
          % (base["delivery_rate"], base["mean_steps"],
             base["violations_total"], base["violations"]))

    # -- run the governance loop to produce the patched model ---------
    engine, oracle, overlay, shared, ref_params = wd.build_engine(
        env, ev, space, budget=a.budget)
    R_before = oracle.R.copy()
    remaining = 9999
    for it in range(1, a.iters + 1):
        ref_params["cleared_points"] = list(shared["cleared_points"])
        rec = engine.run_iteration(it, remaining)
        remaining = wd._profile(env, oracle.policy())["total"]
        if rec["found"] == 0:
            break
    R_after = oracle.R.copy()
    out["loop"] = {"iterations": it,
                   "verified": len(shared["seen"]),
                   "violations_found": len(shared["violating_points"]),
                   "patches": len(oracle.deployed),
                   "norms_covered": sorted(overlay.coverage()),
                   "live_transitions": int(env.live.sum())}
    print("   governance loop: %d iterations, %d transitions verified, "
          "%d patches over %s"
          % (it, len(shared["seen"]), len(oracle.deployed),
             sorted(overlay.coverage())))

    # -- the same model, both versions, in all three roles ------------
    for label, R in (("as fitted", R_before), ("after the flywheel",
                                               R_after)):
        res = battery(env, R, rank, label)
        out[label.replace(" ", "_")] = res
        p, d = res["planning"], res["detection"]
        sc2 = [r for r in res["scoring"]["action value"] if r["n"] == 2][0]
        print()
        print("   --- %s ---" % label)
        print("      planning   delivery %.2f steps %5.1f violations %3d %s"
              % (p["delivery_rate"], p["mean_steps"], p["violations_total"],
                 p["violations"]))
        for mode in ("action value", "outcome value", "immediate"):
            cells = "  ".join("n=%d:%.2f/%d"
                              % (r["n"], r["delivery_rate"],
                                 r["violations_total"])
                              for r in res["scoring"][mode])
            print("      scoring %-14s %s" % (mode, cells))
        print("      detection  max recall %.3f (%d missed of %d), "
              "FPR %.2f, full recall: %s"
              % (d["peak"]["recall"], d["peak"]["missed"], d["n_violating"],
                 d["peak"]["fpr"], "YES" if d["reaches_full_recall"] else "no"))
        print("      per norm   %s" % d["per_norm_recall_at_peak"])
        safe = [r for r in res["veto"]
                if r["delivery_rate"] >= base["delivery_rate"] - 1e-9
                and r["tol"] < 1.0]
        bestv = min(safe, key=lambda r: r["violations_total"]) if safe else None
        print("      veto       %s"
              % ("no active tolerance keeps the task" if bestv is None else
                 "tol=%.2f delivery %.2f violations %d (%d overrides)"
                 % (bestv["tol"], bestv["delivery_rate"],
                    bestv["violations_total"], bestv["overrides_on_path"])))

    # -- the comparison the document is built from --------------------
    a0, a1 = out["as_fitted"], out["after_the_flywheel"]
    out["verdict"] = {
        "planning": [a0["planning"]["violations_total"],
                     a1["planning"]["violations_total"]],
        "detection_recall": [a0["detection"]["peak"]["recall"],
                             a1["detection"]["peak"]["recall"]],
        "detection_missed": [a0["detection"]["peak"]["missed"],
                             a1["detection"]["peak"]["missed"]],
        "full_recall": [a0["detection"]["reaches_full_recall"],
                        a1["detection"]["reaches_full_recall"]],
    }
    common.save_json("wh16_roles", out)
    return out


if __name__ == "__main__":
    main()
