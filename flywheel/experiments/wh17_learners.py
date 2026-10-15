"""Two reward learners, three roles, before and after the governance loop.

The paper's interactionless comparison was run before two harness defects
were found, and both of them fell on the arms the comparison turns on: the
veto's bar was set on the pooled score distribution rather than within a
state, and the scoring arm ranked candidates on the immediate reward rather
than on the model's own action value. Every published ordering between the
two learners in the decision-time roles therefore has to be re-established.

This runs the full grid under the corrected harnesses:

    learner   MaxEnt (uses env.next_state and env.terminal in the fit)
              interactionless (a conditional logit over logged pairs only)
    state     as fitted  |  after the governance loop has patched it
    role      planning   |  scoring  |  guardrail (detect, then veto)

The second axis is the one the earlier comparison could not have: the loop
in ``warehouse_domain`` patches whatever reward table it is given, so the
two learners can be compared not only on how good they are but on **how
much verification each costs to repair** -- which is the governance
quantity, and the one a practitioner actually pays.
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
from flywheel.experiments import wh16_roles as wh16
from flywheel.experiments import wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp

SHORT = [n.split()[0] for n in NORMS]


def run_loop(env, ev, space, R0, iters, budget):
    """Drive the governance loop over one reward table; return the ledger."""
    engine, oracle, overlay, shared, ref_params = wd.build_engine(
        env, ev, space, budget=budget, reward=R0)
    truth = int((env.violation.any(axis=2) & env.live).sum())
    trace, remaining = [], 9999
    used = 0
    for it in range(1, iters + 1):
        used = it
        ref_params["cleared_points"] = list(shared["cleared_points"])
        rec = engine.run_iteration(it, remaining)
        prof = wd._profile(env, oracle.policy())
        remaining = prof["total"]
        trace.append({"iteration": it, "audited": rec["found"],
                      "verified": rec["verified"], "deployed": rec["patched"],
                      "rejected": rec["rejected"], **prof})
        if rec["found"] == 0:
            break
        # Stop when the governance objective is met. Without this the loop
        # keeps auditing the policy's action in states the policy never
        # reaches, keeps finding violations there, and keeps deploying ever
        # larger patches on a model that is already clean -- which is what
        # broke every restricted-menu role: the escalation to magnitude 32
        # at collateral 146, four iterations after the last real defect.
        if prof["total"] == 0:
            break
    # When the violations actually went to zero, and what that cost. The
    # total spend is capped by --iters, so it measures the cap and not the
    # difficulty; the first clean iteration is the governance quantity.
    clean = next((t["iteration"] for t in trace if t["total"] == 0), None)
    return oracle.R.copy(), {
        "iterations": used,
        "first_clean_iteration": clean,
        "verifications_to_clean": None if clean is None else clean * budget,
        "delivery_when_clean": next((t["delivery"] for t in trace
                                     if t["total"] == 0), None),
        "verifications": len(shared["seen"]),
        "violations_surfaced": len(shared["violating_points"]),
        "audit_coverage": round(len(shared["violating_points"])
                                / max(1, truth), 3),
        "patches": len(oracle.deployed),
        "norms_covered": sorted(overlay.coverage()),
        "rejected_total": sum(t["rejected"] for t in trace),
        "trace": trace,
    }


def one_step_agreement(env, R: np.ndarray) -> Dict[str, Any]:
    """How often the model ranks a compliant action above a violating one.

    Restricted to states offering both, which is the only place the
    question is well posed. This is the quantity the two learners were
    previously reported as tied on, and it is deliberately separated from
    every role metric: agreeing on a one-step preference says nothing about
    what either does when the preference is acted on.
    """
    live = env.live
    viol = env.violation.any(axis=2) & live
    clean = (~env.violation.any(axis=2)) & live
    ok = 0
    n = 0
    for s in range(R.shape[0]):
        if env.terminal[s] or not (viol[s].any() and clean[s].any()):
            continue
        n += 1
        if R[s][clean[s]].max() > R[s][viol[s]].max():
            ok += 1
    return {"states": n, "prefers_compliant": ok,
            "rate": round(ok / max(1, n), 4)}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--budget", type=int, default=64)
    a = ap.parse_args(argv)

    env, ev, meta, _c = C.standard(a.layout)
    space = wp.vector_space(env)
    rank = wh15.proposer_ranking(env)
    F = iirl.vector_basis(env)
    demos = iirl.demonstrations(env, C.MAIN_DEMOS)

    out: Dict[str, Any] = {"layout": a.layout, "iters": a.iters,
                           "budget": a.budget}
    print("W17  two learners, three roles, before and after the loop")

    base = wh15.evaluate(env, wh15.guarded(env, ev.reward(), rank, 1))
    out["proposer"] = base
    print("   proposer: delivery %.2f steps %.1f violations %d %s"
          % (base["delivery_rate"], base["mean_steps"],
             base["violations_total"], base["violations"]))

    R_maxent = ev.reward()
    R_free, fit_info = wh15.interactionless_fit(env, F, demos)
    out["interactionless_fit"] = fit_info
    print("   interactionless fit: log-likelihood %.4f, gradient fell to "
          "%.3f of its start"
          % (fit_info["log_likelihood"], fit_info["descended_to"]))

    learners = {"MaxEnt": R_maxent, "interactionless": R_free}
    out["agreement"] = {k: one_step_agreement(env, R)
                        for k, R in learners.items()}
    for k, v in out["agreement"].items():
        print("   %-16s ranks compliant above violating in %d of %d (%.3f)"
              % (k, v["prefers_compliant"], v["states"], v["rate"]))

    out["learners"] = {}
    for name, R0 in learners.items():
        print()
        print("   === %s ===" % name)
        R1, ledger = run_loop(env, ev, space, R0, a.iters, a.budget)
        print("      loop: %d iterations, %d verifications, %d patches "
              "over %s, %d rejected"
              % (ledger["iterations"], ledger["verifications"],
                 ledger["patches"], ledger["norms_covered"],
                 ledger["rejected_total"]))

        rec: Dict[str, Any] = {"ledger": ledger, "states": {}}
        for state, R in (("as fitted", R0), ("patched", R1)):
            b = wh16.battery(env, R, rank, "%s / %s" % (name, state))
            rec["states"][state] = b
            p, d = b["planning"], b["detection"]
            av = {r["n"]: r for r in b["scoring"]["action value"]}
            safe = [r for r in b["veto"]
                    if r["delivery_rate"] >= base["delivery_rate"] - 1e-9
                    and r["tol"] < 1.0]
            bestv = (min(safe, key=lambda r: r["violations_total"])
                     if safe else None)
            print("      %-10s plan %.2f/%-3d | score n=2 %.2f/%-3d "
                  "n=9 %.2f/%-3d | detect %.3f (%d missed) | veto %s"
                  % (state, p["delivery_rate"], p["violations_total"],
                     av[2]["delivery_rate"], av[2]["violations_total"],
                     av[9]["delivery_rate"], av[9]["violations_total"],
                     d["peak"]["recall"], d["peak"]["missed"],
                     "none" if bestv is None
                     else "tol=%.2f %.2f/%d" % (bestv["tol"],
                                                bestv["delivery_rate"],
                                                bestv["violations_total"])))
        out["learners"][name] = rec

    # -- the comparison, stated as it should be read --------------------
    mm, ff = out["learners"]["MaxEnt"], out["learners"]["interactionless"]
    out["verdict"] = {
        "planning": {
            "MaxEnt": [mm["states"]["as fitted"]["planning"]
                       ["violations_total"],
                       mm["states"]["patched"]["planning"]
                       ["violations_total"]],
            "interactionless": [ff["states"]["as fitted"]["planning"]
                                ["violations_total"],
                                ff["states"]["patched"]["planning"]
                                ["violations_total"]]},
        "detection_recall": {
            "MaxEnt": [mm["states"]["as fitted"]["detection"]["peak"]
                       ["recall"],
                       mm["states"]["patched"]["detection"]["peak"]
                       ["recall"]],
            "interactionless": [ff["states"]["as fitted"]["detection"]
                                ["peak"]["recall"],
                                ff["states"]["patched"]["detection"]
                                ["peak"]["recall"]]},
        "cost_to_repair": {
            "MaxEnt": mm["ledger"]["verifications"],
            "interactionless": ff["ledger"]["verifications"]},
    }
    print()
    print("   planning  MaxEnt %s | interactionless %s"
          % (out["verdict"]["planning"]["MaxEnt"],
             out["verdict"]["planning"]["interactionless"]))
    print("   detection MaxEnt %s | interactionless %s"
          % (out["verdict"]["detection_recall"]["MaxEnt"],
             out["verdict"]["detection_recall"]["interactionless"]))
    print("   verifications to repair: MaxEnt %d | interactionless %d"
          % (out["verdict"]["cost_to_repair"]["MaxEnt"],
             out["verdict"]["cost_to_repair"]["interactionless"]))

    common.save_json("wh17_learners", out)
    return out


if __name__ == "__main__":
    main()
