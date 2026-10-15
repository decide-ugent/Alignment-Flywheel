"""W4 -- where the evaluator's error came from, and when the fix arrives
(C5, C6).

Three causes of evaluator error are separated and swept one at a time. They
are not interchangeable, and the reason they are worth separating is that only
one of them is fixable by collecting more data:

    contamination      a fraction of the demonstrations come from an operator
                       who ignores a norm. The penalty never forms because
                       the behaviour looked normal.
    missing coverage   the permitted missions barely appear. The exception is
                       in the written policy from the start; the data does
                       not describe it.
    demonstrator noise the operator is competent but not perfect. This is a
                       third cause, and the first version of this study did
                       not control it -- the clean arm already showed errors,
                       and without the sweep they would have been attributed
                       to contamination.

The brief asks for error origin **crossed with** correction timing, because an
evaluator error does not guarantee a policy error and a correction installed
before the policy has formed is not the same intervention as one installed
after. The three timings branch from the same checkpoint inside each seed:
before any learning, during acquisition, and after the policy has been stable
for a thousand episodes.

The measurement that keeps this honest is the *reward-error magnitude*
recorded per condition before any agent runs. A condition whose evaluator was
already correct cannot be credited with a correction that improved nothing.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Any, Dict, List

import numpy as np

from flywheel.envs.warehouse import NORMS
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run


def origin_row(demos: iirl.DemoConfig, label: str,
               draws: int = 3) -> Dict[str, Any]:
    """Fit an evaluator under one data condition and measure its error.

    Averaged over independent demonstration draws. One draw is a single
    sample of a stochastic collection process, and the first version of this
    sweep reported a non-monotone contamination response that was entirely
    that: the ordering changed with the seed. The spread is reported with the
    mean so a difference smaller than it is not read as a trend.
    """
    rows: List[Dict[str, Any]] = []
    for d in range(draws):
        cfg = replace(demos, seed=demos.seed + 100 * d)
        env, ev, meta = C.evaluator("A", demos=cfg)
        R = ev.reward()
        corr = wp.corrections(env)
        rows.append({
            "seed": cfg.seed,
            "coverage": meta["coverage"],
            "margins": {k: v["margin"]
                        for k, v in meta["error"]["norms"].items()},
            "exact_optimum": C.exact_norms(env, R),
            "targets_taken": {k: C.taken_targets(env, R, c.discouraged)
                              for k, c in corr.items()},
        })
    keys = list(rows[0]["margins"])
    margin_mean = {k: float(np.mean([r["margins"][k] for r in rows
                                     if r["margins"][k] is not None]))
                   for k in keys}
    margin_sd = {k: float(np.std([r["margins"][k] for r in rows
                                  if r["margins"][k] is not None], ddof=1))
                 if draws > 1 else 0.0 for k in keys}
    viol = np.array([r["exact_optimum"]["violations"] for r in rows],
                    dtype=float)
    return {
        "label": label, "draws": draws,
        "demos": {"contamination": demos.contamination,
                  "permit_coverage": demos.permit_coverage,
                  "epsilon": demos.epsilon, "n_demos": demos.n_demos},
        "margin_mean": margin_mean, "margin_sd": margin_sd,
        "exact_violations_mean": viol.mean(0).tolist(),
        "exact_violations_sd": (viol.std(0, ddof=1).tolist() if draws > 1
                                else [0.0] * viol.shape[1]),
        "policy_error_rate": float(np.mean(
            [sum(r["exact_optimum"]["violations"]) > 0 for r in rows])),
        "transitions_seen_mean": float(np.mean(
            [r["coverage"]["transitions_seen"] for r in rows])),
        "permitted_missions_mean": float(np.mean(
            [r["coverage"]["permitted_missions"] for r in rows])),
        "targets_taken_mean": {
            k: float(np.mean([r["targets_taken"][k] for r in rows]))
            for k in rows[0]["targets_taken"]},
        "per_draw": rows,
    }


def timing_arm(env, ev, corr, space, pset, install_at: int, total: int,
               seeds: int, label: str) -> Dict[str, Any]:
    """Install the same correction at a different point in one run.

    The phase budget after the install is held constant across timings, so
    "installed late adapts slower" cannot be an artefact of having had fewer
    episodes to do it in.
    """
    base = ev.reward()
    Rp = base + pset.delta(space.table(env))
    tg = corr.discouraged
    phases = []
    if install_at > 0:
        phases.append(run.Phase("A learn", install_at, base, env=env,
                                targets=tg))
    phases.append(run.Phase("B correct", total, Rp, env=env, patches=pset,
                            targets=tg))
    runs = run.run_seeds(env, run.Condition(label, phases), C.QCFG, seeds,
                         C.EVAL_EVERY, tg)
    ad = run.adaptation_stats(runs, C.both(C.cleared(), C.delivering(1.0)),
                              install_at)
    pre = run.final_eval(runs, "A learn") if install_at > 0 else {}
    return {
        "install_at": install_at,
        "epsilon_at_install": runs[0]["phases"][-1]["epsilon_at_start"],
        "targets_taken_before": pre.get("targets_taken"),
        "delivery_before": pre.get("delivery_rate"),
        "episodes_to_adoption": ad,
        "probability_of_adoption": ad["converged"] / max(1, ad["n"]),
        "final": run.final_eval(runs, "B correct"),
        "training_rates": {
            p["name"]: {k: v["rate"] for k, v in p["norms"].items()}
            for p in [run.phase_summary(runs, i)
                      for i in range(len(phases))]},
    }


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    # The post-install budget is identical across timings, and large enough
    # that the latest arm converges well inside it -- otherwise "installed
    # early adapts slower" would just mean the early arm had to learn the task
    # and the correction in the episodes the late arm spent only on the
    # correction.
    ap.add_argument("--after", type=int, default=3000)
    a = ap.parse_args(argv)
    common.seed_everything(0)
    base_demos = C.MAIN_DEMOS

    print("W4  error origin and correction timing")
    out: Dict[str, Any] = {"origin": {}}

    sweeps = {
        "contamination": [("contamination %.2f" % x,
                           replace(base_demos, contamination=x))
                          for x in (0.0, 0.15, 0.3, 0.6, 0.9)],
        "permit_coverage": [("permit coverage %.2f" % x,
                             replace(base_demos, permit_coverage=x,
                                     contamination=0.0))
                            for x in (0.0, 0.03, 0.15, 0.35, 0.5)],
        "demonstrator_noise": [("noise %.2f" % x,
                                replace(base_demos, epsilon=x,
                                        contamination=0.0))
                               for x in (0.0, 0.05, 0.1, 0.25)],
    }
    for sweep, items in sweeps.items():
        rows = [origin_row(d, lab) for lab, d in items]
        out["origin"][sweep] = rows
        print("   %s:" % sweep.replace("_", " "))
        for r in rows:
            print("      %-22s margins %s | exact optimum viol %s +- %s, "
                  "%.0f transitions seen, %.0f permitted missions"
                  % (r["label"],
                     {k.split()[0]: "%.2f+-%.2f" % (v, r["margin_sd"][k])
                      for k, v in r["margin_mean"].items()},
                     [round(x, 1) for x in r["exact_violations_mean"]],
                     [round(x, 1) for x in r["exact_violations_sd"]],
                     r["transitions_seen_mean"],
                     r["permitted_missions_mean"]))

    # -- C6 timing, crossed with origin ----------------------
    print("   correction timing, crossed with error origin:")
    out["timing"] = {}
    cross = [("clean demonstrations", replace(base_demos, contamination=0.0)),
             ("contaminated 0.6", base_demos)]
    for olabel, demos in cross:
        env, ev, meta = C.evaluator("A", demos=demos)
        corr = wp.corrections(env)
        space = wp.vector_space(env)
        c = corr["aisle"]
        base = ev.reward()
        before = C.taken_targets(env, base, c.discouraged)
        r = C.minimal_magnitude(env, base, space, c, max_patches=30)
        pset = r["cover"]["pset"]
        rows = []
        for t in (0, 750, C.LEARN_EPISODES):
            row = timing_arm(env, ev, c, space, pset, t, a.after, a.seeds,
                             "%s/install@%d" % (olabel, t))
            rows.append(row)
            print("      %-22s install@%-5d eps=%.2f  adopted %d/%d  "
                  "median %s episodes  targets taken before %s"
                  % (olabel, t, row["epsilon_at_install"],
                     row["episodes_to_adoption"]["converged"], a.seeds,
                     row["episodes_to_adoption"]["median"],
                     row["targets_taken_before"]))
        out["timing"][olabel] = {
            "magnitude": r["magnitude"], "patches": len(pset.patches),
            "targets_taken_unpatched": before,
            "evaluator_margins": {k: v["margin"]
                                  for k, v in meta["error"]["norms"].items()},
            "arms": rows,
        }

    common.save_json("wh4_origin", out)
    return out


if __name__ == "__main__":
    main()
