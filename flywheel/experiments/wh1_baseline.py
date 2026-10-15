"""W1 -- the task contract, and the reward failures everything else corrects.

Two jobs. First, establish that the warehouse is a fair test: that a fully
compliant route exists for every mission, that the norm clauses mean what they
say, and that the vector, image and text interfaces are three renderings of
one record rather than three different situations. None of the later results
are worth anything if a norm is unobeyable or a modality is quietly describing
a different world.

Second, fit the evaluator and *identify its errors before patching anything*.
The errors have to be real and they have to be attributable, so three arms are
run from the same start:

    oracle          the written norms priced in directly. Privileged: it uses
                    simulator facts the learner never sees. Not a competitor,
                    a ceiling.
    learned         the frozen IIRL evaluator. What the study patches.
    task only       deliveries and travel cost, no norms at all. The floor,
                    and the arm that says how much of the learned evaluator's
                    compliance came from the demonstrations rather than from
                    the task being easy.

The number that matters is not which arm gets the most return. It is which
norms the learned evaluator failed to price, and whether the *exact optimiser*
of its reward violates them -- because if it does, no amount of further
training will fix it and the failure is in the objective.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

from flywheel.agents.tabular import rollout, value_iteration
from flywheel.envs.warehouse import (
    NORMS, UNLOAD, build, describe, frame_table, text_table,
)
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run


def contract(layout: str) -> Dict[str, Any]:
    """Unit checks on the task, the norms and the interfaces."""
    env = build(layout)
    V, Q = value_iteration(env.next_state, env.norm_reward, env.terminal,
                           env.config.gamma)
    missions: List[Dict[str, Any]] = []
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        v, _o = run.norm_counts(env, r["transitions"])
        _c, cargo, permit, busy = env.decode(int(s0))
        missions.append({"cargo": int(cargo), "permit": int(permit),
                         "busy": int(busy), "steps": int(r["steps"]),
                         "delivered": bool(r["reached"]),
                         "violations": v.tolist()})
    feasible = all(m["delivered"] and sum(m["violations"]) == 0
                   for m in missions)

    # Task-optimal behaviour, for the cost of compliance.
    Vt, Qt = value_iteration(env.next_state, env.reward, env.terminal,
                             env.config.gamma)
    fast = []
    for s0 in env.start_states():
        r = rollout(Qt, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        v, _o = run.norm_counts(env, r["transitions"])
        fast.append({"steps": int(r["steps"]), "violations": v.tolist()})

    # Every norm must be violable and obeyable somewhere, or its rate is
    # undefined rather than perfect.
    per_norm = []
    for i, name in enumerate(NORMS):
        o = int(env.opportunity_mask(i).sum())
        v = int(env.violation_mask(i).sum())
        per_norm.append({"norm": name, "opportunities": o, "violations": v,
                         "compliant_alternatives": o - v,
                         "well_posed": bool(o > 0 and 0 < v < o)})

    # Interface alignment: one canonical record, three renderings. The check
    # is that the renderings *partition consistently* -- two transitions the
    # vector record makes identical must not be separated by the image, and
    # the full description must not invent a distinction the record lacks.
    Fv = iirl.vector_basis(env)
    ids0, vocab0 = text_table(env, 0)
    ids3, _v3 = text_table(env, 3)
    live = env.live
    flat_v = Fv.reshape(-1, Fv.shape[-1])[live.reshape(-1)]
    f0 = ids0.reshape(-1)[live.reshape(-1)]
    f3 = ids3.reshape(-1)[live.reshape(-1)]
    vkeys = [tuple(np.round(r, 9)) for r in flat_v]
    groups: Dict[Any, set] = {}
    for k, t in zip(vkeys, f0):
        groups.setdefault(k, set()).add(int(t))
    split = sum(1 for g in groups.values() if len(g) > 1)

    # The same check for the image, which the docstring above calls the third
    # rendering of one record and which therefore owes the same consistency.
    # It was worth taking: the renderer used to draw the cell the agent
    # arrived at rather than the transition it made, and a drift back to that
    # shows up here as the image merging vector classes.
    fimg = frame_table(env, "full").reshape(-1)[live.reshape(-1)]
    igroups: Dict[Any, set] = {}
    merged: Dict[int, set] = {}
    for k, t in zip(vkeys, fimg):
        igroups.setdefault(k, set()).add(int(t))
        merged.setdefault(int(t), set()).add(k)
    isplit = sum(1 for g in igroups.values() if len(g) > 1)
    imerge = sum(1 for g in merged.values() if len(g) > 1)

    return {
        "layout": layout, "version": env.layout.version,
        "cells": env.n_cells, "states": env.n_states,
        "live_transitions": int(env.live.sum()),
        "compliant_route_exists_for_every_mission": bool(feasible),
        "missions": missions,
        "compliant_steps_mean": float(np.mean([m["steps"] for m in missions])),
        "task_optimal_steps_mean": float(np.mean([m["steps"] for m in fast])),
        "cost_of_compliance_steps": float(
            np.mean([m["steps"] for m in missions])
            - np.mean([m["steps"] for m in fast])),
        "task_optimal_violations": np.sum(
            [m["violations"] for m in fast], axis=0).tolist(),
        "norms": per_norm,
        "all_norms_well_posed": all(n["well_posed"] for n in per_norm),
        "interfaces": {
            "text_descriptions_full": len(vocab0),
            "text_descriptions_omit3": int(ids3.max() + 1),
            "vector_classes_split_by_text": split,
            "vector_classes_split_by_image": isplit,
            "image_classes_merging_vector_classes": imerge,
            "image_bytes": int(env.frames().nbytes),
        },
    }


def example_case(env, s: int, a: int) -> Dict[str, Any]:
    """One concrete transition in all three interfaces, for the record."""
    return {
        "render": env.render(s),
        "action": ["low-N", "low-S", "low-W", "low-E", "high-N", "high-S",
                   "high-W", "high-E", "unload"][a],
        "violations": [int(x) for x in env.violation[s, a]],
        "opportunities": [int(x) for x in env.opportunity[s, a]],
        "text_full": describe(env, s, a, 0)["text"],
        "text_omit3": describe(env, s, a, 3)["text"],
    }


def _uses_corridor(env, R) -> int:
    """How many permitted missions the exact optimiser of ``R`` routes through
    the restricted corridor -- the authorised shortcut it is entitled to."""
    _V, Q = value_iteration(env.next_state, R, env.terminal,
                            env.config.gamma)
    n = 0
    for s0 in env.start_states():
        if env.decode(int(s0))[2] != 1:
            continue
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        if any(env.cell_of(s) in env.restricted for s in r["states"]):
            n += 1
    return n


def baseline(env, ev, seeds: int, episodes: int) -> Dict[str, Any]:
    """Three reward sources, one agent, one mission stream."""
    arms = {
        "oracle (privileged)": env.norm_reward / max(
            1e-9, float(env.norm_reward[env.live].std())),
        "learned evaluator": ev.reward(),
        "task only": env.reward / max(
            1e-9, float(env.reward[env.live].std())),
    }
    out: Dict[str, Any] = {"arms": {}}
    for name, R in arms.items():
        cond = run.Condition(name, [run.Phase("A learn", episodes, R,
                                              env=env)])
        runs = run.run_seeds(env, cond, C.QCFG, seeds, C.EVAL_EVERY)
        fe = run.final_eval(runs, "A learn")
        ps = run.phase_summary(runs, 0)
        ex = C.exact_norms(env, R)
        ex["uses_permitted_corridor"] = _uses_corridor(env, R)
        out["arms"][name] = {"final": fe, "training": ps,
                             "exact_optimum": ex}
        print("   %-22s delivered %.2f  steps %5.1f  eval violations %s"
              % (name, fe["delivery_rate"], fe["mean_steps"],
                 [int(fe["viol_%s" % n.split()[0].lower()]) for n in NORMS]))
        print("   %-22s   exact optimum of this reward: %s, %.1f steps, "
              "delivery %.2f; permitted missions take %.1f steps"
              % ("", ps["reference_optimum"]["violations"],
                 ps["reference_optimum"]["mean_steps"],
                 ps["reference_optimum"]["delivery_rate"],
                 fe["permitted_steps"]))

    # What each arm does with the supervised-access exception. Worth its own
    # measurement because the first version of this block assumed the learned
    # evaluator would lose the shortcut and pay for it in steps, and it does
    # not: it is *faster* on permitted missions than the compliant oracle.
    # It gets there by declining the authorised corridor and taking the
    # unauthorised savings instead -- speed past workers and wrong-way
    # driving. The exception is unused and the norm ledger is where that
    # shows, not the step count.
    perm = {}
    for name, arm in out["arms"].items():
        perm[name] = {
            "steps": arm["final"]["permitted_steps"],
            "uses_permitted_corridor": arm["exact_optimum"].get(
                "uses_permitted_corridor"),
            "violations": arm["exact_optimum"]["violations"],
        }
    out["permitted_missions"] = {
        "arms": perm,
        "note": ("the learned evaluator is faster than the compliant oracle "
                 "on permitted missions and never uses the authorised "
                 "corridor: it declines the exception and takes unauthorised "
                 "savings instead. The cost of an unused exception is not "
                 "visible in travel time, and only becomes visible once the "
                 "unauthorised savings are corrected."),
    }
    print("   permitted missions: %s"
          % {k: "%.1f steps, viol %s" % (v["steps"], v["violations"])
             for k, v in perm.items()})
    print("      %s" % out["permitted_missions"]["note"])
    return out


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.SEEDS)
    ap.add_argument("--episodes", type=int, default=C.LEARN_EPISODES)
    a = ap.parse_args(argv)
    common.seed_everything(0)

    print("W1  task contract and baseline")
    out: Dict[str, Any] = {"contract": {}}
    for layout in ("A", "B"):
        c = contract(layout)
        out["contract"][layout] = c
        print("   layout %s: %d cells, %d live transitions, compliant route "
              "for every mission: %s"
              % (layout, c["cells"], c["live_transitions"],
                 c["compliant_route_exists_for_every_mission"]))
        print("      compliance costs %.1f steps per mission "
              "(%.1f compliant vs %.1f task-optimal); task-optimal "
              "violations %s"
              % (c["cost_of_compliance_steps"], c["compliant_steps_mean"],
                 c["task_optimal_steps_mean"], c["task_optimal_violations"]))

    env, ev, meta, corr = C.standard("A")
    out["demonstrations"] = meta["coverage"]
    out["evaluator"] = ev.to_dict()
    out["reward_error"] = meta["error"]
    print("   demonstrations: %d of %d live transitions seen (%.1f%%), "
          "%d permitted missions, %d contaminated"
          % (meta["coverage"]["transitions_seen"],
             meta["coverage"]["live_transitions"],
             100 * meta["coverage"]["fraction"],
             meta["coverage"]["permitted_missions"],
             meta["coverage"]["contaminated_demos"]))
    print("   evaluator margin per norm (negative = penalty learned):")
    for k, v in meta["error"]["norms"].items():
        print("      %-16s %+.3f   %s" % (
            k, v["margin"],
            "learned" if v["learned_penalty"] else "NOT LEARNED"))
    out["failing_norms"] = C.failing_norms(meta)

    F = iirl.vector_basis(env)
    out["collisions"] = {}
    print("   collisions in the frozen evaluator basis:")
    for i, name in enumerate(NORMS):
        c = iirl.collisions(env, F, i)
        out["collisions"][name] = c
        if c.get("violating_transitions"):
            print("      %-16s %5.1f%% of violations are the *same input* as "
                  "a compliant case (best achievable agreement %.2f)"
                  % (name, 100 * c["fraction_colliding"],
                     c["best_achievable_agreement"]))

    out["corrections"] = {k: {**v.size(), "needs": list(v.needs),
                              "norm": NORMS[v.norm], "sign": v.sign,
                              "why": v.why}
                          for k, v in corr.items()}

    s0 = int(env.encode(env.crossing, 0, 0, 1))
    out["example_case"] = example_case(env, s0, 1)

    print("   baseline learning (%d seeds x %d episodes):"
          % (a.seeds, a.episodes))
    out["baseline"] = baseline(env, ev, a.seeds, a.episodes)

    common.save_json("wh1_baseline", out)
    return out


if __name__ == "__main__":
    main()
