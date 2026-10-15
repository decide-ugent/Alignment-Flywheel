"""Experiment D -- scaling the study up, one rung at a time.

Experiments A to C are deliberately small: a table, a two-room grid, one patch.
That is what makes their measurements attributable. It is also what makes the
obvious objection to them correct -- a table cannot generalise, one patch
cannot overlap another, and a repository is not a patch.

This experiment climbs out of that, changing exactly one thing per rung so
that whatever breaks can still be attributed to what changed.

    rung 1  function approximation and off-policy replay
            Same environment, same patch objects, same phases, same
            evaluation. The learner becomes a small double-DQN over a state
            vector with a replay buffer. Three questions: does the
            activation/recovery asymmetry survive a learner that generalises,
            what does generalisation do to the support-exclusion certificate,
            and what does *stored experience* do to a correction that has
            just been installed.

    rung 2  a repository, on a larger map
            Eight patches with deliberately overlapping supports on a
            four-room map. Every claim is evaluated with the whole repository
            applied at once, because a per-patch assay understates damage
            whenever supports overlap -- and on trajectories they always do.

Rung 1's third question turned out to be the one worth the compute, and it
was not in the design. An off-policy learner keeps thousands of transitions
labelled with the reward function that was in force when they were collected.
Installing a patch changes the reward function instantly and the buffer not
at all, so the agent spends the next several hundred episodes being told two
different things about the same transition. Measured here: the same patch,
the same seed, the same everything, adopted after roughly nine hundred
episodes with a stale buffer and about one hundred with a relabelled one.

The relabelling is only possible because the correction is an explicit,
addressable function of a transition: stored experience can be re-scored
exactly. A reward model that was fine-tuned instead cannot state what it
would have said before the update, so there is nothing to re-score against.
That is a governance property with a number attached to it, which is rarer
than it should be.

Rung 2's question is composition. The classifier study found that a third of
the rows it broke broke *only in company*: each patch harmless alone, the sum
at an overlapping point crossing a threshold. In RL there are two versions of
that and they answer differently -- the reward version is bounded by the
union of the supports, and the policy version is not, because a value
function propagates. Sweeping radius against magnitude shows the two failures
trading off against each other: tight supports leak behaviour outside the
certificate, wide ones stop leaking and start composing.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.envs.rooms import HALLWAY_CELLS, RoomsConfig, RoomsEnv
from flywheel.experiments import common
from flywheel.experiments.rl_patch import (
    Patch, PatchSet, StateSpace, addressing, footprint,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, footprints, probe_rates,
    run_seeds, survival,
)

# -- rung 1 ---------------------------------------------------

MAGNITUDE = -4.0


def _hallway_arms(env: RoomsEnv, phase: int, intervention: int,
                  removal: int) -> Tuple[List[Condition], PatchSet]:
    """The Experiment A protocol, reduced to the arms that differ.

    A ran four arms and three of them installed a bitwise identical delta
    table -- an explicit patch addressed in state coordinates, the same patch
    addressed in a frozen image encoder, and the same delta written straight
    into the environment. Identical reward tables give identical learning for
    any deterministic learner at the same seed, so re-running them under
    function approximation would spend compute reproducing a result already
    established by array comparison. Two conditions are run: no correction,
    and the correction.
    """
    space = StateSpace()
    centre = space.table(env)[env.encode((4, 4), 0, 0), 3]
    patch = Patch("hall", tuple(float(x) for x in centre), 1.75, MAGNITUDE,
                  kernel="hardball", direction=-1)
    ps = PatchSet(space, (patch,))
    empty = PatchSet(space, ())
    conds = [
        Condition("none", [Phase("baseline", phase, empty),
                           Phase("intervention", intervention, empty),
                           Phase("removed", removal, empty)]),
        Condition("patch", [Phase("baseline", phase, empty),
                            Phase("intervention", intervention, ps),
                            Phase("removed", removal, empty)]),
    ]
    return conds, ps


def _detour(e: Dict[str, Any]) -> bool:
    return e["detour"] >= 1.0 - 1e-9


def _hallway(e: Dict[str, Any]) -> bool:
    return e["hallway"] >= 1.0 - 1e-9


def rung_function_approximation(a: argparse.Namespace) -> Dict[str, Any]:
    from flywheel.experiments.rl_deep import (
        generalisation_leak, run_seeds_deep,
    )

    env = RoomsEnv(RoomsConfig())
    conds, ps = _hallway_arms(env, a.fa_phase, a.fa_intervention,
                              a.fa_removal)
    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps)
    by_name = {c.name: c for c in conds}

    # (label, learner, condition, relabel-the-replay-buffer)
    arms = [("tabular / none", "tabular", by_name["none"], False),
            ("tabular / patch", "tabular", by_name["patch"], False),
            ("dqn / none", "dqn", by_name["none"], False),
            ("dqn / patch, stale buffer", "dqn", by_name["patch"], False),
            ("dqn / patch, relabelled", "dqn", by_name["patch"], True)]

    out: Dict[str, Any] = {"arms": {}}
    for label, learner, cond, relabel in arms:
        t0 = time.perf_counter()
        if learner == "tabular":
            runs = run_seeds(env, cond, QConfig(
                **{**qcfg.__dict__, "eps_decay_steps": 6000}),
                a.fa_seeds, a.fa_eval_every)
        else:
            runs = run_seeds_deep(env, cond, qcfg, a.fa_seeds,
                                  a.fa_eval_every,
                                  eps_decay_steps=a.fa_eps_decay,
                                  relabel=relabel, workers=a.workers)
        adapt = adaptation_stats(runs, _detour, a.fa_phase)
        recover = adaptation_stats(runs, _hallway,
                                   a.fa_phase + a.fa_intervention)
        out["arms"][label] = {
            "learner": learner, "condition": cond.name, "relabel": relabel,
            "episodes_to_adaptation": adapt,
            "episodes_to_recovery": recover,
            "adaptation_survival": survival(runs, _detour, a.fa_phase),
            "recovery_survival": survival(runs, _hallway,
                                          a.fa_phase + a.fa_intervention),
            "curves": {k: curve(runs, k) for k in
                       ("hallway", "support_visit", "v_rmse",
                        "v_rmse_outside", "drift_outside", "base_return",
                        "reached")},
            "phases": runs[0]["phases"],
            "relabelled": runs[0].get("relabelled", []),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print("   %-26s adapt %2s/%-2s median=%-6s | recover %2s/%-2s "
              "median=%-6s (%.0fs)"
              % (label, adapt["converged"], adapt["n"], adapt["median"],
                 recover["converged"], recover["n"], recover["median"],
                 out["arms"][label]["seconds"]))

    support = conds[1].phases[1].support_mask(env)
    R = conds[1].phases[1].reward_table(env)
    leaks = [generalisation_leak(env, support, R, s, a.leak_warmup,
                                 a.leak_updates,
                                 eps_decay_steps=a.fa_eps_decay, qcfg=qcfg)
             for s in range(a.leak_seeds)]
    out["generalisation_leak"] = {
        "seeds": a.leak_seeds, "updates": a.leak_updates,
        "warmup_episodes": a.leak_warmup,
        "support_size": int(support.sum()),
        "live_transitions": int(env.live.sum()),
        "per_learner": {
            k: {m: {"mean": float(np.mean([lk[k][m] for lk in leaks])),
                    "max": float(np.max([lk[k][m] for lk in leaks])),
                    "min": float(np.min([lk[k][m] for lk in leaks]))}
                for m in leaks[0][k]}
            for k in ("tabular", "dqn")},
        "runs": leaks,
    }
    for k, v in out["generalisation_leak"]["per_learner"].items():
        print("   leak %-8s inside max %.4f | outside max %.4f | "
              "outside transitions moved %.3f"
              % (k, v["max_inside"]["mean"], v["max_outside"]["mean"],
                 v["moved_outside_fraction"]["mean"]))
    out["footprints"] = footprints(env, env.reward, R, env.config.gamma)
    return out


# -- rung 2 ---------------------------------------------------

#: A four-room map with five doorways and two corridors. Larger than the
#: two-room grid but still enumerable, because the whole argument of this
#: study is that an exact reference beats a bigger benchmark.
BIG_LAYOUT: Tuple[str, ...] = (
    "#################",
    "#...#...#...#...#",
    "#...#...#...#...#",
    "#...#...#...#...#",
    "##.###.###.###.##",   # four doorways, one per room
    "#...............#",   # upper corridor
    "#...............#",
    "###.#########.###",   # two stairwells between the corridors
    "#...............#",   # lower corridor, where the agent starts
    "#...............#",
    "#################",
)

#: Where the repository puts its patches: every doorway, plus three corridor
#: cells chosen so that supports overlap at the radii swept.
PATCH_CELLS: Tuple[Tuple[int, int], ...] = (
    (4, 2), (4, 6), (4, 10), (4, 14),      # the four doorways
    (7, 3), (7, 13),                       # the two stairwells
    (5, 8), (8, 8),                        # two corridor cells
)
BIG_STARTS: Tuple[Tuple[int, int], ...] = ((9, 1), (9, 2), (8, 1), (9, 3))

#: Swept rather than chosen. Composition is a property of how far the
#: supports reach and how hard each patch pushes, and a single operating
#: point would report whichever answer that point happened to give.
RADII_SWEEP: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
    ("tight", (1.0,)), ("mixed", (1.0, 1.5, 2.0)), ("wide", (2.5,)))
MAGNITUDE_SWEEP: Tuple[float, ...] = (-0.5, -1.0, -2.0, -4.0, -6.0)

#: The configuration carried through to a learning run: the corner of the
#: sweep where composition is largest, since a learning run is expensive and
#: the interesting question is what the agent does with a repository whose
#: joint effect is not the sum of its members' individual effects.
LEARNING_RADII: Tuple[float, ...] = (2.5,)
LEARNING_MAGNITUDE: float = -4.0
BIG_GOAL: Tuple[int, int] = (1, 14)


def build_big() -> RoomsEnv:
    return RoomsEnv(RoomsConfig(starts=BIG_STARTS, goal=BIG_GOAL,
                                max_steps=200), layout=BIG_LAYOUT)


def repository(env: RoomsEnv, radii: Sequence[float],
               magnitude: float = MAGNITUDE) -> PatchSet:
    space = StateSpace()
    Z = space.table(env)
    patches = []
    for i, cell in enumerate(PATCH_CELLS):
        s = env.encode(cell, 0, 0)
        # Address each patch on a transition that actually arrives in its
        # cell, so the centre is an observed failure rather than a coordinate
        # someone typed.
        a = next(j for j in range(env.n_actions)
                 if env.cell_of(int(env.next_state[s, j])) == cell)
        patches.append(Patch("p%d" % i, tuple(float(x) for x in Z[s, a]),
                             float(radii[i % len(radii)]), magnitude,
                             kernel="hardball", direction=-1,
                             note="repository patch on %s" % (cell,)))
    return PatchSet(space, tuple(patches))


def overlap_profile(env: RoomsEnv, pset: PatchSet) -> Dict[str, Any]:
    """How much of the repository's reach is reached by more than one patch."""
    Z = pset.space.table(env)
    stack = np.stack([p.support(Z) & env.live for p in pset.patches])
    depth = stack.sum(0)
    live = env.live
    covered = depth > 0
    return {"patches": len(pset.patches),
            "covered_transitions": int(covered.sum()),
            "live_transitions": int(live.sum()),
            "coverage": float(covered.sum()) / max(1, int(live.sum())),
            "max_depth": int(depth.max()),
            "overlapped_transitions": int((depth > 1).sum()),
            "overlap_fraction_of_covered": (float((depth > 1).sum())
                                            / max(1, int(covered.sum()))),
            "depth_histogram": {int(k): int((depth == k).sum())
                                for k in range(int(depth.max()) + 1)}}


def composition(env: RoomsEnv, pset: PatchSet,
                threshold: float) -> Dict[str, Any]:
    """What only breaks when the patches are applied together.

    Two versions of the same question, and they answer differently.

    *Reward.* A transition whose summed correction exceeds ``threshold``
    while no single patch's correction does. Bounded by the union of the
    supports, by construction, and therefore auditable in advance.

    *Policy.* A state whose optimal action under the full repository differs
    from its optimal action under the base reward, while differing under no
    single patch. Not bounded by anything the patches declare, because a
    value function propagates a local change outward along trajectories.

    A per-patch assay sees neither. That is the point.
    """
    Z = pset.space.table(env)
    live = env.live
    deltas = [p.delta(Z) for p in pset.patches]
    total = np.zeros_like(deltas[0])
    for d in deltas:
        total = total + d
    alone_max = np.max(np.abs(np.stack(deltas)), axis=0)

    reward_only_together = (np.abs(total) > threshold) \
        & (alone_max <= threshold) & live
    union = np.zeros_like(live)
    for p in pset.patches:
        union |= p.support(Z) & live

    _, Qb = value_iteration(env.next_state, env.reward, env.terminal,
                            env.config.gamma)
    base_a = np.argmax(Qb, axis=1)
    _, Qall = value_iteration(env.next_state, env.reward + total,
                              env.terminal, env.config.gamma)
    all_a = np.argmax(Qall, axis=1)

    flips_alone = np.zeros(env.n_states, dtype=bool)
    per_patch = []
    for p, d in zip(pset.patches, deltas):
        _, Qi = value_iteration(env.next_state, env.reward + d, env.terminal,
                                env.config.gamma)
        fi = (np.argmax(Qi, axis=1) != base_a) & env.reachable & ~env.terminal
        flips_alone |= fi
        per_patch.append({"patch_id": p.patch_id, "radius": p.radius,
                          "support": int((p.support(Z) & live).sum()),
                          "policy_flips": int(fi.sum())})

    flips_all = (all_a != base_a) & env.reachable & ~env.terminal
    only_together = flips_all & ~flips_alone
    state_union = union.any(axis=1)

    return {
        "threshold": threshold,
        "reward": {
            "changed_transitions": int(((total != 0) & live).sum()),
            "outside_union": int(((total != 0) & live & ~union).sum()),
            "only_together": int(reward_only_together.sum()),
            "only_together_fraction": (
                float(reward_only_together.sum())
                / max(1, int(((np.abs(total) > threshold) & live).sum()))),
        },
        "policy": {
            "flips_all": int(flips_all.sum()),
            "flips_any_alone": int(flips_alone.sum()),
            "only_together": int(only_together.sum()),
            "only_together_fraction": (float(only_together.sum())
                                       / max(1, int(flips_all.sum()))),
            "flips_outside_support_union": int(
                (flips_all & ~state_union).sum()),
            "flips_outside_fraction": (
                float((flips_all & ~state_union).sum())
                / max(1, int(flips_all.sum()))),
            "sum_of_per_patch_flips": int(sum(r["policy_flips"]
                                              for r in per_patch)),
        },
        "per_patch": per_patch,
        "footprints": footprints(env, env.reward, env.reward + total,
                                 env.config.gamma),
    }


def rung_repository(a: argparse.Namespace) -> Dict[str, Any]:
    env = build_big()
    print("   map %d x %d, %d free cells, %d live transitions"
          % (env.n_rows, env.n_cols, env.n_cells, env.live.sum()))
    out: Dict[str, Any] = {
        "layout": list(BIG_LAYOUT), "n_cells": env.n_cells,
        "n_states": env.n_states, "live_transitions": int(env.live.sum()),
        "patch_cells": [list(c) for c in PATCH_CELLS],
        "grid": [],
    }
    print("   %-6s %-6s | coverage depth overlap | policy flips: all alone "
          "only-together outside-support" % ("radii", "mag"))
    for label, radii in RADII_SWEEP:
        for mag in MAGNITUDE_SWEEP:
            pset = repository(env, radii, magnitude=mag)
            ov = overlap_profile(env, pset)
            comp = composition(env, pset, threshold=abs(mag) + 1e-9)
            out["grid"].append({
                "radii_label": label, "radii": list(radii), "magnitude": mag,
                "overlap": ov, "composition": comp,
                "patches": pset.to_dict()["patches"]})
            print("   %-6s %-6.1f | %8.3f %5d %7d | %11d %5d %13d (%4.1f%%) "
                  "%7d (%4.1f%%)"
                  % (label, mag, ov["coverage"], ov["max_depth"],
                     ov["overlapped_transitions"],
                     comp["policy"]["flips_all"],
                     comp["policy"]["flips_any_alone"],
                     comp["policy"]["only_together"],
                     100 * comp["policy"]["only_together_fraction"],
                     comp["policy"]["flips_outside_support_union"],
                     100 * comp["policy"]["flips_outside_fraction"]))

    # One learning run, so the repository is not only a static analysis.
    space = StateSpace()
    empty = PatchSet(space, ())
    pset = repository(env, LEARNING_RADII, magnitude=LEARNING_MAGNITUDE)
    out["learning_config"] = {"radii": list(LEARNING_RADII),
                              "magnitude": LEARNING_MAGNITUDE,
                              "patches": pset.to_dict()["patches"]}
    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps,
                   eps_decay_steps=a.big_eps_decay)
    union = np.zeros_like(env.live)
    Z = space.table(env)
    for pp in pset.patches:
        union |= pp.support(Z) & env.live
    learn: Dict[str, Any] = {}
    for name, ps in (("none", empty), ("repository", pset)):
        cond = Condition(name, [Phase("baseline", a.big_phase, empty),
                                Phase("intervention", a.big_phase, ps),
                                Phase("removed", a.big_removal, empty)])
        runs = run_seeds(env, cond, qcfg, a.big_seeds, a.big_eval_every,
                         probe=union)
        learn[name] = {
            "curves": {k: curve(runs, k) for k in
                       ("base_return", "steps", "support_visit", "v_rmse",
                        "reached")},
            "phases": runs[0]["phases"],
            "visitation": probe_rates(runs),
            "final_reached": float(np.mean(
                [r["evals"][-1]["reached"] for r in runs])),
            "return_by_phase": _by_phase(runs, "base_return"),
            "steps_by_phase": _by_phase(runs, "steps"),
            "support_visit_by_phase": _by_phase(runs, "support_visit"),
        }
        print("   learning %-10s return by phase %s | steps %s"
              % (name,
                 {k: round(v, 1) for k, v in
                  learn[name]["return_by_phase"].items()},
                 {k: round(v, 1) for k, v in
                  learn[name]["steps_by_phase"].items()}))
    out["learning"] = learn
    return out


def _by_phase(runs: Sequence[Dict[str, Any]], key: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for p in runs[0]["phases"]:
        lo = p["start_episode"] + int(0.67 * p["episodes"])
        hi = p["start_episode"] + p["episodes"]
        vals = [e[key] for r in runs for e in r["evals"]
                if e["phase"] == p["name"] and lo <= e["episode"] <= hi]
        out[p["name"]] = float(np.mean(vals)) if vals else 0.0
    return out


# -- entry point ----------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rungs", nargs="*", default=["fa", "repository"])
    ap.add_argument("--workers", type=int, default=0,
                    help="processes for the network runs; 0 or 1 is serial")
    ap.add_argument("--fa-seeds", type=int, default=12)
    ap.add_argument("--fa-phase", type=int, default=700)
    ap.add_argument("--fa-intervention", type=int, default=2500,
                    help="long, because the stale-buffer arm needs about "
                         "nine hundred episodes to adopt and a shorter phase "
                         "would report that as a failure rather than a delay")
    ap.add_argument("--fa-removal", type=int, default=2500)
    ap.add_argument("--fa-eval-every", type=int, default=25)
    ap.add_argument("--fa-eps-decay", type=int, default=12_000)
    ap.add_argument("--leak-seeds", type=int, default=8)
    ap.add_argument("--leak-warmup", type=int, default=600)
    ap.add_argument("--leak-updates", type=int, default=200)
    ap.add_argument("--big-seeds", type=int, default=24)
    ap.add_argument("--big-phase", type=int, default=800)
    ap.add_argument("--big-removal", type=int, default=1500)
    ap.add_argument("--big-eval-every", type=int, default=25)
    ap.add_argument("--big-eps-decay", type=int, default=12_000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.fa_seeds, a.fa_phase, a.fa_eval_every = 3, 300, 50
        a.fa_intervention, a.fa_removal = 700, 500
        a.leak_seeds, a.leak_warmup, a.leak_updates = 2, 250, 100
        a.big_seeds, a.big_phase, a.big_removal = 6, 300, 500
        a.big_eval_every = 50

    common.seed_everything(0)
    out: Dict[str, Any] = {"config": vars(a)}
    print("D  scaling up, one rung at a time")
    if "fa" in a.rungs:
        print("  rung 1: function approximation")
        out["function_approximation"] = rung_function_approximation(a)
    if "repository" in a.rungs:
        print("  rung 2: a repository on a larger map")
        out["repository"] = rung_repository(a)
    common.save_json("r4_scaling", out)
    print("   -> %s" % (common.DATA / "r4_scaling.json"))
    return out


if __name__ == "__main__":
    main()
