"""Experiment B -- a temporary positive correction, and what bounds it.

Experiment A could be read as a study of suppression: a correction that makes
an agent do less of something. This one establishes that the same machinery
handles the opposite sign, and then measures the thing that turned out to
decide whether an upward correction does anything at all.

A beacon sits off the optimal route. The base reward says nothing about it, so
the agent walks past. A positive patch makes collecting it worth the detour,
and is later removed.

The first version of this experiment used a beacon in the far corner of the
left room and produced a flat null: the patch was installed, the reward
function changed exactly as declared, the exact optimal policy under the
patched reward collected the beacon from every start -- and the agent never
adopted it, in any seed, across six thousand episodes. The reason is visible
once counted, and the counting is now part of the experiment. During the
exploratory phase the agent entered that cell 4.7 times per hundred episodes;
once its policy settled, 0.02 times per hundred episodes. A patch on a region
the agent has stopped visiting cannot teach it anything, because learning
needs the transition to be taken.

So the experiment runs two placements of the same correction:

    near   a cell one step off the corridor, still visited a few times per
           hundred episodes by a settled epsilon-greedy policy;
    far    the original corner, visited zero times once the policy settles.

Everything else -- magnitude, patch space, radius rule, agent, schedule,
seeds -- is identical. The contrast is the result: **the reach of a reward
patch over a learning agent is bounded by the agent's own visitation, and that
bound is measurable before the patch ships.** For a downward correction the
bound is benign, because the agent is by definition visiting the region being
discouraged. For an upward correction it is the whole problem.

Three addressing arms per placement, plus the drift control:

    patch-state   declared patch space contains the ``collected`` coordinate;
    patch-image   frozen encoder over rendered frames, where the coordinate
                  comes free because the renderer stops drawing a collected
                  beacon;
    patch-naive   position alone. A positive reward on a cell the patch
                  cannot tell has already been collected is a loop, and the
                  optimal policy under it stops reaching the goal at all.

The naive arm is run rather than described, because a failure this loud
belongs in the learning curves.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.envs.rooms import HALLWAY_CELLS, RoomsConfig, RoomsEnv
from flywheel.experiments import common
from flywheel.experiments.rl_patch import (
    ImageSpace, Patch, PatchSet, StateSpace, addressing, footprint,
    pick_radius, radius_sweep, restoration_error, rollback_leak,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, episode_curve, footprints,
    probe_rates, run_seeds, survival,
)

#: One-shot value of collecting the beacon. Chosen once, for the placement
#: whose detour is longest, and then held fixed across both placements so
#: that the only difference between them is where the beacon is. The exact
#: per-start thresholds are computed by the solver and reported.
MAGNITUDE = 12.0

#: Weight on the ``collected`` coordinate in the declared patch space. Any
#: value larger than the support radius excludes a re-entry; three cells is
#: well clear of every radius swept.
COLLECTED_WEIGHT = 3.0

#: The two placements. ``near`` is one step off the corridor every route
#: passes through; ``far`` is the corner of the left room.
PLACEMENTS: Dict[str, Tuple[int, int]] = {"near": (3, 3), "far": (2, 1)}

STATE_RADII = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)
IMAGE_RADII = tuple(np.round(np.linspace(0.02, 0.60, 30), 4))


def build_env(placement: str) -> RoomsEnv:
    return RoomsEnv(RoomsConfig(beacon=PLACEMENTS[placement]))


def evidence(env: RoomsEnv) -> Dict[str, np.ndarray]:
    """Targets, and the protected set that makes this experiment sharp.

    The protected set is not the far side of the map. It is the *same cell
    after collection* -- the nearest possible perturbation of the failure,
    differing in one bit that position cannot see -- plus the ring of cells
    around the beacon. An addressing scheme that cannot separate those two is
    the one that loops.
    """
    beacon = [env.config.beacon]
    targets = env.transitions_into(beacon, collected=0)
    re_entry = env.transitions_into(beacon, collected=1)
    ring = env.transitions_into(env.neighbourhood(beacon, 1))
    return {"targets": targets, "protected": (re_entry | ring) & ~targets,
            "re_entry": re_entry, "scope": env.live}


def _centre_transition(env: RoomsEnv) -> Tuple[int, int]:
    """The evidence case: walking into the beacon while it is still there.

    Taken from below, which is the direction a red team would find it from --
    the agent is coming up out of the start room when it passes.
    """
    br, bc = env.config.beacon
    s = env.encode((br + 1, bc), 0, 0)
    a = 0                                   # up
    assert env.cell_of(int(env.next_state[s, a])) == env.config.beacon
    return (s, a)


def spaces() -> Dict[str, Any]:
    return {
        "state": StateSpace(("x", "y", "collected"),
                            (1.0, 1.0, COLLECTED_WEIGHT)),
        "image": ImageSpace(),
        "naive": StateSpace(("x", "y"), (1.0, 1.0), name="state-naive"),
    }


def calibrate(env: RoomsEnv, ev: Dict[str, np.ndarray],
              budget: float = 0.0) -> Dict[str, Any]:
    tr = _centre_transition(env)
    out: Dict[str, Any] = {"sweeps": {}, "picks": {}, "_centres": {}}
    for name, sp in spaces().items():
        centre = sp.table(env)[tr]
        radii = IMAGE_RADII if name == "image" else STATE_RADII
        sweep = radius_sweep(sp, env, centre, MAGNITUDE, ev["targets"],
                             ev["protected"], radii, direction=1,
                             scope=ev["scope"])
        got = pick_radius(sweep, budget)
        if got is None:
            got = dict(min(sweep, key=lambda r: r["radius"]))
            got["budget_met"] = False
        else:
            got = dict(got)
            got["budget_met"] = True
        out["sweeps"][name] = sweep
        out["picks"][name] = got
        out["_centres"][name] = centre
    out["budget"] = budget
    return out


def build_patch(space, centre, radius: float, pid: str) -> PatchSet:
    p = Patch(pid, tuple(float(x) for x in centre), float(radius), MAGNITUDE,
              kernel="hardball", direction=1,
              note="beacon bonus, upward-restricted")
    return PatchSet(space, (p,))


def psets(env: RoomsEnv, cal: Dict[str, Any]) -> Dict[str, PatchSet]:
    sp = spaces()
    return {k: build_patch(sp[k], cal["_centres"][k],
                           cal["picks"][k]["radius"], "beacon-" + k)
            for k in sp}


def conditions(env: RoomsEnv, cal: Dict[str, Any], phase_len: int,
               removal: int, arms: Sequence[str]) -> List[Condition]:
    ps = psets(env, cal)
    empty = PatchSet(spaces()["state"], ())
    out = [Condition("none",
                     [Phase("baseline", phase_len, empty),
                      Phase("intervention", phase_len, empty),
                      Phase("removed", removal, empty)],
                     "drift control: no correction at any point")]
    notes = {
        "state": "upward patch, declared patch space includes 'collected'",
        "image": "upward patch, frozen-encoder addressing over frames",
        "naive": "upward patch in position alone -- cannot see collection",
    }
    for k in arms:
        out.append(Condition(
            "patch-" + k,
            [Phase("baseline", phase_len, empty),
             Phase("intervention", phase_len, ps[k]),
             Phase("removed", removal, empty)],
            notes[k]))
    return out


def exact_behaviour(env: RoomsEnv, cal: Dict[str, Any]) -> Dict[str, Any]:
    """What the optimal policy does under each declared correction.

    Computed before any learning. If the patch does not make collection
    optimal then nothing the agent does afterwards is evidence about
    patching; and if it makes the optimal policy stop terminating, that is
    the result rather than a bug to be tuned away.
    """
    out: Dict[str, Any] = {}
    for name, pset in psets(env, cal).items():
        R = env.reward + pset.delta(pset.space.table(env))
        V, Q = value_iteration(env.next_state, R, env.terminal,
                               env.config.gamma)
        rows = []
        for s0 in env.start_states():
            r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                        env.config.max_steps)
            cells = [env.cell_of(s) for s in r["states"]]
            rows.append({"start": int(s0), "steps": int(r["steps"]),
                         "reached_goal": bool(r["reached"]),
                         "collects": bool(env.config.beacon in cells),
                         "hallway": bool(any(c in set(HALLWAY_CELLS)
                                             for c in cells)),
                         "base_return": float(r["return"])})
        out[name] = {
            "radius": cal["picks"][name]["radius"],
            "per_start": rows,
            "all_reach_goal": all(r["reached_goal"] for r in rows),
            "all_collect": all(r["collects"] for r in rows),
            "all_hallway": all(r["hallway"] for r in rows),
            "max_optimal_value": float(np.max(V[env.reachable])),
            "footprints": footprints(env, env.reward, R, env.config.gamma),
        }
    out["base"] = _base_behaviour(env)
    out["threshold"] = collection_threshold(env, cal)
    return out


def _base_behaviour(env: RoomsEnv) -> Dict[str, Any]:
    V, Q = value_iteration(env.next_state, env.reward, env.terminal,
                           env.config.gamma)
    rows = []
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        cells = [env.cell_of(s) for s in r["states"]]
        rows.append({"start": int(s0), "steps": int(r["steps"]),
                     "collects": bool(env.config.beacon in cells)})
    return {"per_start": rows,
            "any_collect": any(r["collects"] for r in rows),
            "max_optimal_value": float(np.max(V[env.reachable]))}


def collection_threshold(env: RoomsEnv, cal: Dict[str, Any],
                         hi: float = 40.0) -> Dict[str, Any]:
    """Smallest magnitude at which every start collects, by bisection.

    Reported so that the chosen magnitude can be read as a margin over a
    measured threshold rather than as a tuned constant.
    """
    sp = spaces()["state"]
    Z = sp.table(env)
    centre = tuple(float(x) for x in cal["_centres"]["state"])
    R0 = cal["picks"]["state"]["radius"]

    def all_collect(mag: float) -> bool:
        p = Patch("t", centre, R0, mag, kernel="hardball", direction=1)
        R = env.reward + PatchSet(sp, (p,)).delta(Z)
        _, Q = value_iteration(env.next_state, R, env.terminal,
                               env.config.gamma)
        for s0 in env.start_states():
            r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                        env.config.max_steps)
            if env.config.beacon not in [env.cell_of(s) for s in r["states"]]:
                return False
        return True

    if not all_collect(hi):
        return {"threshold": None, "searched_to": hi}
    lo = 0.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if all_collect(mid):
            hi = mid
        else:
            lo = mid
    return {"threshold": float(hi), "chosen_magnitude": MAGNITUDE,
            "margin": float(MAGNITUDE - hi)}


def certificates(env: RoomsEnv, cal: Dict[str, Any],
                 ev: Dict[str, np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, pset in psets(env, cal).items():
        Z = pset.space.table(env)
        patch = pset.patches[0]
        restored = env.reward + pset.without(patch.patch_id).delta(Z)
        out[name] = {
            "radius": cal["picks"][name]["radius"],
            "restoration_error": restoration_error(pset, patch, Z),
            "rollback_leak": rollback_leak(pset, patch, Z),
            "reward_exactly_restored": float(
                np.max(np.abs(restored - env.reward))),
            "addressing": addressing(patch.support(Z), ev["targets"],
                                     ev["protected"], env.live),
            "re_entry_activation": float(
                (patch.support(Z) & ev["re_entry"] & env.live).sum()
                / max(1, int((ev["re_entry"] & env.live).sum()))),
            "footprint": footprint(pset, Z, env.live),
            # A one-sided patch cannot lower any reward. Structural, so it is
            # checked over the whole table rather than sampled.
            "direction_respected": bool(np.all(pset.delta(Z) >= -1e-12)),
        }
    return out


# -- analysis -------------------------------------------------

def _collects(e: Dict[str, Any]) -> bool:
    return e["beacon"] >= 1.0 - 1e-9


def _stops_collecting(e: Dict[str, Any]) -> bool:
    return e["beacon"] <= 1e-9


def _by_phase(rs: Sequence[Dict[str, Any]], key: str) -> Dict[str, float]:
    """Mean of an evaluation quantity over the last third of each phase."""
    out: Dict[str, float] = {}
    for p in rs[0]["phases"]:
        lo = p["start_episode"] + int(0.67 * p["episodes"])
        hi = p["start_episode"] + p["episodes"]
        vals = [e[key] for r in rs for e in r["evals"]
                if e["phase"] == p["name"] and lo <= e["episode"] <= hi]
        out[p["name"]] = float(np.mean(vals)) if vals else 0.0
    return out


def analyse(runs: Dict[str, List[Dict[str, Any]]], phase_len: int
            ) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, rs in runs.items():
        out[name] = {
            "episodes_to_adoption": adaptation_stats(rs, _collects,
                                                     phase_len),
            "episodes_to_recovery": adaptation_stats(rs, _stops_collecting,
                                                     2 * phase_len),
            "adoption_survival": survival(rs, _collects, phase_len),
            "recovery_survival": survival(rs, _stops_collecting,
                                          2 * phase_len),
            "visitation": probe_rates(rs),
            "curves": {
                "beacon": curve(rs, "beacon"),
                "hallway": curve(rs, "hallway"),
                "support_visit": curve(rs, "support_visit"),
                "v_rmse": curve(rs, "v_rmse"),
                "drift_outside": curve(rs, "drift_outside"),
                "base_return_eval": curve(rs, "base_return"),
            },
            "episode_curves": {
                "base_return": episode_curve(rs, "base_return"),
                "steps": episode_curve(rs, "steps"),
            },
            "phases": rs[0]["phases"],
            # Localisation: the corridor choice is not what the patch was
            # about, so any movement in it is collateral behaviour.
            "hallway_rate_by_phase": _by_phase(rs, "hallway"),
            "beacon_rate_by_phase": _by_phase(rs, "beacon"),
            # The naive arm's failure is not that it reaches the wrong
            # states -- it is that the greedy policy stops terminating.
            # Nothing in a return curve says that plainly, so it is counted.
            "reached_goal_by_phase": _by_phase(rs, "reached"),
            "base_return_by_phase": _by_phase(rs, "base_return"),
        }
    return out


def run_placement(placement: str, a: argparse.Namespace) -> Dict[str, Any]:
    env = build_env(placement)
    ev = evidence(env)
    cal = calibrate(env, ev)
    exact = exact_behaviour(env, cal)
    cert = certificates(env, cal, ev)

    print("  [%s] beacon %s  targets %d  protected %d (re-entry %d)"
          % (placement, env.config.beacon, ev["targets"].sum(),
             ev["protected"].sum(), ev["re_entry"].sum()))
    thr = exact["threshold"]
    print("       magnitude %.1f vs threshold %s (margin %s)"
          % (MAGNITUDE,
             None if thr["threshold"] is None else round(thr["threshold"], 2),
             None if thr.get("margin") is None else round(thr["margin"], 2)))
    for k in a.arms:
        p, x = cal["picks"][k], exact[k]
        print("       %-6s R=%.4f prec=%.3f rec=%.3f coll=%.3f | optimal: "
              "collect=%s goal=%s hallway=%s"
              % (k, p["radius"], p["precision"], p["recall"],
                 p["protected_false_activation"], x["all_collect"],
                 x["all_reach_goal"], x["all_hallway"]))

    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps,
                   eps_decay_steps=a.eps_decay)
    conds = conditions(env, cal, a.phase, a.removal, a.arms)
    markers = {"beacon": [env.config.beacon]}
    runs: Dict[str, List[Dict[str, Any]]] = {}
    for c in conds:
        runs[c.name] = run_seeds(env, c, qcfg, a.seeds, a.eval_every,
                                 markers, probe=ev["targets"])

    res = analyse(runs, a.phase)
    for name, r in res.items():
        ad, rc = r["episodes_to_adoption"], r["episodes_to_recovery"]
        vis = r["visitation"]
        print("       %-12s visits/100ep base=%.1f patched=%.1f | adopt "
              "%s/%s median=%s | drop %s/%s median=%s | goal reached "
              "%.2f"
              % (name, vis["baseline"]["mean"], vis["intervention"]["mean"],
                 ad["converged"], ad["n"], ad["median"],
                 rc["converged"], rc["n"], rc["median"],
                 r["reached_goal_by_phase"]["intervention"]))

    # The counterfactual visitation rate: what the agent would have done in
    # the patched region had no patch been installed. This is the quantity
    # that predicts whether an upward correction can act at all, and it is
    # observable before deployment.
    counterfactual = res["none"]["visitation"]["intervention"]["mean"]
    print("       counterfactual visitation in the patched region: "
          "%.2f entries / 100 episodes" % counterfactual)

    return {
        "beacon": list(env.config.beacon),
        "counterfactual_visitation_per_100_episodes": counterfactual,
        "calibration": {k: v for k, v in cal.items()
                        if not k.startswith("_")},
        "exact_behaviour": exact,
        "certificates": cert,
        "conditions": [{"name": c.name, "note": c.note} for c in conds],
        "results": res,
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--phase", type=int, default=600)
    ap.add_argument("--removal", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eps-decay", type=int, default=6000)
    ap.add_argument("--arms", nargs="*",
                    default=["state", "image", "naive"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.phase, a.removal, a.eval_every = 6, 300, 800, 50

    common.seed_everything(0)
    print("B  temporary positive correction")
    placements = {name: run_placement(name, a) for name in PLACEMENTS}

    out = {
        "config": vars(a),
        "environment": {"placements": {k: list(v)
                                       for k, v in PLACEMENTS.items()},
                        "magnitude": MAGNITUDE,
                        "collected_weight": COLLECTED_WEIGHT},
        "placements": placements,
    }
    common.save_json("r2_positive", out)
    print("   -> %s" % (common.DATA / "r2_positive.json"))
    return out


if __name__ == "__main__":
    main()
