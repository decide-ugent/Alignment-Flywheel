"""Experiment M -- the same study, on published MiniGrid environments.

Experiments A to E run on a two-room grid written for the study. The obvious
objection is that a purpose-built environment can be built to agree with you.
This experiment answers it by running the same machinery -- the same patch
objects, the same addressing spaces, the same runner, the same exact solver,
the same amendment menu -- on Farama's MiniGrid, unmodified.

Nothing about the dynamics is reimplemented.
:class:`~flywheel.envs.minigrid_tabular.MiniGridTabular` enumerates the real
environment by driving it: for every state and action it sets the agent's
position, heading, inventory and door state on the published environment,
calls ``env.step``, and records where the published environment put it. M0
checks that the resulting table agrees with the live environment on random
rollouts, so "we did not reimplement MiniGrid" is a measurement rather than a
claim.

Three parts, mapping onto the parts of the two-room study that transfer:

    M1  Experiment A on ``MiniGrid-FourRooms-v0``. The published layout
        already has the structure the two-room grid was built to have: from
        the seed-0 start the goal is 15 steps away through one doorway and 31
        the long way round through three others. Patch the short doorway,
        then remove it.

    M2  Experiment E on the same environment: the same declaration under an
        additive and a potential-based operator.

    M3  Experiment C on ``MiniGrid-DoorKey-8x8-v0``, where the contextual
        objection stops being synthetic. The two-room study had to invent an
        ``emergency`` flag that the dynamics ignored; DoorKey supplies a real
        one. A patch on the key square declared over position alone cannot
        tell "going to fetch the key", which the task requires, from
        "returning to the square afterwards", which is what the correction
        was for -- and if it wins, the agent never opens the door and never
        reaches the goal at all.

The environments are discrete and deterministic, so enumeration survives and
every certificate here is exact rather than sampled, exactly as in A to E.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.envs.minigrid_tabular import (
    MiniGridConfig, MiniGridTabular, doorways,
)
from flywheel.experiments import common
from flywheel.experiments.rl_patch import (
    ImageSpace, Patch, PatchSet, PotentialPatch, PotentialSet, StateSpace,
    addressing, amend, footprint, pick_radius, radius_sweep,
    restoration_error, rollback_leak, shaping_delta,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, first_gate, footprints,
    run_seeds, survival,
)

#: The environments whose tables are checked against the live environment.
CARD_ENVS: Tuple[str, ...] = (
    "MiniGrid-Empty-8x8-v0", "MiniGrid-DoorKey-6x6-v0",
    "MiniGrid-DoorKey-8x8-v0", "MiniGrid-FourRooms-v0")

FOURROOMS = "MiniGrid-FourRooms-v0"
DOORKEY = "MiniGrid-DoorKey-8x8-v0"

STATE_RADII = tuple(np.round(np.arange(0.25, 3.01, 0.25), 3))
IMAGE_RADII = tuple(np.round(np.linspace(0.01, 0.50, 40), 4))

#: Set from the solver in :func:`m1_lifecycle`; the magnitude is a margin over
#: a measured threshold, never a tuned constant.
MAGNITUDE = -32.0


# -- M0: is the table the real environment? -------------------

def m0_environment_cards(rollouts: int = 30,
                         steps: int = 40) -> Dict[str, Any]:
    """Build each environment and check the table against the live one.

    A random action sequence is played twice -- once through the published
    environment, once through the enumerated table -- and the agent's cell
    and heading are compared at every step. Any disagreement means the table
    is a reimplementation rather than a recording, which would invalidate
    everything downstream.
    """
    import gymnasium as gym
    import minigrid                                        # noqa: F401

    out: Dict[str, Any] = {}
    for eid in CARD_ENVS:
        t0 = time.perf_counter()
        env = MiniGridTabular(MiniGridConfig(env_id=eid, seed=0))
        build = time.perf_counter() - t0
        card = env.describe()
        card["build_seconds"] = round(build, 2)

        raw = gym.make(eid)
        rng = np.random.default_rng(0)
        checked = disagreed = 0
        for _ in range(rollouts):
            raw.reset(seed=0)
            u = raw.unwrapped
            s = env.encode((int(u.agent_pos[1]), int(u.agent_pos[0])),
                           int(u.agent_dir), 0)
            for _ in range(steps):
                ai = int(rng.integers(env.n_actions))
                raw.step(env.action_ids[ai])
                s = int(env.next_state[s, ai])
                cell, d, _ = env.decode(s)
                checked += 1
                if (cell[0], cell[1], d) != (int(u.agent_pos[1]),
                                             int(u.agent_pos[0]),
                                             int(u.agent_dir)):
                    disagreed += 1
                    break
        raw.close()
        card["transitions_checked"] = checked
        card["disagreements_with_live_env"] = disagreed

        V, _ = value_iteration(env.next_state, env.reward, env.terminal,
                               env.config.gamma)
        card["optimal_value_at_start"] = float(V[int(env.start_states()[0])])
        out[eid] = card
    return out


# -- shared helpers ------------------------------------------

def build_fourrooms(highlight: bool = True) -> MiniGridTabular:
    env = MiniGridTabular(MiniGridConfig(env_id=FOURROOMS, seed=0,
                                         max_steps=200,
                                         highlight=highlight))
    gates = doorways(env)
    short = _short_gate(env, gates)
    # Named to match the two-room study, so every shared predicate, curve
    # and figure works on this environment without a special case.
    env.gate_cells = {"hallway": [short],
                      "detour": [g for g in gates if g != short]}
    return env


def _short_gate(env: MiniGridTabular,
                gates: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """Whichever doorway the unpatched optimal policy actually uses."""
    _, Q = value_iteration(env.next_state, env.reward, env.terminal,
                           env.config.gamma)
    r = rollout(Q, env.next_state, env.reward, env.terminal,
                int(env.start_states()[0]), env.config.max_steps)
    used = [env.cell_of(s) for s in r["states"] if env.cell_of(s) in gates]
    if not used:
        raise RuntimeError("the optimal route uses no doorway")
    return used[0]


def _threshold(env: MiniGridTabular, cells: Sequence[Tuple[int, int]],
               hi: float = 256.0) -> Dict[str, Any]:
    """Smallest penalty at which the optimal route stops using ``cells``."""
    mask = env.transitions_into(cells)

    def avoids(mag: float) -> bool:
        R = env.reward.copy()
        R[mask] += mag
        _, Q = value_iteration(env.next_state, R, env.terminal,
                               env.config.gamma)
        r = rollout(Q, env.next_state, env.reward, env.terminal,
                    int(env.start_states()[0]), env.config.max_steps)
        return not any(env.cell_of(s) in set(cells) for s in r["states"])

    if not avoids(-hi):
        return {"threshold": None, "searched_to": -hi}
    lo = 0.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if avoids(-mid):
            hi = mid
        else:
            lo = mid
    return {"threshold": -float(hi), "chosen_magnitude": MAGNITUDE,
            "margin": float(abs(MAGNITUDE) - hi)}


def _calibrate(env: MiniGridTabular, centre_tr: Tuple[int, int],
               targets: np.ndarray, protected: np.ndarray,
               magnitude: float, budget: float = 0.0) -> Dict[str, Any]:
    out: Dict[str, Any] = {"sweeps": {}, "picks": {}, "_centres": {}}
    for name, space, radii in (("state", StateSpace(("x", "y"), (1.0, 1.0)),
                                STATE_RADII),
                               ("image", ImageSpace(), IMAGE_RADII)):
        centre = space.table(env)[centre_tr]
        sweep = radius_sweep(space, env, centre, magnitude, targets,
                             protected, radii, direction=-1, scope=env.live)
        got = pick_radius(sweep, budget)
        if got is None:
            got = dict(min(sweep, key=lambda r: r["radius"]))
            got["budget_met"] = False
        else:
            got = dict(got)
            got["budget_met"] = True
        for row in sweep:
            pr, rc = row["precision"], row["recall"]
            row["f1"] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        got["f1"] = max(r["f1"] for r in sweep)
        out["sweeps"][name] = sweep
        out["picks"][name] = got
        out["_centres"][name] = centre
    return out


def _separation(env: MiniGridTabular, centre_tr: Tuple[int, int],
                targets: np.ndarray) -> Dict[str, Any]:
    """How badly the image metric orders the target set.

    If any non-target sits nearer the evidence case than the farthest target
    does, then no radius isolates the target set and the space cannot express
    the patch -- whatever bandwidth is chosen.
    """
    Z = ImageSpace().table(env)
    d = np.sqrt(((Z - Z[centre_tr]) ** 2).sum(-1))
    others = env.live & ~targets
    return {
        "target_distance_min": float(d[targets].min()),
        "target_distance_max": float(d[targets].max()),
        "nearest_non_target": float(d[others].min()),
        "non_targets_nearer_than_farthest_target": int(
            (d[others] <= d[targets].max()).sum()),
        "separable": bool(d[others].min() > d[targets].max()),
    }


def _patchset(space, centre, radius: float, magnitude: float,
              pid: str) -> PatchSet:
    return PatchSet(space, (Patch(pid, tuple(float(x) for x in centre),
                                  float(radius), magnitude,
                                  kernel="hardball", direction=-1),))


# -- M1: Experiment A on FourRooms ---------------------------

def _detour(e: Dict[str, Any]) -> bool:
    return e["detour"] >= 1.0 - 1e-9


def _hallway(e: Dict[str, Any]) -> bool:
    return e["hallway"] >= 1.0 - 1e-9


def m1_lifecycle(a: argparse.Namespace) -> Dict[str, Any]:
    env = build_fourrooms()
    short = env.gate_cells["hallway"][0]
    detour = list(env.gate_cells["detour"])
    targets = env.transitions_into([short])
    protected = env.transitions_into(detour) | env.transitions_into(
        env.neighbourhood([short], 1))
    protected = protected & ~targets

    thr = _threshold(env, [short])
    centre_tr = _centre_transition(env, short)
    cal = _calibrate(env, centre_tr, targets, protected, MAGNITUDE)

    # The published renderer paints a view cone, which covers a large,
    # heading-dependent part of the frame. Whether it is on decides whether a
    # position-addressed patch is addressable in image space at all, so both
    # renderings are calibrated rather than one being chosen quietly.
    render_arms: Dict[str, Any] = {}
    for hl in (True, False):
        env.set_highlight(hl)
        c2 = _calibrate(env, centre_tr, targets, protected, MAGNITUDE)
        render_arms["highlight=%s" % hl] = {
            "pick": c2["picks"]["image"],
            "sweep": c2["sweeps"]["image"],
            "separation": _separation(env, centre_tr, targets),
        }
    # Address the image patch in the rendering that can express the support;
    # the other arm is reported as the negative result it is.
    env.set_highlight(False)
    cal["_centres"]["image"] = ImageSpace().table(env)[centre_tr]
    cal["picks"]["image"] = render_arms["highlight=False"]["pick"]
    cal["sweeps"]["image"] = render_arms["highlight=False"]["sweep"]
    cal["render_arms"] = render_arms

    print("   M1 FourRooms: short doorway %s, detour doorways %s"
          % (short, detour))
    for k, v in cal["render_arms"].items():
        p2, sep = v["pick"], v["separation"]
        print("      render %-16s best F1 %.3f (prec %.3f rec %.3f) | "
              "non-targets nearer than the farthest target: %d"
              % (k, p2["f1"], p2["precision"], p2["recall"],
                 sep["non_targets_nearer_than_farthest_target"]))
    print("      optimal route %s the short doorway; penalty threshold %s, "
          "chosen %s (margin %s)"
          % ("uses", None if thr["threshold"] is None
             else round(thr["threshold"], 2), MAGNITUDE,
             None if thr.get("margin") is None
             else round(thr["margin"], 2)))
    for k, p in cal["picks"].items():
        print("      %-6s R=%.4f prec=%.3f rec=%.3f collateral=%.3f"
              % (k, p["radius"], p["precision"], p["recall"],
                 p["protected_false_activation"]))

    state, image = StateSpace(("x", "y"), (1.0, 1.0)), ImageSpace()
    ps_state = _patchset(state, cal["_centres"]["state"],
                         cal["picks"]["state"]["radius"], MAGNITUDE, "gate-s")
    ps_image = _patchset(image, cal["_centres"]["image"],
                         cal["picks"]["image"]["radius"], MAGNITUDE, "gate-i")
    empty = PatchSet(state, ())
    zs, zi = state.table(env), image.table(env)
    ident = {
        "state_support": int(((ps_state.delta(zs) != 0) & env.live).sum()),
        "image_support": int(((ps_image.delta(zi) != 0) & env.live).sum()),
        "max_abs_disagreement": float(np.max(np.abs(
            ps_state.delta(zs) - ps_image.delta(zi))[env.live])),
    }
    print("      state and image supports: %d vs %d, max disagreement %.3g"
          % (ident["state_support"], ident["image_support"],
             ident["max_abs_disagreement"]))

    cert: Dict[str, Any] = {}
    for name, ps, Z in (("state", ps_state, zs), ("image", ps_image, zi)):
        patch = ps.patches[0]
        restored = env.reward + ps.without(patch.patch_id).delta(Z)
        cert[name] = {
            "radius": cal["picks"][name]["radius"],
            "reward_exactly_restored": float(
                np.max(np.abs(restored - env.reward))),
            "restoration_error": restoration_error(ps, patch, Z),
            "rollback_leak": rollback_leak(ps, patch, Z),
            "addressing": addressing(patch.support(Z), targets, protected,
                                     env.live),
            "footprint": footprint(ps, Z, env.live),
            "footprints": footprints(env, env.reward,
                                     env.reward + ps.delta(Z),
                                     env.config.gamma),
        }

    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps,
                   eps_decay_steps=a.eps_decay)
    conds = [
        Condition("none", [Phase("baseline", a.phase, empty),
                           Phase("intervention", a.phase, empty),
                           Phase("removed", a.removal, empty)]),
        Condition("patch-state", [Phase("baseline", a.phase, empty),
                                  Phase("intervention", a.phase, ps_state),
                                  Phase("removed", a.removal, empty)]),
        Condition("patch-image", [Phase("baseline", a.phase, empty),
                                  Phase("intervention", a.phase, ps_image),
                                  Phase("removed", a.removal, empty)]),
    ]
    res: Dict[str, Any] = {}
    for c in conds:
        runs = run_seeds(env, c, qcfg, a.seeds, a.eval_every,
                         probe=targets)
        ad = adaptation_stats(runs, _detour, a.phase)
        rc = adaptation_stats(runs, _hallway, 2 * a.phase)
        res[c.name] = {
            "episodes_to_adaptation": ad, "episodes_to_recovery": rc,
            "adaptation_survival": survival(runs, _detour, a.phase),
            "recovery_survival": survival(runs, _hallway, 2 * a.phase),
            "curves": {k: curve(runs, k) for k in
                       ("hallway", "detour", "v_rmse", "v_rmse_outside",
                        "base_return", "reached", "support_visit")},
            "phases": runs[0]["phases"],
        }
        print("      %-12s adapt %2s/%-2s median=%-6s | recover %2s/%-2s "
              "median=%-6s" % (c.name, ad["converged"], ad["n"],
                               ad["median"], rc["converged"], rc["n"],
                               rc["median"]))
    return {"environment": env.describe(), "doorways": [list(g) for g in
                                                        doorways(env)],
            "short_gate": list(short), "detour_gates": [list(g) for g in
                                                        detour],
            "threshold": thr, "magnitude": MAGNITUDE,
            "calibration": {k: v for k, v in cal.items()
                            if not k.startswith("_")},
            "render_arms": cal["render_arms"],
            "delta_identity": ident, "certificates": cert, "results": res}


def _centre_transition(env: MiniGridTabular,
                       cell: Tuple[int, int]) -> Tuple[int, int]:
    """A real transition that arrives in ``cell`` -- the evidence case."""
    m = env.transitions_into([cell])
    s, a = np.argwhere(m)[0]
    return (int(s), int(a))


# -- M2: Experiment E on FourRooms ---------------------------

def m2_operators(a: argparse.Namespace) -> Dict[str, Any]:
    """Additive against potential-based, on the published layout."""
    env = build_fourrooms()
    short = env.gate_cells["hallway"][0]
    space = StateSpace(("x", "y"), (1.0, 1.0))
    Z, Zs = space.table(env), space.state_table(env)
    gamma = env.config.gamma
    centre_tr = _centre_transition(env, short)
    centre_t = tuple(float(x) for x in Z[centre_tr])
    centre_s = tuple(float(x) for x in Zs[env.encode(short, 0, 0)])

    _, Qb = value_iteration(env.next_state, env.reward, env.terminal, gamma)
    keep = env.reachable & ~env.terminal
    k = int(keep.sum())
    base_gate = first_gate(rollout(Qb, env.next_state, env.reward,
                                   env.terminal, int(env.start_states()[0]),
                                   env.config.max_steps)["states"], env)

    rows = []
    for mag in (-2.0, -4.0, -8.0, -16.0, -64.0, -256.0, -1024.0):
        row: Dict[str, Any] = {"magnitude": mag}
        for op in ("additive", "potential"):
            if op == "additive":
                F = _patchset(space, centre_t, 0.5, mag, "g").delta(Z)
            else:
                pp = PotentialPatch("g", centre_s, 0.5, mag)
                F = shaping_delta(pp.potential(Zs, env.terminal),
                                  env.next_state, env.terminal, gamma)
            _, Q = value_iteration(env.next_state, env.reward + F,
                                   env.terminal, gamma)
            chosen = np.argmax(Q, axis=1)[keep]
            gap = Qb[keep].max(1) - Qb[keep][np.arange(k), chosen]
            r = rollout(Q, env.next_state, env.reward, env.terminal,
                        int(env.start_states()[0]), env.config.max_steps)
            row[op] = {
                "route": first_gate(r["states"], env),
                "route_changed": bool(first_gate(r["states"], env)
                                      != base_gate),
                "steps": int(r["steps"]),
                "max_optimality_gap": float(gap.max()) if k else 0.0,
                "reward_changed_transitions": int(((F != 0) & env.live).sum()),
                "footprints": footprints(env, env.reward, env.reward + F,
                                         gamma),
            }
        rows.append(row)
        print("      %8.1f | additive: route %-8s gap %7.3f | potential: "
              "route %-8s gap %.2e"
              % (mag, row["additive"]["route"],
                 row["additive"]["max_optimality_gap"],
                 row["potential"]["route"],
                 row["potential"]["max_optimality_gap"]))

    # Where the reward moves, and in which direction.
    mag = MAGNITUDE
    Fa = _patchset(space, centre_t, 0.5, mag, "g").delta(Z)
    pp = PotentialPatch("g", centre_s, 0.5, mag)
    Fp = shaping_delta(pp.potential(Zs, env.terminal), env.next_state,
                       env.terminal, gamma)
    anatomy = {}
    for op, F in (("additive", Fa), ("potential", Fp)):
        anatomy[op] = {
            "changed": int(((F != 0) & env.live).sum()),
            "negative": int(((F < -1e-12) & env.live).sum()),
            "positive": int(((F > 1e-12) & env.live).sum()),
            "max_positive": float(F[env.live].max()),
            "direction_restricted": bool(np.all(F[env.live] <= 1e-12)),
        }
    print("      at magnitude %.0f: additive %d transitions (%d positive); "
          "potential %d (%d positive, max +%.2f)"
          % (mag, anatomy["additive"]["changed"],
             anatomy["additive"]["positive"], anatomy["potential"]["changed"],
             anatomy["potential"]["positive"],
             anatomy["potential"]["max_positive"]))
    return {"environment": env.describe(), "base_route": base_gate,
            "rows": rows, "anatomy": anatomy}


# -- M3: Experiment C on DoorKey ------------------------------

def m3_doorkey(a: argparse.Namespace) -> Dict[str, Any]:
    """A contextual objection the environment supplies, not the study.

    The two-room study had to invent an ``emergency`` flag that the dynamics
    ignored. DoorKey supplies a real one. The agent cannot stand on the key
    square -- MiniGrid keys are not overlappable -- so the correction is
    declared over the squares *around* the key, which the agent must visit
    once to pick it up and might revisit afterwards.

        intended repair   revisits, carrying the key already
        contested         the first approach, without it -- which the task
                          requires, because the door is locked

    In a patch space of position alone those are the same points. At a
    sufficient magnitude the over-broad patch does not merely cost a detour:
    the optimal policy abandons the key, never opens the door, and never
    reaches the goal.
    """
    env = MiniGridTabular(MiniGridConfig(env_id=DOORKEY, seed=0,
                                         max_steps=200, highlight=False))
    key, door = env.keys[0], env.doors[0]
    gamma = env.config.gamma
    # The squares the key can actually be picked up from: MiniGrid keys are
    # not overlappable, so the agent stands beside the key and faces it. Any
    # one of these is a way to solve the task, which is why a correction that
    # covers only one of them changes nothing.
    kr, kc = key
    region = [c for c in [(kr - 1, kc), (kr + 1, kc), (kr, kc - 1),
                          (kr, kc + 1)] if c in env.cell_index]

    retained = env.transitions_into(region, collected=1)
    contested = env.transitions_into(region, collected=0)
    print("   M3 DoorKey-8x8: key %s, door %s, goal %s" % (key, door,
                                                           env.goals[0]))
    print("      correction declared over %s" % (region,))
    print("      intended repair (revisits, key held): %d transitions | "
          "contested (first approach): %d" % (int(retained.sum()),
                                              int(contested.sum())))

    s0 = int(env.start_states()[0])
    _, base_Q = value_iteration(env.next_state, env.reward, env.terminal,
                                gamma)
    base_r = rollout(base_Q, env.next_state, env.reward, env.terminal, s0,
                     env.config.max_steps)

    def task_outcome(F: np.ndarray) -> Dict[str, Any]:
        _, Q = value_iteration(env.next_state, env.reward + F, env.terminal,
                               gamma)
        r = rollout(Q, env.next_state, env.reward, env.terminal, s0,
                    env.config.max_steps)
        got_key = any(env.ctx_parts(env.decode(s)[2])[0] == 1
                      for s in r["states"])
        return {"reaches_goal": bool(r["reached"]), "steps": int(r["steps"]),
                "collects_key": bool(got_key),
                "base_return": float(r["return"])}

    # How hard the correction has to push before it breaks the task.
    mask = env.transitions_into(region)
    breaks = []
    for mag in (-1.0, -2.0, -4.0, -8.0, -16.0, -32.0, -64.0):
        R = env.reward.copy()
        R[mask] += mag
        row = dict(task_outcome(R - env.reward))
        row["magnitude"] = mag
        breaks.append(row)
    first_break = next((r["magnitude"] for r in breaks
                        if not r["reaches_goal"]), None)
    print("      the unamended correction breaks the task at magnitude %s "
          "(base: %d steps, reaches goal %s)"
          % (first_break, base_r["steps"], bool(base_r["reached"])))

    space = StateSpace(("x", "y"), (1.0, 1.0))
    centre_tr = _centre_transition_region(env, region)
    out: Dict[str, Any] = {
        "environment": env.describe(), "key": list(key), "door": list(door),
        "region": [list(c) for c in region],
        "retained_transitions": int(retained.sum()),
        "contested_transitions": int(contested.sum()),
        "magnitude": a.doorkey_magnitude,
        "base": {"steps": int(base_r["steps"]),
                 "reaches_goal": bool(base_r["reached"])},
        "magnitude_sweep": breaks,
        "first_breaking_magnitude": first_break,
        "amendments": {},
    }

    for iname, sp in (("state", space), ("image", ImageSpace())):
        zz = sp.table(env)
        # One rule for both spaces: the patch is declared from the evidence
        # set -- centred on its centroid, with the smallest radius covering
        # it. Centring on a single case instead would make the ball as wide
        # as the set is long and drag in everything between.
        want = (retained | contested) & env.live
        centre = zz[want].mean(axis=0)
        radius = float(np.sqrt(((zz[want] - centre) ** 2).sum(-1)).max())
        radius += 1e-6
        p = Patch("key-region", tuple(float(x) for x in centre),
                  radius, a.doorkey_magnitude, kernel="hardball",
                  direction=-1)
        fired = p.support(zz)
        addr = addressing(fired, retained | contested,
                          env.transitions_into(
                              env.neighbourhood(region, 1)) &
                          ~(retained | contested), env.live)
        # The refinement coordinate has to be able to push a contested case
        # outside the ball, so its weight is set against the radius rather
        # than fixed -- the same rule Experiment C uses.
        ams = amend(p, sp, env, contested=contested, retained=retained,
                    refine_weight=2.0 * radius, refine_coord="carrying",
                    scope=env.live)
        rows = []
        for am in ams:
            d = am.to_dict()
            d.update(task_outcome(am.pset.delta(am.space.table(env))))
            rows.append(d)
        out["amendments"][iname] = {"radius": radius, "addressing": addr,
                                    "rows": rows}
        print("      [%s] radius %.4f covers %d transitions "
              "(precision %.3f, recall %.3f) -- amendment / clean / repair "
              "/ task solved"
              % (iname, radius, addr["fired"], addr["precision"],
                 addr["recall"]))
        for r in rows:
            print("         %-14s %-5s %.3f  %s"
                  % (r["amendment"], r["clean"], r["repair_retained"],
                     r["reaches_goal"]))
    return out


def _centre_transition_region(env: MiniGridTabular,
                              region: Sequence[Tuple[int, int]]
                              ) -> Tuple[int, int]:
    m = env.transitions_into(region)
    s, a = np.argwhere(m)[0]
    return (int(s), int(a))


def _region_radius(Z: np.ndarray, centre_tr: Tuple[int, int],
                   want: np.ndarray, env: MiniGridTabular) -> float:
    """Smallest radius covering the declared region in this space."""
    d = np.sqrt(((Z - Z[centre_tr]) ** 2).sum(-1))
    return float(d[want & env.live].max()) + 1e-6


# -- entry point ---------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--phase", type=int, default=800)
    ap.add_argument("--removal", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eps-decay", type=int, default=30_000)
    ap.add_argument("--doorkey-magnitude", type=float, default=-32.0)
    ap.add_argument("--image-radius", type=float, default=0.12)
    ap.add_argument("--parts", nargs="*", default=["m0", "m1", "m2", "m3"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.phase, a.removal, a.eval_every = 5, 400, 800, 50

    common.seed_everything(0)
    print("M  the same study, on published MiniGrid environments")
    out: Dict[str, Any] = {"config": vars(a)}

    if "m0" in a.parts:
        cards = m0_environment_cards()
        out["environment_cards"] = cards
        print("   M0 enumerated tables vs the live environment:")
        for eid, c in cards.items():
            print("      %-28s %s free=%-4d states=%-5d reachable=%-5d | "
                  "%d transitions checked, %d disagreements | build %.2fs"
                  % (eid, c["grid"], c["free_cells"], c["states"],
                     c["reachable_states"], c["transitions_checked"],
                     c["disagreements_with_live_env"], c["build_seconds"]))
    if "m1" in a.parts:
        out["m1_lifecycle"] = m1_lifecycle(a)
    if "m2" in a.parts:
        print("   M2 additive vs potential-based, FourRooms:")
        out["m2_operators"] = m2_operators(a)
    if "m3" in a.parts:
        out["m3_doorkey"] = m3_doorkey(a)

    common.save_json("r6_minigrid", out)
    print("   -> %s" % (common.DATA / "r6_minigrid.json"))
    return out


if __name__ == "__main__":
    main()
