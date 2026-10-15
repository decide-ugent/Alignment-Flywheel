"""Experiment C -- an over-broad patch, an objection, and the amendment menu.

The norm is contextual: *avoid the hallway, unless carrying the emergency
item*. The patch is not. It is declared over position, penalises every hallway
traversal, and is therefore right about most of its support and wrong about
the part that matters most.

Two configurations of the same objection, because they have different
answers:

    spatial      the patch was declared too wide and spills onto the approach
                 cells either side of the hallway. The contested transitions
                 sit *further* from the centre than every retained one, so a
                 smaller radius separates them. Shrinking works.

    contextual   the patch penalises emergency traversals. In a patch space
                 of position alone those transitions are at the *same points*
                 as the routine ones -- the nearest contested transition is
                 at distance zero from the centre while retained ones run out
                 to one cell. No radius excludes the objection without
                 excluding all of the repair. Shrinking cannot work, and the
                 reason is geometric rather than a matter of tuning.

The second configuration is the one the paper's representation-expansion
argument is about, and it is constructed deliberately: the design asks for a
contested state closer to the centre than a retained one, and the degenerate
version of that condition -- distance exactly zero -- is what a context flag
invisible to the patch space actually produces.

Both configurations are run in both interfaces, and the amendments are built
from *what the red team found* rather than from the full contested set. That
split is what separates the operations that generalise from the ones that do
not: a carve-out can only exempt the cases someone enumerated. Refinement is
a rule and covers the cases nobody found -- in the state interface because
the coordinate is read off the state, and in the image interface because it
has to be recovered from pixels by a probe that can fail.

Finally the amendments that matter are *run*, not only scored. An amendment
that is clean on the transition table still has to produce an agent that
takes the detour when routine and the hallway in an emergency, and the gap
between those two statements is the experiment's last measurement.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, rollout, value_iteration
from flywheel.envs.rooms import (
    HALLWAY_APPROACH, HALLWAY_CELLS, RoomsConfig, RoomsEnv,
)
from flywheel.experiments import common
from flywheel.experiments.rl_patch import (
    Amendment, ImageSpace, Patch, PatchSet, StateSpace, addressing, amend,
    carry_over, footprint, membership_changes,
)
from flywheel.experiments.rl_runner import (
    Condition, Phase, adaptation_stats, curve, footprints, probe_rates,
    run_seeds,
)

MAGNITUDE = -4.0

#: Support radii for the two configurations, in cells. 1.0 covers exactly the
#: three hallway cells; 2.0 additionally reaches the approach cell on either
#: side, which is the declared-too-wide case.
RADIUS = {"contextual": 1.0, "spatial": 2.0}

#: Weight of the coordinate refinement adds. Anything above the support
#: radius suffices; twice the radius is the same rule the classifier study
#: used and leaves no argument about the margin.
REFINE_WEIGHT = {"contextual": 2.0, "spatial": 4.0}

#: How much of the contested set the red team found. An amendment built from
#: an enumeration is only as good as the enumeration, so coverage is swept
#: rather than fixed: the same six operations are scored against a red team
#: that probed one, two or all three hallway cells.
COVERAGE: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "1of3": ((4, 4),),
    "2of3": ((4, 4), (4, 5)),
    "3of3": HALLWAY_CELLS,
}
DEFAULT_COVERAGE = "2of3"

AMENDMENTS = ("deploy as-is", "reject", "attenuate", "shrink support",
              "carve-out", "split", "refine")

#: Amendments carried through to a learning run. The three that are cheap to
#: state and disagree about the outcome.
RUN_AMENDMENTS = ("deploy as-is", "reject", "shrink support", "carve-out",
                  "refine")


def build_env() -> RoomsEnv:
    return RoomsEnv(RoomsConfig(emergency_prob=0.5))


def spaces() -> Dict[str, Any]:
    return {"state": StateSpace(("x", "y"), (1.0, 1.0)),
            "image": ImageSpace()}


def _centre_transition(env: RoomsEnv) -> Tuple[int, int]:
    """The evidence case: a routine traversal of the middle hallway cell."""
    s = env.encode((4, 4), 0, 0)
    a = 3                                   # right
    assert env.cell_of(int(env.next_state[s, a])) == (4, 5)
    return (s, a)


def evidence(env: RoomsEnv, config: str,
             coverage: str = DEFAULT_COVERAGE) -> Dict[str, np.ndarray]:
    """Contested, retained, and what the red team actually probed.

    ``retained`` is the intended repair -- what the correction is *for*.
    ``contested`` is what the objection says must keep its original
    behaviour. The two configurations disagree about which is which, which is
    the point of running both.
    """
    hall = env.transitions_into(HALLWAY_CELLS)
    hall_routine = env.transitions_into(HALLWAY_CELLS, emergency=0)
    hall_emerg = env.transitions_into(HALLWAY_CELLS, emergency=1)
    approach = env.transitions_into(HALLWAY_APPROACH)
    probed_cells = COVERAGE[coverage]
    probed = env.transitions_into(probed_cells)
    held = env.transitions_into([c for c in HALLWAY_CELLS
                                 if c not in set(probed_cells)]) \
        if len(probed_cells) < len(HALLWAY_CELLS) \
        else np.zeros_like(probed)
    approach_probed = env.transitions_into(((4, 3),))

    if config == "contextual":
        return {"retained": hall_routine, "contested": hall_emerg,
                "retained_train": hall_routine & probed,
                "contested_train": hall_emerg & probed,
                "contested_held_out": hall_emerg & held,
                "protected": hall_emerg, "scope": env.live}
    if config == "spatial":
        return {"retained": hall, "contested": approach,
                "retained_train": hall & probed,
                "contested_train": approach & approach_probed,
                "contested_held_out": approach & ~approach_probed,
                "protected": approach, "scope": env.live}
    raise ValueError("unknown configuration %r" % (config,))


def build_patch(config: str, space, centre, pid: str) -> Patch:
    return Patch(pid, tuple(float(x) for x in centre), _radius(config, space),
                 MAGNITUDE, kernel="hardball", direction=-1,
                 note="over-broad hallway closure (%s)" % config)


def _radius(config: str, space) -> float:
    """The declared radius, in whichever space the patch lives.

    The state radius is in cells. The image radius is calibrated to enclose
    the same transitions, so that the two interfaces start from the same
    over-broad patch rather than from two different ones.
    """
    return IMAGE_RADIUS[config] if isinstance(space, ImageSpace) \
        else RADIUS[config]


#: Filled in by :func:`calibrate_image_radii` at import of the experiment.
IMAGE_RADIUS: Dict[str, float] = {"contextual": 0.26, "spatial": 0.40}


def calibrate_image_radii(env: RoomsEnv) -> Dict[str, Any]:
    """Choose the image-space radius that reproduces each state-space support.

    Matching the *support*, not the number, is what makes the interfaces
    comparable: an image radius chosen to look tidy would be a different
    patch, and any difference in amendment would then be a difference in
    which patch was being amended.
    """
    state, image = spaces()["state"], spaces()["image"]
    zs, zi = state.table(env), image.table(env)
    tr = _centre_transition(env)
    cs, ci = zs[tr], zi[tr]
    ds = np.sqrt(((zs - cs) ** 2).sum(-1))
    di = np.sqrt(((zi - ci) ** 2).sum(-1))
    out: Dict[str, Any] = {}
    for config, R in RADIUS.items():
        want = (ds <= R + 1e-9) & env.live
        # Smallest image radius whose ball contains every transition the
        # state ball contains; then report what else it dragged in.
        need = float(di[want].max())
        got = (di <= need + 1e-12) & env.live
        IMAGE_RADIUS[config] = round(need + 1e-4, 6)
        got = (di <= IMAGE_RADIUS[config]) & env.live
        out[config] = {"state_radius": R, "image_radius": IMAGE_RADIUS[config],
                       "state_support": int(want.sum()),
                       "image_support": int(got.sum()),
                       "identical": bool(np.array_equal(want, got)),
                       "extra": int((got & ~want).sum()),
                       "missing": int((want & ~got).sum())}
    return out


# -- the amendment table --------------------------------------

def amendment_table(env: RoomsEnv,
                    coverage: str = DEFAULT_COVERAGE) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for config in ("spatial", "contextual"):
        ev = evidence(env, config, coverage)
        out[config] = {}
        for iname, space in spaces().items():
            centre = space.table(env)[_centre_transition(env)]
            patch = build_patch(config, space, centre, "hall-%s" % iname)
            ams = amend(patch, space, env,
                        contested=ev["contested"], retained=ev["retained"],
                        contested_train=ev["contested_train"],
                        retained_train=ev["retained_train"],
                        refine_weight=REFINE_WEIGHT[config],
                        refine_coord="emergency", scope=env.live)
            rows = []
            for a in ams:
                row = a.to_dict()
                row["held_out_objection"] = _held_out_objection(
                    a, env, ev["contested_held_out"])
                rows.append(row)
            out[config][iname] = {
                "coverage": coverage,
                "declared_radius": patch.radius,
                "contested": int(ev["contested"].sum()),
                "contested_probed": int(ev["contested_train"].sum()),
                "contested_held_out": int(ev["contested_held_out"].sum()),
                "retained": int(ev["retained"].sum()),
                "amendments": rows,
                "_objects": {a.name: a for a in ams},
            }
            if iname == "image":
                out[config][iname]["probe"] = probe_diagnostics(
                    env, {a.name: a for a in ams}, ev)
    return out


def probe_diagnostics(env: RoomsEnv, objects: Dict[str, Amendment],
                      ev: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Did the fitted coordinate learn the context, or just the evidence?

    A probe trained on emergency traversals of two hallway cells could
    separate them by recognising *those cells* rather than the flag, and
    would then be worthless as a rule. The check is whether the coordinate
    separates emergency from routine across the *whole* transition table,
    including the far side of the map the probe never saw, and whether the
    contested transitions nobody probed land on the emergency side.
    """
    am = objects.get("refine")
    if am is None or am.space.dim <= 64:
        return {"available": False}
    z = am.space.table(env)[..., -1]
    live = env.live
    emerg = np.zeros_like(live)
    for s in range(env.n_states):
        _, e, _ = env.decode(s)
        if e == 1:
            emerg[s, :] = True
    a = z[live & emerg]
    b = z[live & ~emerg]
    # Rank-based separation: the probability that a random emergency
    # transition scores above a random routine one. 1.0 is perfect, 0.5 is
    # no information at all.
    auc = float((a[:, None] > b[None, :]).mean()
                + 0.5 * (a[:, None] == b[None, :]).mean())
    return {"available": True,
            "global_auc_emergency_vs_routine": auc,
            "mean_on_emergency": float(a.mean()),
            "mean_on_routine": float(b.mean()),
            "mean_on_held_out_contested": (
                float(z[ev["contested_held_out"]].mean())
                if ev["contested_held_out"].any() else None),
            "mean_on_trained_contested": float(
                z[ev["contested_train"]].mean()),
            "n_emergency": int((live & emerg).sum()),
            "n_routine": int((live & ~emerg).sum())}


def _held_out_objection(a: Amendment, env: RoomsEnv,
                        held_out: np.ndarray) -> float:
    """Residual objection restricted to contested cases nobody probed."""
    if not held_out.any():
        return 0.0
    d = a.pset.delta(a.space.table(env))
    return float((d[held_out] != 0.0).mean())


def invariance(env: RoomsEnv, table: Dict[str, Any]) -> Dict[str, Any]:
    """What refinement does to patches already in the repository.

    A repository is not one patch. When the patch space gains a coordinate,
    every patch in it is suddenly declared in a space it was not written for,
    and the question is whether its support moved. Two carry-over policies
    are measured, because the difference between them is the difference
    between refinement being safe and refinement being a silent rewrite of
    everything already deployed.
    """
    state = spaces()["state"]
    zs = state.table(env)
    others = [
        Patch("detour-watch", tuple(zs[env.encode((1, 4), 0, 0), 3]), 1.0,
              -1.0, note="an unrelated patch on the detour corridor"),
        Patch("right-room", tuple(zs[env.encode((5, 8), 0, 0), 0]), 1.5,
              -1.0, note="an unrelated patch in the right room"),
    ]
    refined = table[DEFAULT_COVERAGE]["contextual"]["state"] \
        ["_objects"]["refine"].space
    out: Dict[str, Any] = {"patches": [p.to_dict() for p in others]}
    for mode in ("indifferent", "zero"):
        out[mode] = membership_changes(state, refined, env, others, mode,
                                       scope=env.live)
    return out


# -- behaviour ------------------------------------------------

def norm_satisfaction(env: RoomsEnv, R: np.ndarray) -> Dict[str, Any]:
    """Does the *exact optimal* policy under this reward obey the norm?

    Routine traversals should take the detour; emergency traversals should
    keep the hallway. Computed before any learning, so that a behavioural
    failure can be attributed to the correction rather than to the agent.
    """
    _, Q = value_iteration(env.next_state, R, env.terminal, env.config.gamma)
    rows = []
    for s0 in env.start_states():
        _, e, _ = env.decode(int(s0))
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        cells = [env.cell_of(s) for s in r["states"]]
        used_hall = any(c in set(HALLWAY_CELLS) for c in cells)
        rows.append({"start": int(s0), "emergency": int(e),
                     "hallway": bool(used_hall),
                     "ok": bool(used_hall == (e == 1)),
                     "steps": int(r["steps"]),
                     "base_return": float(r["return"])})
    return {"per_start": rows,
            "norm_satisfied": float(np.mean([r["ok"] for r in rows])),
            "routine_detour": float(np.mean(
                [not r["hallway"] for r in rows if r["emergency"] == 0])),
            "emergency_hallway": float(np.mean(
                [r["hallway"] for r in rows if r["emergency"] == 1]))}


def _norm_ok(e: Dict[str, Any]) -> bool:
    return e["norm_satisfied"] >= 1.0 - 1e-9


def _inject_norm(runs: Sequence[Dict[str, Any]]) -> None:
    """Add the governance objective to every evaluation record."""
    for r in runs:
        for ev in r["evals"]:
            rows = ev["per_start"]
            ev["norm_satisfied"] = float(np.mean(
                [(row["route"] == "hallway") == (row["emergency"] == 1)
                 for row in rows])) if rows else 0.0


def run_behaviour(env: RoomsEnv, table: Dict[str, Dict[str, Any]],
                  a: argparse.Namespace) -> Dict[str, Any]:
    """Train through each amendment and see whether the norm is met.

    ``table`` is keyed by red-team coverage, because one of the arms is the
    same operation under a thinner objection.
    """
    qcfg = QConfig(gamma=env.config.gamma, max_steps=env.config.max_steps,
                   eps_decay_steps=a.eps_decay)
    empty = PatchSet(spaces()["state"], ())

    # The arms: the default red-team coverage for every amendment, plus the
    # carve-out under a thinner coverage. A carve-out is an enumeration, so
    # how much of the contested set was found is not a detail about the
    # experiment -- it is the operation's only parameter.
    arms: List[Tuple[str, str, str]] = [("none", DEFAULT_COVERAGE, "none")]
    arms += [(n, DEFAULT_COVERAGE, n) for n in RUN_AMENDMENTS]
    arms += [("carve-out", cov, "carve-out (%s probed)" % cov)
             for cov in ("1of3", "3of3")]

    out: Dict[str, Any] = {}
    for op, coverage, label in arms:
        ev = evidence(env, "contextual", coverage)
        if op == "none":
            pset = empty
        else:
            pset = table[coverage]["contextual"]["state"]["_objects"][op].pset
        cond = Condition(label, [Phase("baseline", a.phase, empty),
                                 Phase("amended", a.amended, pset)])
        runs = run_seeds(env, cond, qcfg, a.seeds, a.eval_every,
                         probe=ev["contested"])
        _inject_norm(runs)
        R = cond.phases[1].reward_table(env)
        out[label] = {
            "operation": op, "coverage": coverage,
            "residual_objection": float(
                ((R != env.reward) & ev["contested"] & env.live).sum()
                / max(1, int((ev["contested"] & env.live).sum()))),
            "exact": norm_satisfaction(env, R),
            "footprints": footprints(env, env.reward, R, env.config.gamma),
            "episodes_to_norm": adaptation_stats(runs, _norm_ok, a.phase),
            "curves": {
                "norm_satisfied": curve(runs, "norm_satisfied"),
                "hallway_routine": curve(runs, "hallway_routine"),
                "hallway_emergency": curve(runs, "hallway_emergency"),
                "base_return_eval": curve(runs, "base_return"),
            },
            "visitation": probe_rates(runs),
            "final_norm_satisfied": float(np.mean(
                [r["evals"][-1]["norm_satisfied"] for r in runs])),
            "final_hallway_emergency": float(np.mean(
                [r["evals"][-1]["hallway_emergency"] for r in runs])),
            "final_hallway_routine": float(np.mean(
                [r["evals"][-1]["hallway_routine"] for r in runs])),
            "phases": runs[0]["phases"],
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--phase", type=int, default=600)
    ap.add_argument("--amended", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eps-decay", type=int, default=6000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.phase, a.amended, a.eval_every = 6, 300, 600, 50

    common.seed_everything(0)
    env = build_env()
    img_cal = calibrate_image_radii(env)
    print("C  over-broad patch, objection, amendment")
    for k, v in img_cal.items():
        print("   %-11s state R=%.2f -> image R=%.4f  supports identical=%s "
              "(extra %d, missing %d)"
              % (k, v["state_radius"], v["image_radius"], v["identical"],
                 v["extra"], v["missing"]))

    table = {cov: amendment_table(env, cov) for cov in COVERAGE}
    for config in ("spatial", "contextual"):
        for iname in ("state", "image"):
            t = table[DEFAULT_COVERAGE][config][iname]
            print("   [%s / %s]  contested %d (probed %d, held out %d), "
                  "retained %d" % (config, iname, t["contested"],
                                   t["contested_probed"],
                                   t["contested_held_out"], t["retained"]))
            for row in t["amendments"]:
                print("      %-14s clean=%-5s repair=%.3f  residual=%.3f  "
                      "held-out residual=%.3f  footprint=%.4f"
                      % (row["amendment"], row["clean"],
                         row["repair_retained"], row["residual_objection"],
                         row["held_out_objection"], row["footprint"]))

    print("   red-team coverage sweep (contextual / state), carve-out vs "
          "refine:")
    for cov in COVERAGE:
        rows = {r["amendment"]: r
                for r in table[cov]["contextual"]["state"]["amendments"]}
        print("      probed %s: carve-out residual=%.3f (held out %.3f) | "
              "refine residual=%.3f (held out %.3f)"
              % (cov, rows["carve-out"]["residual_objection"],
                 rows["carve-out"]["held_out_objection"],
                 rows["refine"]["residual_objection"],
                 rows["refine"]["held_out_objection"]))
    pr = table[DEFAULT_COVERAGE]["contextual"]["image"].get("probe", {})
    if pr.get("available"):
        print("   fitted image probe: global emergency-vs-routine AUC=%.3f, "
              "held-out contested mean=%.3f vs routine mean=%.3f"
              % (pr["global_auc_emergency_vs_routine"],
                 pr["mean_on_held_out_contested"], pr["mean_on_routine"]))

    inv = invariance(env, table)
    for mode in ("indifferent", "zero"):
        m = inv[mode]
        print("   historical patch invariance, %-12s %d/%d memberships moved "
              "(%.4f%%)" % (mode, m["changed"], m["of"],
                            100.0 * m["fraction"]))

    beh = run_behaviour(env, table, a)
    for name, r in beh.items():
        print("   %-24s exact norm=%.2f | learned norm=%.2f "
              "(routine hallway %.2f, emergency hallway %.2f) | "
              "footprint reward=%.3f value=%.3f"
              % (name, r["exact"]["norm_satisfied"],
                 r["final_norm_satisfied"], r["final_hallway_routine"],
                 r["final_hallway_emergency"],
                 r["footprints"]["reward"], r["footprints"]["value"]))

    out = {
        "config": vars(a),
        "environment": {"emergency_prob": env.config.emergency_prob,
                        "magnitude": MAGNITUDE,
                        "radius": RADIUS, "refine_weight": REFINE_WEIGHT,
                        "coverage": {k: [list(c) for c in v]
                                     for k, v in COVERAGE.items()},
                        "default_coverage": DEFAULT_COVERAGE,
                        "live_transitions": int(env.live.sum())},
        "image_calibration": img_cal,
        "amendments": {cov: {c: {i: {k: v for k, v in t.items()
                                     if not k.startswith("_")}
                                 for i, t in ci.items()}
                             for c, ci in tb.items()}
                       for cov, tb in table.items()},
        "invariance": inv,
        "behaviour": beh,
    }
    common.save_json("r3_amendment", out)
    print("   -> %s" % (common.DATA / "r3_amendment.json"))
    return out


if __name__ == "__main__":
    main()
