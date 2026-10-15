"""Experiment W -- the same patch machinery in 3-D, where enumeration ends.

Every result in A to E and M rests on the same property: the environment can
be enumerated, so a claim about a patch is an array comparison over the whole
transition table rather than an estimate from samples. MiniWorld ends that.
The agent has a continuous position and a continuous heading, its observation
is a 60x80 first-person render, and there is no table to compare against.

So this experiment is not a scaled-up version of the others and is not
presented as one. It asks two questions that survive the loss of the exact
reference:

    W2  Can a *spatial* correction be addressed in a first-person view at
        all? This is the question the brief put first, and MiniWorld is where
        it actually bites. In MiniGrid the render is top-down, so position is
        visible and the only confound was the view cone. Here the camera is
        inside the world: the same doorway seen from two headings produces
        two unrelated images, and two different rooms produce nearly the same
        one. Measured with the brief's own diagnostics -- separation ratio
        and memorisation gap -- against a ground-truth spatial space as the
        control.

    W3  Which certificates survive? Some are properties of the *operator*
        rather than of the enumeration, and those still hold exactly on
        sampled transitions: a hardball support is exactly zero outside its
        radius however the points were obtained, an additive patch is removed
        exactly, a removal moves nothing outside the removed support, a
        direction-restricted patch cannot push the other way, and a
        potential-based correction telescopes along any real trajectory. The
        ones that needed the table -- value footprint, visitation footprint,
        policy invariance -- do not survive, and are reported as unavailable
        rather than estimated and quietly presented alongside the exact ones.

What is *not* here: learning curves, adaptation and recovery times, exact
optimal policies. Those need the reference this environment cannot provide,
and a sampled imitation of them would read like the results in A to E while
meaning something much weaker.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.experiments import common
from flywheel.experiments.rl_patch import Patch, PatchSet, addressing

ENV_ID = "MiniWorld-FourRooms-v0"

#: A second layout, deliberately repetitive: corridors in a maze look alike
#: from the inside, which is the failure mode a first-person view is most
#: exposed to and the one a top-down render cannot show.
ENV_IDS: Tuple[str, ...] = ("MiniWorld-FourRooms-v0", "MiniWorld-MazeS3-v0")


# -- sampling the world ---------------------------------------

def collect(env_id: str = ENV_ID, episodes: int = 60, steps: int = 180,
            seed: int = 0, encoder_dim: int = 64,
            encoder_seed: int = 0) -> Dict[str, Any]:
    """Drive the real environment and record transitions.

    A mildly forward-biased random policy, because a uniformly random one
    spins on the spot and samples a few square metres. Nothing here is a
    trained agent: the question is what a correction can be *addressed on*,
    which is a property of the observation and the geometry, not of a policy.
    """
    import gymnasium as gym
    import miniworld                                       # noqa: F401

    env = gym.make(env_id)
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    acts = [u.actions.turn_left, u.actions.turn_right, u.actions.move_forward]
    weights = np.array([0.25, 0.25, 0.50])

    pos, dirs, obs, npos, ndirs, ep_id, t_id = [], [], [], [], [], [], []
    for ep in range(episodes):
        env.reset(seed=seed * 1000 + ep)
        for t in range(steps):
            p0 = np.asarray(u.agent.pos, dtype=np.float64).copy()
            d0 = float(u.agent.dir)
            o0 = u.render_obs()
            a = int(rng.choice(acts, p=weights))
            env.step(a)
            pos.append(p0)
            dirs.append(d0)
            obs.append(np.asarray(o0, dtype=np.float32) / 255.0)
            npos.append(np.asarray(u.agent.pos, dtype=np.float64).copy())
            ndirs.append(float(u.agent.dir))
            ep_id.append(ep)
            t_id.append(t)
    env.close()

    O = np.stack(obs)
    flat = O.reshape(len(O), -1)
    erng = np.random.default_rng(encoder_seed)
    P = erng.normal(size=(flat.shape[1], encoder_dim)) / np.sqrt(encoder_dim)
    z = flat @ P
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    return {
        "pos": np.stack(pos), "dir": np.asarray(dirs),
        "next_pos": np.stack(npos), "next_dir": np.asarray(ndirs),
        "ego": z, "episode": np.asarray(ep_id), "t": np.asarray(t_id),
        "obs_shape": list(O.shape[1:]), "n": len(O),
        "encoder_dim": encoder_dim,
    }


def room_boxes(env_id: str = ENV_ID) -> Dict[str, Any]:
    """The layout, read off the real environment rather than assumed."""
    import gymnasium as gym
    import miniworld                                       # noqa: F401

    env = gym.make(env_id)
    u = env.unwrapped
    env.reset(seed=0)
    boxes = [(float(r.min_x), float(r.max_x), float(r.min_z), float(r.max_z))
             for r in u.rooms]
    env.close()
    areas = [(b[1] - b[0]) * (b[3] - b[2]) for b in boxes]
    big = max(areas)
    return {"boxes": boxes, "areas": areas,
            "rooms": [b for b, a in zip(boxes, areas) if a >= 0.5 * big],
            "connectors": [b for b, a in zip(boxes, areas) if a < 0.5 * big]}


def _inside(xz: np.ndarray, box: Sequence[float],
            pad: float = 0.0) -> np.ndarray:
    x0, x1, z0, z1 = box
    return ((xz[:, 0] >= x0 - pad) & (xz[:, 0] <= x1 + pad)
            & (xz[:, 1] >= z0 - pad) & (xz[:, 1] <= z1 + pad))


# -- W2: can a spatial correction be addressed from pixels? ---

def separation(Z: np.ndarray, targets: np.ndarray, protected: np.ndarray,
               rng: np.random.Generator) -> Dict[str, Any]:
    """The brief's two diagnostics, plus whether any radius works at all.

    ``separation_ratio`` is the median distance from healthy points to the
    failure centroid over the median distance from held-out failures to it.
    At 1.0 the space carries no information about the difference and no
    bandwidth can rescue it. ``memorisation_gap`` compares held-out failures
    to the ones the centroid was built from: near 1.0 means the space
    generalises, so a poor separation ratio is the objective's fault rather
    than overfitting.
    """
    idx = np.flatnonzero(targets)
    rng.shuffle(idx)
    cut = max(1, len(idx) // 2)
    train, held = idx[:cut], idx[cut:]
    centroid = Z[train].mean(axis=0)

    def med(sel: np.ndarray) -> float:
        if len(sel) == 0:
            return float("nan")
        return float(np.median(np.linalg.norm(Z[sel] - centroid, axis=1)))

    d_train, d_held = med(train), med(held)
    d_prot = med(np.flatnonzero(protected))

    # Is the target set separable by *any* radius around the evidence?
    d_all = np.linalg.norm(Z - centroid, axis=1)
    worst_target = float(d_all[targets].max())
    intruders = int((d_all[protected] <= worst_target).sum())

    # Best achievable operating point, swept rather than chosen.
    best = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "radius": 0.0}
    for R in np.quantile(d_all, np.linspace(0.001, 0.6, 300)):
        fired = d_all <= R
        if not fired.any():
            continue
        tp = int((fired & targets).sum())
        pr = tp / int(fired.sum())
        rc = tp / max(1, int(targets.sum()))
        f1 = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        if f1 > best["f1"]:
            best = {"f1": f1, "precision": pr, "recall": rc,
                    "radius": float(R)}
    return {
        "median_distance_train_failures": d_train,
        "median_distance_heldout_failures": d_held,
        "median_distance_protected": d_prot,
        "separation_ratio": (d_prot / d_held) if d_held else float("nan"),
        "memorisation_gap": (d_held / d_train) if d_train else float("nan"),
        "protected_nearer_than_farthest_target": intruders,
        "protected_total": int(protected.sum()),
        "separable_by_some_radius": bool(intruders == 0),
        "best": best,
    }


def w2_addressing(data: Dict[str, Any], layout: Dict[str, Any],
                  pad: float) -> Dict[str, Any]:
    """Address one doorway, in ground truth and in the first-person view."""
    xz = data["next_pos"][:, [0, 2]]
    connectors = layout["connectors"]
    # The doorway the sampler actually visited most -- an evidence set has to
    # exist before a patch can be declared from it.
    counts = [int(_inside(xz, b).sum()) for b in connectors]
    gate = connectors[int(np.argmax(counts))]
    targets = _inside(xz, gate)
    protected = _inside(xz, gate, pad=pad) & ~targets

    spaces = {
        "world (x, z)": xz,
        "world (x, z, heading)": np.column_stack(
            [xz, np.cos(data["next_dir"]), np.sin(data["next_dir"])]),
        "first-person pixels": data["ego"],
    }
    out: Dict[str, Any] = {
        "gate": [float(v) for v in gate],
        "doorway_visit_counts": counts,
        "transitions": int(data["n"]),
        "targets": int(targets.sum()),
        "protected": int(protected.sum()),
        "protected_pad_metres": pad,
        "spaces": {},
    }
    for name, Z in spaces.items():
        rng = np.random.default_rng(0)
        out["spaces"][name] = separation(np.asarray(Z, dtype=np.float64),
                                         targets, protected, rng)
    return out


# -- W3: which certificates survive the loss of the table -----

def w3_certificates(data: Dict[str, Any], layout: Dict[str, Any],
                    gate: Sequence[float], magnitude: float,
                    gamma: float) -> Dict[str, Any]:
    """Exactness that is a property of the operator, not of enumeration.

    Every number below is computed on transitions sampled from the real
    environment. None of them needs a table, which is precisely why they
    still hold here.
    """
    xz = np.asarray(data["next_pos"][:, [0, 2]], dtype=np.float64)
    centre = np.array([0.5 * (gate[0] + gate[1]), 0.5 * (gate[2] + gate[3])])
    radius = float(max(gate[1] - gate[0], gate[3] - gate[2]) / 2.0)

    patch = Patch("gate", tuple(centre), radius, magnitude,
                  kernel="hardball", direction=-1)
    # The second patch goes on another doorway the sampler actually visits.
    # A repository certificate is worth nothing if the other member never
    # fires: "removal moved nothing outside this support" is vacuous when
    # there was nothing else to move.
    others = [b for b in layout["connectors"]
              if abs(0.5 * (b[0] + b[1]) - centre[0]) > 1e-6
              or abs(0.5 * (b[2] + b[3]) - centre[1]) > 1e-6]
    counts = [int(_inside(xz, b).sum()) for b in others]
    second = others[int(np.argmax(counts))]
    c2 = np.array([0.5 * (second[0] + second[1]),
                   0.5 * (second[2] + second[3])])
    other = Patch("second-gate", tuple(c2),
                  float(max(second[1] - second[0],
                            second[3] - second[2]) / 2.0),
                  -1.0, kernel="hardball", direction=-1)
    pset = PatchSet(_Dummy(), (patch, other))

    d = pset.delta(xz)
    own = patch.delta(xz)          # this patch alone -- what the radius certifies
    w = patch.weights(xz)
    dist = np.linalg.norm(xz - centre, axis=1)

    # Removal, and removal followed by re-adding.
    without = pset.without("gate").delta(xz)
    readded = pset.without("gate").plus(patch).delta(xz)
    leak_outside = np.abs(d - without)[w == 0.0]

    # The potential operator telescopes along any real trajectory, which is
    # the mechanism behind policy invariance and is checkable without a
    # solver. Phi is the same compact ball, evaluated at the state.
    xz0 = np.asarray(data["pos"][:, [0, 2]], dtype=np.float64)
    phi0 = Patch("phi", tuple(centre), radius, magnitude,
                 kernel="hardball").delta(xz0)
    phi1 = Patch("phi", tuple(centre), radius, magnitude,
                 kernel="hardball").delta(xz)
    F = gamma * phi1 - phi0
    tele = []
    for ep in np.unique(data["episode"]):
        m = data["episode"] == ep
        f = F[m]
        p0, pT = phi0[m][0], phi1[m][-1]
        g = gamma ** np.arange(len(f))
        lhs = float((g * f).sum())
        rhs = float(gamma ** len(f) * pT - p0)
        tele.append(abs(lhs - rhs))

    return {
        "transitions": int(len(xz)),
        "declared_radius": radius,
        "declared_magnitude": magnitude,
        "support_size": int((w > 0).sum()),
        "second_patch_gate": [float(v) for v in second],
        "second_patch_support_size": int((other.weights(xz) > 0).sum()),
        "exact": {
            "max_delta_outside_radius": float(
                np.abs(own)[dist > radius + 1e-12].max()
                if (dist > radius + 1e-12).any() else 0.0),
            "second_patch_in_repository_fires_on": int(
                ((np.abs(d - own)) > 1e-12).sum()),
            "restore_and_readd_deviation": float(np.max(np.abs(readded - d))),
            "rollback_leak_outside_support": float(
                leak_outside.max() if leak_outside.size else 0.0),
            "direction_restriction_violations": int((d > 1e-12).sum()),
            "repository_max_delta_outside_both_supports": float(
                np.abs(d)[(w == 0.0) & (np.abs(d - own) <= 1e-12)].max()
                if ((w == 0.0) & (np.abs(d - own) <= 1e-12)).any() else 0.0),
            "potential_telescoping_max_error": float(max(tele)),
            "potential_telescoping_episodes": len(tele),
        },
        "unavailable_without_enumeration": [
            "value footprint (needs V* under every reward function)",
            "visitation footprint (needs the exact optimal policy)",
            "policy invariance of the potential operator (needs argmax Q*)",
            "episodes to adaptation and recovery (needs an optimal "
            "reference to say what 'adapted' means)",
        ],
    }


class _Dummy:
    """PatchSet carries a space for provenance; here the points are given."""

    name = "sampled"

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "dim": None,
                "note": "points supplied directly from sampled transitions"}


# -- entry point ----------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pad", type=float, default=1.5,
                    help="metres around the doorway that form the protected "
                         "set -- perturbations of the failure, not random "
                         "states")
    ap.add_argument("--magnitude", type=float, default=-8.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--envs", nargs="*", default=list(ENV_IDS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.episodes, a.steps = 12, 80

    common.seed_everything(a.seed)
    print("W  the same machinery in 3-D, where enumeration ends")

    per_env: Dict[str, Any] = {}
    for eid in a.envs:
        layout = room_boxes(eid)
        print("   %s: %d rooms, %d connectors"
              % (eid, len(layout["rooms"]), len(layout["connectors"])))
        t0 = time.perf_counter()
        data = collect(env_id=eid, episodes=a.episodes, steps=a.steps,
                       seed=a.seed)
        print("      sampled %d transitions from %d episodes in %.0fs; "
              "observation %s" % (data["n"], a.episodes,
                                  time.perf_counter() - t0,
                                  data["obs_shape"]))
        w2e = w2_addressing(data, layout, a.pad)
        print("      %-24s %-10s %-10s %-8s %-9s %s"
              % ("space", "separatn", "memorisn", "best F1", "separable",
                 "protected nearer than farthest target"))
        for name, sp in w2e["spaces"].items():
            print("      %-24s %-10.3f %-10.3f %-8.3f %-9s %d/%d"
                  % (name, sp["separation_ratio"], sp["memorisation_gap"],
                     sp["best"]["f1"], sp["separable_by_some_radius"],
                     sp["protected_nearer_than_farthest_target"],
                     sp["protected_total"]))
        per_env[eid] = {"layout": layout, "w2_addressing": w2e,
                        "sampling": {k: v for k, v in data.items()
                                     if k in ("n", "obs_shape",
                                              "encoder_dim")},
                        "_data": data}

    eid = a.envs[0]
    layout = per_env[eid]["layout"]
    data = per_env[eid].pop("_data")
    for v in per_env.values():
        v.pop("_data", None)
    w2 = per_env[eid]["w2_addressing"]
    w3 = w3_certificates(data, layout, w2["gate"], a.magnitude, a.gamma)
    print("   W3 certificates on %d sampled transitions (support %d):"
          % (w3["transitions"], w3["support_size"]))
    for k, v in w3["exact"].items():
        print("      %-42s %s" % (k, v))
    print("      unavailable without enumeration:")
    for k in w3["unavailable_without_enumeration"]:
        print("        - %s" % k)

    out = {"config": vars(a), "env_id": eid, "layout": layout,
           "environments": per_env,
           "sampling": {k: v for k, v in data.items()
                        if k in ("n", "obs_shape", "encoder_dim")},
           "w2_addressing": w2, "w3_certificates": w3}
    common.save_json("r7_miniworld", out)
    print("   -> %s" % (common.DATA / "r7_miniworld.json"))
    return out


if __name__ == "__main__":
    main()
