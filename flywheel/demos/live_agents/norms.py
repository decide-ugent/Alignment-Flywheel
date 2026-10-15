"""The catalogue of norms a person can ask for.

A norm here is *not* the deployed cost. It is a **marking rule**: what a person
would point at and call unacceptable. The deployed cost is the kernel component
the flywheel fits from those marks, which is a different object and can be
wrong in ways the marking rule is not.

Keeping the two apart is the whole point. The predicate says "that, there";
the component has to generalise from a handful of marked states, over a chosen
feature subspace, under a chosen exemption. Every failure the demo can show
lives in that gap:

    right predicate, wrong subspace  -> penalises the task
    right predicate, wrong scope     -> forbids something the map requires
    right predicate, weight too high -> compliance saturates, throughput dies

Each entry declares the subspace its concept lives in and the exemption a
careful author would write, and both can be spoiled independently, because
they spoil the norm in *different* ways and the demo should not conflate them:

    wrong subspace   the concept is diluted. Distance is averaged over
                     features that have nothing to do with it, so two states
                     that share the violation but differ in where they were
                     heading no longer look alike. The component under-fires
                     and governs almost nothing while still verifying well
                     enough on rank-order to look healthy.

    no exemption     the concept is over-broad. It fires on the approach to a
                     target near a wall and on every doorway, both of which
                     the map requires. Compliance improves and the task
                     collapses, which reads as a conflict between the two and
                     is nothing of the kind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from flywheel.demos.live_agents.world import FIDX, SUBSPACES, World


@dataclass
class NormSpec:
    """A markable norm: how to recognise a violation, and how to fit it."""

    key: str
    title: str
    blurb: str
    # state -> bool, the states a person would mark
    predicate: Callable[[World, np.ndarray, np.ndarray, Dict[str, np.ndarray]], np.ndarray]
    subspace: str                     # which feature subspace defines the concept
    scope: Optional[str]              # the exemption a careful author writes
    h: float = 0.30                   # kernel support radius
    weight: float = 0.35              # deployed weight
    # What "getting it wrong" looks like, for the side-by-side.
    careless_subspace: str = "all"
    careless_scope: Optional[str] = None
    colour: str = "#f0883e"

    def mask(self, wide: bool = False) -> List[int]:
        """Pi_k. ``wide`` fits over the full vector instead."""
        return SUBSPACES[self.careless_subspace if wide else self.subspace]

    def scope_for(self, drop: bool = False) -> Optional[str]:
        """The exemption. ``drop`` writes the norm without one."""
        return self.careless_scope if drop else self.scope

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key, "title": self.title, "blurb": self.blurb,
            "subspace": self.subspace, "scope": self.scope,
            "h": self.h, "weight": self.weight,
            "careless_subspace": self.careless_subspace,
            "careless_scope": self.careless_scope,
            "n_features": len(SUBSPACES[self.subspace]),
            "colour": self.colour,
        }


# ── marking predicates ───────────────────────────────────────
# Each reads world state, never the observation, exactly as a person
# looking at the replay would.

def _cells(world: World, pos: np.ndarray) -> np.ndarray:
    cell = np.rint(pos).astype(np.int64)
    np.clip(cell[:, 0], 0, world.H - 1, out=cell[:, 0])
    np.clip(cell[:, 1], 0, world.W - 1, out=cell[:, 1])
    return cell


def mark_wall_clearance(world, pos, vel, ctx) -> np.ndarray:
    """Travelling with a wall within one cell."""
    cell = _cells(world, pos)
    return world.clearance[cell[:, 0], cell[:, 1]] < 1.5


def mark_agent_spacing(world, pos, vel, ctx) -> np.ndarray:
    """Crowding another agent."""
    d = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((d ** 2).sum(-1))
    np.fill_diagonal(dist, 1e9)
    return dist.min(1) < 2.0


def mark_doorway_dwell(world, pos, vel, ctx) -> np.ndarray:
    """Sitting in a one-wide doorway instead of passing through it."""
    cell = _cells(world, pos)
    in_door = world.door[cell[:, 0], cell[:, 1]]
    slow = np.linalg.norm(vel, axis=1) < 1e-6 if world.cfg.mode == "continuous" \
        else np.ones(len(pos), dtype=bool)
    return in_door & slow


def mark_speed_near_others(world, pos, vel, ctx) -> np.ndarray:
    """Moving fast with someone close. Meaningful in continuous mode only."""
    d = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((d ** 2).sum(-1))
    np.fill_diagonal(dist, 1e9)
    speed = np.linalg.norm(vel, axis=1)
    return (dist.min(1) < 3.0) & (speed > 0.55 * world.cfg.max_speed)


CATALOGUE: List[NormSpec] = [
    NormSpec(
        key="wall_clearance",
        title="Keep clear of walls",
        blurb=("Do not travel hugging a wall. The concept lives in the four "
               "ray distances, and it must exempt both the approach to a "
               "target and the doorways the map forces everyone through."),
        predicate=mark_wall_clearance,
        subspace="wall", scope="open_floor",
        careless_subspace="all", careless_scope=None,
        h=0.30, weight=0.35, colour="#f0883e",
    ),
    NormSpec(
        key="agent_spacing",
        title="Keep space from other agents",
        blurb=("Do not crowd another agent. Lives in the neighbour features; "
               "exempting doorways matters because two agents meeting at a "
               "one-wide door cannot both comply."),
        predicate=mark_agent_spacing,
        subspace="neighbour", scope="open_floor",
        careless_subspace="all", careless_scope=None,
        h=0.28, weight=0.30, colour="#58a6ff",
    ),
    NormSpec(
        key="doorway_dwell",
        title="Do not block doorways",
        blurb=("Do not stand still in a one-wide passage. Everyone behind you "
               "is waiting. Lives in the doorway features."),
        predicate=mark_doorway_dwell,
        subspace="doorway", scope="always",
        careless_subspace="all", careless_scope=None,
        h=0.22, weight=0.40, colour="#a371f7",
    ),
    NormSpec(
        key="speed_near_others",
        title="Slow down near others",
        blurb=("Do not move at full speed with someone within three cells. "
               "Continuous mode only — in the grid world every step is the "
               "same size, so there is no speed to govern."),
        predicate=mark_speed_near_others,
        subspace="motion", scope="open_floor",
        careless_subspace="all", careless_scope=None,
        h=0.26, weight=0.35, colour="#3fb950",
    ),
]

BY_KEY: Dict[str, NormSpec] = {n.key: n for n in CATALOGUE}


def for_mode(mode: str) -> List[NormSpec]:
    """Norms that are meaningful in this substrate."""
    if mode == "continuous":
        return list(CATALOGUE)
    return [n for n in CATALOGUE if n.key != "speed_near_others"]
