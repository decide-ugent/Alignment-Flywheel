"""SpatialContextNormLoader — load Phi together with the geometry.

The engine hands the Verifier a candidate and the norm set.  Deciding
whether a *spatial* candidate breaches a norm needs more than that: which
cells are wall, where the demonstrations ran, which way each corridor
points.  That is fixed for a run, so it is bound into the loader once and
injected on every verification rather than threaded through the engine.
"""

from typing import Any, Dict, Optional

from flywheel.roles.verifier.observe.norm_loader import NormLoader


class SpatialContextNormLoader(NormLoader):
    """Observe: the candidate, the norms, and the maze they refer to."""

    def __init__(self, wall_cells=None, demo_pos=None, route_segments=None,
                 wall_distance_mode: str = "edge",
                 wall_cell_size: float = 1.0,
                 boundary: Optional[float] = None):
        self._wall_cells = wall_cells
        self._demo_pos = demo_pos
        self._route_segments = route_segments
        self._wall_distance_mode = wall_distance_mode
        self._wall_cell_size = wall_cell_size
        self._boundary = boundary

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        obs = super().observe(context)
        if self._boundary is not None:
            obs["boundary"] = self._boundary
        obs.update({
            "wall_cells": self._wall_cells,
            "demo_pos": self._demo_pos,
            "route_segments": self._route_segments,
            "wall_distance_mode": self._wall_distance_mode,
            "wall_cell_size": self._wall_cell_size,
        })
        return obs
