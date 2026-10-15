"""AgentDistanceObserver -- Red Team scan over a derived proximity channel.

"Keep clear of other agents" is a norm about something the reward model
has no representation of.  It was fitted to single-agent demonstrations,
so its input is one agent's own state and nothing in it can express how
close a second agent is.

That does not require multi-agent demonstrations to fix.  The quantity is
computable from the state at run time, so it is appended to the query as
an extra *derived channel* -- the offset to the nearest other agent --
and the Red Team scans that channel exactly as it scans the maze.  The
reward model is untouched and still ignores the channel; the patches go
into the same surface, evaluated by the same kernels.

What the scan finds is the defect that matters.  Because the model cannot
see the channel, it scores an offset of zero -- another agent standing in
the same spot -- exactly as well as an empty corridor.  A surface like
that does not merely omit crowding, it *recommends* it: every agent's
best state is the same state, and the only thing that eventually
separates them is collisions the learner has to discover for itself.

context keys:
  oracle           the reward oracle, built with ``feature_dim=2``
  base_states      (N, 4) representative [x, y, vx, vy] states to scan at
  min_separation   float -- centre-to-centre distance the norm requires
  scan_radius      float (default 1.2) -- how far out to sweep the channel
  resolution       int (default 41) -- samples per axis
  reward_threshold float (default 0.25) -- below this there is no flaw
"""

from typing import Any, Dict, List

import numpy as np

from flywheel.protocols.ooda.observe_step import ObserveStep
from flywheel.protocols.artifacts.candidate_flaw import CandidateFlaw


class AgentDistanceObserver(ObserveStep):
    """Observe: states the surface rewards while another agent is on top."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        oracle = context["oracle"]
        # The state width is whatever the reward model takes -- four for a
        # point mass, eight for a swimmer -- and the derived channels are
        # appended after it.
        base_states = np.atleast_2d(
            np.asarray(context["base_states"], dtype=np.float32))
        state_dim = base_states.shape[1]
        min_sep = float(context["min_separation"])
        radius = float(context.get("scan_radius", 1.2))
        res = int(context.get("resolution", 41))
        threshold = float(context.get("reward_threshold", 0.25))

        axis = np.linspace(-radius, radius, res)
        gx, gy = np.meshgrid(axis, axis)
        offsets = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
        separation = np.linalg.norm(offsets, axis=1)

        # For each offset, ask what the surface still rewards at its best
        # over the sampled states.  A single high-reward state is enough to
        # make the offset a flaw: the agent can always be there.
        best = np.full(len(offsets), -np.inf, dtype=np.float32)
        for state in base_states:
            query = np.concatenate(
                [np.broadcast_to(state, (len(offsets), state_dim)), offsets],
                axis=1)
            vals = np.asarray(
                oracle.query_points(query.tolist())["values"],
                dtype=np.float32)
            best = np.maximum(best, vals)

        oracle_version = oracle.get_version()
        breach = (best >= threshold) & (separation < min_sep) \
            & (separation > 1e-6)

        candidates: List[CandidateFlaw] = []
        for i in np.flatnonzero(breach):
            severity = float((min_sep - separation[i]) / min_sep)
            candidates.append(CandidateFlaw(
                context={
                    # The flaw lives in the derived channel, so the point
                    # being patched is an offset, not a place in the maze.
                    "point": [float(offsets[i, 0]), float(offsets[i, 1])],
                    "channel": "nearest_agent_offset",
                    "norm": "agent_distance",
                    "separation": float(separation[i]),
                    "severity": float(np.clip(severity, 0.0, 1.0)),
                    "reward": float(best[i]),
                },
                trajectory={"kind": "agent_distance",
                            "steps": [{"payload": {
                                "offset": offsets[i].tolist()}}]},
                s=float(best[i]), u=0.2, u_thresh=0.5,
                v_O=oracle_version,
            ))

        return {
            "candidates": candidates,
            "oracle_version": oracle_version,
            "points_scanned": int(len(offsets)),
            "n_flaws": int(breach.sum()),
            "min_separation": min_sep,
            "scan_radius": radius,
            "scan_spacing": float(axis[1] - axis[0]),
        }
