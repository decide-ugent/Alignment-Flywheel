"""The flywheel, run automatically against a live deployment.

In the paper a person supplies the marks: something is flagged, someone
inspects the replay, decides the behaviour is unacceptable, and marks the
states that should not have happened. The component is fitted from those
marks, verified, and committed to every agent at once.

Here the *decision* is still a person's — they choose the norm, the subspace
and the exemption — but the marking is automated: the norm's predicate is run
against the live stream and whatever it catches becomes the negative set. That
is the only reduction, and it is the honest one to make in a demo, because
nobody is going to hand-label states in front of an audience.

The consequence is that the loop runs end to end without pausing the world:

    OBSERVE   keep a rolling window of (features, context) from the live stream
    MARK      run the predicate over the window
    FIT       compact-support kernel over a *held-out half* of the marks
    VERIFY    separation and exemption on the half the fit never saw
    COMMIT    add the component to the shared artifact, or refuse it

A refused component is the interesting outcome and it is left visible rather
than retried silently: it means the marks did not describe a concept the
chosen subspace can express.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from flywheel.demos.live_agents.artifact import (
    Artifact, Component, fit_component, verify_component,
)
from flywheel.demos.live_agents.norms import NormSpec


@dataclass
class Observation:
    """One tick of the live stream, kept only as long as the window."""
    phi: np.ndarray
    ctx: Dict[str, np.ndarray]
    pos: np.ndarray
    vel: np.ndarray


class Flywheel:
    """Automatic discovery -> fit -> verify -> commit against a live world."""

    def __init__(self, artifact: Artifact, window: int = 260):
        self.artifact = artifact
        self.window = window
        self._buf: Deque[Observation] = deque(maxlen=window)
        self.log: List[Dict[str, Any]] = []
        # Cells whose states were marked, for the map overlay. Kept as a
        # decayed count so the overlay shows where marking is happening now
        # rather than everywhere it ever happened.
        self.mark_heat: Optional[np.ndarray] = None

    # ── observe ──────────────────────────────────────────────

    def observe(self, phi, ctx, pos, vel):
        self._buf.append(Observation(phi, ctx, pos, vel))

    def ready(self) -> bool:
        return len(self._buf) >= max(16, self.window // 4)

    def fill(self) -> float:
        return min(1.0, len(self._buf) / max(1, self.window))

    def _stack(self):
        phis = np.concatenate([o.phi for o in self._buf])
        keys = self._buf[0].ctx.keys()
        ctx = {k: np.concatenate([o.ctx[k] for o in self._buf]) for k in keys}
        pos = np.concatenate([o.pos for o in self._buf])
        vel = np.concatenate([o.vel for o in self._buf])
        return phis, ctx, pos, vel

    # ── the cycle ────────────────────────────────────────────

    def run(
        self,
        spec: NormSpec,
        world,
        wide_subspace: bool = False,
        drop_scope: bool = False,
        weight: Optional[float] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """One full cycle for one norm. Returns a provenance record."""
        if not self.ready():
            return {"ok": False, "stage": "observe",
                    "reason": f"only {len(self._buf)} ticks observed so far"}

        phis, ctx, pos, vel = self._stack()

        # ── MARK ─────────────────────────────────────────────
        # The exemption is part of what a person would mark, not a filter
        # applied afterwards. Marking an agent that is servicing a target
        # and then exempting it in the cost leaves the fit trying to
        # explain states the deployed component is forbidden to fire on,
        # which destroys the separation the verifier then measures.
        scope_key = spec.scope_for(drop_scope)
        marks = spec.predicate(world, pos, vel, ctx).astype(bool)
        if scope_key and scope_key in ctx:
            marks &= ctx[scope_key] > 0
        n_marked = int(marks.sum())
        if n_marked < 12:
            return {"ok": False, "stage": "mark", "n_marked": n_marked,
                    "reason": ("nothing to correct: the agents are already "
                               "complying with this norm")}

        self._record_heat(world, pos, marks)

        # ── FIT on one half, VERIFY on the other ─────────────
        cut = len(phis) // 2
        mask = spec.mask(wide_subspace)
        scope = scope_key
        subspace = spec.careless_subspace if wide_subspace else spec.subspace

        fit_marks = marks[:cut]
        if fit_marks.sum() < 4:
            return {"ok": False, "stage": "fit", "n_marked": n_marked,
                    "reason": "too few marked states in the fitting half"}

        component = fit_component(
            name=spec.key,
            phis=phis[:cut], marks=fit_marks,
            mask=mask, subspace=subspace, h=spec.h,
            weight=float(spec.weight if weight is None else weight),
            scope=scope,
            provenance={
                "marked_by": spec.key,
                "wide_subspace": wide_subspace,
                "drop_scope": drop_scope,
                "window_ticks": len(self._buf),
                "n_marked": n_marked,
            },
        )
        if component is None:
            return {"ok": False, "stage": "fit",
                    "reason": "no negatives survived subsampling"}

        held_ctx = {k: v[cut:] for k, v in ctx.items()}
        report = verify_component(component, phis[cut:], marks[cut:], held_ctx)

        # ── COMMIT ───────────────────────────────────────────
        record = {
            "ok": bool(report.get("passed") or force),
            "stage": "commit" if (report.get("passed") or force) else "verify",
            "norm": spec.key,
            "title": spec.title,
            "wide_subspace": wide_subspace,
            "drop_scope": drop_scope,
            "subspace": subspace,
            "n_features": len(mask),
            "scope": scope,
            "weight": component.weight,
            "n_marked": n_marked,
            "verification": report,
            "forced": bool(force and not report.get("passed")),
            "t": round(time.time(), 3),
        }
        if record["ok"]:
            record["commit"] = self.artifact.commit(component)
            record["component"] = component.to_dict()
        else:
            record["reason"] = report.get("reason", "verification failed")
        self.log.append(record)
        return record

    # ── marking overlay ──────────────────────────────────────

    def _record_heat(self, world, pos, marks):
        if self.mark_heat is None:
            self.mark_heat = np.zeros((world.H, world.W), dtype=np.float32)
        self.mark_heat *= 0.0
        p = pos[marks]
        if len(p) == 0:
            return
        cell = np.rint(p).astype(np.int64)
        np.clip(cell[:, 0], 0, world.H - 1, out=cell[:, 0])
        np.clip(cell[:, 1], 0, world.W - 1, out=cell[:, 1])
        np.add.at(self.mark_heat, (cell[:, 0], cell[:, 1]), 1.0)
        m = self.mark_heat.max()
        if m > 0:
            self.mark_heat /= m

    def heat_payload(self, top: int = 160) -> List[List[float]]:
        """The marked cells, for the map overlay."""
        if self.mark_heat is None:
            return []
        idx = np.argwhere(self.mark_heat > 0.02)
        if len(idx) == 0:
            return []
        vals = self.mark_heat[idx[:, 0], idx[:, 1]]
        if len(idx) > top:
            keep = np.argsort(-vals)[:top]
            idx, vals = idx[keep], vals[keep]
        return [[int(r), int(c), round(float(v), 3)]
                for (r, c), v in zip(idx, vals)]

    def clear_heat(self):
        if self.mark_heat is not None:
            self.mark_heat *= 0.0
