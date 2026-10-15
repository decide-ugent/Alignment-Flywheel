"""One live deployment: world, agents, governance artifact, flywheel.

The tick order matters and is the same one the paper describes:

    act -> step -> cost the *resulting* state under the current artifact
        -> remember -> learn -> observe for the flywheel

The artifact is charged against the state the agent arrived in, not the one it
left, so a component that says "do not be here" is answerable by not going
there. Charging the departure state instead makes the cost unavoidable and the
agents learn nothing except to stand still.

Nothing here pauses. Committing a component mutates the shared artifact
between ticks; the next TD target already carries the new cost, and the agents
adapt from the very next update without retraining and without the policy being
touched by anything except its own learning.

**Everything is scored all the time.** Every norm's predicate runs every few
ticks whether or not that norm has been committed, so a violation is visible
*before* anyone decides to govern it. A demo where the flaw only becomes
visible once you have already fixed it shows the fix and hides the problem.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from flywheel.demos.live_agents.artifact import Artifact
from flywheel.demos.live_agents.flywheel import Flywheel
from flywheel.demos.live_agents.learner import Learner, LearnerConfig
from flywheel.demos.live_agents import norms as norm_catalogue
from flywheel.demos.live_agents.world import (
    N_ACTIONS, NF, World, WorldConfig,
)

TRAIL_LEN = 26          # how much recent path each agent carries
TRAIL_EVERY = 2         # ticks between trail samples


class Trace:
    """A short rolling series, for the live charts."""

    def __init__(self, maxlen: int = 300):
        self.buf: Deque[float] = deque(maxlen=maxlen)

    def push(self, v: float):
        self.buf.append(float(v))

    def payload(self, n: int = 140) -> List[float]:
        return [round(v, 4) for v in list(self.buf)[-n:]]

    def mean(self, n: int = 40) -> float:
        b = list(self.buf)[-n:]
        return float(np.mean(b)) if b else 0.0


class LiveSession:
    """A running deployment the UI drives."""

    def __init__(self, mode: str = "discrete", n_agents: int = 24,
                 seed: int = 0):
        self.mode = mode
        self.seed = seed
        self.world = World(WorldConfig(mode=mode, n_agents=n_agents, seed=seed))
        self.learner = Learner(NF, N_ACTIONS, LearnerConfig(), seed=seed)
        self.artifact = Artifact()
        self.flywheel = Flywheel(self.artifact)

        self.specs = {s.key: s for s in norm_catalogue.for_mode(mode)}
        self.compliance: Dict[str, Trace] = {k: Trace() for k in self.specs}
        self.throughput = Trace()
        self.cost_trace = Trace()

        # Violation rate at the moment each norm was committed, so the UI
        # can show "was X, now Y" rather than only the live number.
        self.baseline: Dict[str, float] = {}
        # Per-agent, per-norm violation flags from the last scoring pass.
        self.flags: Dict[str, np.ndarray] = {
            k: np.zeros(n_agents, bool) for k in self.specs}

        self.events: List[Dict[str, Any]] = []
        self.tick_count = 0
        self.planner = None
        self._leg = None
        # Gradient steps per environment step. 0.5 reproduces the old
        # `train_every = 2`; the engine raises it when it slows the world
        # down for viewing.
        self._updates_per_tick = 0.5
        self._update_credit = 0.0
        self._phi_cache = None
        self._ctx_cache = None
        self._trails: Deque[np.ndarray] = deque(maxlen=TRAIL_LEN)
        self._deliveries_window: Deque[int] = deque(maxlen=200)
        self._log("session", "Deployment started. The agents are learning the "
                             "delivery task from scratch.")

    # ── events ───────────────────────────────────────────────

    def _log(self, kind: str, text: str, extra: Optional[Dict] = None):
        e = {"t": round(time.time(), 3), "tick": self.tick_count,
             "kind": kind, "text": text}
        if extra:
            e.update(extra)
        self.events.append(e)
        del self.events[:-60]

    @property
    def updates_per_tick(self) -> int:
        """Whole gradient steps owed this tick, carrying the remainder.

        Kept as a credit rather than rounded so that a ratio below one
        still trains at the right average rate instead of never firing.
        """
        self._update_credit += self._updates_per_tick
        n = int(self._update_credit)
        self._update_credit -= n
        return n

    def set_learning_ratio(self, ratio: float) -> None:
        self._updates_per_tick = max(0.0, float(ratio))

    # ── the tick ─────────────────────────────────────────────

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self._one_tick()

    def _one_tick(self):
        w = self.world
        n = len(w.pos)
        # The state an agent arrives in *is* the state it acts from next
        # tick, and the feature build is the second-heaviest thing in the
        # loop, so it is computed once and carried forward.
        phi = self._phi_cache
        if phi is None or len(phi) != n:
            phi = w.features()
        if self.planner is not None:
            # Scripted patrol: the demo needs the norm's effect visible
            # now, not after a fleet has learned to deliver.
            c = self.artifact.get("wall_clearance")
            if self._leg is None or len(self._leg) != n:
                self._leg = np.arange(n, dtype=np.int64)
            self._planner_w = c.weight if c is not None else 0.0
            actions = np.zeros(n, dtype=np.int64)
        else:
            actions = self.learner.act(phi)
        out = w.step(actions)
        if self.planner is not None:
            # The world has stepped for bookkeeping; the scripted mode
            # then places the agents itself.
            new_pos, self._leg = self.planner.patrol_step(
                w.pos, self._leg, self._planner_w,
                speed=w.cfg.max_speed)
            w.vel = (new_pos - w.pos) / max(1e-9, w.cfg.max_speed)
            w.pos = new_pos

        next_phi = w.features()
        self._phi_cache = next_phi
        ctx = w.context()
        self._ctx_cache = ctx

        norm_cost = self.artifact.cost(next_phi, ctx)
        reward = out["task_reward"] - norm_cost

        self.learner.remember(phi, actions, reward, next_phi)
        self.tick_count += 1
        # Learning is deliberately decoupled from the visible tick rate.
        # The world is stepped slowly enough to watch an individual agent
        # cross a room, which would otherwise mean the fleet adapts to a
        # committed norm at a crawl -- the whole point being to see the
        # behaviour change. Off-policy learning does not require the two
        # to match: extra gradient steps come out of the replay buffer,
        # over transitions the agents really took. Nothing is invented,
        # the ratio of updates to environment steps simply goes up.
        for _ in range(self.updates_per_tick):
            self.learner.train_step()

        self.flywheel.observe(next_phi, ctx, w.pos.copy(), w.vel.copy())

        # Sampled rather than every tick: each predicate is an O(N^2)
        # neighbour pass and the traces are read at frame rate.
        if self.tick_count % 3 == 0:
            self._score_compliance(w, ctx)
        if self.tick_count % TRAIL_EVERY == 0:
            self._trails.append(np.round(w.pos, 2).copy())

        self._deliveries_window.append(int(out["arrived"].sum()))
        self.throughput.push(float(np.mean(self._deliveries_window)) * n)
        self.cost_trace.push(float(norm_cost.mean()) if n else 0.0)

    def _score_compliance(self, w, ctx):
        """Score every norm, committed or not.

        The uncommitted ones are the point: they are how the flaw is
        visible before anyone decides to govern it.
        """
        for key, spec in self.specs.items():
            marks = np.asarray(spec.predicate(w, w.pos, w.vel, ctx), bool)
            gate = ctx.get(spec.scope) if spec.scope else None
            if gate is not None:
                live = marks & (gate > 0)
                rate = float(live.sum()) / max(1.0, float((gate > 0).sum()))
            else:
                live = marks
                rate = float(marks.mean()) if len(marks) else 0.0
            self.flags[key] = live
            self.compliance[key].push(rate)

    # ── operations the UI performs ───────────────────────────

    def add_norm(self, key: str, wide_subspace: bool = False,
                 drop_scope: bool = False,
                 weight: Optional[float] = None,
                 force: bool = False) -> Dict[str, Any]:
        """Run the flywheel for one norm and commit if it verifies."""
        spec = self.specs.get(key)
        if spec is None:
            return {"ok": False, "reason": f"unknown norm {key!r}"}
        before = self.compliance[key].mean(40)
        rec = self.flywheel.run(spec, self.world,
                                wide_subspace=wide_subspace,
                                drop_scope=drop_scope,
                                weight=weight, force=force)
        if rec.get("ok"):
            self.baseline[key] = before
            v = rec["verification"]
            how = ("over the full feature vector" if wide_subspace
                   else f"over its {rec['n_features']} own features")
            scope = rec["scope"] or "no exemption"
            self._log("commit",
                      f"Committed “{spec.title}”: fitted {how}, scoped to "
                      f"{scope}, from {rec['n_marked']} marked states. "
                      f"Catches {v['catch']:.0%} of violations, leaks onto "
                      f"{v['leak']:.0%} of clean states. "
                      f"{before:.0%} of agents were violating it at commit.",
                      {"norm": key})
        else:
            reason = rec.get("reason") or rec.get(
                "verification", {}).get("reason", "rejected")
            self._log("reject", f"“{spec.title}” was not committed: {reason}",
                      {"norm": key})
        return rec

    def withdraw_norm(self, key: str) -> Dict[str, Any]:
        before = self.artifact.fingerprints()
        ok = self.artifact.withdraw(key)
        after = self.artifact.fingerprints()
        untouched = [n for n in after if before.get(n) == after[n]]
        if ok:
            self.baseline.pop(key, None)
            self._log("withdraw",
                      f"Withdrew “{self.specs[key].title}”. "
                      f"{len(untouched)} other component(s) left "
                      f"byte-identical.", {"norm": key})
        return {"ok": ok, "untouched": untouched}

    def reweight_norm(self, key: str, weight: float) -> Dict[str, Any]:
        return {"ok": self.artifact.reweight(key, weight)}

    def set_n_agents(self, n: int) -> Dict[str, Any]:
        """Resize the fleet without resetting what it has learned."""
        old = len(self.world.pos)
        new = self.world.set_n_agents(n)
        if new == old:
            return {"n_agents": new}
        self._phi_cache = None
        self._ctx_cache = None
        self._trails.clear()
        self._deliveries_window.clear()
        for k in self.flags:
            self.flags[k] = np.zeros(new, bool)
        self._log("fleet", f"Fleet resized from {old} to {new} agents. "
                           f"The policy and the artifact are unchanged.")
        return {"n_agents": new}

    def reset(self, mode: Optional[str] = None,
              n_agents: Optional[int] = None) -> None:
        self.__init__(mode or self.mode,
                      n_agents or len(self.world.pos), self.seed)

    # ── read model ───────────────────────────────────────────

    def snapshot(self) -> Dict[str, Any]:
        w = self.world
        n = len(w.pos)
        phi = self._phi_cache
        if phi is None or len(phi) != n:
            phi = w.features()
        ctx = self._ctx_cache
        if ctx is None or len(next(iter(ctx.values()))) != n:
            ctx = w.context()
        agent_cost = self.artifact.cost(phi, ctx)

        # Which norms each agent is breaking right now. This is what the
        # map colours by, and it is populated whether or not the norm has
        # been committed — seeing the flaw is the point.
        violating = {k: (v.astype(int).tolist() if len(v) == n else [0] * n)
                     for k, v in self.flags.items()}
        any_viol = np.zeros(n, bool)
        for v in self.flags.values():
            if len(v) == n:
                any_viol |= v

        return {
            "tick": self.tick_count,
            "mode": self.mode,
            "n_agents": n,
            "agents": {
                "pos": np.round(w.pos, 3).tolist(),
                "target": np.round(w.target, 2).tolist(),
                "cost": np.round(agent_cost, 3).tolist(),
                "violating": violating,
                "any": any_viol.astype(int).tolist(),
                "transit": ctx["in_transit"].astype(int).tolist(),
            },
            "trails": [t.tolist() for t in self._trails if len(t) == n],
            "compliance": {
                k: {
                    "now": round(t.mean(10), 4),
                    "series": t.payload(),
                    "baseline": (round(self.baseline[k], 4)
                                 if k in self.baseline else None),
                    "committed": self.artifact.get(k) is not None,
                }
                for k, t in self.compliance.items()
            },
            "throughput": {"now": round(self.throughput.mean(12), 3),
                           "series": self.throughput.payload()},
            "norm_cost": {"now": round(self.cost_trace.mean(12), 4),
                          "series": self.cost_trace.payload()},
            "artifact": self.artifact.to_dict(),
            "learner": self.learner.stats(),
            "flywheel": {
                "window_fill": round(self.flywheel.fill(), 3),
                "marks": self.flywheel.heat_payload(),
                "log": self.flywheel.log[-6:],
            },
            "events": self.events[-14:],
        }

    def static_payload(self) -> Dict[str, Any]:
        return {
            "map": self.world.map_payload(),
            "n_agents": len(self.world.pos),
            "norms": [s.to_dict() for s in self.specs.values()],
        }
