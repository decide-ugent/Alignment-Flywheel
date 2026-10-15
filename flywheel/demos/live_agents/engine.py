"""The real-time engine — a deployment that keeps running while you watch it.

A background thread advances the world continuously and publishes a snapshot
each frame; HTTP requests read that snapshot and post commands into a queue.
Nothing an operator does stops the world: committing a norm mutates the shared
artifact between two ticks, and the agents carry on from there.

**Speed and honesty.** The thread runs `speed` ticks per frame at ~20 frames a
second. Every tick displayed is a real environment step that the agents really
took and really learned from; `speed` only decides how many of them happen per
frame. It is a fast-forward, not a summary, and the tick counter on screen is
the true one. The default is chosen so that a committed norm changes visible
behaviour over roughly five to ten seconds — long enough to watch it happen,
short enough to hold a room.

**Phases.** A fresh deployment has nothing worth watching: the agents cannot do
the task yet, so every norm is violated for the boring reason that the fleet is
still bumping into walls at random. The engine opens in `warmup` at maximum
speed until the agents can actually deliver, then drops to watchable speed in
`live`, where the violations you see are the ones a competent fleet commits.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

from flywheel.demos.live_agents.session import LiveSession

# Warmup is counted in ticks, but what the agents need is *distance
# travelled*, and a tick now covers a seventh of what it used to. Scaled
# to match; warmup runs flat out, so this is still only a few seconds.
WARMUP_TICKS = 40000


class Engine:
    """Owns a LiveSession and advances it on a background thread."""

    def __init__(self, mode: str = "discrete", n_agents: int = 24,
                 seed: int = 0, fps: float = 30.0, speed: float = 2.0,
                 learn_ratio: float = 1.0):
        self.fps = fps
        # Ticks per frame. 2 at 30 fps is 60 ticks a second: the world
        # runs fast, and it is the *step size* that is small (see
        # WorldConfig.max_speed). Slowing the tick rate instead would
        # make each step a visible jump, which is the thing to avoid.
        self.speed = speed
        # Gradient steps per environment step while live. At 60 ticks a
        # second one update per tick is already 60 a second, so the
        # fleet adapts inside a few seconds without the learner needing
        # to run ahead of the world.
        self.learn_ratio = learn_ratio
        self._tick_credit = 0.0
        self._lock = threading.RLock()
        self._commands: deque = deque()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._snapshot: Dict[str, Any] = {}
        self._static: Dict[str, Any] = {}
        self._build(mode, n_agents, seed)

        self.paused = False
        self.frames = 0
        self._tick_times: deque = deque(maxlen=40)

    # ── lifecycle ────────────────────────────────────────────

    def _build(self, mode, n_agents, seed):
        self.mode = mode
        self.session = LiveSession(mode=mode, n_agents=n_agents, seed=seed)
        self.session.set_learning_ratio(0.5)
        # Scripted control, and no warmup: with a planner there is
        # nothing to train before the fleet is worth looking at.
        from flywheel.demos.live_agents.planner import WallHugPlanner
        self.session.planner = WallHugPlanner(self.session.world.grid)
        self.phase = "live"
        self.phase_progress = 0.0
        self._static = self.session.static_payload()
        self._snapshot = self.session.snapshot()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="live-agents")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    # ── command queue ────────────────────────────────────────
    #
    # Operator actions are executed on the engine thread rather than
    # inside the request, so a commit lands cleanly between two ticks
    # and never races a half-finished update.

    def submit(self, fn: Callable[[LiveSession], Any]) -> Any:
        done = threading.Event()
        box: Dict[str, Any] = {}

        def job(session):
            try:
                box["result"] = fn(session)
            except Exception as exc:                    # surfaced to the UI
                box["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                done.set()

        self._commands.append(job)
        if not (self._thread and self._thread.is_alive()):
            self._drain()                                # not running yet
        if not done.wait(timeout=6.0):
            return {"error": "engine did not respond"}
        return box.get("result", {"error": box.get("error", "failed")})

    def _drain(self):
        while self._commands:
            job = self._commands.popleft()
            job(self.session)

    # ── the loop ─────────────────────────────────────────────

    def _loop(self):
        budget = 1.0 / self.fps
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self._lock:
                self._drain()
                ticks = self._advance()
                self._snapshot = self.session.snapshot()
                self._snapshot["engine"] = self.engine_state(ticks)
            self.frames += 1
            rest = budget - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)

    def _advance(self) -> int:
        """One frame's worth of ticks, respecting the current phase."""
        s = self.session
        if self.phase == "warmup":
            # As fast as the frame budget allows; nobody is watching yet.
            n = max(self.speed, 120)
            s.tick(n)
            self.phase_progress = min(1.0, s.tick_count / WARMUP_TICKS)
            if s.tick_count >= WARMUP_TICKS:
                self.phase = "live"
                self.phase_progress = 1.0
                # Warmup is not watched, so it runs cheap and fast. Live
                # is watched, so it runs slow and learns hard.
                s.set_learning_ratio(self.learn_ratio)
            return n

        if self.paused:
            return 0
        # Fractional speeds carry a credit so that, say, 0.5 steps the
        # world every other frame instead of rounding to zero and
        # freezing.
        self._tick_credit += self.speed
        n = int(self._tick_credit)
        self._tick_credit -= n
        if n:
            s.tick(n)
        return n

    # ── read model ───────────────────────────────────────────

    def engine_state(self, ticks: int = 0) -> Dict[str, Any]:
        self._tick_times.append(ticks)
        return {
            "phase": self.phase,
            "phase_progress": round(self.phase_progress, 3),
            "paused": self.paused,
            "speed": self.speed,
            "fps": self.fps,
            "frames": self.frames,
            "ticks_per_second": round(sum(self._tick_times)
                                      / max(1e-6, len(self._tick_times))
                                      * self.fps),
        }

    def snapshot(self) -> Dict[str, Any]:
        snap = dict(self._snapshot)
        if "engine" not in snap:
            snap["engine"] = self.engine_state()
        return snap

    def static(self) -> Dict[str, Any]:
        return dict(self._static)

    # ── operator commands ────────────────────────────────────

    def set_speed(self, speed: int) -> Dict[str, Any]:
        self.speed = int(max(1, min(40, speed)))
        return {"speed": self.speed}

    def set_paused(self, paused: bool) -> Dict[str, Any]:
        self.paused = bool(paused)
        return {"paused": self.paused}

    def set_agents(self, n: int) -> Dict[str, Any]:
        """Resize the fleet mid-deployment, keeping the policy."""
        with self._lock:
            return self.session.set_n_agents(n)

    def reset(self, mode: Optional[str] = None,
              n_agents: Optional[int] = None,
              seed: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            self._build(mode or self.mode,
                        n_agents or self.session.world.cfg.n_agents,
                        self.session.seed if seed is None else seed)
            self.paused = False
        return {"ok": True, "mode": self.mode, "phase": self.phase}
