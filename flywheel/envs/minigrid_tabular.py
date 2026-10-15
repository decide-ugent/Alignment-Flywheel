"""An exact transition table for a real MiniGrid environment.

The controlled study in :mod:`flywheel.envs.rooms` rests on one property:
every state can be enumerated, so every claim about a patch is an array
comparison rather than a sample estimate. The obvious objection is that the
gridworld was built for the study, and a purpose-built environment can be
built to agree with you.

This module removes that objection without giving up the property. It takes an
*actual* Farama MiniGrid environment -- the published layouts, the published
action semantics, the published renderer -- and enumerates it by driving it:
for every state and action it sets the agent's position, heading, inventory
and the door states on the real environment, calls ``env.step``, and records
where the real environment put it. Nothing about the dynamics is
reimplemented, and if MiniGrid changes its rules the table changes with it.

That works because MiniGrid is a discrete, deterministic MDP over a state
smaller than it looks:

    (cell, heading, carrying, door states)

For ``MiniGrid-FourRooms-v0`` that is 260 cells x 4 headings = 1,040 states;
for ``MiniGrid-DoorKey-8x8-v0``, 31 x 4 x 2 x 2 = 496. Value iteration over
either is instant, so the exact optimal policy is available under every
patched reward function, exactly as in the two-room study.

Two deliberate departures from the published task, both because the study
needs a well-defined MDP rather than because MiniGrid is wrong:

*Reward.* MiniGrid pays ``1 - 0.9 * step_count / max_steps`` on reaching the
goal. That depends on the step count, which is not part of the state, so the
published reward is not Markov over the state above. This wrapper installs the
same reward the rest of the study uses -- a step cost and a goal bonus -- which
also makes the cross-environment comparison a change of *environment* only.

*Actions.* ``drop`` is excluded. Dropping a key anywhere it can be dropped
multiplies the state space by the number of free cells for no experimental
gain; every other published action is kept, including ``pickup`` and
``toggle``, which is what makes DoorKey a real object-interaction task rather
than navigation with extra steps.

The object presents the same surface as :class:`~flywheel.envs.rooms.RoomsEnv`,
so the patch machinery, the runner, the solver and the figures work on it
unchanged. That is the point: if "the same correction machinery, on a standard
benchmark" needs a special case, it was not the same machinery.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: (left, right, forward) -- navigation only, for environments with no
#: objects to interact with.
NAV_ACTIONS: Tuple[int, ...] = (0, 1, 2)
#: ... plus pickup and toggle, which DoorKey needs to be solvable at all.
OBJECT_ACTIONS: Tuple[int, ...] = (0, 1, 2, 3, 5)

ACTION_NAMES = {0: "left", 1: "right", 2: "forward", 3: "pickup",
                4: "drop", 5: "toggle", 6: "done"}

#: Which published environments this module has been exercised on, and the
#: action set each needs. Anything else still works; this only picks a
#: sensible default.
DEFAULT_ACTIONS: Dict[str, Tuple[int, ...]] = {
    "MiniGrid-FourRooms-v0": NAV_ACTIONS,
    "MiniGrid-Empty-8x8-v0": NAV_ACTIONS,
    "MiniGrid-Empty-16x16-v0": NAV_ACTIONS,
    "MiniGrid-DoorKey-6x6-v0": OBJECT_ACTIONS,
    "MiniGrid-DoorKey-8x8-v0": OBJECT_ACTIONS,
    "MiniGrid-DoorKey-16x16-v0": OBJECT_ACTIONS,
}

#: Cell types an agent may stand on. A door counts: it is standable once open,
#: and the enumeration needs the state where it is.
STANDABLE = {"goal", "door", "key", "ball", "box", "lava", "floor"}

FEATURES: Tuple[str, ...] = ("x", "y", "dir", "carrying", "door")


@dataclass(frozen=True)
class MiniGridConfig:
    """Only the parts the study varies; the layout comes from MiniGrid."""

    env_id: str = "MiniGrid-FourRooms-v0"
    seed: int = 0
    step_cost: float = -1.0
    goal_reward: float = 10.0
    lava_reward: float = -10.0
    gamma: float = 0.99
    max_steps: int = 200
    tile_size: int = 4
    #: Whether the renderer paints MiniGrid's view cone. It is part of the
    #: published rendering and on by default, and it turns out to decide
    #: whether a position-addressed patch can be addressed in image space at
    #: all -- so it is a condition of the experiment, not a detail.
    highlight: bool = True
    actions: Optional[Tuple[int, ...]] = None
    #: Fixed starts. ``None`` uses the layout's own reset position, which is
    #: what the published task does.
    starts: Optional[Tuple[Tuple[int, int], ...]] = None


class MiniGridTabular:
    """A real MiniGrid environment, enumerated exactly.

    Cells are ``(row, col)`` to match the rest of this codebase; MiniGrid's
    own ``agent_pos`` is ``(col, row)``, and the conversion happens here so no
    experiment has to remember which convention it is in.
    """

    transition_frame_is_arrival_frame = True

    def __init__(self, config: Optional[MiniGridConfig] = None):
        import gymnasium as gym
        import minigrid                                    # noqa: F401

        self.config = config or MiniGridConfig()
        self.gym_env = gym.make(self.config.env_id)
        self.u = self.gym_env.unwrapped
        self.gym_env.reset(seed=self.config.seed)

        self.n_rows = int(self.u.height)
        self.n_cols = int(self.u.width)
        self.action_ids: Tuple[int, ...] = tuple(
            self.config.actions
            or DEFAULT_ACTIONS.get(self.config.env_id, NAV_ACTIONS))
        self.n_actions = len(self.action_ids)
        self.action_names = tuple(ACTION_NAMES[a] for a in self.action_ids)

        self._grid0 = copy.deepcopy(self.u.grid)
        self._scan_layout()
        self._build()
        self._highlight = bool(self.config.highlight)
        self._state_frames: Optional[np.ndarray] = None
        self._frames: Optional[np.ndarray] = None

    # -- layout ----------------------------------------------

    def _scan_layout(self) -> None:
        g = self._grid0
        self.cells: List[Tuple[int, int]] = []
        rows: List[str] = []
        self.doors: List[Tuple[int, int]] = []
        self.keys: List[Tuple[int, int]] = []
        self.goals: List[Tuple[int, int]] = []
        self.lava: List[Tuple[int, int]] = []
        for r in range(self.n_rows):
            line = []
            for c in range(self.n_cols):
                obj = g.get(c, r)
                t = None if obj is None else obj.type
                if t is None or t in STANDABLE:
                    self.cells.append((r, c))
                    line.append({"goal": "G", "door": "D", "key": "K",
                                 "lava": "L"}.get(t, "."))
                else:
                    line.append("#")
                if t == "door":
                    self.doors.append((r, c))
                elif t == "key":
                    self.keys.append((r, c))
                elif t == "goal":
                    self.goals.append((r, c))
                elif t == "lava":
                    self.lava.append((r, c))
            rows.append("".join(line))
        self.layout = tuple(rows)
        self.cell_index = {cell: i for i, cell in enumerate(self.cells)}
        self.n_cells = len(self.cells)

        # The context axis: whether the key is held, and whether each door is
        # open. Enumerated rather than assumed, so an environment with no
        # objects costs nothing.
        self.n_carry = 2 if self.keys else 1
        self.n_door = 2 ** len(self.doors)
        self.n_ctx = self.n_carry * self.n_door
        self.per_cell = 4 * self.n_ctx
        self.n_states = self.n_cells * self.per_cell

        self.feature_index = {n: i for i, n in enumerate(FEATURES)}
        goal = self.goals[0] if self.goals else self.cells[-1]
        starts = self.config.starts or ((int(self.u.agent_pos[1]),
                                         int(self.u.agent_pos[0])),)
        self._goal = goal
        self._starts = tuple(starts)
        self._start_dir = int(self.u.agent_dir)

    # -- encoding --------------------------------------------

    def encode(self, cell: Tuple[int, int], direction: int = 0,
               ctx: int = 0) -> int:
        return (self.cell_index[cell] * self.per_cell
                + int(direction) * self.n_ctx + int(ctx))

    def decode(self, s: int) -> Tuple[Tuple[int, int], int, int]:
        ci, rest = divmod(int(s), self.per_cell)
        d, ctx = divmod(rest, self.n_ctx)
        return self.cells[ci], d, ctx

    def cell_of(self, s: int) -> Tuple[int, int]:
        return self.cells[int(s) // self.per_cell]

    def ctx_parts(self, ctx: int) -> Tuple[int, Tuple[int, ...]]:
        """``ctx`` split into (carrying, one bit per door)."""
        carry, doors = divmod(int(ctx), self.n_door)
        bits = tuple((doors >> i) & 1 for i in range(len(self.doors)))
        return carry, bits

    def ctx_index(self, carry: int, bits: Sequence[int]) -> int:
        d = 0
        for i, b in enumerate(bits):
            d |= (int(b) & 1) << i
        return int(carry) * self.n_door + d

    # -- driving the real environment ------------------------

    def _restore(self, cell: Tuple[int, int], direction: int,
                 ctx: int) -> None:
        """Put the real environment into exactly this state."""
        u = self.u
        carry, bits = self.ctx_parts(ctx)
        if self.n_ctx > 1:
            u.grid = copy.deepcopy(self._grid0)
            for (r, c), b in zip(self.doors, bits):
                door = u.grid.get(c, r)
                door.is_open = bool(b)
                door.is_locked = not bool(b)
            if self.keys:
                kr, kc = self.keys[0]
                if carry:
                    key = u.grid.get(kc, kr)
                    if key is None:
                        key = copy.deepcopy(self._grid0.get(kc, kr))
                    u.grid.set(kc, kr, None)
                    u.carrying = key
                    u.carrying.cur_pos = np.array([-1, -1])
                else:
                    u.grid.set(kc, kr, copy.deepcopy(
                        self._grid0.get(kc, kr)))
                    u.carrying = None
            else:
                u.carrying = None
        u.agent_pos = (cell[1], cell[0])
        u.agent_dir = int(direction)
        u.step_count = 0

    def _read(self) -> Tuple[Tuple[int, int], int, int]:
        u = self.u
        cell = (int(u.agent_pos[1]), int(u.agent_pos[0]))
        carry = 1 if (self.keys and u.carrying is not None) else 0
        bits = []
        for (r, c) in self.doors:
            door = u.grid.get(c, r)
            bits.append(1 if (door is not None
                              and getattr(door, "is_open", False)) else 0)
        return cell, int(u.agent_dir), self.ctx_index(carry, bits)

    def _build(self) -> None:
        S, A = self.n_states, self.n_actions
        self.next_state = np.zeros((S, A), dtype=np.int64)
        self.reward = np.zeros((S, A), dtype=np.float64)
        self.terminal = np.zeros(S, dtype=bool)
        self.phi = np.zeros((S, A, len(FEATURES)), dtype=np.float64)
        self.phi_state = np.zeros((S, len(FEATURES)), dtype=np.float64)

        goals, lava = set(self.goals), set(self.lava)
        cfg = self.config
        for s in range(S):
            cell, d, ctx = self.decode(s)
            carry, bits = self.ctx_parts(ctx)
            self.phi_state[s] = (cell[1], cell[0], d, carry,
                                 bits[0] if bits else 0)
            if cell in goals or cell in lava:
                self.terminal[s] = True
                self.next_state[s, :] = s
                self.phi[s, :, :] = self.phi_state[s]
                continue
            for ai, action in enumerate(self.action_ids):
                self._restore(cell, d, ctx)
                self.gym_env.step(action)
                cell2, d2, ctx2 = self._read()
                s2 = self.encode(cell2, d2, ctx2)
                self.next_state[s, ai] = s2
                r = cfg.step_cost
                if cell2 in goals:
                    r += cfg.goal_reward
                elif cell2 in lava:
                    r += cfg.lava_reward
                self.reward[s, ai] = r
                c2, b2 = self.ctx_parts(ctx2)
                self.phi[s, ai] = (cell2[1], cell2[0], d2, carry,
                                   bits[0] if bits else 0)
                del c2, b2

        self.reachable = self._reachable()
        self.live = np.repeat((self.reachable & ~self.terminal)[:, None],
                              self.n_actions, axis=1)
        self.gate_cells: Dict[str, Sequence[Tuple[int, int]]] = {}

    def _reachable(self) -> np.ndarray:
        seen = np.zeros(self.n_states, dtype=bool)
        frontier = [int(s) for s in self.start_states()]
        for s in frontier:
            seen[s] = True
        while frontier:
            s = frontier.pop()
            for a in range(self.n_actions):
                s2 = int(self.next_state[s, a])
                if not seen[s2]:
                    seen[s2] = True
                    frontier.append(s2)
        return seen

    # -- the RoomsEnv surface --------------------------------

    def start_states(self, emergency: Optional[int] = None) -> np.ndarray:
        del emergency
        return np.array([self.encode(c, self._start_dir, 0)
                         for c in self._starts], dtype=np.int64)

    def sample_start(self, rng: np.random.Generator) -> int:
        starts = self.start_states()
        return int(starts[rng.integers(len(starts))])

    def transitions_into(self, cells: Sequence[Tuple[int, int]],
                         emergency: Optional[int] = None,
                         collected: Optional[int] = None,
                         direction: Optional[int] = None) -> np.ndarray:
        """``(S, A)`` mask of live transitions arriving in ``cells``.

        ``emergency`` and ``collected`` are accepted under the names the
        two-room study uses so the experiment code is shared: here they mean
        the door state and whether the key is held.
        """
        want = {tuple(c) for c in cells}
        m = np.zeros((self.n_states, self.n_actions), dtype=bool)
        for s in range(self.n_states):
            if self.terminal[s] or not self.reachable[s]:
                continue
            _, d, ctx = self.decode(s)
            carry, bits = self.ctx_parts(ctx)
            if collected is not None and carry != int(collected):
                continue
            if emergency is not None and (bits[0] if bits else 0) != \
                    int(emergency):
                continue
            if direction is not None and d != int(direction):
                continue
            for a in range(self.n_actions):
                if self.cell_of(int(self.next_state[s, a])) in want:
                    m[s, a] = True
        return m

    def neighbourhood(self, cells: Sequence[Tuple[int, int]],
                      radius: int = 1) -> List[Tuple[int, int]]:
        want = {tuple(c) for c in cells}
        out = []
        for cell in self.cells:
            if cell in want:
                continue
            d = min(max(abs(cell[0] - r), abs(cell[1] - c)) for r, c in want)
            if d <= radius:
                out.append(cell)
        return out

    def goal_distance(self) -> np.ndarray:
        INF = float(self.n_states * 10)
        d = np.full(self.n_states, INF, dtype=np.float64)
        frontier = [s for s in range(self.n_states) if self.terminal[s]]
        for s in frontier:
            d[s] = 0.0
        preds: List[List[int]] = [[] for _ in range(self.n_states)]
        for s in range(self.n_states):
            if self.terminal[s]:
                continue
            for a in range(self.n_actions):
                s2 = int(self.next_state[s, a])
                if s2 != s:
                    preds[s2].append(s)
        head = 0
        while head < len(frontier):
            s2 = frontier[head]
            head += 1
            for s in preds[s2]:
                if d[s] > d[s2] + 1:
                    d[s] = d[s2] + 1
                    frontier.append(s)
        return d

    # -- rendering -------------------------------------------

    def set_highlight(self, highlight: bool) -> "MiniGridTabular":
        """Switch the view cone on or off, discarding cached frames.

        Returns self so a caller can write ``env.set_highlight(False)`` in an
        expression; the dynamics are untouched, only what the correction
        mechanism is shown.
        """
        if bool(highlight) != self._highlight:
            self._highlight = bool(highlight)
            self._state_frames = None
            self._frames = None
        return self

    def render_state(self, s: int) -> np.ndarray:
        """MiniGrid's own renderer, for the situation this state describes."""
        cell, d, ctx = self.decode(int(s))
        self._restore(cell, d, ctx)
        frame = self.u.get_frame(highlight=self._highlight,
                                 tile_size=self.config.tile_size)
        return np.asarray(frame, dtype=np.float32) / 255.0

    def state_frames(self) -> np.ndarray:
        if self._state_frames is None:
            first = self.render_state(0)
            out = np.zeros((self.n_states,) + first.shape, dtype=np.float32)
            out[0] = first
            for s in range(1, self.n_states):
                out[s] = self.render_state(s)
            self._state_frames = out
        return self._state_frames

    def render_transition(self, s: int, a: int) -> np.ndarray:
        return self.render_state(int(self.next_state[s, a]))

    def frames(self) -> np.ndarray:
        """``(S, A, H, W, 3)``.

        Materialising this is hundreds of megabytes on a 19x19 layout, which
        is why ``transition_frame_is_arrival_frame`` exists and the image
        patch space gathers from the state encoding instead. Kept for parity
        and for small environments.
        """
        if self._frames is None:
            self._frames = self.state_frames()[self.next_state]
        return self._frames

    # -- description -----------------------------------------

    def describe(self) -> Dict[str, Any]:
        return {
            "env_id": self.config.env_id,
            "seed": self.config.seed,
            "grid": "%dx%d" % (self.n_cols, self.n_rows),
            "free_cells": self.n_cells,
            "states": self.n_states,
            "reachable_states": int(self.reachable.sum()),
            "live_transitions": int(self.live.sum()),
            "actions": list(self.action_names),
            "doors": [list(c) for c in self.doors],
            "keys": [list(c) for c in self.keys],
            "goals": [list(c) for c in self.goals],
            "starts": [list(c) for c in self._starts],
            "start_dir": self._start_dir,
            "context_states_per_cell": self.n_ctx,
            "reward": {"step": self.config.step_cost,
                       "goal": self.config.goal_reward},
            "highlight": self._highlight,
            "gamma": self.config.gamma,
            "layout": list(self.layout),
        }


def doorways(env: MiniGridTabular) -> List[Tuple[int, int]]:
    """Free cells that are the only way between two parts of the map.

    Detected rather than hand-listed: a cell qualifies when exactly two of
    its four neighbours are free and they are opposite one another, which is
    what a one-wide passage through a wall looks like. On FourRooms this
    recovers the four gaps the layout generator cut.
    """
    free = set(env.cells)
    out = []
    for (r, c) in env.cells:
        n = [(r - 1, c) in free, (r + 1, c) in free,
             (r, c - 1) in free, (r, c + 1) in free]
        if sum(n) == 2 and ((n[0] and n[1]) or (n[2] and n[3])):
            out.append((r, c))
    return out
