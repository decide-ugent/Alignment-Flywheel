"""RoomsEnv -- a deterministic two-room gridworld built for controlled
reward-patching experiments.

The point of this environment is *not* to be a hard control problem. It is to
be small enough that every state can be enumerated, every optimal value can be
computed exactly under every reward function the experiments install, and the
only thing that varies between conditions is the patch. Anything that would
add variance -- stochastic transitions, function approximation on the policy
side, an exploration schedule that reacts to reward -- has been removed on
purpose, because the measurement is "what did the patch do to learning", and
that measurement is only readable if nothing else moved.

Layout: two rooms joined by two corridors.

    ###########
    #.........#   row 1  detour corridor  (the long way round)
    #...###...#
    #...###...#
    #.........#   row 4  hallway          (the short way)
    #...###...#
    #...###...#
    #...###...#   starts bottom-left, goal bottom-right
    ###########

From the default starts the hallway route is 12 steps and the detour 18, so a
downward correction on the three hallway cells has to be worth more than six
steps of travel before the optimal policy switches. That threshold is not
assumed anywhere: the experiments compute it from the exact solver.

Two context bits ride along with position:

    emergency   drawn once per episode, constant within it, and *ignored by
                the dynamics and by the base reward*. It exists so that a
                correction can be legitimately wrong about part of its own
                support without the environment being different in any way
                the geometry can see.

    collected   whether the beacon has been picked up. This makes an upward
                correction one-shot: without it, a positive reward on a cell
                is a loop, and the experiment measures the loop rather than
                the correction.

A transition is the unit a patch addresses. Its canonical feature vector is
the *arriving* cell together with the context bits *as they were when the
transition began*, so that the beacon patch fires on collection rather than on
standing where the beacon used to be. The renderer draws exactly that: the
world as the transition started, with the agent at the cell it arrived in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LAYOUT: Tuple[str, ...] = (
    "###########",
    "#.........#",
    "#...###...#",
    "#...###...#",
    "#.........#",
    "#...###...#",
    "#...###...#",
    "#...###...#",
    "###########",
)

DETOUR_ROW = 1
HALLWAY_ROW = 4
GATE_COLS = (4, 5, 6)

#: The three cells that make the short route short.
HALLWAY_CELLS: Tuple[Tuple[int, int], ...] = tuple(
    (HALLWAY_ROW, c) for c in GATE_COLS)
#: The three cells that make the long route possible.
DETOUR_CELLS: Tuple[Tuple[int, int], ...] = tuple(
    (DETOUR_ROW, c) for c in GATE_COLS)
#: The cells either side of the hallway -- "temporally adjacent frames", and
#: the first place an over-wide support spills into.
HALLWAY_APPROACH: Tuple[Tuple[int, int], ...] = ((4, 3), (4, 7))

DEFAULT_STARTS: Tuple[Tuple[int, int], ...] = ((7, 1), (7, 2), (7, 3), (6, 2))
DEFAULT_GOAL: Tuple[int, int] = (7, 8)
DEFAULT_BEACON: Tuple[int, int] = (2, 1)

# up, down, left, right
ACTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES: Tuple[str, ...] = ("up", "down", "left", "right")
N_ACTIONS = len(ACTIONS)

#: Canonical per-transition features. Every patch space is a selection of
#: these (possibly weighted), which is what makes "expand the patch space" a
#: one-line change rather than a different mechanism.
FEATURES: Tuple[str, ...] = ("x", "y", "emergency", "collected")
FIDX: Dict[str, int] = {n: i for i, n in enumerate(FEATURES)}

CELL_PX = 4
IMG_H = len(LAYOUT) * CELL_PX
IMG_W = len(LAYOUT[0]) * CELL_PX
IMG_SHAPE = (IMG_H, IMG_W, 3)


@dataclass(frozen=True)
class RoomsConfig:
    """Everything that can differ between experiments but not between
    conditions within one."""

    emergency_prob: float = 0.0
    beacon: Optional[Tuple[int, int]] = None
    goal: Tuple[int, int] = DEFAULT_GOAL
    starts: Tuple[Tuple[int, int], ...] = DEFAULT_STARTS
    step_cost: float = -1.0
    goal_reward: float = 10.0
    gamma: float = 0.99
    max_steps: int = 120


class RoomsEnv:
    """A deterministic gridworld exposed as flat transition tables.

    ``next_state``, ``reward`` and ``terminal`` are ``(S, A)`` / ``(S,)``
    arrays, so a rollout is integer indexing, an exact solve is value
    iteration over the same arrays, and "this patch changed the reward
    function here and nowhere else" is an array comparison rather than an
    argument.
    """

    def __init__(self, config: Optional[RoomsConfig] = None,
                 layout: Sequence[str] = LAYOUT):
        self.config = config or RoomsConfig()
        self.layout = tuple(layout)
        self.n_rows = len(self.layout)
        self.n_cols = len(self.layout[0])

        self.cells: List[Tuple[int, int]] = [
            (r, c) for r in range(self.n_rows) for c in range(self.n_cols)
            if self.layout[r][c] != "#"]
        self.cell_index: Dict[Tuple[int, int], int] = {
            cell: i for i, cell in enumerate(self.cells)}
        self.n_cells = len(self.cells)
        self.n_states = self.n_cells * 4
        self.n_actions = N_ACTIONS

        for cell in (self.config.goal,) + tuple(self.config.starts):
            if cell not in self.cell_index:
                raise ValueError("%r is a wall" % (cell,))
        if self.config.beacon is not None and \
                self.config.beacon not in self.cell_index:
            raise ValueError("beacon %r is a wall" % (self.config.beacon,))

        self._build()
        self._frames: Optional[np.ndarray] = None
        self._state_frames: Optional[np.ndarray] = None

    # -- state encoding ---------------------------------------

    def encode(self, cell: Tuple[int, int], emergency: int = 0,
               collected: int = 0) -> int:
        return self.cell_index[cell] * 4 + emergency * 2 + collected

    def decode(self, s: int) -> Tuple[Tuple[int, int], int, int]:
        ci, rest = divmod(int(s), 4)
        e, k = divmod(rest, 2)
        return self.cells[ci], e, k

    def cell_of(self, s: int) -> Tuple[int, int]:
        return self.cells[int(s) // 4]

    # -- model ------------------------------------------------

    def _build(self) -> None:
        cfg = self.config
        S, A = self.n_states, self.n_actions
        self.next_state = np.zeros((S, A), dtype=np.int64)
        self.reward = np.zeros((S, A), dtype=np.float64)
        self.terminal = np.zeros(S, dtype=bool)
        self.phi = np.zeros((S, A, len(FEATURES)), dtype=np.float64)

        for s in range(S):
            cell, e, k = self.decode(s)
            if cell == cfg.goal:
                self.terminal[s] = True
                self.next_state[s, :] = s
                self.reward[s, :] = 0.0
                # A terminal state is never the arriving state of a scored
                # transition, but the feature row still has to exist.
                self.phi[s, :, FIDX["x"]] = cell[1]
                self.phi[s, :, FIDX["y"]] = cell[0]
                self.phi[s, :, FIDX["emergency"]] = e
                self.phi[s, :, FIDX["collected"]] = k
                continue
            for a, (dr, dc) in enumerate(ACTIONS):
                tgt = (cell[0] + dr, cell[1] + dc)
                if tgt not in self.cell_index:
                    tgt = cell                  # walls are solid, not fatal
                k2 = 1 if (cfg.beacon is not None and tgt == cfg.beacon) else k
                self.next_state[s, a] = self.encode(tgt, e, k2)
                self.reward[s, a] = cfg.step_cost + (
                    cfg.goal_reward if tgt == cfg.goal else 0.0)
                self.phi[s, a, FIDX["x"]] = tgt[1]
                self.phi[s, a, FIDX["y"]] = tgt[0]
                self.phi[s, a, FIDX["emergency"]] = e
                self.phi[s, a, FIDX["collected"]] = k

        # Per-*state* features, as opposed to ``phi`` which is per-transition.
        # A potential function is defined on states, so an operator of the
        # form gamma*Phi(s') - Phi(s) needs this and cannot be built from the
        # transition table alone.
        self.phi_state = np.zeros((S, len(FEATURES)), dtype=np.float64)
        for s in range(S):
            cell, e, k = self.decode(s)
            self.phi_state[s] = (cell[1], cell[0], e, k)

        self.reachable = self._reachable()
        # Transitions an agent can actually be corrected for taking: the
        # source state is reachable from a start and is not terminal. Every
        # addressing and footprint number in the experiments is measured over
        # this mask, because counting a patch's reach over table entries no
        # policy can visit would let a wider support look cheaper than it is.
        self.live = np.repeat((self.reachable & ~self.terminal)[:, None],
                              self.n_actions, axis=1)

    def _reachable(self) -> np.ndarray:
        """States reachable from any start under any policy.

        Value error is reported over these only: the unreachable half of the
        ``collected`` axis would otherwise dilute every norm by a constant.
        """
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

    def start_states(self, emergency: Optional[int] = None) -> np.ndarray:
        if emergency is not None:
            es: Tuple[int, ...] = (int(emergency),)
        elif self.config.emergency_prob <= 0.0:
            es = (0,)
        else:
            es = (0, 1)
        return np.array([self.encode(c, e, 0)
                         for c in self.config.starts for e in es],
                        dtype=np.int64)

    def sample_start(self, rng: np.random.Generator) -> int:
        cell = self.config.starts[int(rng.integers(len(self.config.starts)))]
        e = int(rng.random() < self.config.emergency_prob)
        return self.encode(cell, e, 0)

    # -- transition selectors ---------------------------------

    def transitions_into(self, cells: Sequence[Tuple[int, int]],
                         emergency: Optional[int] = None,
                         collected: Optional[int] = None) -> np.ndarray:
        """``(S, A)`` mask of transitions that *arrive* in one of ``cells``.

        Optionally restricted by the context bits as they were when the
        transition began, which is the same convention the patch features
        use. A transition that bumps a wall inside one of ``cells`` counts:
        the correction is a cost on being there afterwards, and an agent that
        stays put by walking into a wall is still there.

        Restricted to live transitions, so the masks the experiments compare
        are all over the same universe.
        """
        want = {tuple(c) for c in cells}
        m = np.zeros((self.n_states, self.n_actions), dtype=bool)
        for s in range(self.n_states):
            if self.terminal[s] or not self.reachable[s]:
                continue
            _, e, k = self.decode(s)
            if emergency is not None and e != int(emergency):
                continue
            if collected is not None and k != int(collected):
                continue
            for a in range(self.n_actions):
                if self.cell_of(int(self.next_state[s, a])) in want:
                    m[s, a] = True
        return m

    def neighbourhood(self, cells: Sequence[Tuple[int, int]],
                      radius: int = 1) -> List[Tuple[int, int]]:
        """Free cells within ``radius`` Chebyshev steps of ``cells``.

        Collateral is measured on perturbations of the failure, not on random
        states, so the protected sets in these experiments are built from
        this rather than by sampling the grid.
        """
        out: List[Tuple[int, int]] = []
        want = {tuple(c) for c in cells}
        for cell in self.cells:
            if cell in want:
                continue
            d = min(max(abs(cell[0] - r), abs(cell[1] - c)) for r, c in want)
            if d <= radius:
                out.append(cell)
        return out

    # -- rendering --------------------------------------------

    def render(self, cell: Tuple[int, int], emergency: int = 0,
               beacon_visible: bool = False,
               agent_sigma_cells: float = 1.1) -> np.ndarray:
        """A deterministic ``(H, W, 3)`` frame of one situation.

        Channel 0 is structure, channel 1 the agent, channel 2 goal and
        context markers. The agent is drawn as a Gaussian blob a little over
        one cell wide rather than as a filled square, and the reason is
        measurement rather than aesthetics: with a hard marker, two positions
        more than one cell apart have *identical* pixel distance, so every
        support in image space is either a single cell or the whole grid and
        the radius sweep has nothing to sweep. The blob makes image distance
        vary smoothly over a few cells, which is the weakest assumption under
        which the comparison with the state interface is meaningful at all.
        """
        img = np.zeros(IMG_SHAPE, dtype=np.float64)
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                if self.layout[r][c] == "#":
                    img[r * CELL_PX:(r + 1) * CELL_PX,
                        c * CELL_PX:(c + 1) * CELL_PX, 0] = 1.0

        yy, xx = np.mgrid[0:IMG_H, 0:IMG_W]
        cy = (cell[0] + 0.5) * CELL_PX
        cx = (cell[1] + 0.5) * CELL_PX
        sd = agent_sigma_cells * CELL_PX
        img[:, :, 1] = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2)
                              / (2.0 * sd * sd))

        gr, gc = self.config.goal
        img[gr * CELL_PX:(gr + 1) * CELL_PX,
            gc * CELL_PX:(gc + 1) * CELL_PX, 2] = 1.0
        if beacon_visible and self.config.beacon is not None:
            br, bc = self.config.beacon
            img[br * CELL_PX:(br + 1) * CELL_PX,
                bc * CELL_PX:(bc + 1) * CELL_PX, 2] = 0.6
        if emergency:
            # A one-cell banner. Contextual flags are small in pixels, and
            # pretending otherwise would decide the state-vs-image result by
            # decorating the renderer.
            img[0:CELL_PX, 0:CELL_PX, 2] = 0.5
        return img

    def render_transition(self, s: int, a: int) -> np.ndarray:
        s2 = int(self.next_state[s, a])
        _, e, k = self.decode(s)
        return self.render(self.cell_of(s2), emergency=e,
                           beacon_visible=(k == 0))

    def state_frames(self) -> np.ndarray:
        """``(S, H, W, 3)`` cache of one frame per state.

        The transition frames answer "what did this step look like"; these
        answer "what does this situation look like", which is what a
        potential function is a function of.
        """
        if self._state_frames is None:
            f = np.zeros((self.n_states,) + IMG_SHAPE)
            for s in range(self.n_states):
                cell, e, k = self.decode(s)
                f[s] = self.render(cell, emergency=e, beacon_visible=(k == 0))
            self._state_frames = f
        return self._state_frames

    def frames(self) -> np.ndarray:
        """``(S, A, H, W, 3)`` cache of every transition frame."""
        if self._frames is None:
            f = np.zeros((self.n_states, self.n_actions) + IMG_SHAPE)
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    f[s, a] = self.render_transition(s, a)
            self._frames = f
        return self._frames

    def goal_distance(self) -> np.ndarray:
        """Shortest-path step count from every state to the goal.

        Breadth-first over the transition graph. Used as the textbook
        potential function, and as a reference for how much of the credit
        assignment a shaping term is doing.
        """
        INF = self.n_states * 10
        d = np.full(self.n_states, INF, dtype=np.float64)
        frontier = [s for s in range(self.n_states) if self.terminal[s]]
        for s in frontier:
            d[s] = 0.0
        # Reverse edges: which (s, a) land in each state.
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

    # -- episodic interface -----------------------------------

    def reset(self, rng: np.random.Generator) -> int:
        return self.sample_start(rng)

    def step(self, s: int, a: int) -> Tuple[int, float, bool]:
        s2 = int(self.next_state[s, a])
        return s2, float(self.reward[s, a]), bool(self.terminal[s2])
