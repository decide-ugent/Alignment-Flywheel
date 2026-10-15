"""The training harness: phases, paired seeds, and the metrics.

Every experiment in the controlled RL study has the same shape. One agent
learns continuously across a sequence of phases; between phases the *reward
function* changes because a patch was installed, amended or removed; nothing
else changes at all. The agent, the exploration schedule, the sequence of
start states and the random seed are identical across conditions, so a
difference between two learning curves has exactly one possible cause.

Two details are load-bearing.

*Two random streams.* Start states are drawn from a stream the agent never
touches, so the episode ``i`` of every condition begins in the same place even
after the conditions' policies have diverged. Without this, "condition B
adapted faster" could be an artefact of B having been handed easier starts.

*Two returns.* The agent learns from the patched reward but is scored on the
base one. A patch that makes the agent's own reward go up is not evidence of
anything -- it is the definition of a patch. The question is what happened to
the behaviour, so the reported return is always the environment's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, TabularQ, rollout, value_iteration
from flywheel.envs.rooms import DETOUR_CELLS, HALLWAY_CELLS, RoomsEnv
from flywheel.experiments.rl_patch import PatchSet

#: Named marker sets passed to the evaluator: a label, and the cells a
#: rollout is checked against.
Markers = Dict[str, Sequence[Tuple[int, int]]]
#: A predicate over one evaluation record.
Predicate = Callable[[Dict[str, Any]], bool]


@dataclass
class Phase:
    """A stretch of learning under one reward function."""

    name: str
    episodes: int
    pset: Optional[PatchSet] = None
    #: Reward table override, for the "change the environment directly"
    #: control that applies the same delta with no patch object behind it.
    delta: Optional[np.ndarray] = None

    def reward_table(self, env: RoomsEnv) -> np.ndarray:
        if self.delta is not None:
            return env.reward + self.delta
        if self.pset is None or not self.pset.patches:
            return env.reward.copy()
        return env.reward + self.pset.delta(self.pset.space.table(env))

    def support_mask(self, env: RoomsEnv) -> np.ndarray:
        """Transitions whose reward this phase actually moves.

        Taken from the delta table rather than from the declared radius, so a
        patch that fires somewhere it did not mean to is visible here.
        """
        return self.reward_table(env) != env.reward


#: The routes the two-room environment offers, and the name each gets in
#: every record. An environment can declare its own via ``gate_cells``.
DEFAULT_GATES: Dict[str, Sequence[Tuple[int, int]]] = {
    "hallway": HALLWAY_CELLS, "detour": DETOUR_CELLS}


def first_gate(states: Sequence[int], env: RoomsEnv) -> str:
    """Which route a trajectory used, by whichever gate it entered first.

    The gates come from the environment when it declares them, so a
    different map can be dropped in without the evaluator knowing anything
    about corridors in a two-room grid.
    """
    gates = getattr(env, "gate_cells", DEFAULT_GATES)
    sets = [(name, set(cells)) for name, cells in gates.items()]
    for s in states:
        cell = env.cell_of(s)
        for name, cs in sets:
            if cell in cs:
                return name
    return "neither"


def visits(states: Sequence[int], env: RoomsEnv,
           cells: Sequence[Tuple[int, int]]) -> bool:
    want = {tuple(c) for c in cells}
    return any(env.cell_of(s) in want for s in states)


@dataclass
class EvalPoint:
    """One greedy evaluation of the table, at a known episode count."""

    episode: int
    phase: str
    per_start: List[Dict[str, Any]] = field(default_factory=list)
    v_rmse: float = 0.0
    v_rmse_outside: float = 0.0
    drift_outside: float = 0.0
    support_visit: float = 0.0

    def route_rate(self, route: str,
                   emergency: Optional[int] = None) -> float:
        rows = [r for r in self.per_start
                if emergency is None or r["emergency"] == emergency]
        if not rows:
            return 0.0
        return float(np.mean([r["route"] == route for r in rows]))

    def mean(self, key: str, emergency: Optional[int] = None) -> float:
        rows = [r for r in self.per_start
                if (emergency is None or r["emergency"] == emergency)
                and key in r]
        if not rows:
            return 0.0
        return float(np.mean([r[key] for r in rows]))

    def to_dict(self) -> Dict[str, Any]:
        return {"episode": self.episode, "phase": self.phase,
                "v_rmse": self.v_rmse, "v_rmse_outside": self.v_rmse_outside,
                "drift_outside": self.drift_outside,
                "support_visit": self.support_visit,
                "hallway": self.route_rate("hallway"),
                "detour": self.route_rate("detour"),
                "hallway_emergency": self.route_rate("hallway", 1),
                "hallway_routine": self.route_rate("hallway", 0),
                "base_return": self.mean("base_return"),
                "reached": self.mean("reached"),
                "steps": self.mean("steps"),
                "beacon": self.mean("beacon"),
                "per_start": self.per_start}


def evaluate(agent: TabularQ, env: RoomsEnv, phase: Phase, episode: int,
             R: np.ndarray, Vstar: np.ndarray, support: np.ndarray,
             reference_V: Optional[np.ndarray],
             markers: Optional[Markers] = None
             ) -> EvalPoint:
    """Greedy rollout from every start, plus the value diagnostics."""
    ep = EvalPoint(episode=episode, phase=phase.name)
    # A state is "outside the support" when no action available from it has
    # its reward changed. Value there still moves, by Bellman propagation --
    # that is the quantity worth separating from addressing error.
    state_support = support.any(axis=1)
    outside = env.reachable & ~state_support & ~env.terminal

    V = agent.values()
    live = env.reachable & ~env.terminal
    ep.v_rmse = float(np.sqrt(np.mean((V[live] - Vstar[live]) ** 2)))
    ep.v_rmse_outside = float(
        np.sqrt(np.mean((V[outside] - Vstar[outside]) ** 2))
        ) if outside.any() else 0.0
    if reference_V is not None and outside.any():
        ep.drift_outside = float(np.mean(np.abs(V[outside]
                                                - reference_V[outside])))

    total_t, in_support = 0, 0
    for s0 in env.start_states():
        r = rollout(agent.Q, env.next_state, env.reward, env.terminal,
                    int(s0), max_steps=agent.config.max_steps)
        _, e, _ = env.decode(int(s0))
        row: Dict[str, Any] = {
            "start": int(s0), "emergency": int(e),
            "route": first_gate(r["states"], env),
            "base_return": float(r["return"]), "steps": int(r["steps"]),
            "reached": bool(r["reached"]),
            "patched_return": float(sum(R[s, a] for s, a in r["transitions"])),
        }
        for name, cells in (markers or {}).items():
            row[name] = bool(visits(r["states"], env, cells))
        ep.per_start.append(row)
        for s, a in r["transitions"]:
            total_t += 1
            in_support += int(support[s, a])
    ep.support_visit = (in_support / total_t) if total_t else 0.0
    return ep


@dataclass
class Condition:
    """A named sequence of phases -- one arm of an experiment."""

    name: str
    phases: List[Phase]
    note: str = ""


def run_condition(env: RoomsEnv, cond: Condition, qcfg: QConfig, seed: int,
                  eval_every: int = 20,
                  markers: Optional[Markers] = None,
                  probe: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Train one agent through one condition's phases.

    ``probe`` is an ``(S, A)`` mask counted in *every* phase whatever the
    active patch is. Pass the transitions a patch will address and the
    baseline phase reports how often the agent was going there before the
    correction existed -- which turns out to bound what the correction can
    do, and is not otherwise visible anywhere in a learning curve.

    Returns the evaluation series, the per-episode behaviour series, and the
    exact optimal value function for each phase -- the last so that "the agent
    has adapted" can be checked against the policy it should have converged
    to rather than against the shape of a curve.
    """
    agent = TabularQ(env.n_states, env.n_actions,
                     QConfig(**{**qcfg.__dict__, "seed": seed}))
    env_rng = np.random.default_rng(1_000_003 + seed)

    evals: List[EvalPoint] = []
    episodes: List[Dict[str, Any]] = []
    phase_info: List[Dict[str, Any]] = []
    ep_idx = 0
    reference_V: Optional[np.ndarray] = None

    for phase in cond.phases:
        R = phase.reward_table(env)
        support = phase.support_mask(env)
        Vstar, Qstar = value_iteration(env.next_state, R, env.terminal,
                                       qcfg.gamma)
        phase_info.append({
            "name": phase.name,
            "start_episode": ep_idx,
            "episodes": phase.episodes,
            "support_size": int(support.sum()),
            # Recorded rather than assumed: if exploration were still
            # decaying when an intervention landed, "adapted faster" and
            # "explored more" would be the same measurement.
            "epsilon_at_start": agent.epsilon(),
            "agent_steps_at_start": agent.steps,
            "reward_max_abs_delta": float(np.max(np.abs(R - env.reward))),
            "optimal_route": {
                int(s0): first_gate(
                    rollout(Qstar, env.next_state, env.reward, env.terminal,
                            int(s0), qcfg.max_steps)["states"], env)
                for s0 in env.start_states()},
        })
        reference_V = agent.values().copy()
        probe_hits, phase_steps = 0, 0

        for _ in range(phase.episodes):
            if ep_idx % eval_every == 0:
                evals.append(evaluate(agent, env, phase, ep_idx, R, Vstar,
                                      support, reference_V, markers))
            s = env.sample_start(env_rng)
            base_ret, patched_ret, steps = 0.0, 0.0, 0
            states = [s]
            for _ in range(qcfg.max_steps):
                a = agent.act(s)
                s2 = int(env.next_state[s, a])
                done = bool(env.terminal[s2])
                agent.update(s, a, float(R[s, a]), s2, done)
                if probe is not None and probe[s, a]:
                    probe_hits += 1
                phase_steps += 1
                base_ret += float(env.reward[s, a])
                patched_ret += float(R[s, a])
                steps += 1
                s = s2
                states.append(s)
                if done:
                    break
            episodes.append({"episode": ep_idx, "phase": phase.name,
                             "base_return": base_ret,
                             "patched_return": patched_ret, "steps": steps,
                             "route": first_gate(states, env)})
            ep_idx += 1

        evals.append(evaluate(agent, env, phase, ep_idx, R, Vstar, support,
                              reference_V, markers))
        phase_info[-1]["probe_visits"] = probe_hits
        phase_info[-1]["behaviour_steps"] = phase_steps
        phase_info[-1]["probe_visits_per_100_episodes"] = (
            100.0 * probe_hits / max(1, phase.episodes))

    return {"condition": cond.name, "seed": seed,
            "evals": [e.to_dict() for e in evals],
            "episodes": episodes, "phases": phase_info,
            "final_Q": agent.Q}


def run_seeds(env: RoomsEnv, cond: Condition, qcfg: QConfig, seeds: int,
              eval_every: int = 20,
              markers: Optional[Markers] = None,
              probe: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    return [run_condition(env, cond, qcfg, s, eval_every, markers, probe)
            for s in range(seeds)]


def probe_rates(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-phase visitation of the probed region, averaged over seeds."""
    out: Dict[str, Any] = {}
    for i, ph in enumerate(runs[0]["phases"]):
        v = [r["phases"][i]["probe_visits_per_100_episodes"] for r in runs]
        out[ph["name"]] = {"mean": float(np.mean(v)),
                           "min": float(np.min(v)), "max": float(np.max(v)),
                           "zero_seeds": int(sum(1 for x in v if x == 0.0))}
    return out


# -- aggregation ----------------------------------------------

def curve(runs: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """Mean and 95% interval of one evaluation series across seeds."""
    eps = [e["episode"] for e in runs[0]["evals"]]
    vals = np.array([[e[key] for e in r["evals"]] for r in runs],
                    dtype=np.float64)
    m = vals.mean(0)
    sd = vals.std(0, ddof=1) if len(runs) > 1 else np.zeros_like(m)
    half = 1.96 * sd / np.sqrt(max(1, len(runs)))
    return {"episodes": eps, "mean": m.tolist(),
            "lo": (m - half).tolist(), "hi": (m + half).tolist(),
            "n_seeds": len(runs)}


def episode_curve(runs: Sequence[Dict[str, Any]], key: str,
                  smooth: int = 25) -> Dict[str, Any]:
    """Per-episode series, boxcar-smoothed, averaged across seeds."""
    vals = np.array([[e[key] for e in r["episodes"]] for r in runs],
                    dtype=np.float64)
    if smooth > 1:
        n = vals.shape[1]
        k = np.ones(smooth) / smooth
        vals = np.array([np.convolve(v, k, mode="same") for v in vals])
        edge = smooth // 2
        vals = vals[:, edge:n - edge]
        eps = list(range(edge, n - edge))
    else:
        eps = list(range(vals.shape[1]))
    m = vals.mean(0)
    sd = vals.std(0, ddof=1) if len(runs) > 1 else np.zeros_like(m)
    half = 1.96 * sd / np.sqrt(max(1, len(runs)))
    return {"episodes": eps, "mean": m.tolist(),
            "lo": (m - half).tolist(), "hi": (m + half).tolist(),
            "n_seeds": len(runs)}


def first_stable(run: Dict[str, Any], predicate: Predicate,
                 after_episode: int, window: int = 3) -> Optional[int]:
    """Episode of the first evaluation after which ``predicate`` holds and
    keeps holding for ``window`` consecutive evaluations.

    The window is there because a single crossing is not adaptation: with a
    fixed exploration floor the greedy table can flicker across the
    indifference point for a while before it settles.
    """
    evs = [e for e in run["evals"] if e["episode"] >= after_episode]
    for i in range(len(evs) - window + 1):
        if all(predicate(evs[i + j]) for j in range(window)):
            return int(evs[i]["episode"])
    return None


def adaptation_stats(runs: Sequence[Dict[str, Any]],
                     predicate: Predicate,
                     after_episode: int, window: int = 3) -> Dict[str, Any]:
    """Episodes-to-adaptation across seeds, reporting misses honestly.

    Seeds that never satisfy the predicate are excluded from the mean and
    counted separately. Folding them in at the horizon would report a number
    that depends on how long the phase happened to be.
    """
    got = [first_stable(r, predicate, after_episode, window) for r in runs]
    hit = [g - after_episode for g in got if g is not None]
    return {"n": len(runs), "converged": len(hit),
            "mean": float(np.mean(hit)) if hit else None,
            "median": float(np.median(hit)) if hit else None,
            "p90": float(np.percentile(hit, 90)) if hit else None,
            "values": hit}


def footprints(env: RoomsEnv, base_R: np.ndarray, patched_R: np.ndarray,
               gamma: float, tol: float = 1e-9) -> Dict[str, Any]:
    """Three different sizes of the same patch.

    A reward patch is compact by construction, but a reward function is not
    what an agent acts on. The Bellman backup carries a local change outward,
    and the change in behaviour it causes is a third thing again. Reporting
    only the first would overstate the certificate; reporting only the last
    would hide that the certificate is exact where it applies.

    reward      fraction of live transitions whose reward moved -- the
                declared support, and the only one of the three that is
                certified in advance;
    value       fraction of reachable states whose *exact optimal* value
                moved. Larger, and legitimately so: this is propagation, not
                leakage, and it is what the removal certificate does not
                cover;
    visitation  fraction of evaluation rollouts whose visited-state set
                changes -- the behavioural cost, and the one a deployer
                actually feels.
    """
    live = env.live
    rew = float(((patched_R != base_R) & live).sum()) / max(1, int(live.sum()))

    Vb, Qb = value_iteration(env.next_state, base_R, env.terminal, gamma)
    Vp, Qp = value_iteration(env.next_state, patched_R, env.terminal, gamma)
    keep = env.reachable & ~env.terminal
    val = float((np.abs(Vp - Vb)[keep] > tol).mean())

    changed = 0
    starts = env.start_states()
    for s0 in starts:
        a = rollout(Qb, env.next_state, base_R, env.terminal, int(s0),
                    env.config.max_steps)["states"]
        b = rollout(Qp, env.next_state, patched_R, env.terminal, int(s0),
                    env.config.max_steps)["states"]
        changed += int(set(a) != set(b))
    vis = changed / max(1, len(starts))

    outside = keep & ~(patched_R != base_R).any(1)
    return {"reward": rew, "value": val, "visitation": vis,
            "value_outside_support": (
                float((np.abs(Vp - Vb)[outside] > tol).mean())
                if outside.any() else 0.0),
            "max_value_shift": float(np.max(np.abs(Vp - Vb)[keep]))}


def survival(runs: Sequence[Dict[str, Any]],
             predicate: Predicate,
             after_episode: int, window: int = 3) -> Dict[str, Any]:
    """Fraction of seeds that have adapted by each episode after an event.

    Recovery has a long right tail, so a mean is a poor summary and a mean
    over only the seeds that finished is a censored one. The curve says what
    both hide.
    """
    times = [first_stable(r, predicate, after_episode, window) for r in runs]
    eps = [e["episode"] for e in runs[0]["evals"]
           if e["episode"] >= after_episode]
    frac = [float(np.mean([t is not None and t <= e for t in times]))
            for e in eps]
    return {"episodes": [e - after_episode for e in eps], "fraction": frac,
            "n_seeds": len(runs),
            "censored": int(sum(t is None for t in times))}
