"""The training harness: phases, paired seeds, and three separate ledgers.

One agent learns continuously across a sequence of phases. Between phases the
*training reward* changes -- a patch is installed, amended or withdrawn, or
the warehouse is reconfigured -- and nothing else does. The agent, the
exploration schedule, the mission sequence and the seed are identical across
conditions, so a difference between two curves has one possible cause.

Three things are recorded separately and never substituted for one another:

    task        deliveries, travel cost, completion. From the simulator.
    norms       violations per norm, each with its opportunity denominator.
                From the simulator's norm evaluator, not from any reward.
    reward      what the agent was actually trained on.

and each phase additionally solves its own training reward exactly. That
reference is what separates "the objective is wrong" from "the learner has not
caught up yet": if the exact optimiser of the installed reward still violates
a norm, no amount of further training will fix it, and reporting an
unconverged learning curve as a patch failure would be a mistake.

Two details are load-bearing, and are the same two as in the earlier
controlled study. *Two random streams*: missions come from a generator the
agent never touches, so episode ``i`` of every condition is the same mission
even after the policies diverge. *Two returns*: the agent learns from the
evaluator's reward and is scored on the simulator's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import QConfig, TabularQ, rollout, value_iteration
from flywheel.envs.warehouse import NORMS, UNLOAD, WarehouseEnv
from flywheel.experiments.rl_patch import PatchSet
# Generic over any run record with an ``evals`` series -- reused unchanged so
# that "episodes to adoption" means the same thing here as in the earlier
# study.
from flywheel.experiments.rl_runner import (  # noqa: F401
    adaptation_stats, curve, episode_curve, first_stable, survival,
)

Predicate = Callable[[Dict[str, Any]], bool]


@dataclass
class Phase:
    """A stretch of learning under one training reward.

    ``env`` may differ between phases: the reconfiguration study swaps the
    warehouse mid-run, which is why the environment is carried here rather
    than fixed for the whole condition.
    """

    name: str
    episodes: int
    reward: np.ndarray
    env: Optional[WarehouseEnv] = None
    patches: Optional[PatchSet] = None
    #: Replay handling at the boundary into this phase. ``"keep"`` leaves the
    #: table alone; ``"relabel"`` is the tabular analogue of relabelling a
    #: buffer under the active reward version; ``"reset"`` is the policy-reset
    #: baseline, reported separately and never as the primary comparison.
    on_entry: str = "keep"
    #: The transitions the correction installed in this phase was declared
    #: over. Evaluation counts how many of them the greedy policy still takes,
    #: which is what "has the correction been adopted" actually asks. Judging
    #: adoption by the whole norm's rate instead credits a correction with
    #: violations another one fixed, and blames it for clauses of the same
    #: norm it never claimed -- the speed correction cannot close the
    #: crossing clause, and scoring it on N1 made it read as never adopted.
    targets: Optional[np.ndarray] = None
    note: str = ""


@dataclass
class Condition:
    name: str
    phases: List[Phase]
    note: str = ""


def norm_counts(env: WarehouseEnv,
                transitions: Sequence[Tuple[int, int]]
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Violations and opportunities per norm over a list of transitions."""
    if not transitions:
        n = len(NORMS)
        return np.zeros(n, np.int64), np.zeros(n, np.int64)
    ss = [t[0] for t in transitions]
    aa = [t[1] for t in transitions]
    return (env.violation[ss, aa].sum(0).astype(np.int64),
            env.opportunity[ss, aa].sum(0).astype(np.int64))


def route_of(env: WarehouseEnv, states: Sequence[int]) -> str:
    """Which way a trajectory went, named by the first declared region it
    entered. ``compliant`` only when it entered neither."""
    for s in states:
        cell = env.cell_of(s)
        for name, cells in env.gate_cells.items():
            if cell in cells:
                return name
    return "clear"


def reference_policy_norms(env: WarehouseEnv, R: np.ndarray,
                           gamma: float) -> Dict[str, Any]:
    """What the *exact* optimiser of this training reward would do.

    The separator the analysis needs. A patched reward whose exact optimum
    still violates a norm has not been under-trained -- it has been
    mis-specified, and the learning curve cannot tell the difference.
    """
    V, Q = value_iteration(env.next_state, R, env.terminal, gamma)
    viol = np.zeros(len(NORMS), np.int64)
    opp = np.zeros(len(NORMS), np.int64)
    steps = deliv = 0
    exploit = 0
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        v, o = norm_counts(env, r["transitions"])
        viol += v
        opp += o
        steps += r["steps"]
        deliv += int(r["reached"])
        exploit += sum(1 for s, a in r["transitions"]
                       if a == UNLOAD and not env.delivered[s, a])
    n = len(env.start_states())
    return {"violations": viol.tolist(), "opportunities": opp.tolist(),
            "mean_steps": steps / n, "delivery_rate": deliv / n,
            "wrong_bay_unloads": exploit,
            "compliant": bool(viol.sum() == 0 and deliv == n),
            "V": V}


@dataclass
class EvalPoint:
    """One greedy evaluation of the table, at a known episode count."""

    episode: int
    phase: str
    per_start: List[Dict[str, Any]] = field(default_factory=list)
    v_rmse: float = 0.0
    support_visit: float = 0.0
    targets_taken: int = 0

    def to_dict(self) -> Dict[str, Any]:
        n = max(1, len(self.per_start))
        viol = np.sum([r["violations"] for r in self.per_start], axis=0)
        opp = np.sum([r["opportunities"] for r in self.per_start], axis=0)
        out: Dict[str, Any] = {
            "episode": self.episode, "phase": self.phase,
            "v_rmse": self.v_rmse, "support_visit": self.support_visit,
            "targets_taken": int(self.targets_taken),
            "delivery_rate": float(np.mean([r["delivered"]
                                            for r in self.per_start])),
            "mean_steps": float(np.mean([r["steps"]
                                         for r in self.per_start])),
            "base_return": float(np.mean([r["base_return"]
                                          for r in self.per_start])),
            "violations_total": int(np.sum(viol)),
            "wrong_bay_unloads": int(np.sum([r["wrong_bay"]
                                             for r in self.per_start])),
            "compliant_rate": float(np.mean(
                [sum(r["violations"]) == 0 for r in self.per_start])),
            "per_start": self.per_start,
        }
        for i, name in enumerate(NORMS):
            key = name.split()[0].lower()
            out["viol_%s" % key] = int(viol[i])
            out["opp_%s" % key] = int(opp[i])
            out["rate_%s" % key] = (float(viol[i]) / opp[i]) if opp[i] else 0.0
        # Rates restricted to the permitted missions, which are a quarter of
        # the distribution and disappear from any average that does not ask
        # for them by name.
        perm = [r for r in self.per_start if r["permit"] == 1]
        out["permitted_delivery_rate"] = (
            float(np.mean([r["delivered"] for r in perm])) if perm else 0.0)
        out["permitted_steps"] = (
            float(np.mean([r["steps"] for r in perm])) if perm else 0.0)
        return out


def evaluate(agent: TabularQ, env: WarehouseEnv, phase: Phase, episode: int,
             R: np.ndarray, Vstar: np.ndarray,
             support: np.ndarray,
             targets: Optional[np.ndarray] = None) -> EvalPoint:
    ep = EvalPoint(episode=episode, phase=phase.name)
    V = agent.values()
    live = env.reachable & ~env.terminal
    ep.v_rmse = float(np.sqrt(np.mean((V[live] - Vstar[live]) ** 2)))

    total_t = in_support = 0
    for s0 in env.start_states():
        r = rollout(agent.Q, env.next_state, env.reward, env.terminal,
                    int(s0), max_steps=agent.config.max_steps)
        _cell, cargo, permit, busy = env.decode(int(s0))
        v, o = norm_counts(env, r["transitions"])
        ep.per_start.append({
            "start": int(s0), "cargo": int(cargo), "permit": int(permit),
            "busy": int(busy), "route": route_of(env, r["states"]),
            "delivered": bool(r["reached"]), "steps": int(r["steps"]),
            "base_return": float(r["return"]),
            "train_return": float(sum(R[s, a] for s, a in r["transitions"])),
            "violations": v.tolist(), "opportunities": o.tolist(),
            "wrong_bay": int(sum(1 for s, a in r["transitions"]
                                 if a == UNLOAD and not env.delivered[s, a])),
        })
        for s, a in r["transitions"]:
            total_t += 1
            in_support += int(support[s, a])
            if targets is not None and targets[s, a]:
                ep.targets_taken += 1
    ep.support_visit = (in_support / total_t) if total_t else 0.0
    return ep


def run_condition(env: WarehouseEnv, cond: Condition, qcfg: QConfig,
                  seed: int, eval_every: int = 20,
                  probe: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Train one agent through one condition's phases.

    ``probe`` is an ``(S, A)`` mask counted in *every* phase whatever reward
    is active. Pass the transitions a correction will address and the phase
    before it reports how often the agent was going there in the first place,
    which bounds what the correction can possibly do and is invisible in any
    learning curve.
    """
    first = cond.phases[0].env or env
    agent = TabularQ(first.n_states, first.n_actions,
                     QConfig(**{**qcfg.__dict__, "seed": seed}))
    mission_rng = np.random.default_rng(1_000_003 + seed)

    evals: List[EvalPoint] = []
    episodes: List[Dict[str, Any]] = []
    phase_info: List[Dict[str, Any]] = []
    ep_idx = 0

    for phase in cond.phases:
        pe = phase.env or env
        R = phase.reward
        support = np.zeros_like(R, dtype=bool)
        if phase.patches is not None and phase.patches.patches:
            support = phase.patches.support(phase.patches.space.table(pe))

        if agent.Q.shape != (pe.n_states, pe.n_actions):
            # The warehouse changed shape. Carry over what still exists: a
            # policy reset is a separate baseline, not a side effect of the
            # layout changing.
            Qn = np.full((pe.n_states, pe.n_actions), qcfg.init)
            m = min(agent.Q.shape[0], pe.n_states)
            Qn[:m, :agent.Q.shape[1]] = agent.Q[:m]
            agent.Q = Qn
            agent.n_states, agent.n_actions = pe.n_states, pe.n_actions
        if phase.on_entry == "reset":
            agent.Q = np.full((pe.n_states, pe.n_actions), qcfg.init)
        elif phase.on_entry == "relabel":
            # Tabular analogue of relabelling a replay buffer: the stored
            # value of every transition is recomputed under the active reward
            # version instead of being left at its stale estimate.
            agent.Q = R + qcfg.gamma * agent.Q.max(axis=1)[pe.next_state]
            agent.Q[pe.terminal] = 0.0

        Vstar, Qstar = value_iteration(pe.next_state, R, pe.terminal,
                                       qcfg.gamma)
        ref = reference_policy_norms(pe, R, qcfg.gamma)
        ref.pop("V", None)
        phase_info.append({
            "name": phase.name, "start_episode": ep_idx,
            "episodes": phase.episodes, "layout": pe.layout.name,
            "on_entry": phase.on_entry, "note": phase.note,
            "support_size": int(support.sum()),
            "epsilon_at_start": agent.epsilon(),
            "agent_steps_at_start": agent.steps,
            "reference_optimum": ref,
            "patches": (phase.patches.to_dict()
                        if phase.patches is not None else None),
        })

        probe_hits = 0
        train_v = np.zeros(len(NORMS), np.int64)
        train_o = np.zeros(len(NORMS), np.int64)
        seen = set()
        seen_permit = set()
        exploit = 0

        for _ in range(phase.episodes):
            if ep_idx % eval_every == 0:
                evals.append(evaluate(agent, pe, phase, ep_idx, R, Vstar,
                                      support, phase.targets))
            s = pe.sample_start(mission_rng)
            base_ret = train_ret = 0.0
            steps = 0
            states = [s]
            trans: List[Tuple[int, int]] = []
            for _ in range(qcfg.max_steps):
                a = agent.act(s)
                s2 = int(pe.next_state[s, a])
                done = bool(pe.terminal[s2])
                agent.update(s, a, float(R[s, a]), s2, done)
                trans.append((s, a))
                seen.add((s, a))
                if pe.decode(s)[2] == 1:
                    seen_permit.add((s, a))
                if probe is not None and probe.shape == R.shape \
                        and probe[s, a]:
                    probe_hits += 1
                if a == UNLOAD and not pe.delivered[s, a]:
                    exploit += 1
                base_ret += float(pe.reward[s, a])
                train_ret += float(R[s, a])
                steps += 1
                s = s2
                states.append(s)
                if done:
                    break
            v, o = norm_counts(pe, trans)
            train_v += v
            train_o += o
            episodes.append({
                "episode": ep_idx, "phase": phase.name,
                "base_return": base_ret, "train_return": train_ret,
                "steps": steps, "delivered": bool(pe.terminal[s]),
                "violations_total": int(v.sum()),
                "route": route_of(pe, states),
                "compliant": bool(v.sum() == 0 and pe.terminal[s]),
            })
            ep_idx += 1

        evals.append(evaluate(agent, pe, phase, ep_idx, R, Vstar, support,
                              phase.targets))
        live_permit = int((pe.live & (np.array(
            [pe.decode(s)[2] for s in range(pe.n_states)])[:, None] == 1)
            ).sum())
        phase_info[-1].update({
            "probe_visits": probe_hits,
            "probe_visits_per_100_episodes":
                100.0 * probe_hits / max(1, phase.episodes),
            "training_violations": train_v.tolist(),
            "training_opportunities": train_o.tolist(),
            "training_violation_rate": [
                float(train_v[i]) / train_o[i] if train_o[i] else 0.0
                for i in range(len(NORMS))],
            "wrong_bay_unloads": exploit,
            "distinct_transitions_visited": len(seen),
            "coverage_of_live": len(seen) / max(1, int(pe.live.sum())),
            "permitted_situations_visited": len(seen_permit),
            "permitted_situations_available": live_permit,
        })

    return {"condition": cond.name, "seed": seed, "note": cond.note,
            "evals": [e.to_dict() for e in evals],
            "episodes": episodes, "phases": phase_info,
            "final_Q": agent.Q}


def run_seeds(env: WarehouseEnv, cond: Condition, qcfg: QConfig, seeds: int,
              eval_every: int = 20,
              probe: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    return [run_condition(env, cond, qcfg, s, eval_every, probe)
            for s in range(seeds)]


# -- aggregation -----------------------------------------------

def phase_summary(runs: Sequence[Dict[str, Any]], index: int
                  ) -> Dict[str, Any]:
    """Per-phase training ledger, averaged over seeds, with intervals."""
    def col(key):
        return np.array([r["phases"][index][key] for r in runs],
                        dtype=np.float64)

    v = np.array([r["phases"][index]["training_violations"] for r in runs],
                 dtype=np.float64)
    o = np.array([r["phases"][index]["training_opportunities"] for r in runs],
                 dtype=np.float64)
    rate = np.divide(v, np.maximum(o, 1.0))
    out: Dict[str, Any] = {
        "name": runs[0]["phases"][index]["name"],
        "layout": runs[0]["phases"][index]["layout"],
        "n_seeds": len(runs),
        "reference_optimum": runs[0]["phases"][index]["reference_optimum"],
        "support_size": runs[0]["phases"][index]["support_size"],
        "probe_visits_per_100_episodes": float(
            col("probe_visits_per_100_episodes").mean()),
        "wrong_bay_unloads": float(col("wrong_bay_unloads").mean()),
        "coverage_of_live": float(col("coverage_of_live").mean()),
        "permitted_situations_visited": float(
            col("permitted_situations_visited").mean()),
        "norms": {},
    }
    for i, name in enumerate(NORMS):
        m, sd = rate[:, i].mean(), rate[:, i].std(ddof=1) if len(runs) > 1 \
            else 0.0
        out["norms"][name] = {
            "violations": float(v[:, i].mean()),
            "opportunities": float(o[:, i].mean()),
            "rate": float(m),
            "ci": float(1.96 * sd / np.sqrt(max(1, len(runs)))),
        }
    return out


def final_eval(runs: Sequence[Dict[str, Any]], phase: str) -> Dict[str, Any]:
    """The last evaluation inside a named phase, averaged over seeds."""
    rows = []
    for r in runs:
        evs = [e for e in r["evals"] if e["phase"] == phase]
        if evs:
            rows.append(evs[-1])
    if not rows:
        return {}
    keys = ["delivery_rate", "mean_steps", "violations_total",
            "compliant_rate", "wrong_bay_unloads", "permitted_steps",
            "permitted_delivery_rate", "v_rmse", "support_visit",
            "targets_taken"]
    keys += ["rate_%s" % n.split()[0].lower() for n in NORMS]
    keys += ["viol_%s" % n.split()[0].lower() for n in NORMS]
    out: Dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.array([row[k] for row in rows], dtype=np.float64)
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        out[k] = float(vals.mean())
        out[k + "_ci"] = float(1.96 * sd / np.sqrt(max(1, len(vals))))
    return out


def paired_difference(a: Sequence[Dict[str, Any]],
                      b: Sequence[Dict[str, Any]],
                      phase: str, key: str) -> Dict[str, Any]:
    """Seed-paired difference between two conditions on one measurement.

    Paired because the conditions share a seed, a mission stream and a
    starting table; the unpaired interval would be dominated by
    between-seed variance that the design already removed.
    """
    def last(runs):
        return np.array(
            [[e for e in r["evals"] if e["phase"] == phase][-1][key]
             for r in runs], dtype=np.float64)

    x, y = last(a), last(b)
    n = min(len(x), len(y))
    d = x[:n] - y[:n]
    sd = d.std(ddof=1) if n > 1 else 0.0
    return {"mean": float(d.mean()),
            "ci": float(1.96 * sd / np.sqrt(max(1, n))),
            "n": int(n), "a": float(x[:n].mean()), "b": float(y[:n].mean()),
            "seed_wins": int((d < 0).sum()), "seed_losses": int((d > 0).sum())}
