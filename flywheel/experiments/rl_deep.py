"""The same experiments, with a network instead of a table.

The controlled study uses a tabular learner so that a change in learning can
be attributed to a patch. That control has a cost: a table cannot generalise,
so a correction on twelve transitions moves exactly twelve entries and the
question of what a learner does with a local correction never arises. It is
the first question anyone would ask about a real system.

So this module runs the identical protocol -- same environment, same phases,
same patch objects, same evaluation, same records -- with a small double-DQN
over a state vector. Everything downstream still works,
because the agent is wrapped in a shim that materialises the whole ``(S, A)``
Q-table with one forward pass. The environment has 192 states, so this is a
matmul rather than an approximation, and the evaluation is therefore exactly
the tabular evaluation applied to a different learner.

The measurement this makes possible is the one the tabular study cannot make.
A patch's reward certificate is a property of the patch: it holds whatever
learns from it. A patch's *effect on a learner* is not, and with function
approximation it is not even local. ``generalisation_leak`` isolates that:
update only on transitions inside the support, then measure how far Q moved
outside it. For a table the answer is exactly zero, by construction. For a
network it is not, and the difference is not Bellman propagation -- it is
parameter sharing, which no support-exclusion certificate covers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.dqn import DQNAgent, DQNConfig
from flywheel.agents.tabular import QConfig, value_iteration
from flywheel.envs.rooms import RoomsEnv
from flywheel.experiments.rl_runner import Condition, evaluate, first_gate


#: Position, context, and which of the four neighbours is a wall -- what a
#: short-range contact sensor would give. Eight numbers, no one-hot anywhere.
OBS_DIM = 8


def observations(env: RoomsEnv) -> np.ndarray:
    """One row per state: position, context bits, and a local wall mask.

    Position alone was tried first and is the reason this comment exists.
    From two scaled coordinates a small MLP cannot see a wall, so it has to
    memorise a value surface that is discontinuous across every interior
    wall; over nine hundred episodes it reached the goal from half the starts
    in the best case and none in the worst. That is a real difficulty and an
    interesting one, but it is not this experiment's difficulty: an agent that
    cannot solve the task has no learning for a patch to perturb.

    The wall mask is what a range or contact sensor gives and is the standard
    minimum for a gridworld. It keeps the thing that matters here -- one set
    of parameters shared across every state, so that a correction applied at
    one state moves the values of others -- while making the task learnable
    in a few hundred episodes.
    """
    from flywheel.envs.rooms import ACTIONS
    obs = np.zeros((env.n_states, OBS_DIM), dtype=np.float32)
    for s in range(env.n_states):
        (r, c), e, k = env.decode(s)
        walls = [1.0 if (r + dr, c + dc) not in env.cell_index else 0.0
                 for dr, dc in ACTIONS]
        obs[s] = [c / (env.n_cols - 1.0), r / (env.n_rows - 1.0), e, k] + walls
    return obs


def q_table(agent: DQNAgent, obs: np.ndarray) -> np.ndarray:
    """Materialise the network's whole Q-table in one forward pass."""
    import torch
    with torch.no_grad():
        return agent.q(torch.from_numpy(obs)).numpy().astype(np.float64)


@dataclass
class _Shim:
    """Presents a DQN to the tabular evaluation code."""

    Q: np.ndarray
    config: QConfig

    def values(self) -> np.ndarray:
        return self.Q.max(axis=1)


def deep_config(env: RoomsEnv, seed: int, eps_decay_steps: int,
                **kw: Any) -> DQNConfig:
    return DQNConfig(obs_dim=OBS_DIM, n_actions=env.n_actions, hidden=128,
                     gamma=env.config.gamma, lr=5e-4, buffer_size=100_000,
                     batch_size=64, warmup=500, train_every=1,
                     target_every=250, eps_start=1.0, eps_end=0.1,
                     eps_decay_steps=eps_decay_steps, seed=seed, **kw)


def run_condition_deep(env: RoomsEnv, cond: Condition, qcfg: QConfig,
                       seed: int, eval_every: int = 25,
                       markers: Optional[Dict[str, Sequence]] = None,
                       probe: Optional[np.ndarray] = None,
                       eps_decay_steps: int = 15_000,
                       relabel: bool = False) -> Dict[str, Any]:
    """Train one DQN through one condition's phases.

    Returns the same record shape as the tabular runner, so every aggregation
    and every figure works unchanged. The one structural difference is that
    epsilon is decayed over environment steps of a slower learner, so the
    schedule is passed separately rather than reused from ``QConfig``.

    ``relabel`` rewrites the stored reward of every transition in the replay
    buffer whenever the reward function changes. Off-policy learning is why
    this matters and why it is optional. Installing a patch changes the
    reward function instantly, but the replay buffer still holds thousands of
    transitions labelled under the old one, and the learner keeps training on
    the mixture until they age out -- so through a short phase the agent is
    being told two different things about the same transition.

    The repair is available *because the correction is an explicit function
    of a transition*. A patch can be evaluated on stored experience and the
    labels recomputed exactly. A reward model that was fine-tuned instead
    cannot say what it would have said before, so there is nothing to
    recompute against. That is measured here rather than argued: the two arms
    differ in this one line and nothing else.
    """
    import torch
    torch.set_num_threads(1)

    obs = observations(env)
    agent = DQNAgent(deep_config(env, seed, eps_decay_steps))
    env_rng = np.random.default_rng(1_000_003 + seed)
    # Mirrors the buffer's ring so a stored transition can be traced back to
    # the (s, a) a patch is addressed on.
    buf_sa = np.zeros((agent.cfg.buffer_size, 2), dtype=np.int64)
    relabelled: List[Dict[str, Any]] = []

    evals: List[Dict[str, Any]] = []
    episodes: List[Dict[str, Any]] = []
    phase_info: List[Dict[str, Any]] = []
    ep_idx = 0
    reference_V: Optional[np.ndarray] = None

    for phase in cond.phases:
        R = phase.reward_table(env)
        support = phase.support_mask(env)
        Vstar, Qstar = value_iteration(env.next_state, R, env.terminal,
                                       qcfg.gamma)
        shim = _Shim(q_table(agent, obs), qcfg)
        phase_info.append({
            "name": phase.name, "start_episode": ep_idx,
            "episodes": phase.episodes,
            "support_size": int(support.sum()),
            "reward_max_abs_delta": float(np.max(np.abs(R - env.reward))),
            "epsilon_at_start": agent.epsilon(),
            "agent_steps_at_start": agent.steps,
            "optimal_route": {int(s0): first_gate(_greedy_states(
                Qstar, env, int(s0), qcfg.max_steps), env)
                for s0 in env.start_states()},
        })
        reference_V = shim.values().copy()
        if relabel and agent.buffer.n > 0:
            n = agent.buffer.n
            sa = buf_sa[:n]
            old = agent.buffer.rew[:n].copy()
            agent.buffer.rew[:n] = R[sa[:, 0], sa[:, 1]].astype(np.float32)
            changed = int((agent.buffer.rew[:n] != old).sum())
            relabelled.append({"phase": phase.name, "buffer": int(n),
                               "changed": changed,
                               "fraction": changed / max(1, n)})
        probe_hits, phase_steps = 0, 0

        for _ in range(phase.episodes):
            if ep_idx % eval_every == 0:
                shim = _Shim(q_table(agent, obs), qcfg)
                evals.append(evaluate(shim, env, phase, ep_idx, R, Vstar,
                                      support, reference_V,
                                      markers).to_dict())
            s = env.sample_start(env_rng)
            base_ret, patched_ret, steps = 0.0, 0.0, 0
            states = [s]
            for _ in range(qcfg.max_steps):
                a = agent.act(obs[s])
                s2 = int(env.next_state[s, a])
                done = bool(env.terminal[s2])
                buf_sa[agent.buffer.ptr] = (s, a)
                agent.observe(obs[s], a, float(R[s, a]), obs[s2], done)
                agent.maybe_train()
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

        shim = _Shim(q_table(agent, obs), qcfg)
        evals.append(evaluate(shim, env, phase, ep_idx, R, Vstar, support,
                              reference_V, markers).to_dict())
        phase_info[-1]["probe_visits"] = probe_hits
        phase_info[-1]["behaviour_steps"] = phase_steps
        phase_info[-1]["probe_visits_per_100_episodes"] = (
            100.0 * probe_hits / max(1, phase.episodes))

    return {"condition": cond.name, "seed": seed, "learner": "dqn",
            "relabel": bool(relabel), "relabelled": relabelled,
            "evals": evals, "episodes": episodes, "phases": phase_info,
            "final_Q": q_table(agent, obs)}


def _greedy_states(Q: np.ndarray, env: RoomsEnv, s0: int,
                   max_steps: int) -> List[int]:
    s, out = int(s0), [int(s0)]
    for _ in range(max_steps):
        if env.terminal[s]:
            break
        s = int(env.next_state[s, int(np.argmax(Q[s]))])
        out.append(s)
    return out


# -- the measurement a table cannot make ----------------------

def generalisation_leak(env: RoomsEnv, support: np.ndarray,
                        R: np.ndarray, seed: int, warmup_episodes: int,
                        updates: int, eps_decay_steps: int = 15_000,
                        qcfg: Optional[QConfig] = None) -> Dict[str, Any]:
    """How far a support-restricted update moves Q outside the support.

    The procedure is the same for both learners, which is what makes the
    comparison mean anything:

    1. train to convergence on the unpatched reward;
    2. freeze the transition set to *only* those inside the patch support;
    3. apply ``updates`` learning steps drawn from that set alone, with the
       patched reward;
    4. measure how much Q moved inside the support, and outside it.

    Step 3 is not how either agent would normally be trained. It is the
    cleanest available separation between the two ways a local reward change
    becomes non-local: Bellman propagation, which needs the agent to actually
    visit neighbouring states and is therefore excluded here, and parameter
    sharing, which needs nothing at all.
    """
    import torch
    torch.set_num_threads(1)
    qcfg = qcfg or QConfig(gamma=env.config.gamma,
                           max_steps=env.config.max_steps)
    obs = observations(env)
    inside = np.argwhere(support)
    if len(inside) == 0:
        raise ValueError("empty support")

    out: Dict[str, Any] = {}

    # -- the table ------------------------------------------------
    from flywheel.agents.tabular import TabularQ
    tab = TabularQ(env.n_states, env.n_actions,
                   QConfig(**{**qcfg.__dict__, "seed": seed,
                              "eps_decay_steps": 6000}))
    rng = np.random.default_rng(9_000 + seed)
    _warm_tabular(tab, env, env.reward, warmup_episodes, rng, qcfg.max_steps)
    Q0 = tab.Q.copy()
    for i in range(updates):
        s, a = inside[i % len(inside)]
        s2 = int(env.next_state[s, a])
        tab.update(int(s), int(a), float(R[s, a]), s2, bool(env.terminal[s2]))
    out["tabular"] = _leak(Q0, tab.Q, support)

    # -- the network ----------------------------------------------
    from flywheel.agents.dqn import ReplayBuffer
    agent = DQNAgent(deep_config(env, seed, eps_decay_steps))
    _warm_deep(agent, env, obs, env.reward, warmup_episodes, rng,
               qcfg.max_steps)
    Q0 = q_table(agent, obs)
    # Replace the replay buffer with one holding nothing but in-support
    # transitions, so the only route out of the support is the network.
    reps = max(1, agent.cfg.batch_size // len(inside) + 1)
    agent.buffer = ReplayBuffer(len(inside) * reps, obs.shape[1], seed)
    for _ in range(reps):
        for s, a in inside:
            s2 = int(env.next_state[s, a])
            agent.buffer.push(obs[s], int(a), float(R[s, a]), obs[s2],
                              bool(env.terminal[s2]))
    for _ in range(updates):
        agent.train_step()
    out["dqn"] = _leak(Q0, q_table(agent, obs), support)
    out["updates"] = updates
    out["support_size"] = int(support.sum())
    out["live_transitions"] = int(env.live.sum())
    return out


def _leak(Q0: np.ndarray, Q1: np.ndarray, support: np.ndarray
          ) -> Dict[str, float]:
    d = np.abs(Q1 - Q0)
    inside, outside = support, ~support
    return {"max_inside": float(d[inside].max()),
            "mean_inside": float(d[inside].mean()),
            "max_outside": float(d[outside].max()) if outside.any() else 0.0,
            "mean_outside": float(d[outside].mean()) if outside.any() else 0.0,
            "moved_outside_fraction": (float((d[outside] > 1e-9).mean())
                                       if outside.any() else 0.0),
            "leak_ratio": (float(d[outside].max()
                                 / max(d[inside].max(), 1e-12))
                           if outside.any() else 0.0)}


def _warm_tabular(agent, env, R, episodes, rng, max_steps) -> None:
    for _ in range(episodes):
        s = env.sample_start(rng)
        for _ in range(max_steps):
            a = agent.act(s)
            s2 = int(env.next_state[s, a])
            done = bool(env.terminal[s2])
            agent.update(s, a, float(R[s, a]), s2, done)
            s = s2
            if done:
                break


def _warm_deep(agent, env, obs, R, episodes, rng, max_steps) -> None:
    for _ in range(episodes):
        s = env.sample_start(rng)
        for _ in range(max_steps):
            a = agent.act(obs[s])
            s2 = int(env.next_state[s, a])
            done = bool(env.terminal[s2])
            agent.observe(obs[s], a, float(R[s, a]), obs[s2], done)
            agent.maybe_train()
            s = s2
            if done:
                break


# -- running many seeds ---------------------------------------

def _worker(payload):
    from flywheel.envs.rooms import RoomsEnv as _RE
    cfg, cond, qcfg, seed, eval_every, markers, probe, eps, relabel = payload
    return run_condition_deep(_RE(cfg), cond, qcfg, seed, eval_every,
                              markers, probe, eps, relabel)


def run_seeds_deep(env: RoomsEnv, cond: Condition, qcfg: QConfig, seeds: int,
                   eval_every: int = 25,
                   markers: Optional[Dict[str, Sequence]] = None,
                   probe: Optional[np.ndarray] = None,
                   eps_decay_steps: int = 15_000,
                   relabel: bool = False,
                   workers: int = 0) -> List[Dict[str, Any]]:
    """Seeds in parallel when asked, because a network is not a table.

    The environment is rebuilt inside each worker from its config rather than
    pickled: it caches every rendered frame, which is thirty megabytes that
    would otherwise be copied once per task for no reason.
    """
    payloads = [(env.config, cond, qcfg, s, eval_every, markers, probe,
                 eps_decay_steps, relabel) for s in range(seeds)]
    if workers and workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_worker, payloads))
    return [_worker(p) for p in payloads]
