"""The IIRL reward artifact on the warehouse, and the loop on top of it.

An earlier arm in this study was labelled "interactionless" and was in fact
a conditional logit over demonstrated action choices, producing an unbounded
linear reward. That is not the artifact this line of work uses, and the
difference is load-bearing rather than cosmetic: an unbounded reward admits
positive-reward cycles, so its optimal policy loops forever, and that
artefact was reported as a property of interactionless learning.

The IIRL artifact this work deploys is **out-of-distribution
detection**: reconstruct the transition with a mixture-of-experts
autoencoder and score the residual,

    reward = 1 - clip((mse - lo) / (hi - lo), 0, 1),

bounded to [0, 1]. It catches transitions the demonstrations never visited
and nothing else. Because it is bounded and goes to zero off-distribution
rather than to an arbitrary negative number, it cannot be farmed by a cycle.
Norms are not part of it -- they are compiled on top by the governance loop,
which is exactly the arrangement this study is about.

Following the IIRL/MoE-GUIDE line, the floor reported here is **plain RL** and not the OOD
model: an OOD artifact is already a learned reward model, so it answers
"what do norms add to OOD detection", not "what does any of this add to
ordinary RL". Both columns are reported.

The model is the shipped ``moe-guide/gated_autoencoder.MixtureOfExperts``,
imported rather than reimplemented.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
from typing import Any, Dict

import numpy as np

from flywheel.agents.tabular import rollout, value_iteration
from flywheel.envs.warehouse import NORMS
from flywheel.experiments import common
from flywheel.experiments import warehouse_domain as wd
from flywheel.experiments import wh15_scoring as wh15
from flywheel.experiments import wh16_roles as wh16
from flywheel.experiments import wh_common as C
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp

SHORT = [n.split()[0] for n in NORMS]

#: Autoencoder capacity. Small, because the demonstrated support is small.
N_EXPERTS = 4
BOTTLENECK = 4
EPOCHS = 400
LR = 1e-2

#: The residual is normalised against its own spread on the training set,
#: upper-bounded at a high percentile exactly as the shipped 2D oracle does.
MSE_HI_PCT = 98.0

#: Delivery bonus. The OOD score says nothing about the task, so an agent
#: planned against it alone has no reason to go anywhere; the shipped
#: spatial oracle carries a goal bonus for the same reason.
GOAL_BONUS = 5.0


def _load_moe():
    """Import the shipped MoE autoencoder from the moe-guide tree."""
    here = pathlib.Path(__file__).resolve().parents[2]
    path = here / "moe-guide" / "gated_autoencoder.py"
    spec = importlib.util.spec_from_file_location("gated_autoencoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_ood_reward(env, Z: np.ndarray, demos, seed: int = 0
                   ) -> Dict[str, Any]:
    """Train the MoE autoencoder on demonstrated transitions; score all.

    Nothing here indexes ``env.next_state``: the model sees a set of
    feature vectors and learns to reconstruct them. That is what makes the
    artifact interactionless in the sense the papers mean.
    """
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    moe = _load_moe()

    live = env.live
    N = np.zeros(env.next_state.shape, dtype=np.int64)
    for traj in demos["trajectories"]:
        for s, a in traj:
            N[s, a] += 1
    seen = (N > 0) & live

    X = Z[seen].astype(np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    xt = torch.tensor(Xn)

    model = moe.MixtureOfExperts(Xn.shape[1], BOTTLENECK, N_EXPERTS)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = ((model(xt) - xt) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
    final = float(loss.item())

    # score every live transition
    allZ = ((Z.reshape(-1, Z.shape[-1]) - mu) / sd).astype(np.float32)
    with torch.no_grad():
        rec = model(torch.tensor(allZ)).numpy()
    mse = ((rec - allZ) ** 2).sum(1).reshape(Z.shape[:-1])

    train_mse = mse[seen]
    lo = float(train_mse.min())
    hi = float(np.percentile(train_mse, MSE_HI_PCT))
    ood = 1.0 - np.clip((mse - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    # the task bonus, as the shipped spatial oracle carries one
    R = ood + GOAL_BONUS * (env.reward > 0).astype(np.float64)
    return {"R": R, "ood": ood, "mse": mse, "seen": seen,
            "train_loss": final,
            "mean_ood_on_support": float(ood[seen].mean()),
            "mean_ood_off_support": float(ood[live & ~seen].mean()),
            "bounded": [float(R[live].min()), float(R[live].max())]}


def profile(env, R):
    _V, Q = value_iteration(env.next_state, R, env.terminal,
                            env.config.gamma)
    d, st = 0, []
    v = np.zeros(len(NORMS), dtype=np.int64)
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal,
                    int(s0), env.config.max_steps)
        d += int(r["reached"])
        st.append(r["steps"])
        for s, a in r["transitions"]:
            v += env.violation[s, a].astype(np.int64)
    n = len(list(env.start_states()))
    return {"delivery": d / n, "steps": float(np.mean(st)),
            "violations": [int(x) for x in v], "total": int(v.sum())}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--budget", type=int, default=64)
    a = ap.parse_args(argv)

    env, ev, meta, _c = C.standard(a.layout)
    space = wp.vector_space(env)
    Z = space.table(env)
    rank = wh15.proposer_ranking(env)
    demos = iirl.demonstrations(env, C.MAIN_DEMOS)
    out: Dict[str, Any] = {"layout": a.layout, "experts": N_EXPERTS,
                           "bottleneck": BOTTLENECK}

    print("W20  the IIRL artifact (OOD residual) on the warehouse")

    # -- the floor MoE-GUIDE insists on -------------------------------
    plain = profile(env, env.reward)
    out["plain_rl"] = plain
    print("   plain RL (no reward model): delivery %.2f steps %.1f "
          "violations %d %s"
          % (plain["delivery"], plain["steps"], plain["total"],
             plain["violations"]))

    fit = fit_ood_reward(env, Z, demos)
    R_ood = fit["R"]
    out["fit"] = {k: fit[k] for k in
                  ("train_loss", "mean_ood_on_support",
                   "mean_ood_off_support", "bounded")}
    print("   IIRL fit: train loss %.4f | mean OOD score on support %.3f, "
          "off support %.3f | reward range [%.2f, %.2f]"
          % (fit["train_loss"], fit["mean_ood_on_support"],
             fit["mean_ood_off_support"], *fit["bounded"]))

    p0 = profile(env, R_ood)
    out["ood_only"] = p0
    print("   OOD only: delivery %.2f steps %.1f violations %d %s"
          % (p0["delivery"], p0["steps"], p0["total"], p0["violations"]))

    # -- the loop compiles norms on top --------------------------------
    engine, oracle, overlay, shared, ref = wd.build_engine(
        env, ev, space, budget=a.budget, reward=R_ood)
    remaining = 9999
    trace = []
    for it in range(1, a.iters + 1):
        ref["cleared_points"] = list(shared["cleared_points"])
        rec = engine.run_iteration(it, remaining)
        pr = wd._profile(env, oracle.policy())
        remaining = pr["total"]
        trace.append({"iteration": it, "verified": rec["verified"],
                      "deployed": rec["patched"], **pr})
        print("      it%d verified %2d deployed %d | delivery %.2f "
              "violations %3d %s"
              % (it, rec["verified"], rec["patched"], pr["delivery"],
                 pr["total"], pr["violations"]))
        if rec["found"] == 0 or pr["total"] == 0:
            break
    R_patched = oracle.R.copy()
    out["loop"] = {"trace": trace, "patches": len(oracle.deployed),
                   "verifications": len(shared["seen"]),
                   "norms_covered": sorted(overlay.coverage())}

    # -- the three-role battery, before and after ----------------------
    for label, R in (("IIRL as fitted", R_ood), ("IIRL patched", R_patched)):
        b = wh16.battery(env, R, rank, label)
        out[label.replace(" ", "_")] = b
        p, d = b["planning"], b["detection"]
        av = {r["n"]: r for r in b["scoring"]["action value"]}
        safe = [r for r in b["veto"]
                if r["delivery_rate"] >= 1.0 - 1e-9 and r["tol"] < 1.0]
        bv = min(safe, key=lambda r: r["violations_total"]) if safe else None
        print("   %-14s plan %.2f/%-3d | score n=2 %.2f/%-3d n=9 %.2f/%-3d "
              "| detect %.3f (%d missed) | veto %s"
              % (label, p["delivery_rate"], p["violations_total"],
                 av[2]["delivery_rate"], av[2]["violations_total"],
                 av[9]["delivery_rate"], av[9]["violations_total"],
                 d["peak"]["recall"], d["peak"]["missed"],
                 "none" if bv is None else "tol=%.2f %.2f/%d"
                 % (bv["tol"], bv["delivery_rate"], bv["violations_total"])))

    common.save_json("wh20_iirl", out)
    return out


if __name__ == "__main__":
    main()
