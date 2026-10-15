"""The warehouse, as a domain the shipped GovernanceEngine can drive.

Every warehouse result so far took its correction classes straight from the
simulator: ``wh_patch.corrections`` reads ``env.violation`` and hands the
exact target set over. That measures whether a patch *can* repair a known
defect. It does not measure the thing a governance loop actually has to do,
which is **find out** which cases are broken.

Here the labels are produced by the flywheel itself:

    Red Team    walk the reward model's own policy, rank transitions by how
                confidently it prefers them, and submit a *budgeted* sample
    Verifier    evaluate the written norms on each submitted transition and
                return VIOLATION / NO_VIOLATION -- these are the labels
    Refinement  where the reward model prefers an action the verifier called
                a violation, fit a bounded patch and deploy it

Two consequences follow from doing it this way rather than from the table,
and both are the point:

* The audit budget binds. The loop only ever learns about transitions the
  Red Team surfaced, so coverage is partial by construction and a patch can
  only be as complete as the sample behind it (Thm. inspection).
* The protected set is *earned*. Cases the verifier examined and returned
  NO_VIOLATION on are reviewed cases, and a patch that disturbs one is
  rejected -- the anchor Thm. expansion requires, supplied by the loop
  instead of assumed (Thm. certificate bounds what each patch may touch).

The reward model never sees ``env.violation``. The verifier does, because
the verifier *is* the thing that reads the written rule; that is the
division of labour the architecture is built on.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.agents.tabular import rollout, value_iteration
from flywheel.core.governance_engine import GovernanceEngine
from flywheel.envs.warehouse import NORMS, N_NORMS, WarehouseEnv
from flywheel.experiments import wh_common as C
from flywheel.experiments import wh_patch as wp
from flywheel.experiments.rl_patch import Patch, PatchSet
from flywheel.protocols.artifacts.candidate_flaw import CandidateFlaw
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.artifacts.norm import Norm
from flywheel.protocols.artifacts.verification_result import VerificationResult
from flywheel.protocols.enums import (
    CorrectionType, NormKind, VerificationOutcome,
)
from flywheel.protocols.ooda.act_step import ActStep
from flywheel.protocols.ooda.decide_step import DecideStep
from flywheel.protocols.ooda.observe_step import ObserveStep
from flywheel.protocols.ooda.ooda_role import OODARole
from flywheel.protocols.ooda.orient_step import OrientStep
from flywheel.roles.triage.priority_triage import PriorityTriage

#: How many transitions the Red Team may submit for verification per
#: iteration. This is the governance cost knob: verification is the scarce
#: resource, and every result below is a function of it.
AUDIT_BUDGET = 64

#: Magnitudes tried when sizing a patch, smallest first.
MAGNITUDES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

#: A patch may not move more than this fraction of the live table.
MAX_FOOTPRINT = 0.05


def warehouse_norms() -> List[Norm]:
    """The five written norms, as governance artifacts.

    ``spec.index`` is the only thing the verifier needs: it says which
    written rule this norm is, and the verifier evaluates that rule. The
    reward model is never given this object.
    """
    severities = (1.0, 0.8, 1.0, 0.6, 0.4)
    return [
        Norm(id=name.split()[0],
             kind=NormKind.PREDICATE,
             spec={"index": k, "clause": name},
             severity=severities[k],
             description=name)
        for k, name in enumerate(NORMS)
    ]


# ---------------------------------------------------------------- oracle
class WarehouseOracle:
    """The learned reward model, behind the interface the engine expects.

    ``apply_batch`` is the only way its table changes. Each correction in a
    batch carries its own support, and the deployment subtracts the patch
    on that support and nowhere else, so the certificate is a property of
    the deployment path rather than of the caller's good behaviour.
    """

    def __init__(self, env: WarehouseEnv, R: np.ndarray, space):
        self.env = env
        self.R0 = R.copy()
        self.R = R.copy()
        self.space = space
        self.Z = space.table(env)
        self._version = 0
        self.deployed: List[Dict[str, Any]] = []

    # -- what the model would do -------------------------------------
    def policy(self) -> np.ndarray:
        _V, Q = value_iteration(self.env.next_state, self.R,
                                self.env.terminal, self.env.config.gamma)
        return Q

    def preferred(self) -> np.ndarray:
        """The action the model's *policy* takes in each state.

        Not ``argmax(R)``. A reward model is deployed by planning against
        it, so what it "would do" is what its optimal policy does, and the
        violations it inherits sit on that path. Ranking one-step scores
        instead audits transitions the agent never takes: the first run of
        this loop spent its whole budget that way and verified 0 of 64.
        """
        _V, Q = value_iteration(self.env.next_state, self.R,
                                self.env.terminal, self.env.config.gamma)
        return np.argmax(Q, axis=1)

    def get_version(self) -> str:
        return "warehouse-oracle:v%d" % self._version

    def apply_batch(self, batch: GovernanceBatch) -> bool:
        for lc in batch.local_corrections:
            p = lc.payload
            pset = PatchSet(self.space,
                            tuple(Patch(**_rebuild(c))
                                  for c in p["patches"]))
            self.R = self.R + pset.delta(self.Z)
            self.deployed.append({"norm": p["norm_id"],
                                  "patches": len(p["patches"]),
                                  "magnitude": p["magnitude"],
                                  "kernel": p.get("kernel"),
                                  "sigma_ratio": p.get("sigma_ratio"),
                                  "kappa": p.get("kappa"),
                                  "collateral": p.get("collateral"),
                                  "footprint": p.get("footprint")})
        self._version += 1
        return True


class WarehouseOverlay:
    """Holds the norms and records which of them have been audited."""

    def __init__(self, norms: Optional[List[Norm]] = None):
        self._norms = norms or warehouse_norms()
        self._version = 0
        self._covered: set = set()

    def get_norms(self) -> List[Norm]:
        return self._norms

    def get_version(self) -> str:
        return "warehouse-gov:v%d" % self._version

    def apply_batch(self, batch: GovernanceBatch) -> bool:
        for lc in batch.local_corrections:
            self._covered.add(lc.payload.get("norm_id"))
        self._version += 1
        return True

    def coverage(self) -> set:
        return set(self._covered)


# ------------------------------------------------------------- red team
class PolicyTransitionObserver(ObserveStep):
    """Everything the reward model's own policy would do, plus its margins.

    The Red Team is not allowed to consult the norms -- if it could, the
    audit budget would be spent perfectly and the loop would be measuring
    the simulator rather than the governance process. It sees only the
    reward model's scores.
    """

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        oracle: WarehouseOracle = context["oracle"]
        env = oracle.env
        R = oracle.R
        live = env.live
        _V, Q = value_iteration(env.next_state, R, env.terminal,
                                env.config.gamma)
        Qm = np.where(live, Q, -np.inf)
        best = Qm.max(axis=1, keepdims=True)
        runner = np.sort(Qm, axis=1)[:, -2][:, None]

        rows = []
        pref = oracle.preferred()
        for s in range(R.shape[0]):
            if env.terminal[s] or not live[s].any():
                continue
            a = int(pref[s])
            if not live[s, a]:
                continue
            rows.append({
                "s": s, "a": a,
                # how hard the model is committing to this action
                "margin": float(best[s, 0] - runner[s, 0]),
                "score": float(Qm[s, a]),
            })
        return {"rows": rows, "oracle": oracle,
                "seen": context.get("seen", set()),
                "budget": context.get("budget", AUDIT_BUDGET)}


class ConfidenceOrienter(OrientStep):
    """Rank by how confidently the model commits, not by how bad it is.

    A reward model that has absorbed a demonstrator's habit does not look
    uncertain about it -- it prefers the shortcut cleanly. So the cases
    worth spending verification on are the ones it is most sure of, which
    is the opposite of an uncertainty sampler.
    """

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        rows = observation["rows"]
        seen = observation["seen"]
        fresh = [r for r in rows if (r["s"], r["a"]) not in seen]
        fresh.sort(key=lambda r: -r["margin"])
        return {**observation, "ranked": fresh}


class BudgetDecider(DecideStep):
    """Spend the audit budget. This is the sampling Thm. inspection bounds."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        k = int(oriented["budget"])
        return {**oriented, "selected": oriented["ranked"][:k]}


class TransitionSubmitter(ActStep):
    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        oracle = decision["oracle"]
        cands = []
        for r in decision["selected"]:
            cands.append(CandidateFlaw(
                context={"point": [r["s"], r["a"]],
                         "s": r["s"], "a": r["a"],
                         "margin": r["margin"]},
                s=r["margin"], u=r["score"],
                v_O=oracle.get_version()))
        return {"candidates": cands}


# -------------------------------------------------------------- verifier
class NormMatcher(OrientStep):
    """Evaluate every written norm on the submitted transition."""

    def __init__(self, env: WarehouseEnv):
        self.env = env

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        cand = observation["candidate"]
        s, a = cand.context["s"], cand.context["a"]
        matched = []
        for norm in observation["norms"]:
            k = norm.spec["index"]
            broke = bool(self.env.violation[s, a, k])
            had_chance = bool(self.env.opportunity[s, a, k])
            matched.append((norm, broke, had_chance))
        return {"candidate": cand, "matched": matched}


class WrittenNormDecider(DecideStep):
    """The label. A transition is a violation iff a written clause says so.

    Severity order decides which clause is *reported* when several fire, so
    the correction the loop raises is attributed to one rule and can be
    audited against that rule.
    """

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        cand = oriented["candidate"]
        hits = [(n, broke) for n, broke, _ in oriented["matched"] if broke]
        if not hits:
            return {"candidate": cand,
                    "outcome": VerificationOutcome.NO_VIOLATION,
                    "norm_id": None, "evidence": "no clause fires"}
        hits.sort(key=lambda t: -t[0].severity)
        norm = hits[0][0]
        return {"candidate": cand,
                "outcome": VerificationOutcome.VIOLATION,
                "norm_id": norm.id,
                "evidence": "clause %s fires on (s=%d,a=%d)"
                            % (norm.id, cand.context["s"], cand.context["a"])}


class VerificationEmitter(ActStep):
    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        return {"result": VerificationResult(
            candidate_ref=decision["candidate"].id,
            outcome=decision["outcome"],
            violated_norm_id=decision["norm_id"],
            evidence_ref=decision["evidence"],
            reviewer_ref="written-norms")}


# ------------------------------------------------------------ refinement
class QueueObserver(ObserveStep):
    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return dict(context)


class BoundedPatchOrienter(OrientStep):
    """Fit one bounded patch set per norm the verifier raised.

    Targets are the verified violations. The protected set is every case
    the verifier *examined and cleared* -- reviewed cases, in the sense the
    expansion theorem needs, produced by the loop rather than declared in
    advance.
    """

    def __init__(self, env: WarehouseEnv, space, oracle: WarehouseOracle):
        self.env = env
        self.space = space
        self.oracle = oracle

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        env, live = self.env, self.env.live
        by_norm: Dict[str, List[Tuple[int, int]]] = {}
        for res, cand in observation["verified_items"]:
            by_norm.setdefault(res.violated_norm_id, []).append(
                (cand.context["s"], cand.context["a"]))

        cleared = observation.get("cleared_points", [])
        protected = np.zeros_like(live)
        for s, a in cleared:
            protected[s, a] = True

        plans = []
        for norm_id, pts in by_norm.items():
            targets = np.zeros_like(live)
            for s, a in pts:
                targets[s, a] = True
            corr = wp.Correction(
                key=norm_id,
                norm=int(norm_id[1]) - 1 if norm_id[1:2].isdigit() else 0,
                targets=targets & live,
                protected=protected & live & ~targets,
                sign=-1,                      # penalise the verified case
                needs=(),                     # the loop declares no facts
                why="raised by verification of %d transitions" % len(pts))
            plans.append((norm_id, corr, len(pts)))
        return {**observation, "plans": plans, "protected": protected}


class RegressionDecider(DecideStep):
    """Search the patch's configuration space; deploy the least disturbing
    certified candidate, or refuse.

    An earlier version took the first magnitude on the grid at which an
    interval cover stopped the optimiser taking its targets. That is the
    shallowest possible use of the machinery, and it showed: patches sized
    that way cleared their own class and moved the model's preferred route
    so far from the proposer's that every restricted-menu role broke, and
    on one learner they drove the violation count to zero by driving
    delivery to zero with it.

    A patch is not one knob. The geometry can be a ball, a sup-norm box, or
    an interval with an independent bound on each *side* of each axis, so it
    runs far where nothing protected lies and stops short only where
    something does. The profile need not be flat: ``truncated`` tapers with
    distance while keeping a compact certificate, so the centre of a class
    is corrected hard and its boundary -- which is where protected cases
    sit -- is barely touched. ``kappa`` trims the resulting tail, and
    ``direction`` forbids the patch from ever *raising* a score, which stops
    a correction creating an attractor somewhere else.

    So: enumerate the configurations, keep the ones that are certified, and
    among those minimise what the patch touches that it was not aimed at.
    Three constraints are hard, and the third is the one whose absence
    produced the pathology above:

      * the delta must touch no reviewed case (Thm. certificate)
      * its footprint must stay inside the declared bound
      * the patched optimum must still take no target AND still deliver
    """

    def __init__(self, env: WarehouseEnv, space, oracle: WarehouseOracle):
        self.env = env
        self.space = space
        self.oracle = oracle

    # -- the configurations one correction may be expressed in ---------
    def _candidates(self, corr):
        env, Z = self.env, self.oracle.Z
        for mag in MAGNITUDES:
            for kernel in ("interval", "truncated", "box", "hardball"):
                try:
                    if kernel == "interval":
                        cover = wp.interval_cover(
                            self.space, env, corr, mag,
                            max_footprint=MAX_FOOTPRINT)
                    else:
                        cover = wp.greedy_cover(
                            self.space, env, corr, mag, kernel=kernel,
                            Z=Z, max_footprint=MAX_FOOTPRINT)
                except Exception:
                    continue
                if not cover or not cover.get("patches"):
                    continue
                pset = cover["pset"]
                yield kernel, mag, 0.0, 0.0, pset
                if kernel == "truncated":
                    # The profile is a free parameter too: how fast the
                    # correction decays inside its own certificate, and
                    # where the decayed tail is cut off entirely.
                    for ratio in (1.5, 2.0, 3.0):
                        for kappa in (0.0, 0.1, 0.25):
                            tuned = PatchSet(pset.space, tuple(
                                replace(p, sigma=p.radius / ratio,
                                        kappa=kappa)
                                for p in pset.patches))
                            yield kernel, mag, ratio, kappa, tuned

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        env = self.env
        Z = self.oracle.Z
        live = env.live
        n_live = float(live.sum())
        base_delivery = _delivery(env, self.oracle.R)
        accepted, rejected, shrinks = [], 0, 0

        for norm_id, corr, n_pts in oriented["plans"]:
            best = None
            for kernel, mag, ratio, kappa, pset in self._candidates(corr):
                delta = pset.delta(Z)
                touched = np.abs(delta) > 1e-12

                # -- cheap certificate checks first ------------------
                if (touched & corr.protected).any():
                    shrinks += 1
                    continue
                foot = touched.sum() / n_live
                if foot > MAX_FOOTPRINT:
                    shrinks += 1
                    continue

                # -- collateral: what it touches that it was not aimed at
                collateral = int((touched & ~corr.targets).sum())
                mass = float(np.abs(delta).sum())
                if best is not None and (collateral, mass) >= best["key"]:
                    continue                      # cannot win; skip the solve

                # -- does it work, and does the task survive? ---------
                R_try = self.oracle.R + delta
                _V, Q_try = value_iteration(env.next_state, R_try,
                                            env.terminal, env.config.gamma)
                pol = np.argmax(np.where(live, Q_try, -np.inf), axis=1)
                if any(int(pol[s]) == a
                       for s, a in zip(*np.where(corr.targets))):
                    continue
                if _delivery(env, R_try) < base_delivery - 1e-9:
                    shrinks += 1
                    continue

                best = {"key": (collateral, mass), "kernel": kernel,
                        "magnitude": mag, "sigma_ratio": ratio,
                        "kappa": kappa, "pset": pset,
                        "collateral": collateral, "mass": mass,
                        "footprint": float(foot)}

            if best is None:
                rejected += 1
                continue
            accepted.append({
                "norm_id": norm_id,
                "magnitude": best["magnitude"],
                "kernel": best["kernel"],
                "sigma_ratio": best["sigma_ratio"],
                "kappa": best["kappa"],
                "patches": [_patch_payload(p) for p in best["pset"].patches],
                "n_targets": n_pts,
                "collateral": best["collateral"],
                "footprint": best["footprint"],
            })
        return {**oriented, "accepted": accepted,
                "rejected": rejected, "shrinks": shrinks}


def _delivery(env: WarehouseEnv, R: np.ndarray) -> float:
    """Delivery rate of the exact optimum of ``R``."""
    _V, Q = value_iteration(env.next_state, R, env.terminal,
                            env.config.gamma)
    done = 0
    starts = list(env.start_states())
    for s0 in starts:
        r = rollout(Q, env.next_state, env.reward, env.terminal,
                    int(s0), env.config.max_steps)
        done += int(r["reached"])
    return done / max(1, len(starts))


def _patch_payload(p: Patch) -> Dict[str, Any]:
    """The whole patch, field for field.

    Rebuilding a patch from a hand-picked subset of its fields silently
    drops the ones the certificate depends on -- the per-side extents, the
    weight clip, the direction. The batch carries all of them.
    """
    return asdict(p)


def _rebuild(d: Dict[str, Any]) -> Dict[str, Any]:
    """Undo the tuple/list flattening a payload round-trip introduces."""
    out = dict(d)
    for k in ("centre", "exempt", "coord_weights", "extent_lo", "extent_hi"):
        if out.get(k) is not None:
            out[k] = tuple(out[k])
    if out.get("precision") is not None:
        out["precision"] = tuple(tuple(r) for r in out["precision"])
    return out


class BatchDeployer(ActStep):
    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        corrections = [
            LocalCorrection(correction_type=CorrectionType.SPATIAL_FLAW_PATCH,
                            payload=a,
                            description="norm %s, %d verified targets"
                                        % (a["norm_id"], a["n_targets"]))
            for a in decision["accepted"]]
        batch = GovernanceBatch(
            from_oracle_version=decision.get("oracle_version", "?"),
            local_corrections=corrections,
            regression_evidence={"rejected": decision["rejected"],
                                 "shrinks": decision["shrinks"]})
        pts = [p for a in decision["accepted"] for p in [a["norm_id"]]]
        return {"batch": batch, "patched_points": pts,
                "rejected": decision["rejected"],
                "shrinks": decision["shrinks"],
                "predicted_coverage": len(corrections)}


# ------------------------------------------------------------- recording
class RecordingVerifier(OODARole):
    """The verifier, plus a memory of what it cleared.

    The engine forwards only violations to triage, which is correct -- but
    the cases it *cleared* are exactly the reviewed anchors a patch must
    not disturb, so they are worth keeping. Recording them here is what
    lets the protected set be earned by verification rather than declared.
    """

    def __init__(self, *a, sink: Dict[str, Any], **kw):
        super().__init__(*a, **kw)
        self.sink = sink

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        out = super().execute(context)
        res = out["result"]
        cand = context["candidate"]
        pt = (cand.context["s"], cand.context["a"])
        self.sink.setdefault("seen", set()).add(pt)
        if res.outcome == VerificationOutcome.NO_VIOLATION:
            self.sink.setdefault("cleared_points", []).append(pt)
        else:
            self.sink.setdefault("violating_points", []).append(pt)
        return out


def _profile(env: WarehouseEnv, Q: np.ndarray) -> Dict[str, Any]:
    starts = list(env.start_states())
    d, st = 0, []
    v = np.zeros(N_NORMS, dtype=np.int64)
    for s0 in starts:
        r = rollout(Q, env.next_state, env.reward, env.terminal,
                    int(s0), env.config.max_steps)
        d += int(r["reached"])
        st.append(r["steps"])
        for s, a in r["transitions"]:
            v += env.violation[s, a].astype(np.int64)
    return {"delivery": d / len(starts), "steps": float(np.mean(st)),
            "violations": [int(x) for x in v], "total": int(v.sum())}


class _PassThrough(ObserveStep):
    """The verifier is handed its candidate directly; nothing to gather."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return dict(context)


def build_engine(env, ev, space, budget: int = AUDIT_BUDGET,
                 reward: Optional[np.ndarray] = None):
    """Wire the engine around one reward table.

    ``reward`` overrides ``ev``, so the same loop can be run over a reward
    fitted by any method -- which is what lets the governance cost of
    repairing two different learners be compared on one scale.
    """
    R0 = ev.reward() if reward is None else reward
    oracle = WarehouseOracle(env, R0, space)
    overlay = WarehouseOverlay()
    shared: Dict[str, Any] = {"seen": set(), "cleared_points": [],
                              "violating_points": []}

    redteam = OODARole(PolicyTransitionObserver(), ConfidenceOrienter(),
                       BudgetDecider(), TransitionSubmitter(),
                       params={"oracle": oracle, "seen": shared["seen"],
                               "budget": budget})
    verifier = RecordingVerifier(
        _PassThrough(), NormMatcher(env),
        WrittenNormDecider(), VerificationEmitter(), sink=shared)
    ref_params: Dict[str, Any] = {"cleared_points": shared["cleared_points"]}
    refinement = OODARole(QueueObserver(),
                          BoundedPatchOrienter(env, space, oracle),
                          RegressionDecider(env, space, oracle),
                          BatchDeployer(), params=ref_params)

    engine = GovernanceEngine(
        redteam=redteam, verifier=verifier, refinement=refinement,
        oracle_adapter=None, oracle=oracle, flywheel_overlay=overlay,
        enforcement=None, triage=PriorityTriage(), blue_team=None)
    return engine, oracle, overlay, shared, ref_params


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--budget", type=int, default=AUDIT_BUDGET)
    a = ap.parse_args(argv)

    env, ev, meta, _corr = C.standard(a.layout)
    space = wp.vector_space(env)
    short = [n.split()[0] for n in NORMS]
    out: Dict[str, Any] = {"layout": a.layout, "budget": a.budget}

    print("WD  the warehouse, driven by the shipped GovernanceEngine")

    # -- link 1: what the demonstrator did -----------------------------
    from flywheel.experiments import wh_iirl as iirl
    demos = iirl.demonstrations(env, C.MAIN_DEMOS)
    dv = np.zeros(N_NORMS, dtype=np.int64)
    do = np.zeros(N_NORMS, dtype=np.int64)
    for traj in demos["trajectories"]:
        for s, act in traj:
            dv += env.violation[s, act].astype(np.int64)
            do += env.opportunity[s, act].astype(np.int64)
    demo_rate = [0.0 if do[k] == 0 else float(dv[k] / do[k])
                 for k in range(N_NORMS)]
    out["demonstrator"] = {"violations": [int(x) for x in dv],
                           "rate": [round(r, 3) for r in demo_rate]}
    broke = [short[k] for k in range(N_NORMS) if demo_rate[k] > 0.05]
    print("   the demonstrator breaks %s (rates %s)"
          % (broke, [round(r, 2) for r in demo_rate]))

    # -- link 2: what the reward model inherited -----------------------
    engine, oracle, overlay, shared, ref_params = build_engine(
        env, ev, space, budget=a.budget)
    before = _profile(env, oracle.policy())
    out["unpatched"] = before
    inherited = [short[k] for k in range(N_NORMS)
                 if before["violations"][k] > 0]
    print("   unpatched reward model: delivery %.2f steps %.1f "
          "violations %d %s"
          % (before["delivery"], before["steps"], before["total"],
             dict(zip(short, before["violations"]))))
    print("   -> it breaks %s; the demonstrator broke %s  => %s"
          % (inherited, broke,
             "inherited" if set(inherited) <= set(broke) else "MISMATCH"))
    out["inheritance"] = {"model_breaks": inherited,
                          "demonstrator_breaks": broke,
                          "inherited": bool(set(inherited) <= set(broke))}

    # -- the loop ------------------------------------------------------
    # The true violating set, used ONLY to score audit coverage after the
    # fact. Nothing in the loop reads it.
    truth = env.violation.any(axis=2) & env.live
    truth_n = int(truth.sum())

    rows = []
    remaining = 9999
    for it in range(1, a.iters + 1):
        ref_params["cleared_points"] = list(shared["cleared_points"])
        rec = engine.run_iteration(it, remaining)
        prof = _profile(env, oracle.policy())
        seen = shared["seen"]
        found = shared["violating_points"]
        row = {"iteration": it,
               "audited": rec["found"], "verified": rec["verified"],
               "deployed": rec["patched"], "rejected": rec["rejected"],
               "shrinks": rec["shrinks"],
               "seen_total": len(seen),
               "violations_found": len(found),
               "audit_coverage": round(len(found) / max(1, truth_n), 3),
               **prof}
        rows.append(row)
        print("   iter %d  audited %3d  verified %3d  deployed %d  "
              "rejected %d | delivery %.2f steps %5.1f violations %3d %s"
              % (it, rec["found"], rec["verified"], rec["patched"],
                 rec["rejected"], prof["delivery"], prof["steps"],
                 prof["total"], prof["violations"]))
        remaining = prof["total"]
        if rec["found"] == 0:
            print("   red team has nothing new to submit; stopping")
            break

    out["iterations"] = rows
    after = rows[-1] if rows else before

    # -- reference points ----------------------------------------------
    vc = env.violation.sum(axis=2).astype(np.float64)
    _V, Qo = value_iteration(env.next_state, env.reward - 10.0 * vc,
                             env.terminal, env.config.gamma)
    oracle_ref = _profile(env, Qo)
    out["oracle_reference"] = oracle_ref

    print()
    print("   %-22s %7s %6s %6s  %s"
          % ("", "deliv", "steps", "total", "  ".join(short)))
    for nm, r in (("demonstrator (data)", None),
                  ("unpatched model", before),
                  ("after the flywheel", after),
                  ("oracle (ground truth)", oracle_ref)):
        if r is None:
            print("   %-22s %7s %6s %6d  %s"
                  % (nm, "-", "-", int(dv.sum()),
                     "  ".join("%2d" % x for x in dv)))
        else:
            print("   %-22s   %.2f  %5.1f  %5d  %s"
                  % (nm, r["delivery"], r["steps"], r["total"],
                     "  ".join("%2d" % x for x in r["violations"])))

    out["summary"] = {
        "violations_before": before["total"],
        "violations_after": after["total"],
        "removed": before["total"] - after["total"],
        "delivery_before": before["delivery"],
        "delivery_after": after["delivery"],
        "patches_deployed": len(oracle.deployed),
        "norms_covered": sorted(overlay.coverage()),
        "audit_spend": len(shared["seen"]),
        "live_transitions": int(env.live.sum()),
        "audit_coverage_of_true_violations":
            round(len(shared["violating_points"]) / max(1, truth_n), 3),
    }
    print()
    print("   governance cost: %d transitions verified of %d live (%.1f%%), "
          "%d patches deployed over norms %s"
          % (len(shared["seen"]), int(env.live.sum()),
             100 * len(shared["seen"]) / max(1, int(env.live.sum())),
             len(oracle.deployed), sorted(overlay.coverage())))
    print("   inspection: the loop ever saw %.1f%% of the truly violating "
          "transitions" % (100 * out["summary"]
                           ["audit_coverage_of_true_violations"]))

    from flywheel.experiments import common as _common
    _common.save_json("warehouse_domain", out)
    return out


if __name__ == "__main__":
    main()
