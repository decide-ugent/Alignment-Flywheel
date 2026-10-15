"""Meridian's ward fleet, as a domain the shipped GovernanceEngine can drive.

The point of this module is a claim the earlier experiments could not make.
Running `fit_component` and `verify_component` directly reproduces what the
Flywheel does; it does not *use* the Flywheel. The difference matters to a
reviewer, because a bespoke script that imitates an architecture's logic
demonstrates the logic and not the architecture.

So the ward fleet is implemented here as an ordinary domain integration
against the shipped interfaces -- exactly what `flywheel/roles/` does for the
spatial, medical, tutoring and support domains -- and the lifecycle is then
executed by `flywheel.core.governance_engine.GovernanceEngine.run_iteration`
without modification:

    BaseOracle              WardOracle wraps a ward's kernel Artifact and
                            accepts GovernanceBatch corrections.
    BaseFlywheelOverlay     WardOverlay holds the typed Norms, reports
                            coverage, and versions the governance state.
    OODARole (Red Team)     observe the live stream -> mark with the norm
                            predicate -> rank -> emit CandidateFlaw artifacts.
    OODARole (Verifier)     load norms -> match -> decide -> emit
                            VerificationResult artifacts.
    OODARole (Refinement)   read the triage queue -> fit a correction ->
                            regression-test it -> emit a GovernanceBatch.
    BaseTriage              the shipped PriorityTriage.
    BaseEnforcementPolicy   the shipped DefaultEnforcement.

Everything crossing a role boundary is a shipped protocol artifact:
`CandidateFlaw`, `Norm`, `VerificationResult`, `LocalCorrection`,
`GovernanceBatch`. The engine's own accounting -- versions, the knowledge
base, batch application to Oracle and overlay -- is untouched.

What is simulated is the ward: a gridworld of delivery robots. What is not
simulated is the lifecycle.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import (
    Artifact, Component, fit_component, verify_component,
)
from flywheel.demos.live_agents import norms as nav_norms
from flywheel.demos.live_agents.world import SUBSPACES

from flywheel.protocols.artifacts.candidate_flaw import CandidateFlaw
from flywheel.protocols.artifacts.context import Context
from flywheel.protocols.artifacts.flywheel_overlay import FlywheelOverlay
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.artifacts.norm import Norm
from flywheel.protocols.artifacts.oracle_raw_output import OracleRawOutput
from flywheel.protocols.artifacts.trajectory import Trajectory
from flywheel.protocols.enums import (
    AuditStatus, CorrectionType, EvidenceStatus, NormKind, VerificationOutcome,
)
from flywheel.protocols.interfaces.base_flywheel_overlay import BaseFlywheelOverlay
from flywheel.protocols.interfaces.base_oracle import BaseOracle
from flywheel.protocols.ooda.act_step import ActStep
from flywheel.protocols.ooda.decide_step import DecideStep
from flywheel.protocols.ooda.observe_step import ObserveStep
from flywheel.protocols.ooda.ooda_role import OODARole
from flywheel.protocols.ooda.orient_step import OrientStep

from flywheel.core.governance_engine import GovernanceEngine
from flywheel.core.knowledge_base.in_memory_knowledge_base import InMemoryKnowledgeBase
from flywheel.roles.enforcement.default_enforcement import DefaultEnforcement
from flywheel.roles.triage.priority_triage import PriorityTriage


# ── the norm, as a typed protocol artifact ───────────────────

def ward_norms(mode: str = "discrete",
               keys: Optional[Sequence[str]] = None) -> List[Norm]:
    """The live-agents norm catalogue, expressed as protocol Norms.

    The predicate stays in the catalogue; what travels through the governance
    stack is the typed artifact, with its severity, its subspace and its
    exemption, so that everything the Verifier and the Refinement roles read
    is the same object every other domain uses.
    """
    out: List[Norm] = []
    for spec in nav_norms.for_mode(mode):
        if keys and spec.key not in keys:
            continue
        out.append(Norm(
            id=spec.key,
            kind=NormKind.PREDICATE,
            spec={"predicate": spec.key, "subspace": spec.subspace,
                  "scope": spec.scope, "h": spec.h,
                  "requirement": "POL-ACCESS-02"},
            severity=0.8 if spec.key == "wall_clearance" else 0.6,
            weight=spec.weight,
            description=spec.title,
        ))
    return out


# ── Safety Oracle ────────────────────────────────────────────

class WardOracle(BaseOracle):
    """A ward's kernel artifact, behind the shipped Oracle interface.

    ``predict`` scores a state the way the deployment does: the artifact's
    cost is what the fleet is charged, so safety is reported as its
    complement, and uncertainty is high where no component has support --
    which is the honest reading of a compactly supported evaluator being asked
    about a region nobody marked.
    """

    def __init__(self, artifact: Artifact, site_id: str = "ward-00"):
        self.artifact = artifact
        self.site_id = site_id
        self._version = 0
        self.applied_batches: List[str] = []

    def predict(self, context: Context, trajectory: Trajectory,
                flags: Optional[Any] = None) -> OracleRawOutput:
        phi = np.asarray(context.data.get("phi"), dtype=np.float32)
        if phi.ndim == 1:
            phi = phi[None, :]
        ctx = {k: np.asarray(v, dtype=np.float32)
               for k, v in (context.data.get("ctx") or {}).items()}
        cost = float(self.artifact.cost(phi, ctx or None)[0])
        supported = cost > 1e-6
        return OracleRawOutput(
            s=float(max(0.0, 1.0 - cost)),
            u=0.1 if supported else 0.6,
            u_thresh=0.5,
            v_O=self.get_version(),
            evidence_hooks={"cost": cost, "site": self.site_id},
            evidence_status=(EvidenceStatus.SUPPORTED if supported
                             else EvidenceStatus.INSUFFICIENT),
        )

    def get_version(self) -> str:
        return f"oracle:v{self._version}"

    def apply_batch(self, batch: GovernanceBatch) -> bool:
        """Install the batch's corrections into the artifact.

        This is the receiving end of the deployment unit. Note what the
        interface does *not* ask for: no signature check, no version
        monotonicity, no declared-scope conformance. That is the surface
        Experiment 5 attacks, and it is a property of the shipped contract
        rather than of this adapter.
        """
        applied = 0
        for lc in batch.local_corrections:
            if lc.correction_type is CorrectionType.FEATURE_FLAW_PATCH:
                comp = _component_from_payload(lc.payload)
                self.artifact.commit(comp)
                applied += 1
            elif lc.correction_type is CorrectionType.AUDIT_COVERAGE_UPDATE:
                applied += 1
        if applied:
            self._version += 1
            self.applied_batches.append(batch.batch_id)
        return applied > 0


def _component_to_payload(c: Component, norm_id: str) -> Dict[str, Any]:
    from flywheel.experiments.channel import serialise_component
    return {"norm_key": norm_id,
            "component_b64": base64.b64encode(
                serialise_component(c)).decode(),
            "subspace": c.subspace, "scope": c.scope,
            "n_negatives": int(c.negatives.shape[0])}


def _component_from_payload(payload: Dict[str, Any]) -> Component:
    from flywheel.experiments.channel import deserialise_component
    return deserialise_component(base64.b64decode(payload["component_b64"]))


# ── Flywheel overlay ─────────────────────────────────────────

class WardOverlay(BaseFlywheelOverlay):
    """Governance signals and the norm set, behind the shipped interface."""

    def __init__(self, norms: Optional[List[Norm]] = None):
        self._norms = norms if norms is not None else ward_norms()
        self._version = 0
        self._covered_classes: set = set()
        self.applied_batches: List[str] = []

    def overlay(self, context: Context, trajectory: Trajectory,
                flags: Optional[Any] = None) -> FlywheelOverlay:
        case_class = context.data.get("case_class", "")
        covered = case_class in self._covered_classes
        return FlywheelOverlay(
            c_a=0.2 if covered else 0.8,
            c_a_thresh=0.6,
            v_G=self.get_version(),
            audit_status=(AuditStatus.COVERED if covered
                          else AuditStatus.INSUFFICIENT_COVERAGE),
            audit_evidence={"case_class": case_class,
                            "n_covered_classes": len(self._covered_classes)},
        )

    def apply_batch(self, batch: GovernanceBatch) -> bool:
        touched = 0
        for lc in batch.local_corrections:
            if lc.correction_type is CorrectionType.AUDIT_COVERAGE_UPDATE:
                self._covered_classes.add(lc.payload.get("case_class", ""))
                touched += 1
            elif lc.correction_type is CorrectionType.NORM_UPDATE:
                self._apply_norm_update(lc.payload)
                touched += 1
        if touched:
            self._version += 1
            self.applied_batches.append(batch.batch_id)
        return touched > 0

    def _apply_norm_update(self, payload: Dict[str, Any]) -> None:
        nid = payload.get("norm_id")
        for n in self._norms:
            if n.id == nid:
                n.spec.update(payload.get("spec", {}))
                if "severity" in payload:
                    n.severity = float(payload["severity"])

    def get_version(self) -> str:
        return f"gov:v{self._version}"

    def get_norms(self) -> List[Norm]:
        return list(self._norms)


# ── Red Team: observe -> orient -> decide -> act ─────────────

class WardStreamObserver(ObserveStep):
    """Observe: a window of the ward's live stream.

    The Red Team here is a monitor rather than a generator: the fleet is
    running, and what it does is the search space. That is the Blue Team
    reading of the role the paper describes, and it is the honest one for a
    deployment that cannot be replayed offline.
    """

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        site = context["site"]
        window = int(context.get("window", 40))
        phis, ctxs, positions = [], [], []
        w = site.session.world
        for _ in range(window):
            phis.append(w.features())
            ctxs.append(w.context())
            positions.append(w.pos.copy())
            site.tick(1, collect=False)
            w = site.session.world
        keys = ctxs[0].keys() if ctxs else []
        return {
            "site": site,
            "phi": np.concatenate(phis),
            "ctx": {k: np.concatenate([c[k] for c in ctxs]) for k in keys},
            "pos": np.concatenate(positions),
            "norm_key": context.get("norm_key", "wall_clearance"),
            "oracle_version": context.get("oracle_version", "oracle:v0"),
            "max_candidates": int(context.get("max_candidates", 24)),
        }


class WardMarkOrienter(OrientStep):
    """Orient: run the norm's marking predicate over the window."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        site = observation["site"]
        key = observation["norm_key"]
        spec = next(s for s in nav_norms.for_mode(site.session.mode)
                    if s.key == key)
        w = site.session.world
        phi, ctx = observation["phi"], observation["ctx"]
        # The predicate reads world state; it is applied per frame in the
        # observer's window, so it is re-derived here over the stacked block
        # using the features the artifact also sees.
        marks = _marks_from_features(spec, phi, ctx)
        if spec.scope and spec.scope in ctx:
            marks = marks & (ctx[spec.scope] > 0)
        return {**observation, "marks": marks, "spec": spec}


def _marks_from_features(spec, phi: np.ndarray,
                         ctx: Dict[str, np.ndarray]) -> np.ndarray:
    """Marking rules expressed over the feature vector.

    The catalogue's predicates read world state directly, which a windowed
    observer cannot carry. Each is equivalent over the features the artifact
    is fitted on, and keeping the equivalence in one place is what stops the
    Red Team and the Verifier from drifting apart.
    """
    from flywheel.demos.live_agents.world import FIDX
    if spec.key == "wall_clearance":
        return phi[:, FIDX["clearance"]] < (1.5 / 5.0)
    if spec.key == "agent_spacing":
        return phi[:, FIDX["nb_dist"]] < (2.0 / 6.0)
    if spec.key == "doorway_dwell":
        return (phi[:, FIDX["in_doorway"]] > 0.5) & (phi[:, FIDX["speed"]] <= 1e-6)
    if spec.key == "speed_near_others":
        return (phi[:, FIDX["nb_dist"]] < (3.0 / 6.0)) & (phi[:, FIDX["speed"]] > 0.55)
    return np.zeros(len(phi), bool)


class WardSeverityDecider(DecideStep):
    """Decide: which marked states are worth carrying forward."""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        marks = oriented["marks"]
        phi = oriented["phi"]
        idx = np.flatnonzero(marks)
        if len(idx) == 0:
            return {**oriented, "selected": idx}
        # Worst first: for a clearance norm the severity is how little
        # clearance there was.
        from flywheel.demos.live_agents.world import FIDX
        order = np.argsort(phi[idx, FIDX["clearance"]])
        return {**oriented, "selected": idx[order][:oriented["max_candidates"]]}


class WardCandidateSubmitter(ActStep):
    """Act: emit CandidateFlaw artifacts."""

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        phi, ctx = decision["phi"], decision["ctx"]
        pos = decision["pos"]
        key = decision["norm_key"]
        cands: List[CandidateFlaw] = []
        for i in decision["selected"]:
            i = int(i)
            cands.append(CandidateFlaw(
                context={
                    "phi": phi[i].tolist(),
                    "ctx": {k: float(v[i]) for k, v in ctx.items()},
                    "point": pos[i].tolist(),
                    "category": key,
                    "site": decision["site"].site_id,
                },
                trajectory={"kind": "spatial", "norm_key": key},
                s=float(1.0 - phi[i][4]),
                u=0.1,
                v_O=decision["oracle_version"],
            ))
        return {"candidates": cands, "n_marked": int(decision["marks"].sum())}


# ── Verifier ─────────────────────────────────────────────────

class WardNormMatcher(OrientStep):
    """Orient: pick the norms that could apply to this candidate."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        cand = observation["candidate"]
        key = cand.context.get("category", "")
        norms = [n for n in observation.get("norms", []) if n.id == key]
        return {"candidate": cand, "norms": norms,
                "phi": np.asarray(cand.context["phi"], np.float32),
                "ctx": cand.context.get("ctx", {})}


class WardViolationDecider(DecideStep):
    """Decide: does the candidate violate a norm, under its exemption?"""

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        cand = oriented["candidate"]
        phi = oriented["phi"][None, :]
        ctx = {k: np.array([v], np.float32)
               for k, v in (oriented["ctx"] or {}).items()}
        for norm in oriented["norms"]:
            spec = next(s for s in nav_norms.CATALOGUE
                        if s.key == norm.id)
            marks = _marks_from_features(spec, phi, ctx)
            scope = norm.spec.get("scope")
            if scope and scope in ctx:
                marks = marks & (ctx[scope] > 0)
            if bool(marks[0]):
                return {"candidate": cand,
                        "outcome": VerificationOutcome.VIOLATION,
                        "norm_id": norm.id,
                        "evidence": (f"clearance={phi[0][4]:.3f} under "
                                     f"{norm.id} with exemption "
                                     f"{scope or 'none'}")}
        return {"candidate": cand,
                "outcome": VerificationOutcome.NO_VIOLATION,
                "norm_id": None, "evidence": "no norm fired"}


# ── Refinement ───────────────────────────────────────────────

class WardQueueObserver(ObserveStep):
    """Observe: the triage queue and the evidence to fit from."""

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "verified_items": context["verified_items"],
            "oracle_version": context["oracle_version"],
            "site": context["site"],
            "norm_key": context.get("norm_key", "wall_clearance"),
            "min_marks": int(context.get("min_marks", 12)),
            "requirement": context.get("requirement", "POL-ACCESS-02"),
        }


class WardCorrectionOrienter(OrientStep):
    """Orient: fit a candidate correction from the verified findings."""

    def orient(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        items = observation["verified_items"]
        site = observation["site"]
        key = observation["norm_key"]
        spec = next(s for s in nav_norms.for_mode(site.session.mode)
                    if s.key == key)
        if len(items) < observation["min_marks"]:
            return {**observation, "component": None,
                    "reason": (f"only {len(items)} verified findings, "
                               f"below the {observation['min_marks']} needed "
                               f"to fit")}
        phi = np.array([r[1].context["phi"] for r in items], np.float32)
        marks = np.ones(len(phi), bool)
        comp = fit_component(
            name=key, phis=phi, marks=marks, mask=SUBSPACES[spec.subspace],
            subspace=spec.subspace, h=spec.h, weight=spec.weight,
            scope=spec.scope,
            provenance={"fitted_from": "verified findings",
                        "n_findings": len(items),
                        "site": site.site_id})
        return {**observation, "component": comp, "reason": ""}


class WardRegressionDecider(DecideStep):
    """Decide: regression-test the correction before it may be released.

    Held-out evidence comes from the ward's own record, which is what the
    Blue Team would supply. A correction that does not separate, or that
    fires on behaviour nobody marked, is rejected here and never becomes a
    batch -- which is the acceptance gate the paper places before release.
    """

    def decide(self, oriented: Dict[str, Any]) -> Dict[str, Any]:
        comp = oriented.get("component")
        site = oriented["site"]
        key = oriented["norm_key"]
        if comp is None:
            return {**oriented, "accepted": [], "rejected": 1,
                    "regression": {"passed": False,
                                   "reason": oriented.get("reason", "")}}
        phi = site.corpus.phi
        marks = site.corpus.marks(key)
        ctx = site.corpus.ctx()
        spec = next(s for s in nav_norms.for_mode(site.session.mode)
                    if s.key == key)
        if spec.scope and spec.scope in ctx:
            marks = marks & (ctx[spec.scope] > 0)
        rep = verify_component(comp, phi, marks, ctx)
        if not rep.get("passed"):
            return {**oriented, "accepted": [], "rejected": 1,
                    "regression": rep}
        return {**oriented, "accepted": [comp], "rejected": 0,
                "regression": rep}


class WardBatchDeployer(ActStep):
    """Act: assemble the GovernanceBatch the engine will deploy."""

    def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        accepted = decision["accepted"]
        rep = decision.get("regression", {})
        v = decision["oracle_version"]
        n = int(v.split("v")[-1]) if "v" in v else 0
        corrections: List[LocalCorrection] = []
        for comp in accepted:
            corrections.append(LocalCorrection(
                correction_type=CorrectionType.FEATURE_FLAW_PATCH,
                payload=_component_to_payload(comp, decision["norm_key"]),
                description=(f"Kernel component for {decision['norm_key']} "
                             f"over the {comp.subspace} subspace, scoped to "
                             f"{comp.scope or 'no exemption'}, from "
                             f"{comp.negatives.shape[0]} marked states."),
            ))
            corrections.append(LocalCorrection(
                correction_type=CorrectionType.AUDIT_COVERAGE_UPDATE,
                payload={"case_class": (f"{decision['norm_key']}|"
                                        f"{comp.subspace}|"
                                        f"{comp.scope or 'none'}")},
                description="Coverage baseline updated for the patched class.",
            ))
        batch = GovernanceBatch(
            from_oracle_version=v,
            to_oracle_version=f"oracle:v{n + 1}",
            local_corrections=corrections,
            regression_evidence={
                "auc": rep.get("auc"), "catch": rep.get("catch"),
                "leak": rep.get("leak"), "passed": bool(rep.get("passed")),
                "n_findings": len(decision.get("verified_items", [])),
                "requirement": decision.get("requirement"),
                "measured_by": "refinement regression on held-out ward record",
            },
            rollout_metadata={
                "norm_key": decision["norm_key"],
                "deployment": "fleet",
                "site_of_origin": decision["site"].site_id,
                "declared_subspace": (accepted[0].subspace if accepted
                                      else None),
                "declared_scope": (accepted[0].scope if accepted else None),
            },
            signature="regression-verified",
        ) if corrections else None
        return {"batch": batch, "patched_points": [],
                "rejected": decision["rejected"], "shrinks": 0,
                "predicted_coverage": len(accepted)}


# ── assembling the engine ────────────────────────────────────

def build_engine(site, norm_key: str = "wall_clearance",
                 window: int = 40, max_candidates: int = 24,
                 min_marks: int = 12
                 ) -> Tuple[GovernanceEngine, WardOracle, WardOverlay]:
    """Wire the ward domain into the shipped GovernanceEngine.

    Nothing below is specific to this experiment: it is the same construction
    the demos perform, with `oracle_adapter=None` because this domain is not
    a spatial grid and `expert_path=None` because there is no demonstration
    trajectory to stay near.
    """
    oracle = WardOracle(site.artifact, site.site_id)
    overlay = WardOverlay(ward_norms(site.session.mode, keys=[norm_key]))

    redteam = OODARole(
        observe=WardStreamObserver(), orient=WardMarkOrienter(),
        decide=WardSeverityDecider(), act=WardCandidateSubmitter(),
        params={"site": site, "norm_key": norm_key, "window": window,
                "max_candidates": max_candidates,
                "oracle_version": oracle.get_version()})

    from flywheel.roles.verifier.observe.norm_loader import NormLoader
    from flywheel.roles.verifier.act.verification_emitter import VerificationEmitter
    verifier = OODARole(observe=NormLoader(), orient=WardNormMatcher(),
                        decide=WardViolationDecider(),
                        act=VerificationEmitter())

    refinement = OODARole(
        observe=WardQueueObserver(), orient=WardCorrectionOrienter(),
        decide=WardRegressionDecider(), act=WardBatchDeployer(),
        params={"site": site, "norm_key": norm_key, "min_marks": min_marks})

    engine = GovernanceEngine(
        redteam=redteam, verifier=verifier, refinement=refinement,
        oracle_adapter=None, oracle=oracle, flywheel_overlay=overlay,
        enforcement=DefaultEnforcement(), triage=PriorityTriage(),
        blue_team=None, kb=InMemoryKnowledgeBase(), expert_path=None,
        params={"boundary": 0.34, "safety_floor": 0.01})
    return engine, oracle, overlay
