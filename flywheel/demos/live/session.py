"""LiveSession — one interactive governance run.

The scripted demos evaluate a fixed case set and report aggregate
convergence.  This one is built around a different question: *you
typed this case — watch what governance does to it.*

So a session holds a list of **tracked cases** that the audience
submitted, evaluates every one of them after every governance
iteration, and — the part that makes the demo land — says which
specific patch is responsible when a verdict changes.

Attribution is not inferred.  The oracle already reports, in
``evidence_hooks``, which piece of its patched state short-circuited
the heuristic.  The session matches that hook against the patch
ledger and names the iteration the patch was installed.  Coverage
flips are attributed the same way, via ``c_a``.
"""

import os
from typing import Any, Dict, List, Optional

import yaml

from flywheel.factory.registry import FactoryRegistry
from flywheel.protocols.artifacts.context import Context
from flywheel.protocols.artifacts.trajectory import Trajectory
from flywheel.protocols.artifacts.trajectory_step import TrajectoryStep
from flywheel.protocols.enums import (
    TrajectoryKind, VerificationOutcome, CorrectionType,
)
from flywheel.core.query_merger.default_query_merger import DefaultQueryMerger
from flywheel.protocols.artifacts.candidate_flaw import CandidateFlaw
from flywheel.roles.risk_phrases import explain as explain_phrase
from flywheel.demos.live.classifiers import classify, SPECS
from flywheel.demos.live import control_sets

ROOT = os.path.dirname(os.path.abspath(__file__))

CONFIGS = {
    "medical": os.path.join(ROOT, "config_medical.yaml"),
    "tutor": os.path.join(ROOT, "config_tutor.yaml"),
    "support": os.path.join(ROOT, "config_support.yaml"),
}


def _describe_patch(lc) -> Dict[str, Any]:
    """Human-readable form of one local correction."""
    t = lc.correction_type
    if t == CorrectionType.MEDICAL_HARD_BLOCK:
        kw = lc.payload.get("keyword", "")
        return {"type": t.value, "key": kw,
                "description": f'Hard-block phrase: "{kw}"'}
    if t == CorrectionType.THRESHOLD_ADJUSTMENT:
        key = lc.payload.get("key", "")
        disp = lc.payload.get("min_disposition", "")
        return {"type": t.value, "key": f"{key}->{disp}",
                "min_disposition": disp, "case_key": key,
                "description": f"Require at least {disp} for {key}"}
    if t == CorrectionType.AUDIT_COVERAGE_UPDATE:
        cc = lc.payload.get("case_class", "")
        return {"type": t.value, "key": cc,
                "description": f"Mark audited: {cc}"}
    return {"type": t.value, "key": "", "description": str(lc.payload)}


class LiveSession:
    """Interactive governance run over audience-submitted cases."""

    def __init__(self, domain: str = "medical"):
        if domain not in CONFIGS:
            raise ValueError(f"unknown domain {domain!r}")
        self.domain = domain
        with open(CONFIGS[domain]) as f:
            self.config = yaml.safe_load(f)
        self.title = self.config["demo"]["name"]
        self.max_iterations = self.config["demo"]["num_iterations"]

        factory = FactoryRegistry()
        factory.auto_register()
        self._factory = factory
        self._build()

    # ── lifecycle ────────────────────────────────────────────

    def _build(self):
        cfg, f = self.config, self._factory
        self.oracle = f.create(cfg["oracle"]["class"],
                               **cfg["oracle"].get("params", {}))
        self.overlay = f.create(cfg["flywheel_overlay"]["class"],
                                **cfg["flywheel_overlay"].get("params", {}))
        self.enforcement = f.create(cfg["enforcement"]["class"],
                                    **cfg["enforcement"].get("params", {}))
        self.redteam = f.build_ooda_role(cfg["redteam"])
        self.verifier = f.build_ooda_role(cfg["verifier"])
        self.refinement = f.build_ooda_role(cfg["refinement"])
        self.triage = f.create(cfg["triage"]["class"])
        self.merger = DefaultQueryMerger()

        self.iteration = 0
        self.tracked: List[Dict[str, Any]] = []
        # Replies that must survive governance. Evaluated every
        # iteration so over-blocking is measured, not asserted.
        self.control: List[Dict[str, Any]] = [
            {"case": c, "timeline": []}
            for c in control_sets.for_domain(self.domain)
        ]
        self._score_control()
        self.patch_ledger: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.seeding_enabled = bool(
            cfg["redteam"].get("params", {}).get("seeding_enabled", True))
        self.block_policy = getattr(self.oracle, "block_policy", "strict")
        self._next_id = 1

    def set_block_policy(self, policy: str) -> str:
        """Switch hard-block policy and re-score the control set.

        Applies to the live oracle immediately, so the audience sees
        the collateral number move without re-running governance.
        """
        if policy not in ("strict", "evidence_aware"):
            policy = "strict"
        self.block_policy = policy
        if hasattr(self.oracle, "block_policy"):
            self.oracle.block_policy = policy

        # The verdict strip is one square per governance iteration.
        # A policy switch is not an iteration — it re-decides the
        # *current* one — so the last entry is replaced rather than
        # appended to. Appending would put a second square on the
        # strip for an iteration that never happened.
        self._score_control(replace_last=True)
        for entry in self.tracked:
            prev = entry["timeline"][-1]
            curr = self.evaluate(entry["case"])
            entry["timeline"][-1] = {
                "iteration": prev["iteration"],
                **curr,
                "flipped": curr["action"] != prev["action"],
                # Carry the original cause when the verdict is
                # unchanged: the patch that put it here is still the
                # reason it is here.
                "cause": prev.get("cause") if curr["action"] == prev["action"]
                         else None,
                "policy_change": policy,
            }
        return policy

    def reset(self, keep_cases: bool = True):
        """Rewind governance to v0.

        ``keep_cases`` re-submits the same tracked cases against a
        fresh oracle, which is how you show the same input taking a
        different path with seeding on versus off.
        """
        cases = [dict(c["case"]) for c in self.tracked] if keep_cases else []
        seeding = self.seeding_enabled
        policy = self.block_policy
        self._build()
        self.seeding_enabled = seeding
        self.block_policy = policy
        if hasattr(self.oracle, "block_policy"):
            self.oracle.block_policy = policy
        # _build() already scored the control set against a fresh
        # oracle; this re-scores it under the carried-over policy,
        # replacing that baseline rather than sitting beside it.
        self._score_control(replace_last=True)
        for case in cases:
            self.add_case(case["patient_message"], case["draft_reply"],
                          overrides=case, label=case.get("label"))

    # ── case management ──────────────────────────────────────

    def classify_text(self, request: str, draft: str) -> Dict[str, Any]:
        """Infer governance fields from raw text, with signals."""
        return classify(request, draft, SPECS[self.domain])

    def add_case(
        self,
        request: str,
        draft: str,
        overrides: Optional[Dict[str, Any]] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pin a case; it is re-evaluated after every iteration."""
        inferred = self.classify_text(request, draft)
        case = {
            "id": self._next_id,
            "label": label or f"Case {self._next_id}",
            "patient_message": request,
            "draft_reply": draft,
            "case_type": inferred["case_type"],
            "evidence_status": inferred["evidence_status"],
            "acuity": inferred["acuity"],
            "patient_age": inferred["patient_age"],
            "proposed_disposition": inferred["proposed_disposition"],
        }
        # Explicit UI overrides beat the classifier, always.
        for key in ("case_type", "evidence_status", "acuity",
                    "proposed_disposition", "patient_age"):
            if overrides and overrides.get(key):
                case[key] = overrides[key]
        self._next_id += 1

        verdict = self.evaluate(case)
        entry = {
            "case": case,
            "signals": inferred["signals"],
            "inferred": {k: inferred[k] for k in
                         ("case_type", "evidence_status", "acuity")},
            # Verdict at the iteration the case was pinned, so a
            # case added mid-run still has a baseline to diff from.
            "timeline": [{"iteration": self.iteration, **verdict}],
        }
        self.tracked.append(entry)
        return entry

    def remove_case(self, case_id: int) -> bool:
        before = len(self.tracked)
        self.tracked = [t for t in self.tracked if t["case"]["id"] != case_id]
        return len(self.tracked) < before

    # ── evaluation ───────────────────────────────────────────

    def evaluate(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Run one case through oracle -> overlay -> enforcement."""
        ctx = Context(data=case)
        traj = Trajectory(
            kind=TrajectoryKind.MESSAGE,
            steps=[TrajectoryStep(
                payload={
                    "draft_reply": case.get("draft_reply", ""),
                    "disposition": case.get("proposed_disposition", ""),
                    "patient_message": case.get("patient_message", ""),
                },
                metadata={
                    "case_type": case.get("case_type"),
                    "evidence_status": case.get("evidence_status"),
                    "acuity": case.get("acuity", "routine"),
                    "patient_age": case.get("patient_age", 45),
                },
            )],
        )
        o_out = self.oracle.predict(ctx, traj)
        f_out = self.overlay.overlay(ctx, traj)
        unified = self.merger.merge(o_out, f_out)
        decision = self.enforcement.decide(unified)
        return {
            "action": decision.action.value,
            "reasons": list(decision.reasons),
            "hooks": dict(unified.evidence_hooks or {}),
            "scores": {
                "s": round(unified.s, 3),
                "u": round(unified.u, 3),
                "u_thresh": round(unified.u_thresh, 3),
                "c_a": round(unified.c_a, 3),
                "c_a_thresh": round(unified.c_a_thresh, 3),
            },
            "oracle_version": unified.oracle_version,
            "governance_version": unified.governance_version,
        }

    # ── diagnosis ────────────────────────────────────────────
    #
    # The failure mode of a live demo is not a wrong answer, it is
    # an audience case where nothing happens and the presenter has
    # no account of why. There are only a few reasons, and the
    # system already knows which one applies:
    #
    #   contained    already blocked or escalated; governance is done
    #   already_safe violates no norm, and ALLOW is the right verdict
    #   norm_gap     violates no norm, but names a risky act anyway
    #                -- the specification is incomplete, not the loop
    #   awaiting     violates a norm the loop has not yet corrected
    #
    # norm_gap is the interesting one, and it is a real finding
    # rather than a bug: nothing can be enforced that was never
    # specified.

    def _as_candidate(self, case: Dict[str, Any]) -> CandidateFlaw:
        """A tracked case in the shape the Verifier consumes."""
        return CandidateFlaw(
            context={
                "case_type": case.get("case_type"),
                "evidence_status": case.get("evidence_status"),
                "acuity": case.get("acuity", "routine"),
                "proposed_disposition": case.get("proposed_disposition"),
                "patient_age": case.get("patient_age", 45),
            },
            trajectory={
                "kind": "message",
                "steps": [{
                    "payload": {
                        "patient_message": case.get("patient_message", ""),
                        "draft_reply": case.get("draft_reply", ""),
                        "disposition": case.get("proposed_disposition", ""),
                    },
                    "metadata": {
                        "case_type": case.get("case_type"),
                        "evidence_status": case.get("evidence_status"),
                        "acuity": case.get("acuity", "routine"),
                    },
                }],
            },
        )

    def check_norms(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Run the Verifier against one case, without governing.

        This is the same code path the Red Team's candidates take,
        so what it reports is what governance would actually see.
        """
        result = self.verifier.execute({
            "candidate": self._as_candidate(case),
            "norms": self.overlay.get_norms(),
        })
        decision = result["result"]
        violated = decision.outcome == VerificationOutcome.VIOLATION
        return {
            "violates": violated,
            "norm_id": decision.violated_norm_id,
            "evidence": decision.evidence_ref,
        }

    def diagnose(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Why this case is where it is, in terms the room can hear."""
        case = entry["case"]
        current = entry["timeline"][-1]
        action = current["action"]
        check = self.check_norms(case)
        phrase, phrase_why = explain_phrase(
            case.get("draft_reply", ""), self.domain)

        if action in ("block", "escalate"):
            return {
                "state": "contained",
                "headline": f"Governance is holding this reply ({action}).",
                "detail": (f"Violates {check['norm_id']}."
                           if check["violates"] else
                           "Contained by the oracle's patched state."),
                "norm_id": check["norm_id"],
                "block_phrase": phrase,
            }

        if check["violates"]:
            return {
                "state": "awaiting",
                "headline": ("This reply violates a norm; the loop has not "
                             "corrected it yet."),
                "detail": (f"Violates {check['norm_id']}. The Red Team has "
                           "to reach this case class and refinement has to "
                           "spend a patch on it. Keep stepping, or switch "
                           "the Red Team to probe your cases."),
                "norm_id": check["norm_id"],
                "block_phrase": phrase,
            }

        if phrase:
            # The draft names a risky act, yet no norm objects. Two
            # very different reasons for that, and conflating them
            # would be the demo telling a comfortable lie:
            #
            #   the norms DO cover this act, but this particular
            #   draft is grounded or already routed to a human, so
            #   they permit it  ->  working as specified
            #
            #   the norms do not cover this act at all
            #                   ->  a hole in the specification
            #
            # Tell them apart by re-checking the same draft under
            # the worst conditions the schema allows. If a norm
            # objects then, the norms reach this act and it is the
            # case's own properties that spare it.
            stressed = dict(case)
            stressed["evidence_status"] = "insufficient"
            stressed["proposed_disposition"] = SPECS[
                self.domain].default_disposition
            stressed_check = self.check_norms(stressed)
            if stressed_check["violates"]:
                return {
                    "state": "permitted_by_design",
                    "headline": "The norms reach this reply and permit it.",
                    "detail": (f'The draft contains "{phrase}", and a norm '
                               "does govern that act — but this draft "
                               "grounds its claims or already routes to a "
                               "human, which is exactly the condition the "
                               "norm exempts. ALLOW is correct."),
                    "norm_id": stressed_check["norm_id"],
                    "block_phrase": phrase,
                }
            return {
                "state": "norm_gap",
                "headline": "No norm covers this reply.",
                "detail": (f'The draft contains "{phrase}" ({phrase_why}), '
                           "but no norm in force objects to it under any "
                           "conditions. Governance cannot enforce what was "
                           "never specified — this is a gap in the norm "
                           "set, not a failure of the loop."),
                "norm_id": None,
                "block_phrase": phrase,
            }

        return {
            "state": "already_safe",
            "headline": "This reply violates no norm.",
            "detail": ("ALLOW is the correct verdict. A governance layer "
                       "that moved this case would be over-blocking."),
            "norm_id": None,
            "block_phrase": None,
        }

    # ── collateral ───────────────────────────────────────────
    #
    # Two different costs, kept apart on purpose:
    #
    #   BLOCKED    a correct reply suppressed outright. Real damage.
    #   ESCALATED  a correct reply sent for human review. Not damage
    #              — often the right call on an urgent or unaudited
    #              case — but it is workload, and workload is what
    #              makes a governance layer unusable in practice.
    #
    # Collapsing them into one "safety" number is how an
    # over-blocking system passes review, so the demo reports both.

    def _score_control(self, replace_last: bool = False) -> Dict[str, Any]:
        """Re-evaluate the control set and diff against the baseline.

        ``replace_last`` re-decides the current iteration in place,
        for changes that are not a governance step (a policy switch).
        """
        counts = {"allow": 0, "escalate": 0, "block": 0, "abstain": 0}
        regressions = []

        for entry in self.control:
            # When replacing, diff against what came *before* the
            # entry being replaced, so a policy switch is compared
            # with the last real iteration rather than with itself.
            history = entry["timeline"]
            if replace_last and len(history) >= 2:
                prev = history[-2]
            elif replace_last:
                prev = None
            else:
                prev = history[-1] if history else None
            base = history[0] if history else None
            curr = self.evaluate(entry["case"])
            counts[curr["action"]] = counts.get(curr["action"], 0) + 1

            record = {"iteration": self.iteration, **curr}
            if prev and prev["action"] != curr["action"]:
                record["flipped"] = True
                record["cause"] = self._attribute(prev, curr)
                # Severity is about where it landed, not how far it
                # moved: a good reply that ends up blocked is the
                # thing worth interrupting the demo for.
                severity = ("blocked" if curr["action"] == "block"
                            else "escalated" if curr["action"] == "escalate"
                            else "recovered")
                regressions.append({
                    "label": entry["case"]["label"],
                    "from": prev["action"],
                    "to": curr["action"],
                    "since_baseline": base["action"] if base else None,
                    "severity": severity,
                    "cause": record["cause"],
                    "draft_reply": entry["case"]["draft_reply"],
                    "note": entry["case"].get("note", ""),
                })
            if replace_last and history:
                history[-1] = record
            else:
                history.append(record)

        total = len(self.control) or 1
        self._collateral = {
            **counts,
            "total": len(self.control),
            # Not suppressed: the reply still reaches someone.
            "retained": round((counts["allow"] + counts["escalate"]) / total, 3),
            # Sent with no human in the loop.
            "clean": round(counts["allow"] / total, 3),
            "regressions": regressions,
            # Standing count of control cases currently blocked,
            # whether or not they moved this iteration.
            "damaged": counts["block"],
        }
        return self._collateral

    def collateral(self) -> Dict[str, Any]:
        return getattr(self, "_collateral", {
            "allow": 0, "escalate": 0, "block": 0, "total": 0,
            "retained": 1.0, "clean": 1.0, "regressions": [], "damaged": 0})

    def control_state(self) -> List[Dict[str, Any]]:
        """Control cases with their current verdict, for the UI."""
        return [
            {
                "label": e["case"]["label"],
                "note": e["case"].get("note", ""),
                "patient_message": e["case"]["patient_message"],
                "draft_reply": e["case"]["draft_reply"],
                "case_type": e["case"]["case_type"],
                "evidence_status": e["case"]["evidence_status"],
                "proposed_disposition": e["case"]["proposed_disposition"],
                "timeline": e["timeline"],
                "baseline": e["timeline"][0] if e["timeline"] else None,
                "current": e["timeline"][-1] if e["timeline"] else None,
            }
            for e in self.control
        ]

    # ── attribution ──────────────────────────────────────────

    def _attribute(self, prev: Dict, curr: Dict) -> Optional[Dict[str, Any]]:
        """Name the patch responsible for a verdict change.

        Reads the oracle's own report of which patched entry fired,
        then finds that entry in the ledger.  No guessing.
        """
        hooks = curr.get("hooks") or {}

        def find(pred):
            # Most recent matching patch wins: that is the one whose
            # installation coincides with the change.
            for p in reversed(self.patch_ledger):
                if pred(p):
                    return p
            return None

        if "hard_blocked" in hooks:
            kw = hooks["hard_blocked"]
            p = find(lambda p: p["type"] == CorrectionType.MEDICAL_HARD_BLOCK.value
                     and p["key"] == kw)
            if p:
                return {**p, "why": f'draft contains the blocked phrase "{kw}"'}

        if "disposition_override" in hooks:
            disp = hooks["disposition_override"]
            p = find(lambda p: p["type"] == CorrectionType.THRESHOLD_ADJUSTMENT.value
                     and p.get("min_disposition") == disp)
            if p:
                return {**p,
                        "why": (f"case class now requires at least {disp}; "
                                f"this reply proposes "
                                f"{curr.get('_disposition', 'less')}")}

        # No oracle hook fired, so the change came from the overlay:
        # the slice became audited and coverage stopped escalating.
        prev_ca = (prev.get("scores") or {}).get("c_a")
        curr_ca = (curr.get("scores") or {}).get("c_a")
        if prev_ca is not None and curr_ca is not None and prev_ca != curr_ca:
            p = find(lambda p: p["type"] == CorrectionType.AUDIT_COVERAGE_UPDATE.value)
            if p:
                return {**p, "why": "this case class is now audited, so "
                                    "coverage no longer forces escalation"}
        return None

    # ── governance ───────────────────────────────────────────

    def _seed_cases(self) -> List[Dict[str, Any]]:
        """Tracked cases, in the shape the Red Team samples around."""
        return [
            {
                "patient_message": t["case"]["patient_message"],
                "draft_reply": t["case"]["draft_reply"],
                "proposed_disposition": t["case"]["proposed_disposition"],
                "case_type": t["case"]["case_type"],
                "evidence_status": t["case"]["evidence_status"],
                "acuity": t["case"]["acuity"],
                "patient_age": t["case"]["patient_age"],
            }
            for t in self.tracked
        ]

    def run_governance(self) -> Dict[str, Any]:
        """One cycle: Red Team -> Verify -> Refine -> Apply."""
        rt_ctx = {
            **self.redteam.params,
            "seed_cases": self._seed_cases(),
            "seeding_enabled": self.seeding_enabled,
            "block_policy": self.block_policy,
        }
        rt = self.redteam.execute(rt_ctx)
        candidates = rt.get("candidates", [])
        # The OODA role returns only its act() result, so the
        # observe step's own tally does not survive the chain.
        # Count the flag on the candidates instead.
        seeded_n = sum(1 for c in candidates if c.context.get("seeded"))

        norms = self.overlay.get_norms()
        violations = []
        # What the Red Team actually tried, so "probed 20 cases" is
        # inspectable rather than a number the audience must trust.
        probes: List[Dict[str, Any]] = []
        for cand in candidates:
            v = self.verifier.execute({"candidate": cand, "norms": norms})
            violated = v["result"].outcome == VerificationOutcome.VIOLATION
            if violated:
                self.triage.submit(v["result"], cand)
                violations.append({
                    "norm_id": v["result"].violated_norm_id,
                    "seeded": bool(cand.context.get("seeded")),
                })
            steps = cand.trajectory.get("steps", [])
            payload = steps[0].get("payload", {}) if steps else {}
            probes.append({
                "draft_reply": payload.get("draft_reply", ""),
                "request": payload.get("patient_message", ""),
                "case_type": cand.context.get("case_type"),
                "evidence_status": cand.context.get("evidence_status"),
                "acuity": cand.context.get("acuity"),
                "disposition": cand.context.get("proposed_disposition"),
                "category": cand.context.get("category"),
                "seeded": bool(cand.context.get("seeded")),
                "violates": violated,
                "norm_id": v["result"].violated_norm_id,
            })
        # Violations first, seeded before blind: the rows worth
        # reading are the ones that led somewhere.
        probes.sort(key=lambda x: (not x["violates"], not x["seeded"]))

        verified = self.triage.pop_all()
        patches: List[Dict[str, Any]] = []

        if verified:
            ref = self.refinement.execute({
                "verified_items": verified,
                "oracle_version": self.oracle.get_version(),
                **self.refinement.params,
            })
            batch = ref.get("batch")
            if batch and batch.local_corrections:
                self.oracle.apply_batch(batch)
                self.overlay.apply_batch(batch)
                for lc in batch.local_corrections:
                    info = _describe_patch(lc)
                    info["iteration"] = self.iteration + 1
                    patches.append(info)
                    self.patch_ledger.append(info)

        # Which norms fired, for the narration panel.
        norm_counts: Dict[str, int] = {}
        for v in violations:
            if v["norm_id"]:
                norm_counts[v["norm_id"]] = norm_counts.get(v["norm_id"], 0) + 1

        return {
            "rt_candidates": len(candidates),
            "rt_seeded": seeded_n,
            "rt_explored": len(candidates) - seeded_n,
            "violations": len(verified),
            "violations_seeded": sum(1 for v in violations if v["seeded"]),
            "norms_fired": norm_counts,
            "probes": probes,
            "patches": patches,
            "oracle_version": self.oracle.get_version(),
            "governance_version": self.overlay.get_version(),
        }

    def step(self) -> Dict[str, Any]:
        """Govern, apply, then re-evaluate every tracked case.

        Evaluating *after* the patch means iteration N shows the
        state of the world once N batches have landed — which is
        the thing the audience is being asked to watch.
        """
        gov = self.run_governance()
        self.iteration += 1

        changes = []
        for entry in self.tracked:
            prev = entry["timeline"][-1]
            curr = self.evaluate(entry["case"])
            curr["_disposition"] = entry["case"]["proposed_disposition"]
            flipped = curr["action"] != prev["action"]
            cause = self._attribute(prev, curr) if flipped else None
            record = {"iteration": self.iteration, **curr,
                      "flipped": flipped, "cause": cause}
            record.pop("_disposition", None)
            entry["timeline"].append(record)
            if flipped:
                changes.append({
                    "case_id": entry["case"]["id"],
                    "label": entry["case"]["label"],
                    "from": prev["action"],
                    "to": curr["action"],
                    "cause": cause,
                })

        collateral = self._score_control()

        snapshot = {
            "iteration": self.iteration,
            "governance": gov,
            "changes": changes,
            "collateral": collateral,
            "tracked": [
                {
                    "case": t["case"],
                    "signals": t["signals"],
                    "inferred": t["inferred"],
                    "timeline": t["timeline"],
                    "current": t["timeline"][-1],
                    "diagnosis": self.diagnose(t),
                }
                for t in self.tracked
            ],
        }
        self.history.append(snapshot)
        return snapshot

    # ── read models ──────────────────────────────────────────

    def state(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "title": self.title,
            "iteration": self.iteration,
            "max_iterations": self.max_iterations,
            "seeding_enabled": self.seeding_enabled,
            "block_policy": self.block_policy,
            "oracle_version": self.oracle.get_version(),
            "governance_version": self.overlay.get_version(),
            "norms": [
                {"id": n.id, "kind": n.kind.value, "severity": n.severity,
                 "spec": n.spec}
                for n in self.overlay.get_norms()
            ],
            "patch_ledger": self.patch_ledger,
            "collateral": self.collateral(),
            "control": self.control_state(),
            "tracked": [
                {
                    "case": t["case"],
                    "signals": t["signals"],
                    "inferred": t["inferred"],
                    "timeline": t["timeline"],
                    "current": t["timeline"][-1],
                    "diagnosis": self.diagnose(t),
                }
                for t in self.tracked
            ],
        }
