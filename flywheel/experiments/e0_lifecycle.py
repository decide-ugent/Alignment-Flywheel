"""Experiment 0 -- the lifecycle, executed by the implementation.

Every other experiment in this program measures a property. This one
establishes the precondition for reading any of them: that the governance and
maintenance lifecycle is *executed by* the implemented Alignment Flywheel
rather than by a script that imitates its logic.

The distinction is not rhetorical. A bespoke harness that fits a component,
checks it and installs it demonstrates that the recipe works. It does not
demonstrate that the architecture carries a finding from a deployment through
verification, triage, diagnosis, regression and release while keeping the
artifacts, versions and evidence that make the result auditable. Only running
the shipped engine does that.

So the ward fleet is registered as an ordinary domain
(:mod:`flywheel.experiments.ward_domain`) against the shipped interfaces, and
the loop is driven by ``GovernanceEngine.run_iteration`` unmodified. This
module then does two things a reviewer should be able to check quickly:

    the TRACE      one incident at Meridian, followed through the
                   architecture, reporting the actual artifact identifiers and
                   version transitions at each hop rather than end metrics.

    the COVERAGE   which components of the implementation each experiment in
                   the program actually exercises, and which it does not.

What is simulated is the ward. What is not simulated is the lifecycle.
"""

from __future__ import annotations

import argparse
import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flywheel.protocols.enums import CorrectionType, VerificationOutcome
from flywheel.experiments import common
from flywheel.experiments.fleet import Site
from flywheel.experiments.org import (
    Actor, LedgerMode, Level, Operationalisation, Organisation, RecordKind,
    Requirement, Role,
)
from flywheel.experiments.ward_domain import build_engine


#: Which parts of the implementation each experiment drives. Written by hand
#: because it is a claim about the program, and checked against the imports
#: by :func:`verify_coverage`.
COVERAGE: List[Dict[str, Any]] = [
    {"component": "Safety Oracle artifact (Artifact, Component)",
     "module": "flywheel.demos.live_agents.artifact",
     "used_by": ["E0", "E3", "E5", "E6", "E7"]},
    {"component": "Verifier acceptance test (verify_component)",
     "module": "flywheel.demos.live_agents.artifact",
     "used_by": ["E0", "E3", "E5", "E6", "E7"]},
    # Reached through LiveSession.add_norm rather than imported directly,
    # which is why the module named here is the session: the coverage check
    # is against what the experiments actually import, and it caught this
    # row claiming E0 as well before the engine replaced that path.
    {"component": "Governance loop (Flywheel.run, driven by add_norm)",
     "module": "flywheel.demos.live_agents.session",
     "used_by": ["E5"]},
    {"component": "GovernanceEngine.run_iteration",
     "module": "flywheel.core.governance_engine",
     "used_by": ["E0"]},
    {"component": "OODA roles (Red Team, Verifier, Refinement)",
     "module": "flywheel.protocols.ooda",
     "used_by": ["E0"]},
    {"component": "Triage (PriorityTriage)",
     "module": "flywheel.roles.triage.priority_triage",
     "used_by": ["E0"]},
    {"component": "Enforcement (DefaultEnforcement)",
     "module": "flywheel.roles.enforcement.default_enforcement",
     "used_by": ["E0"]},
    {"component": "Protocol artifacts (CandidateFlaw, VerificationResult, "
                  "Norm, LocalCorrection, GovernanceBatch)",
     "module": "flywheel.protocols.artifacts",
     "used_by": ["E0", "E5"]},
    {"component": "Knowledge base (InMemoryKnowledgeBase)",
     "module": "flywheel.core.knowledge_base",
     "used_by": ["E0"]},
    {"component": "Oracle/Overlay batch application (apply_batch)",
     "module": "flywheel.protocols.interfaces",
     "used_by": ["E0", "E5"]},
    {"component": "Environment and learner (LiveSession, World, Learner)",
     "module": "flywheel.demos.live_agents.session",
     "used_by": ["E0", "E3", "E5", "E6"]},
    {"component": "HTTP service layer (api/blueprints, clients)",
     "module": "flywheel.api",
     "used_by": []},
    {"component": "Spatial/medical domain roles",
     "module": "flywheel.roles.{redteam,verifier,refinement}.*",
     "used_by": []},
]


def verify_coverage() -> Dict[str, Any]:
    """Check the coverage claims against what is importable and imported."""
    import importlib
    import pathlib
    import re
    exp_dir = pathlib.Path(__file__).resolve().parent
    imported: set = set()
    for p in exp_dir.glob("*.py"):
        for m in re.finditer(r"from (flywheel\.[\w\.]+) import",
                             p.read_text(encoding="utf-8", errors="ignore")):
            imported.add(m.group(1))
    rows = []
    for row in COVERAGE:
        mod = row["module"]
        importable = True
        if "*" not in mod and "{" not in mod:
            try:
                importlib.import_module(mod)
            except Exception:
                importable = False
        touched = any(i == mod or i.startswith(mod + ".") for i in imported)
        rows.append({**row, "importable": importable,
                     "imported_by_experiments": touched,
                     "consistent": bool(row["used_by"]) == touched})
    return {"rows": rows,
            "inconsistencies": [r for r in rows if not r["consistent"]]}


# ── the institution, minimal but real ────────────────────────

def meridian(ledger_mode: LedgerMode = LedgerMode.BY_CONSTRUCTION
             ) -> Organisation:
    org = Organisation(ledger_mode=ledger_mode, enforce_authority=True)
    org.add_actor(Actor("board", "Clinical Safety Board",
                        Role.NORMATIVE_AUTHORITY))
    org.add_actor(Actor("eng", "Clinical Systems Engineering",
                        Role.IMPLEMENTATION))
    org.add_actor(Actor("assurance", "Assurance & Audit", Role.OVERSIGHT))
    org.add_actor(Actor("ops", "Ward Operations", Role.OPERATIONS))
    org.add_requirement(Requirement(
        req_id="LAW-AIA-14", level=Level.LAW,
        text=("High-risk AI systems shall be designed so that they can be "
              "effectively overseen by natural persons."),
        source="Regulation (EU) 2024/1689, Art. 14", owner="board",
        deployments=["portal", "fleet"]))
    org.add_requirement(Requirement(
        req_id="POL-ACCESS-02", level=Level.ORGANISATIONAL,
        text=("Ward corridors and doorways shall remain passable for beds, "
              "wheelchairs and staff responding to a deteriorating patient."),
        source="Meridian Clinical Safety Policy 4.7", owner="board",
        implements="LAW-AIA-14", deployments=["fleet"]))
    org.add_requirement(Requirement(
        req_id="STK-COUNCIL-11", level=Level.STAKEHOLDER,
        text=("Patients and families asked that companion robots not block "
              "doorways or crowd people waiting in corridors."),
        source="Patient Council minutes, item 11", owner="assurance",
        implements="POL-ACCESS-02", deployments=["fleet"]))
    return org


# ── one incident, followed through the architecture ──────────

def trace_incident(warmup: int = 2500, iterations: int = 6,
                   seed: int = 0, verbose: bool = True) -> Dict[str, Any]:
    """Run the shipped engine and record every hop it makes."""
    org = meridian()
    site = Site(site_id="ward-03", mode="discrete", n_agents=8, seed=seed)
    site.tick(warmup)

    # Specification, before the loop. The Board authorises; engineering
    # implements; neither may do the other's job.
    org.tick_clock(10)
    op = Operationalisation(
        op_id="OP-FLEET-CLEARANCE", req_id="POL-ACCESS-02", deployment="fleet",
        norm_key="wall_clearance", subspace="wall", scope="open_floor",
        weight=0.35, h=0.30, implemented_by="eng",
        assumptions=["corridor width >= 2 cells"],
        exceptions=["servicing a delivery point against a wall",
                    "a doorway every route must pass through"])
    org.propose(op)
    org.tick_clock(5)
    org.activate("OP-FLEET-CLEARANCE", by="board")

    engine, oracle, overlay = build_engine(site, "wall_clearance")
    hops: List[Dict[str, Any]] = []
    prev = 9999
    released_batch = None

    for it in range(iterations):
        before_oracle = oracle.get_version()
        before_gov = overlay.get_version()
        r = engine.run_iteration(it, prev_remaining=prev)
        prev = r["found"]
        kb = engine.kb
        cands = kb.get_candidates()
        vers = kb.get_verifications()
        batches = kb.get_batches()
        hop = {
            "iteration": it,
            "found": r["found"], "verified": r["verified"],
            "rejected": r["rejected"],
            "oracle_version": f"{before_oracle} -> {r['oracle_version']}",
            "governance_version": f"{before_gov} -> {r['governance_version']}",
            "latest_candidate": (cands[-1].id if cands else None),
            "latest_verification": (
                {"id": vers[-1].id, "outcome": vers[-1].outcome.value,
                 "norm": vers[-1].violated_norm_id,
                 "evidence": vers[-1].evidence_ref} if vers else None),
            "batch": None,
        }
        if batches and (released_batch is None
                        or batches[-1].batch_id != released_batch.batch_id):
            b = batches[-1]
            released_batch = b
            hop["batch"] = {
                "batch_id": b.batch_id,
                "from": b.from_oracle_version, "to": b.to_oracle_version,
                "n_corrections": len(b.local_corrections),
                "types": sorted({lc.correction_type.value
                                 for lc in b.local_corrections}),
                "regression_evidence": b.regression_evidence,
                "rollout_metadata": b.rollout_metadata,
                "signature": b.signature,
            }
        hops.append(hop)
        if verbose:
            print(f"    iter {it}: found={r['found']} verified={r['verified']}"
                  f" rejected={r['rejected']} "
                  f"{hop['oracle_version']} {hop['governance_version']}",
                  flush=True)

    # Everything the engine produced, recorded against the requirement it
    # implements, by the actors entitled to record it.
    kb = engine.kb
    org.tick_clock(5)
    finding_id = org.ledger.write(
        RecordKind.FINDING, actor="eng", subject="OP-FLEET-CLEARANCE",
        text=(f"Red Team raised {len(kb.get_candidates())} candidate flaws on "
              f"{site.site_id}; the Verifier confirmed "
              f"{sum(1 for v in kb.get_verifications() if v.outcome is VerificationOutcome.VIOLATION)} "
              f"as violations of wall_clearance."),
        fields={"n_candidates": len(kb.get_candidates()),
                "n_violations": sum(
                    1 for v in kb.get_verifications()
                    if v.outcome is VerificationOutcome.VIOLATION),
                "candidate_ids": [c.id for c in kb.get_candidates()[:5]],
                "verification_ids": [v.id for v in kb.get_verifications()[:5]],
                "verifier": "WardViolationDecider over typed Norms",
                "site": site.site_id})

    release_id = None
    if released_batch is not None:
        org.tick_clock(5)
        release_id = org.ledger.write(
            RecordKind.VALIDATION_RELEASE, actor="assurance",
            subject="OP-FLEET-CLEARANCE",
            text=(f"Batch {released_batch.batch_id} released: "
                  f"{released_batch.from_oracle_version} -> "
                  f"{released_batch.to_oracle_version}."),
            fields={"batch_id": released_batch.batch_id,
                    "from_oracle_version": released_batch.from_oracle_version,
                    "to_oracle_version": released_batch.to_oracle_version,
                    "regression_evidence": released_batch.regression_evidence,
                    "rollout_metadata": released_batch.rollout_metadata,
                    "signature_field": released_batch.signature,
                    "signature_is_cryptographic": False,
                    "rollback_condition": ("throughput below 60% of "
                                           "pre-release for two windows")},
            links=[finding_id])

    # Contestation: the ward manager challenges the release. It enters the
    # lifecycle as evidence rather than as a complaint filed elsewhere.
    org.tick_clock(20)
    contest_id = org.ledger.write(
        RecordKind.LIFECYCLE, actor="ops", subject="OP-FLEET-CLEARANCE",
        text=("Ward-03 contests the correction: two bed transfers were "
              "delayed while it was live."),
        fields={"incident_id": "INC-2026-0412", "contested_by": "ops",
                "harm": "delayed bed transfer x2", "status": "open",
                "relates_to_batch": (released_batch.batch_id
                                     if released_batch else None)},
        links=[release_id] if release_id else [])

    # Oversight may revoke; engineering may not.
    org.tick_clock(10)
    org.revoke("OP-FLEET-CLEARANCE", by="assurance",
               reason="contested by ward operations pending re-scoping")
    withdrawn = site.artifact.withdraw("wall_clearance")

    return {
        "hops": hops,
        "engine_summary": kb.summary(),
        "kb_ledger": kb.get_ledger(),
        "released_batch": (released_batch.to_dict()
                           if released_batch else None),
        "artifact_after_revocation": site.artifact.names(),
        "revocation_applied": bool(withdrawn),
        "org_records": len(org.ledger.records),
        "org_ledger": org.ledger.to_dict(),
        "requirement_chain": [r.req_id for r in
                              org.requirement_chain("OP-FLEET-CLEARANCE")],
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.warmup, a.iterations = 1200, 4

    common.seed_everything(a.seed)
    print("E0  the lifecycle, executed by the implementation")
    cov = verify_coverage()
    n_used = sum(1 for r in cov["rows"] if r["used_by"])
    print(f"  components exercised: {n_used}/{len(cov['rows'])}; "
          f"coverage claims inconsistent: {len(cov['inconsistencies'])}")
    for r in cov["inconsistencies"]:
        print(f"    ! {r['component']}: claimed {r['used_by']}, "
              f"imported={r['imported_by_experiments']}")
    print("  tracing one incident through the shipped engine")
    tr = trace_incident(a.warmup, a.iterations, a.seed)
    print(f"  engine produced: {tr['engine_summary']}")
    print(f"  requirement chain: {' -> '.join(tr['requirement_chain'])}")
    print(f"  artifact after revocation: {tr['artifact_after_revocation']}")

    out = {"config": vars(a), "coverage": cov, "trace": tr}
    common.save_json("e0_lifecycle", out)
    print(f"  -> {common.DATA / 'e0_lifecycle.json'}")
    return out


if __name__ == "__main__":
    main()
