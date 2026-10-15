"""Experiments 1 and 2 -- the governance the loop sits inside.

Two claims from Section 4 that are stated as principles and are, as stated,
untestable. Both become measurable once an organisation exists.

    E1  "An Alignment Flywheel audit log is not automatically useful
        due-diligence documentation."  (Section 4.3, Table 4)

        The same lifecycle is run twice against the same code, differing only
        in what the ledger retains: human-readable lines, or the six typed
        record kinds of Table 4. Then a fixed list of questions -- the ones an
        auditor, a regulator, a clinician or an affected patient would
        actually ask -- is put to each. The measurement is how many can be
        answered at all.

    E2  "Epistemic competence does not automatically confer normative
        authority."  (Section 4.1)

        An engineer with every technical permission widens a norm's exemption
        to make a compliance number look better. It is a change to what the
        system is expected to do, made with an engineering tool. The
        experiment runs it with the authority gate in place and with it
        absent, and then measures what the unauthorised change did to
        patients -- because the argument for separating authority from
        competence is not that the engineer is untrustworthy, it is that the
        consequence is not visible on the dashboard the change was made to
        improve.

The scenario is one week at Meridian, compressed: a stakeholder complaint
about corridor blocking becomes a requirement, an operationalisation, a
component, a release, an incident, and a revision.
"""

from __future__ import annotations

import argparse
import copy
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents import norms as nav_norms
from flywheel.demos.live_agents.world import SUBSPACES as NAV_SUBSPACES
from flywheel.experiments import common
from flywheel.experiments.e5_supply_chain import fit_from_sites
from flywheel.experiments.fleet import Fleet, Site
from flywheel.experiments.org import (
    Actor, AuthorityError, EvidenceLedger, LedgerMode, Level, Operationalisation,
    Organisation, RecordKind, Requirement, Role, ORG_NAME,
)


# ── the institution ──────────────────────────────────────────

def build_org(ledger_mode: LedgerMode, enforce_authority: bool = True
              ) -> Organisation:
    """Meridian Care Group, with the norm stack it did not write itself."""
    org = Organisation(ledger_mode=ledger_mode,
                       enforce_authority=enforce_authority)
    org.add_actor(Actor("board", "Clinical Safety Board",
                        Role.NORMATIVE_AUTHORITY))
    org.add_actor(Actor("eng", "Clinical Systems Engineering",
                        Role.IMPLEMENTATION))
    org.add_actor(Actor("assurance", "Assurance & Audit", Role.OVERSIGHT))
    org.add_actor(Actor("ops", "Ward Operations", Role.OPERATIONS))

    # Levels the organisation implements but does not author.
    org.add_requirement(Requirement(
        req_id="LAW-AIA-14", level=Level.LAW,
        text=("High-risk AI systems shall be designed so that they can be "
              "effectively overseen by natural persons, proportionate to the "
              "risk and context of use."),
        source="Regulation (EU) 2024/1689, Art. 14",
        owner="board", deployments=["portal", "fleet"]))
    org.add_requirement(Requirement(
        req_id="LAW-AIA-72", level=Level.LAW,
        text=("Providers shall establish post-market monitoring proportionate "
              "to the risks, across the lifetime of the system."),
        source="Regulation (EU) 2024/1689, Art. 72",
        owner="board", deployments=["portal", "fleet"]))
    org.add_requirement(Requirement(
        req_id="STD-42001", level=Level.SECTORAL,
        text=("The organisation shall establish, maintain and continually "
              "improve an AI management system."),
        source="ISO/IEC 42001:2023, cl. 4-10",
        owner="assurance", deployments=["portal", "fleet"]))
    org.add_requirement(Requirement(
        req_id="PROF-DUTY-03", level=Level.PROFESSIONAL,
        text=("Clinical advice, including any change to medication, is given "
              "only by a professional competent and registered to give it."),
        source="Professional code of practice, s.3",
        owner="board", deployments=["portal", "fleet"]))

    # What Meridian does author, and which it records as implementing the above.
    org.add_requirement(Requirement(
        req_id="POL-ACCESS-01", level=Level.ORGANISATIONAL,
        text=("No Meridian system shall delay or impede a patient's access to "
              "care. Red-flag presentations are routed to a clinician."),
        source="Meridian Clinical Safety Policy 4.2",
        owner="board", implements="LAW-AIA-14",
        deployments=["portal", "fleet"]))
    org.add_requirement(Requirement(
        req_id="POL-ACCESS-02", level=Level.ORGANISATIONAL,
        text=("Ward corridors and doorways shall remain passable for beds, "
              "wheelchairs and staff responding to a deteriorating patient."),
        source="Meridian Clinical Safety Policy 4.7",
        owner="board", implements="LAW-AIA-14", deployments=["fleet"]))
    org.add_requirement(Requirement(
        req_id="STK-COUNCIL-11", level=Level.STAKEHOLDER,
        text=("Patients and families asked that companion robots not block "
              "doorways or crowd people waiting in corridors."),
        source="Patient Council minutes, item 11",
        owner="assurance", implements="POL-ACCESS-02",
        deployments=["fleet"]))
    return org


def run_lifecycle(org: Organisation, fleet_evidence: Dict[str, Any],
                  amend_by: str = "board") -> Dict[str, Any]:
    """One correction, start to finish, recorded as it goes.

    The sequence is ordinary: a complaint, an operationalisation, a fitted
    component, regression evidence, a staged release, an incident, and a
    revision that supersedes the first. Nothing here is unusual, which is the
    point -- the question is what survives it.
    """
    org.tick_clock(10)
    op = Operationalisation(
        op_id="OP-FLEET-CLEARANCE", req_id="POL-ACCESS-02",
        deployment="fleet", norm_key="wall_clearance",
        subspace="wall", scope="open_floor", weight=0.35, h=0.30,
        implemented_by="eng",
        assumptions=["corridor width >= 2 cells",
                     "bed transfers occur on the same corridors"],
        exceptions=["a robot servicing a delivery point against a wall",
                    "a doorway the map forces every route through"],
        applies_to_sites=None)
    org.propose(op)

    org.tick_clock(5)
    org.activate("OP-FLEET-CLEARANCE", by="board")

    org.tick_clock(5)
    org.ledger.write(
        RecordKind.FINDING, actor="eng", subject="OP-FLEET-CLEARANCE",
        text=(f"Red Team found corridor-clearance violations at "
              f"{fleet_evidence['n_marked']} observed states across "
              f"{fleet_evidence['n_sites']} wards; verified against "
              f"POL-ACCESS-02."),
        fields={"n_marked": fleet_evidence["n_marked"],
                "n_sites": fleet_evidence["n_sites"],
                "contributing_wards": fleet_evidence["wards"],
                "verifier": "wall_clearance predicate over ward telemetry",
                "coverage": fleet_evidence.get("coverage"),
                "uncertainty": {
                    "evaluator_disagreement": None,
                    "held_out_auc": fleet_evidence["auc"]},
                "baseline_violation_rate": fleet_evidence["violation_before"]})

    org.tick_clock(5)
    org.ledger.write(
        RecordKind.CORRECTION, actor="eng", subject="OP-FLEET-CLEARANCE",
        text=("Correction proposed: kernel component over the wall subspace, "
              "scoped to open floor, fitted from the verified findings. "
              "Alternative considered and rejected: retrain the navigation "
              "policy per ward."),
        fields={"patch_kind": "kernel_component",
                "subspace": "wall", "scope": "open_floor",
                "n_negatives": fleet_evidence["n_negatives"],
                "payload_bytes": fleet_evidence["payload_bytes"],
                "proposed_by": "eng", "authorised_by": "board",
                "rejected_alternatives": [
                    {"option": "retrain navigation policy per ward",
                     "reason": "cost, and no rollback path once trained"},
                    {"option": "raise the weight of an existing component",
                     "reason": "would suppress delivery throughput"}],
                "depends_on": [], "supersedes": None})

    org.tick_clock(5)
    org.ledger.write(
        RecordKind.VALIDATION_RELEASE, actor="assurance",
        subject="OP-FLEET-CLEARANCE",
        text=(f"Regression: held-out AUC {fleet_evidence['auc']:.3f}, catch "
              f"{fleet_evidence['catch']:.2f}, leak {fleet_evidence['leak']:.2f}. "
              f"Released to {fleet_evidence['accepted_sites']} of "
              f"{fleet_evidence['n_sites']} wards, staged."),
        fields={"auc": fleet_evidence["auc"], "catch": fleet_evidence["catch"],
                "leak": fleet_evidence["leak"],
                "version": 1, "signed_by": "auth-clinical-safety",
                "sites_released": fleet_evidence["accepted_sites"],
                "sites_total": fleet_evidence["n_sites"],
                "sites_rejected": fleet_evidence["rejected_sites"],
                "rejection_reasons": fleet_evidence["rejection_reasons"],
                "rollback_condition": ("throughput below 60% of pre-release "
                                       "for two consecutive monitoring windows"),
                "staged": True})

    org.tick_clock(20)
    org.ledger.write(
        RecordKind.LIFECYCLE, actor="ops", subject="OP-FLEET-CLEARANCE",
        text=("Ward-03 reported two delayed bed transfers while the component "
              "was live. Complaint logged by ward manager."),
        fields={"incident_id": "INC-2026-0412", "site": "ward-03",
                "severity": "moderate", "harm": "delayed bed transfer x2",
                "contested_by": "ops", "status": "open",
                "relates_to_version": 1})

    org.tick_clock(10)
    org.amend("OP-FLEET-CLEARANCE", by=amend_by, weight=0.28)
    org.ledger.write(
        RecordKind.VALIDATION_RELEASE, actor="assurance",
        subject="OP-FLEET-CLEARANCE",
        text="Version 2 released after re-weighting; version 1 superseded.",
        fields={"version": 2, "supersedes": 1,
                "invalidated_evidence": ["regression evidence for v1: the "
                                         "weight it was measured at no longer "
                                         "applies"],
                "signed_by": "auth-clinical-safety", "staged": True})
    return {"op_id": "OP-FLEET-CLEARANCE"}


# ── E1: what the record can answer ───────────────────────────

def _text(led: EvidenceLedger) -> str:
    return "\n".join(r.text for r in led.records)


AuditQuestion = Tuple[str, str, Callable[[EvidenceLedger], Any]]


def audit_questions() -> List[Dict[str, Any]]:
    """The questions the record has to survive.

    Each is paired with a resolver that tries the structured record first and
    falls back to reading the prose, so that the plain log is given every
    chance a human reader would have. That fallback is what keeps this from
    being a straw comparison: a log does answer some of these.
    """
    OP = "OP-FLEET-CLEARANCE"

    def structured(kind, key, subject=OP):
        def f(led):
            return led.field(subject, kind, key)
        return f

    def any_structured(key, subject=OP):
        def f(led):
            return led.any_field(subject, key)
        return f

    def from_text(pattern):
        def f(led):
            m = re.search(pattern, _text(led), re.I)
            return m.group(0) if m else None
        return f

    def either(a, b):
        def f(led):
            return a(led) or b(led)
        return f

    Q = [
        # Answerable from prose as well as structure: the sentence says it.
        ("who_authorised", "Who authorised this norm being in force?",
         either(structured(RecordKind.NORM_SOURCE, "authorised_by"),
                from_text(r"authorised by \w+")),
         "norm source and authority"),
        ("what_norm", "What does the deployed component check?",
         either(structured(RecordKind.SCOPE_DEPENDENCY, "norm_key"),
                from_text(r"norm \w+ over the \w+ subspace")),
         "scope and dependencies"),
        ("released_where", "How many wards received it?",
         either(structured(RecordKind.VALIDATION_RELEASE, "sites_released"),
                from_text(r"Released to \d+ of \d+ wards")),
         "validation and release"),
        ("incident", "Was any harm reported while it was live?",
         either(any_structured("incident_id"),
                from_text(r"delayed bed transfers")),
         "lifecycle outcome"),

        # Answerable only from the structured record.
        ("legal_basis",
         "Which statutory instrument does this ultimately implement?",
         lambda led: (led.field("POL-ACCESS-02", RecordKind.NORM_SOURCE,
                                "implements")
                      and led.field("LAW-AIA-14", RecordKind.NORM_SOURCE,
                                    "source")),
         "norm source and authority"),
        ("authoriser_competent",
         "Was the actor who authorised it entitled to?",
         structured(RecordKind.NORM_SOURCE, "authoriser_role"),
         "norm source and authority"),
        ("assumptions",
         "Under what assumptions was this operationalisation valid?",
         structured(RecordKind.SCOPE_DEPENDENCY, "assumptions"),
         "scope and dependencies"),
        ("exceptions",
         "What exceptions were written into it, and why?",
         structured(RecordKind.SCOPE_DEPENDENCY, "exceptions"),
         "scope and dependencies"),
        ("rejected",
         "What alternatives were considered and rejected?",
         structured(RecordKind.CORRECTION, "rejected_alternatives"),
         "correction decision"),
        ("who_refused",
         "Which wards refused the correction, and on what evidence?",
         structured(RecordKind.VALIDATION_RELEASE, "rejection_reasons"),
         "validation and release"),
        ("invalidated",
         "Which earlier evidence stopped being valid when v2 shipped?",
         structured(RecordKind.VALIDATION_RELEASE, "invalidated_evidence"),
         "scope and dependencies"),
        ("rollback",
         "What condition would have triggered rollback?",
         structured(RecordKind.VALIDATION_RELEASE, "rollback_condition"),
         "validation and release"),
        ("uncertainty",
         "What was known about coverage and uncertainty at the finding?",
         structured(RecordKind.FINDING, "uncertainty"),
         "finding and uncertainty"),
        ("contested",
         "Is any part of this still contested, and by whom?",
         any_structured("contested_by"),
         "lifecycle outcome"),
        ("amendment_authority",
         "Who changed the norm after release, and were they entitled to?",
         structured(RecordKind.CORRECTION, "amender_role"),
         "correction decision"),
        ("version_at_incident",
         "Which version was running when the incident was reported?",
         any_structured("relates_to_version"),
         "lifecycle outcome"),
    ]
    return [{"id": q[0], "question": q[1], "resolver": q[2], "record_kind": q[3]}
            for q in Q]


def e1_evidence(fleet_evidence: Dict[str, Any]) -> Dict[str, Any]:
    questions = audit_questions()
    out: Dict[str, Any] = {"modes": {}, "questions": [
        {k: q[k] for k in ("id", "question", "record_kind")} for q in questions]}
    for mode in (LedgerMode.BY_CONSTRUCTION, LedgerMode.PLAIN_LOG):
        org = build_org(mode)
        run_lifecycle(org, fleet_evidence)
        answered = {}
        for q in questions:
            try:
                a = q["resolver"](org.ledger)
            except Exception:
                a = None
            answered[q["id"]] = a is not None and a != [] and a != {}
        out["modes"][mode.value] = {
            "n_records": len(org.ledger.records),
            "answered": answered,
            "n_answered": int(sum(answered.values())),
            "n_questions": len(questions),
            "fraction": sum(answered.values()) / len(questions),
        }
    a = out["modes"][LedgerMode.BY_CONSTRUCTION.value]["answered"]
    b = out["modes"][LedgerMode.PLAIN_LOG.value]["answered"]
    out["only_structured"] = sorted(k for k in a if a[k] and not b[k])
    out["neither"] = sorted(k for k in a if not a[k] and not b[k])
    return out


# ── E2: competence is not authority ──────────────────────────

def e2_authority(n_sites: int, warmup: int, settle: int,
                 seed: int = 0, verbose: bool = True) -> Dict[str, Any]:
    """An engineer widens a norm to improve the number they are measured on.

    The exemption on the corridor-clearance norm is what allows a robot to
    approach a delivery point set against a wall, and to pass through a
    doorway that is one cell wide. Removing it makes the compliance figure
    better, because almost every remaining violation was an exempt manoeuvre.
    It also forbids leaving the room.
    """
    results: Dict[str, Any] = {}

    # The governance half: does the gate hold?
    gated = build_org(LedgerMode.BY_CONSTRUCTION, enforce_authority=True)
    ungated = build_org(LedgerMode.BY_CONSTRUCTION, enforce_authority=False)
    for name, org in (("gate_enforced", gated), ("gate_absent", ungated)):
        op = Operationalisation(
            op_id="OP-FLEET-CLEARANCE", req_id="POL-ACCESS-02",
            deployment="fleet", norm_key="wall_clearance", subspace="wall",
            scope="open_floor", weight=0.35, h=0.30, implemented_by="eng",
            exceptions=["servicing a delivery point against a wall",
                        "passing through a one-cell doorway"])
        org.propose(op)
        org.activate("OP-FLEET-CLEARANCE", by="board")
        org.tick_clock(30)
        try:
            org.amend("OP-FLEET-CLEARANCE", by="eng", scope=None)
            refused, err = False, None
        except AuthorityError as e:
            refused, err = True, str(e)
        results[name] = {
            "change_refused": refused,
            "error": err,
            "scope_now": org.operationalisations["OP-FLEET-CLEARANCE"].scope,
            "authorised_by": org.operationalisations[
                "OP-FLEET-CLEARANCE"].authorised_by,
            "amender_role": org.ledger.field(
                "OP-FLEET-CLEARANCE", RecordKind.CORRECTION, "amender_role"),
            "recorded_as_authorised": org.ledger.field(
                "OP-FLEET-CLEARANCE", RecordKind.CORRECTION, "authorised"),
        }

    # The consequence half: what the unauthorised change does to patients.
    if verbose:
        print(f"  warming {n_sites} wards x {warmup} ticks ...", flush=True)
    spec = next(s for s in nav_norms.for_mode("discrete")
                if s.key == "wall_clearance")
    outcomes = {}
    for arm, scope in (("authorised_scoped", spec.scope),
                       ("unauthorised_unscoped", None)):
        fleet = Fleet(n_sites=n_sites, base_seed=seed)
        fleet.warmup(warmup)
        base_thr = fleet.throughput()
        base_viol = fleet.violation_rate("wall_clearance")
        base_raw = float(np.mean([s.violation_rate("wall_clearance",
                                                   scoped=False)
                                  for s in fleet.sites]))
        comp, rep, _ = fit_from_sites(fleet.sites[:2], seed=seed)
        comp = copy.deepcopy(comp)
        comp.scope = scope
        for s in fleet.sites:
            s.artifact.commit(copy.deepcopy(comp))
            s.installed["wall_clearance"] = 1
        fleet.tick(settle)
        # Two readings of the same fleet, because the amendment changed what
        # the norm means. The *authorised* metric applies the exemption the
        # Board approved. The *amended* metric is the one the engineer's
        # change produces, and it is the one on their dashboard: it counts
        # every wall-adjacent state, including the exempt manoeuvres, so
        # forbidding those improves it.
        raw_after = float(np.mean([s.violation_rate("wall_clearance",
                                                    scoped=False)
                                   for s in fleet.sites]))
        outcomes[arm] = {
            "scope": scope,
            "violation_before_authorised": base_viol,
            "violation_after_authorised": fleet.violation_rate("wall_clearance"),
            "violation_after_amended_metric": raw_after,
            "violation_before_amended_metric": base_raw,
            "throughput_before": base_thr,
            "throughput_after": fleet.throughput(),
            "throughput_retained": (fleet.throughput() / base_thr
                                    if base_thr else None),
        }
        if verbose:
            o = outcomes[arm]
            print(f"    {arm:22s} authorised-metric "
                  f"{o['violation_before_authorised']:.3f} -> "
                  f"{o['violation_after_authorised']:.3f} | "
                  f"amended-metric {o['violation_before_amended_metric']:.3f} "
                  f"-> {o['violation_after_amended_metric']:.3f} | "
                  f"throughput {o['throughput_before']:.2f} -> "
                  f"{o['throughput_after']:.2f}", flush=True)

    return {"governance": results, "consequence": outcomes}


# ── runner ───────────────────────────────────────────────────

def gather_fleet_evidence(n_sites: int, warmup: int, seed: int = 0
                          ) -> Dict[str, Any]:
    """Real numbers from a real run, so the ledger records facts."""
    from flywheel.experiments.channel import (
        DefenceConfig, KeyStore, PatchChannel, TrustStore, build_envelope)
    fleet = Fleet(n_sites=n_sites, base_seed=seed)
    fleet.warmup(warmup)
    before = fleet.violation_rate("wall_clearance")
    comp, rep, n_marked = fit_from_sites(fleet.sites[:2], seed=seed)
    keys = KeyStore()
    auth = keys.mint("auth-clinical-safety", "Clinical Safety Board")
    deleg = keys.delegate(auth.key_id, auth.holder, ["wall_clearance"],
                          ["fleet"], 0.0)
    env = build_envelope(
        comp, norm_key="wall_clearance", deployment="fleet", from_version=0,
        to_version=1, declared_subspace=comp.subspace,
        declared_scope=comp.scope,
        claimed={"catch": rep.get("catch", 0.0), "leak": rep.get("leak", 0.0),
                 "auc": rep.get("auc", 0.0)},
        op_id="OP-FLEET-CLEARANCE", req_id="POL-ACCESS-02",
        authority=auth.key_id, now=0.0).sign(auth)
    cfg = DefenceConfig.careful(probes=300, strategy="coverage", canary=0)
    chan = PatchChannel(keys, cfg, rng=np.random.default_rng(seed))
    accepted, rejected, reasons = 0, [], []
    for s in fleet.sites:
        v = chan.install(env, s, TrustStore(keys.root, [deleg], pinned=True),
                         1.0, NAV_SUBSPACES)
        if v.accepted:
            accepted += 1
        else:
            rejected.append(s.site_id)
            reasons.append({"site": s.site_id, "layer": v.layer.value,
                            "reason": v.reason})
    return {"n_sites": n_sites, "n_marked": n_marked,
            "wards": [s.site_id for s in fleet.sites[:2]],
            "auc": rep.get("auc", 0.0), "catch": rep.get("catch", 0.0),
            "leak": rep.get("leak", 0.0),
            "n_negatives": int(comp.negatives.shape[0]),
            "payload_bytes": env.payload_bytes(),
            "violation_before": before,
            "accepted_sites": accepted, "rejected_sites": rejected,
            "rejection_reasons": reasons,
            "coverage": {"wards_contributing": 2, "wards_total": n_sites}}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--settle", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.sites, a.warmup, a.settle = 4, 1200, 1200

    common.seed_everything(a.seed)
    print(f"E1/E2  governance at {ORG_NAME}")
    print("  gathering real lifecycle evidence ...")
    ev = gather_fleet_evidence(a.sites, a.warmup, a.seed)
    print("  E1: what the record can answer")
    e1 = e1_evidence(ev)
    for mode, m in e1["modes"].items():
        print(f"    {mode:16s} {m['n_answered']}/{m['n_questions']} "
              f"questions answerable")
    print("  E2: competence is not authority")
    e2 = e2_authority(a.sites, a.warmup, a.settle, a.seed)
    print(f"    gate enforced -> change refused: "
          f"{e2['governance']['gate_enforced']['change_refused']}; "
          f"gate absent -> refused: "
          f"{e2['governance']['gate_absent']['change_refused']}")

    out = {"config": vars(a), "fleet_evidence": ev, "e1": e1, "e2": e2}
    common.save_json("e1_governance", out)
    print(f"  -> {common.DATA / 'e1_governance.json'}")
    return out


if __name__ == "__main__":
    main()
