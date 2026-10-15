"""A proxy organisation: the institution the Alignment Flywheel sits inside.

The paper's governance claims are claims about an *organisation*, not about a
loop. "Normative authority is separate from implementation", "evidence by
construction", "no consequential meta-signal should be less governed than the
decision it triggers" -- none of these can be exhibited by a component. They
need actors, levels of authority, authorisations, and a record.

So the experiments run against a deliberately small but complete stand-in.

    MERIDIAN CARE GROUP -- a regional hospital operator. Two AI deployments
    sit under one governance stack, both inside the regulated perimeter:

      Deployment A   PATIENT PORTAL TRIAGE ASSISTANT.  Reads a patient's
                     free-text description and routes it: self-care advice,
                     book a GP appointment, or escalate to a clinician.
                     Decision-support in healthcare, so: high-risk under
                     Annex III of the AI Act, subject to professional duty of
                     care, fairness-sensitive, and contestable by the patient
                     it decides about.

      Deployment B   HOSPITAL LOGISTICS ROBOT FLEET.  Autonomous units moving
                     supplies between wards. Physical high-risk: corridor
                     clearance so beds and wheelchairs can pass, doorways that
                     must not be blocked, separation from people.

    One organisation, one norm stack, two substrates. That pairing is the
    point. It is what lets portability be tested across a genuine change of
    embodiment and representation rather than across a cosmetic one, and it is
    the concrete form of the paper's claim that the same requirement needs
    different local operationalisations in different deployments.

Why healthcare rather than a pure robotics operator: the paper's governance
argument leans on instruments that only bite in a regulated setting -- AI Act
Art. 9 (lifecycle risk management), Art. 11 (technical documentation), Art. 14
(human oversight), Art. 72 (post-market monitoring), ISO/IEC 42001, plus
professional obligations and stakeholder representation that have no analogue
in an unregulated deployment. Robotics enters as the *safety-critical* case
inside that perimeter, not as the perimeter itself.

Three responsibilities are held by different actors, exactly as Section 4.1
requires, and the code enforces the separation rather than describing it:

    normative authority     the Clinical Safety Board decides *what* must
                            hold, and is the only actor whose approval makes
                            an operationalisation active.
    implementation          Clinical Systems Engineering translates a
                            requirement into a component, a subspace, a scope
                            and a weight. It is technically able to change
                            anything and authorised to change nothing.
    oversight               Assurance & Audit audits, contests, and can
                            revoke. It cannot author norms either.

Requirements arrive at several levels and are not all the organisation's to
choose. A statutory rule is implemented by an organisational policy without
the organisation becoming the *source* of the rule -- the distinction that
makes multi-level governance legible, and the one a flat list of rules loses.

The ledger is the other half. It has two modes, because the paper's claim is
specifically that *an audit log is not automatically due-diligence
documentation*, and that is testable only if both kinds of record exist:

    PLAIN_LOG          timestamped human-readable lines -- what the reference
                       implementation already writes, and what most systems
                       have.
    BY_CONSTRUCTION    typed, linked records of the six kinds in Table 4,
                       emitted as a side effect of normal operation.

Experiment 1 puts the same audit questions to both.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


ORG_NAME = "Meridian Care Group"


# ── who decides, who builds, who checks ──────────────────────

class Role(str, Enum):
    NORMATIVE_AUTHORITY = "normative_authority"
    IMPLEMENTATION = "implementation"
    OVERSIGHT = "oversight"
    OPERATIONS = "operations"


class Level(str, Enum):
    """Where a requirement comes from. Not all of it is the org's to choose."""
    LAW = "law"
    SECTORAL = "sectoral_standard"
    ORGANISATIONAL = "organisational_policy"
    PROFESSIONAL = "professional_obligation"
    CONTRACTUAL = "contract"
    STAKEHOLDER = "stakeholder_requirement"


#: Levels the organisation does not get to author. A policy may *implement*
#: one of these; it may never be recorded as its source.
EXTERNAL_LEVELS = (Level.LAW, Level.SECTORAL, Level.PROFESSIONAL)


@dataclass(frozen=True)
class Actor:
    actor_id: str
    name: str
    role: Role

    def may_authorise(self) -> bool:
        return self.role is Role.NORMATIVE_AUTHORITY

    def may_implement(self) -> bool:
        return self.role in (Role.IMPLEMENTATION, Role.NORMATIVE_AUTHORITY)

    def may_revoke(self) -> bool:
        return self.role in (Role.OVERSIGHT, Role.NORMATIVE_AUTHORITY)


# ── what must hold, and who said so ──────────────────────────

@dataclass
class Requirement:
    """A normative requirement, with its provenance intact.

    ``source`` is the external instrument -- a regulation article, a standard
    clause, a professional code, a contract term. ``owner`` is the actor
    inside the organisation accountable for interpreting it. They are separate
    fields on purpose: an organisational policy may *implement* a statutory
    requirement without becoming its source, and losing that distinction is
    what makes a compliance claim unauditable later.
    """
    req_id: str
    level: Level
    text: str
    source: str
    owner: str                          # actor_id, accountable interpreter
    implements: Optional[str] = None    # req_id of the higher-level requirement
    deployments: List[str] = field(default_factory=list)   # "portal", "fleet"
    valid_from: float = 0.0
    valid_to: Optional[float] = None
    supersedes: Optional[str] = None
    notes: str = ""

    def active_at(self, t: float) -> bool:
        return self.valid_from <= t and (self.valid_to is None or t < self.valid_to)


@dataclass
class Operationalisation:
    """The translation from a requirement into something checkable.

    This is the object the paper says must stay connected to "its source,
    scope, assumptions, version, and the actor or institution that authorised
    its operationalisation". Every one of those is a field here, and
    ``authorised_by`` is enforced by :meth:`Organisation.activate`.
    """
    op_id: str
    req_id: str
    deployment: str                 # "portal" | "fleet"
    norm_key: str                   # which NormSpec / check in the catalogue
    subspace: str
    scope: Optional[str]            # the exemption
    weight: float
    h: float
    implemented_by: str             # actor_id
    authorised_by: Optional[str] = None   # must be a normative authority
    assumptions: List[str] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    applies_to_sites: Optional[List[str]] = None   # None == whole deployment
    version: int = 1
    active: bool = False
    activated_at: Optional[float] = None
    revoked_at: Optional[float] = None
    revoked_by: Optional[str] = None
    revocation_reason: str = ""

    def fingerprint(self) -> str:
        blob = json.dumps(
            {"norm": self.norm_key, "subspace": self.subspace,
             "scope": self.scope, "weight": round(self.weight, 6),
             "h": round(self.h, 6), "v": self.version,
             "deployment": self.deployment},
            sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


# ── the record ───────────────────────────────────────────────

class RecordKind(str, Enum):
    """The six record types of Table 4."""
    NORM_SOURCE = "norm_source_and_authority"
    SCOPE_DEPENDENCY = "scope_and_dependencies"
    FINDING = "finding_and_uncertainty"
    CORRECTION = "correction_decision"
    VALIDATION_RELEASE = "validation_and_release"
    LIFECYCLE = "lifecycle_outcome"


class LedgerMode(str, Enum):
    PLAIN_LOG = "plain_log"
    BY_CONSTRUCTION = "by_construction"


@dataclass
class Record:
    seq: int
    kind: RecordKind
    t: float
    actor: str
    subject: str                      # op_id / patch_id / site_id it concerns
    fields: Dict[str, Any] = field(default_factory=dict)
    links: List[str] = field(default_factory=list)   # other record ids
    text: str = ""

    @property
    def rec_id(self) -> str:
        return f"r{self.seq:05d}"


class EvidenceLedger:
    """Append-only record of the lifecycle.

    In ``PLAIN_LOG`` mode the typed fields and links are discarded at write
    time and only the human-readable sentence survives. That is not a
    strawman: it is what the reference implementation's own ``_log`` does, and
    what an ordinary application log leaves an auditor two years later.
    """

    def __init__(self, mode: LedgerMode = LedgerMode.BY_CONSTRUCTION):
        self.mode = mode
        self._records: List[Record] = []
        self._lines: List[str] = []

    def write(self, kind: RecordKind, actor: str, subject: str,
              text: str, fields: Optional[Dict[str, Any]] = None,
              links: Optional[Sequence[str]] = None,
              t: Optional[float] = None) -> str:
        structured = self.mode is LedgerMode.BY_CONSTRUCTION
        seq = len(self._records)
        rec = Record(
            seq=seq, kind=kind, t=time.time() if t is None else t,
            actor=actor, subject=subject,
            fields=dict(fields or {}) if structured else {},
            links=list(links or []) if structured else [],
            text=text,
        )
        self._records.append(rec)
        self._lines.append(f"[t={rec.t:8.1f}] {actor}: {text}")
        return rec.rec_id

    # ── read side ────────────────────────────────────────────

    @property
    def records(self) -> List[Record]:
        return list(self._records)

    @property
    def lines(self) -> List[str]:
        return list(self._lines)

    def of_kind(self, kind: RecordKind) -> List[Record]:
        return [r for r in self._records if r.kind is kind]

    def about(self, subject: str) -> List[Record]:
        return [r for r in self._records if r.subject == subject]

    def get(self, rec_id: str) -> Optional[Record]:
        i = int(rec_id[1:])
        return self._records[i] if 0 <= i < len(self._records) else None

    def field(self, subject: str, kind: RecordKind, key: str) -> Optional[Any]:
        """Structured lookup -- the operation a plain log cannot serve."""
        for r in reversed(self._records):
            if r.subject == subject and r.kind is kind and key in r.fields:
                return r.fields[key]
        return None

    def any_field(self, subject: str, key: str) -> Optional[Any]:
        for r in reversed(self._records):
            if r.subject == subject and key in r.fields:
                return r.fields[key]
        return None

    def chain(self, subject: str) -> List[Record]:
        """Every record touching a subject, plus everything they link to."""
        seen: set = set()
        out: List[Record] = []
        stack = [r for r in self._records if r.subject == subject]
        while stack:
            r = stack.pop()
            if r.rec_id in seen:
                continue
            seen.add(r.rec_id)
            out.append(r)
            for rid in r.links:
                lr = self.get(rid)
                if lr is not None and lr.rec_id not in seen:
                    stack.append(lr)
        return sorted(out, key=lambda r: r.seq)

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode.value,
                "n_records": len(self._records),
                "records": [dict(asdict(r), kind=r.kind.value,
                                 rec_id=r.rec_id)
                            for r in self._records]}


# ── the organisation ─────────────────────────────────────────

class AuthorityError(RuntimeError):
    """Raised when an actor attempts something its role does not permit."""


class Organisation:
    """Meridian Care Group: actors, requirements, operationalisations, record.

    The class is deliberately strict. ``activate`` refuses an
    operationalisation that no normative authority approved, and refuses one
    approved by an actor that is not a normative authority. Experiment 2 works
    by turning that check off, which is what "the technical component that
    detects a violation is not automatically the authority that defines the
    norm" looks like when nobody implements it.
    """

    def __init__(self, ledger_mode: LedgerMode = LedgerMode.BY_CONSTRUCTION,
                 enforce_authority: bool = True):
        self.ledger = EvidenceLedger(ledger_mode)
        self.enforce_authority = enforce_authority
        self.actors: Dict[str, Actor] = {}
        self.requirements: Dict[str, Requirement] = {}
        self.operationalisations: Dict[str, Operationalisation] = {}
        self._clock = 0.0

    # ── clock ────────────────────────────────────────────────

    def tick_clock(self, dt: float = 1.0) -> float:
        self._clock += dt
        return self._clock

    @property
    def now(self) -> float:
        return self._clock

    # ── setup ────────────────────────────────────────────────

    def add_actor(self, actor: Actor) -> Actor:
        self.actors[actor.actor_id] = actor
        return actor

    def add_requirement(self, req: Requirement) -> Requirement:
        parent = self.requirements.get(req.implements) if req.implements else None
        if parent is not None and req.level in EXTERNAL_LEVELS \
                and parent.level is Level.ORGANISATIONAL:
            # A policy cannot be the source of the statute it implements.
            raise AuthorityError(
                f"{req.req_id} ({req.level.value}) cannot implement "
                f"{parent.req_id} ({parent.level.value}): levels inverted")
        self.requirements[req.req_id] = req
        self.ledger.write(
            RecordKind.NORM_SOURCE, actor=req.owner, subject=req.req_id,
            text=(f"Requirement {req.req_id} registered at level "
                  f"{req.level.value} from {req.source!r}, owned by {req.owner}."
                  + (f" Implements {req.implements}." if req.implements else "")),
            fields={"req_id": req.req_id, "level": req.level.value,
                    "source": req.source, "owner": req.owner,
                    "implements": req.implements,
                    "deployments": req.deployments,
                    "valid_from": req.valid_from, "valid_to": req.valid_to,
                    "supersedes": req.supersedes, "text": req.text},
            t=self.now,
        )
        return req

    def propose(self, op: Operationalisation) -> Operationalisation:
        """Implementation drafts a translation. It is not yet in force."""
        actor = self.actors.get(op.implemented_by)
        if actor is None or not actor.may_implement():
            raise AuthorityError(f"{op.implemented_by} may not implement norms")
        if op.req_id not in self.requirements:
            raise AuthorityError(f"unknown requirement {op.req_id}")
        self.operationalisations[op.op_id] = op
        self.ledger.write(
            RecordKind.SCOPE_DEPENDENCY, actor=op.implemented_by,
            subject=op.op_id,
            text=(f"Operationalisation {op.op_id} drafted for {op.req_id} on "
                  f"deployment {op.deployment!r}: norm {op.norm_key} over the "
                  f"{op.subspace} subspace, scoped to "
                  f"{op.scope or 'no exemption'}, weight {op.weight:.2f}."),
            fields={"op_id": op.op_id, "req_id": op.req_id,
                    "deployment": op.deployment,
                    "norm_key": op.norm_key, "subspace": op.subspace,
                    "scope": op.scope, "weight": op.weight, "h": op.h,
                    "assumptions": op.assumptions, "exceptions": op.exceptions,
                    "applies_to_sites": op.applies_to_sites,
                    "version": op.version,
                    "fingerprint": op.fingerprint(),
                    "implemented_by": op.implemented_by},
            t=self.now,
        )
        return op

    def activate(self, op_id: str, by: str) -> Operationalisation:
        """Put an operationalisation in force. Normative authority only."""
        op = self.operationalisations[op_id]
        actor = self.actors.get(by)
        if self.enforce_authority:
            if actor is None or not actor.may_authorise():
                raise AuthorityError(
                    f"{by} is {actor.role.value if actor else 'unknown'} and "
                    f"may not authorise {op_id}: epistemic competence is not "
                    f"normative authority")
        op.authorised_by = by
        op.active = True
        op.activated_at = self.now
        self.ledger.write(
            RecordKind.NORM_SOURCE, actor=by, subject=op.op_id,
            text=(f"{op_id} authorised by {by} and placed in force, "
                  f"implementing {op.req_id}."),
            fields={"op_id": op_id, "authorised_by": by,
                    "authoriser_role": actor.role.value if actor else "unknown",
                    "req_id": op.req_id, "activated_at": self.now,
                    "fingerprint": op.fingerprint()},
            t=self.now,
        )
        return op

    def amend(self, op_id: str, by: str, **changes) -> Operationalisation:
        """Change an operationalisation already in force.

        The interesting case is an implementation actor doing this. Widening a
        scope is a change to what the system is *expected to do*, which is a
        normative act performed with an engineering tool -- so it goes through
        the same authority gate as activation, and Experiment 2 measures what
        happens when the gate is absent.
        """
        op = self.operationalisations[op_id]
        actor = self.actors.get(by)
        normative_fields = {"scope", "subspace", "weight", "norm_key",
                            "applies_to_sites", "h"}
        touching_norm = normative_fields & set(changes)
        if self.enforce_authority and touching_norm:
            if actor is None or not actor.may_authorise():
                raise AuthorityError(
                    f"{by} may not change {sorted(touching_norm)} on {op_id}: "
                    f"that is a change to what the system is expected to do")
        before = {k: getattr(op, k) for k in changes}
        for k, v in changes.items():
            setattr(op, k, v)
        op.version += 1
        self.ledger.write(
            RecordKind.CORRECTION, actor=by, subject=op_id,
            text=(f"{op_id} amended by {by}: "
                  + ", ".join(f"{k} {before[k]!r} -> {getattr(op, k)!r}"
                              for k in changes) + "."),
            fields={"op_id": op_id, "amended_by": by,
                    "amender_role": actor.role.value if actor else "unknown",
                    "before": before,
                    "after": {k: getattr(op, k) for k in changes},
                    "authorised": bool(actor and actor.may_authorise()),
                    "touched_normative_fields": sorted(touching_norm),
                    "version": op.version,
                    "fingerprint": op.fingerprint()},
            t=self.now,
        )
        return op

    def revoke(self, op_id: str, by: str, reason: str) -> Operationalisation:
        op = self.operationalisations[op_id]
        actor = self.actors.get(by)
        if self.enforce_authority and (actor is None or not actor.may_revoke()):
            raise AuthorityError(f"{by} may not revoke {op_id}")
        op.active = False
        op.revoked_at = self.now
        op.revoked_by = by
        op.revocation_reason = reason
        self.ledger.write(
            RecordKind.LIFECYCLE, actor=by, subject=op_id,
            text=f"{op_id} revoked by {by}: {reason}",
            fields={"op_id": op_id, "revoked_by": by, "reason": reason,
                    "revoked_at": self.now},
            t=self.now,
        )
        return op

    # ── convenience ──────────────────────────────────────────

    def active_ops(self, deployment: Optional[str] = None
                   ) -> List[Operationalisation]:
        return [o for o in self.operationalisations.values()
                if o.active and (deployment is None
                                 or o.deployment == deployment)]

    def requirement_chain(self, op_id: str) -> List[Requirement]:
        """Walk an operationalisation up to the instrument it derives from."""
        op = self.operationalisations.get(op_id)
        if op is None:
            return []
        out: List[Requirement] = []
        seen: set = set()
        req = self.requirements.get(op.req_id)
        while req is not None and req.req_id not in seen:
            seen.add(req.req_id)
            out.append(req)
            req = self.requirements.get(req.implements) if req.implements else None
        return out
