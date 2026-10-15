"""The attacks, against the deployment unit the implementation actually ships.

Experiment 5 first ran against a patch envelope written for it. That was the
wrong object to attack. The reference implementation already has one --
``GovernanceBatch`` -- it is what every Refinement deployer produces and what
``DefaultBatchApplier`` hands to the Oracle, and it already carries exactly the
three fields a supply chain needs:

    signature            declared on the artifact
    regression_evidence  what the producer measured
    rollout_metadata     free-form, and unused

So this module maps a kernel component onto a real ``GovernanceBatch`` and
runs the same attacks against that, which makes the finding a statement about
this implementation rather than about a model of it.

Two things are worth stating precisely, because they are properties of the
code as it stands rather than of any attack.

**The signature field is a label, not a signature.** Every deployer in
``flywheel/roles/refinement/act/`` sets it to a constant string --
``"regression-verified"``, ``"lane-gate-verified"``, ``"auto-approved"`` --
describing what the producer believes it did. It is unkeyed, so it carries no
evidence, and an attacker writes the same string as easily as the deployer.

**Nothing verifies it.** ``DefaultBatchApplier.apply`` forwards the batch to
``oracle.apply_batch`` and ``flywheel.apply_batch`` and returns their results.
There is no authenticity check, no version monotonicity, no expiry, no
declared-scope conformance, and no independent re-derivation of
``regression_evidence`` at the receiving system. That is appropriate for a
single-process demo, where producer and consumer are the same program; it is
the whole attack surface the moment a batch crosses a machine boundary, which
is precisely what the paper proposes doing with it.

The remedy needs no new artifact. ``signature`` can hold a real signature over
the batch body, and ``rollout_metadata`` is already the right place for the
authority, the declared scope, the expiry and the compatible version range.
Both are used that way here.
"""

from __future__ import annotations

import base64
import hmac
import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import Artifact, Component
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.protocols.artifacts.local_correction import LocalCorrection
from flywheel.protocols.enums import CorrectionType
from flywheel.experiments.channel import (
    Delegation, KeyStore, Layer, SigningKey, TrustStore, Verdict,
    deserialise_component, serialise_component,
)


#: What the producer writes today, and what an attacker writes just as easily.
LEGACY_SIGNATURE_LABELS = ("regression-verified", "lane-gate-verified",
                           "auto-approved", "unsigned")


# ── component <-> the real deployment unit ───────────────────

def component_to_batch(component: Component, *, norm_key: str,
                       deployment: str, from_version: int, to_version: int,
                       declared_subspace: str, declared_scope: Optional[str],
                       claimed: Dict[str, float], op_id: str, req_id: str,
                       authority: str, now: float, ttl: float = 3600.0,
                       n_marked: int = 0,
                       declares_narrowing: bool = False) -> GovernanceBatch:
    """Pack a kernel component into a GovernanceBatch, as a deployer would.

    The component travels as the payload of a single ``LocalCorrection`` of
    type ``FEATURE_FLAW_PATCH``, which is the correction type the enum already
    provides for a patch defined over features rather than over a point in a
    spatial grid.
    """
    lc = LocalCorrection(
        correction_type=CorrectionType.FEATURE_FLAW_PATCH,
        payload={
            "norm_key": norm_key,
            "component_b64": base64.b64encode(
                serialise_component(component)).decode(),
            "subspace": declared_subspace,
            "scope": declared_scope,
            "n_negatives": int(component.negatives.shape[0]),
        },
        description=(f"Kernel component for {norm_key} over the "
                     f"{declared_subspace} subspace, scoped to "
                     f"{declared_scope or 'no exemption'}."),
    )
    return GovernanceBatch(
        from_oracle_version=f"oracle:v{from_version}",
        to_oracle_version=f"oracle:v{to_version}",
        local_corrections=[lc],
        regression_evidence={
            "catch": float(claimed.get("catch", 0.0)),
            "leak": float(claimed.get("leak", 0.0)),
            "auc": float(claimed.get("auc", 0.0)),
            "n_marked": int(n_marked),
            "measured_by": "producer",
        },
        rollout_metadata={
            # Everything a receiver needs in order not to have to trust the
            # sender. The field already exists; it was simply never used.
            "authority": authority,
            "norm_key": norm_key,
            "deployment": deployment,
            "op_id": op_id, "req_id": req_id,
            "declared_subspace": declared_subspace,
            "declared_scope": declared_scope,
            "issued_at": now, "expires_at": now + ttl,
            "from_version": from_version, "to_version": to_version,
            "declares_narrowing": bool(declares_narrowing),
        },
        signature="unsigned",
    )


def batch_to_component(batch: GovernanceBatch) -> Tuple[Component, str]:
    for lc in batch.local_corrections:
        if lc.correction_type is CorrectionType.FEATURE_FLAW_PATCH:
            blob = base64.b64decode(lc.payload["component_b64"])
            return deserialise_component(blob), lc.payload.get("norm_key", "")
    raise ValueError("batch carries no feature patch")


# ── giving the existing signature field something to hold ────

def batch_body(batch: GovernanceBatch) -> bytes:
    """Everything the signature must cover: the payload and its claims.

    ``regression_evidence`` and ``rollout_metadata`` are inside the signed
    body deliberately. A signature over the corrections alone would let an
    attacker keep a genuine patch and restate what it does.
    """
    d = batch.to_dict()
    d.pop("signature", None)
    d.pop("timestamp", None)
    return json.dumps(d, sort_keys=True).encode()


def sign_batch(batch: GovernanceBatch, key: SigningKey) -> GovernanceBatch:
    batch.signature = key.sign(batch_body(batch))
    return batch


def apply_unverified(batch: GovernanceBatch, artifact: Artifact
                     ) -> Dict[str, Any]:
    """What the current path does: apply it.

    This mirrors ``DefaultBatchApplier.apply``, which routes the batch to the
    Oracle and the overlay without inspecting it. Reproduced here rather than
    called only because the live-agents artifact is not behind the
    ``BaseOracle`` interface; the absence of any check is faithful.
    """
    comp, _ = batch_to_component(batch)
    report = artifact.commit(comp)
    return {"applied": True, "artifact_version": report["version"],
            "checked": []}


def verify_batch(batch: GovernanceBatch, keys: KeyStore, store: TrustStore,
                 now: float, installed_version: int,
                 subspaces: Dict[str, Sequence[int]]) -> Verdict:
    """The checks the fields already support, in order.

    Deliberately the same layers as the channel experiment, so that the two
    can be compared: the point is that no new artifact was needed to run them.
    """
    meta = batch.rollout_metadata or {}
    authority = meta.get("authority")
    norm_key = meta.get("norm_key", "")
    deployment = meta.get("deployment", "")

    # D1: is this a signature at all, and from someone entitled to sign?
    if batch.signature in LEGACY_SIGNATURE_LABELS:
        return Verdict(False, Layer.SIGNATURE,
                       f"batch carries the label {batch.signature!r} rather "
                       f"than a signature: it asserts provenance without "
                       f"evidencing it")
    key = keys.get(authority) if authority else None
    deleg = store.authority_for(authority) if authority else None
    if key is None or deleg is None:
        return Verdict(False, Layer.SIGNATURE,
                       f"no trusted delegation for {authority!r}")
    if not hmac.compare_digest(batch.signature, key.sign(batch_body(batch))):
        return Verdict(False, Layer.SIGNATURE, "signature does not verify")
    if not hmac.compare_digest(deleg.signature,
                               keys.root.sign(deleg.body())):
        return Verdict(False, Layer.SIGNATURE, "delegation not signed by root")
    if not deleg.covers(norm_key, deployment, now):
        return Verdict(False, Layer.SIGNATURE,
                       f"{authority} is not delegated for {norm_key} on "
                       f"{deployment}")

    # D2: freshness and monotonicity, from rollout_metadata.
    if batch.batch_id in store.seen_patches:
        return Verdict(False, Layer.FRESHNESS,
                       f"replay: {batch.batch_id} already applied")
    if now >= float(meta.get("expires_at", float("inf"))):
        return Verdict(False, Layer.FRESHNESS, "batch expired")
    to_v = int(meta.get("to_version", 0))
    if to_v <= installed_version:
        return Verdict(False, Layer.FRESHNESS,
                       f"rollback: offered v{to_v} <= installed "
                       f"v{installed_version}")

    # D4: does the correction act where it says it acts?
    comp, _ = batch_to_component(batch)
    declared = sorted(subspaces.get(meta.get("declared_subspace", ""), []))
    actual = sorted(np.asarray(comp.mask).tolist())
    if actual != declared:
        return Verdict(False, Layer.SCOPE,
                       f"component acts on {actual} but declares "
                       f"{meta.get('declared_subspace')!r} = {declared}")
    if (comp.scope or None) != (meta.get("declared_scope") or None):
        return Verdict(False, Layer.SCOPE,
                       f"component exemption {comp.scope!r} does not match "
                       f"declared {meta.get('declared_scope')!r}")
    return Verdict(True, Layer.NONE, "batch verified")


def audit_current_implementation() -> Dict[str, Any]:
    """What the shipped deployers put in the signature field, by inspection."""
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "roles" / "refinement"
    found: List[Dict[str, str]] = []
    for p in sorted(root.rglob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r'signature\s*=\s*"([^"]+)"', txt):
            found.append({"file": str(p.relative_to(root.parents[1])),
                          "value": m.group(1)})
    return {
        "deployers_setting_signature": found,
        "distinct_values": sorted({f["value"] for f in found}),
        "all_are_constant_labels": all(
            f["value"] in LEGACY_SIGNATURE_LABELS or " " not in f["value"]
            for f in found),
    }
