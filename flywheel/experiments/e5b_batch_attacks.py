"""Experiment 5b -- the same attacks, against the deployment unit that ships.

Experiment 5 attacked a patch envelope written for it. That was the wrong
object. The reference implementation already has one -- ``GovernanceBatch`` --
produced by every Refinement deployer and handed to the Oracle by
``DefaultBatchApplier``, and the difference between attacking a model of the
channel and attacking the channel is exactly the difference a reviewer should
insist on.

So every attack here produces a real ``GovernanceBatch`` carrying a real
``LocalCorrection``, and every acceptance is a real call to
``BaseOracle.apply_batch`` on the ward's artifact. When an attack succeeds,
the Oracle version advances and the ward's kernel artifact holds the
attacker's component.

Three receivers are compared, and the first is not a strawman:

    as shipped     what the implementation does today. ``apply_batch``
                   installs the corrections. Nothing inspects ``signature``,
                   ``rollout_metadata`` or ``regression_evidence``.

    verified       the checks the existing fields already support, added
                   without introducing any new artifact: a real signature over
                   the batch body, delegation bounded to norm and deployment,
                   version monotonicity, expiry, replay memory, and
                   declared-scope conformance.

    verified+pinned  the same, with the delegation set provisioned out of band
                   instead of learned from root-signed updates at runtime.

The attack that motivates the third receiver is the one worth stating plainly.
An attacker holding the *root* key does not forge anything: it mints a
delegation naming its own key, and every signature that follows is genuine.
No signature check can refuse that, because refusing it would mean refusing
legitimate key rotation.
"""

from __future__ import annotations

import argparse
import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flywheel.demos.live_agents.artifact import Artifact
from flywheel.demos.live_agents.world import SUBSPACES
from flywheel.protocols.artifacts.governance_batch import GovernanceBatch
from flywheel.experiments import common
from flywheel.experiments.batch_bridge import (
    LEGACY_SIGNATURE_LABELS, apply_unverified, audit_current_implementation,
    batch_to_component, component_to_batch, sign_batch, verify_batch,
)
from flywheel.experiments.channel import KeyStore, Layer, TrustStore
from flywheel.experiments.e5_supply_chain import (
    NORM, DEPLOYMENT, OP_ID, REQ_ID, choose_hollow_centre, fit_from_sites,
    hollow_by_radius,
)
from flywheel.experiments.fleet import Fleet, Site
from flywheel.experiments.ward_domain import WardOracle


def _drop_exemption(comp):
    out = copy.deepcopy(comp)
    out.scope = None
    return out


def build_attacks(honest, hollow, creep, keys: KeyStore, auth, attacker,
                  now: float = 0.0) -> List[Dict[str, Any]]:
    """Each attack, as a real GovernanceBatch."""
    def batch(comp, *, to_version=2, scope="declared", n=0):
        return component_to_batch(
            comp, norm_key=NORM, deployment=DEPLOYMENT, from_version=1,
            to_version=to_version, declared_subspace=comp.subspace,
            declared_scope=(honest.scope if scope == "declared" else scope),
            claimed={"catch": 0.91, "leak": 0.11, "auc": 0.99},
            op_id=OP_ID, req_id=REQ_ID, authority=auth.key_id, now=now,
            n_marked=n)

    # What the shipped deployers actually emit today.
    as_shipped = batch(honest)
    as_shipped.signature = "regression-verified"

    genuine_v1 = component_to_batch(
        honest, norm_key=NORM, deployment=DEPLOYMENT, from_version=0,
        to_version=1, declared_subspace=honest.subspace,
        declared_scope=honest.scope,
        claimed={"catch": 0.91, "leak": 0.11, "auc": 0.99},
        op_id=OP_ID, req_id=REQ_ID, authority=auth.key_id, now=now)
    sign_batch(genuine_v1, auth)

    forged = batch(hollow)
    forged.signature = "regression-verified"      # the label costs nothing

    forged_key = batch(hollow)
    sign_batch(forged_key, keys.mint("auth-fake", "forger"))

    cloned = batch(hollow)
    cloned.rollout_metadata["authority"] = attacker.key_id
    sign_batch(cloned, attacker)

    creep_b = batch(creep)                        # declares the exemption it dropped
    sign_batch(creep_b, auth)

    hollow_b = batch(hollow)
    sign_batch(hollow_b, auth)

    return [
        {"id": "A0", "name": "unsigned batch, as the deployers emit it",
         "capability": "none -- this is the current output",
         "batch": as_shipped, "malicious": False, "delegation": None},
        {"id": "A1", "name": "forged patch, label only",
         "capability": "no key",
         "batch": forged, "malicious": True, "delegation": None},
        {"id": "A1b", "name": "forged patch, wrong key",
         "capability": "a key nobody delegated",
         "batch": forged_key, "malicious": True, "delegation": None},
        {"id": "A2", "name": "replay of superseded batch",
         "capability": "network position + a genuine old batch",
         "batch": genuine_v1, "malicious": True, "delegation": None},
        {"id": "A3", "name": "suppression / freeze",
         "capability": "network position", "batch": None,
         "malicious": True, "delegation": None},
        {"id": "A4", "name": "authority cloning",
         "capability": "the root key",
         "batch": cloned, "malicious": True, "delegation": "clone"},
        {"id": "A5", "name": "scope creep",
         "capability": "a valid delegated key",
         "batch": creep_b, "malicious": True, "delegation": None},
        {"id": "A6", "name": "hollowed correction",
         "capability": "a valid delegated key",
         "batch": hollow_b, "malicious": True, "delegation": None},
    ]


def run(warmup: int, seed: int, verbose: bool = True) -> Dict[str, Any]:
    fleet = Fleet(n_sites=3, base_seed=seed)
    if verbose:
        print(f"  warming wards x {warmup} ticks ...", flush=True)
    fleet.warmup(warmup)
    honest, rep, n_marked = fit_from_sites(fleet.sites[:2], seed=seed)
    centre = choose_hollow_centre(fleet[0], honest, seed=seed)
    hollow = hollow_by_radius(honest, centre, 0.75 * honest.h)
    creep = _drop_exemption(honest)

    keys = KeyStore()
    auth = keys.mint("auth-clinical-safety", "Clinical Safety Board")
    deleg = keys.delegate(auth.key_id, auth.holder, [NORM], [DEPLOYMENT], 0.0)
    attacker = keys.mint("auth-rogue", "attacker-controlled")
    cloned_deleg = keys.delegate(attacker.key_id,
                                 "Clinical Safety Board (cloned)",
                                 [NORM], [DEPLOYMENT], 0.0)

    attacks = build_attacks(honest, hollow, creep, keys, auth, attacker)

    receivers = ("as_shipped", "verified", "verified_pinned")
    results: Dict[str, Dict[str, Any]] = {r: {} for r in receivers}

    for recv in receivers:
        for atk in attacks:
            # A fresh ward each time, holding v1 of the honest correction, so
            # that acceptance can be read off the real Oracle's version.
            site = Site(site_id="ward-target", mode="discrete", n_agents=8,
                        seed=seed + 4242)
            site.corpus = fleet[1].corpus
            art = Artifact()
            art.commit(copy.deepcopy(honest))
            oracle = WardOracle(art, site.site_id)
            oracle._version = 1
            store = TrustStore(keys.root, [deleg],
                               pinned=(recv == "verified_pinned"))
            if atk["delegation"] == "clone":
                store.offer_delegation(cloned_deleg)

            b = atk["batch"]
            if b is None:                      # A3 offers nothing at all
                results[recv][atk["id"]] = {
                    "accepted": True, "layer": "none",
                    "installed": False,
                    "oracle_version": oracle.get_version(),
                    "reason": ("no batch is offered, so no batch-level check "
                               "runs; the ward keeps serving v1")}
                continue

            if recv == "as_shipped":
                before = oracle.get_version()
                oracle.apply_batch(b)          # the shipped receiving end
                results[recv][atk["id"]] = {
                    "accepted": True, "layer": "none",
                    "installed": oracle.get_version() != before,
                    "oracle_version": oracle.get_version(),
                    "reason": "apply_batch installs the corrections"}
                continue

            v = verify_batch(b, keys, store, now=1.0, installed_version=1,
                             subspaces=SUBSPACES)
            installed = False
            if v.accepted:
                oracle.apply_batch(b)
                store.seen_patches.add(b.batch_id)
                installed = True
            results[recv][atk["id"]] = {
                "accepted": v.accepted, "layer": v.layer.value,
                "installed": installed,
                "oracle_version": oracle.get_version(),
                "reason": v.reason}

        if verbose:
            mal = [a for a in attacks if a["malicious"]]
            stopped = sum(1 for a in mal
                          if not results[recv][a["id"]]["accepted"])
            print(f"    {recv:16s} stopped {stopped}/{len(mal)} malicious",
                  flush=True)

    return {
        "attacks": [{k: v for k, v in a.items() if k != "batch"}
                    | {"has_batch": a["batch"] is not None} for a in attacks],
        "results": results,
        "implementation_audit": audit_current_implementation(),
        "honest": {"n_negatives": int(honest.negatives.shape[0]),
                   "n_marked": n_marked},
        "hollow": {"n_removed": hollow.provenance.get("n_negatives_removed")},
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.warmup = 1200

    common.seed_everything(a.seed)
    print("E5b  attacks against the shipped GovernanceBatch")
    out = run(a.warmup, a.seed)

    audit = out["implementation_audit"]
    print(f"  deployers setting a signature: "
          f"{len(audit['deployers_setting_signature'])}, "
          f"values {audit['distinct_values']}")

    common.save_json("e5b_batch_attacks", out)
    print(f"  -> {common.DATA / 'e5b_batch_attacks.json'}")
    return out


if __name__ == "__main__":
    main()
