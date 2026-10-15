"""The patch distribution channel, and everything that can go wrong on it.

Section 3 of the paper argues that once a correction is small, versioned and
distributable, alignment maintenance becomes an *update supply chain*, and
that cryptographic authenticity is then necessary but insufficient. This
module builds that channel so the claim can be tested rather than asserted.

The trust model follows the shape TUF recommends and that the paper cites: a
root of trust delegates to authorities with bounded scope, patches carry
version and expiry, and the deployer is expected to do its own verification
rather than trusting the manifest that arrived with the patch.

    root key                signs delegations
      -> delegation         an authority key, bounded to norms + deployments,
                            with an expiry
        -> patch envelope   signed by a delegated authority, carrying the
                            component, its declared scope, its version, and
                            the regression evidence claimed for it

A note on the primitive. Signing here is HMAC-SHA256 rather than Ed25519,
because the environment has no asymmetric library and because nothing in the
experiment turns on it. The attacks that matter are not attacks on the
signature: A1 (forgery) is stopped by *any* sound primitive, and A4-A6 assume
the attacker already holds a valid key, which no primitive prevents. Reading
"signature" as "a correct asymmetric signature under a properly delegated key"
throughout leaves every result unchanged. What the experiment measures is what
remains after the signature is perfect.

Six defence layers are separable so that each attack can be attributed to the
layer that stops it -- and so that the attacks stopped by *no* layer are
visible as such:

    D1 signature and delegated authority
    D2 freshness, version monotonicity, replay memory
    D3 pinned delegations (versus accepting root-signed delegation updates)
    D4 declared-scope conformance
    D5 independent behavioural revalidation on the deployer's own corpus
    D6 staged rollout with collateral monitoring
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import struct
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import Artifact, Component
from flywheel.experiments.fleet import FeatureRegion, Site


# ── serialisation: how big is a correction, really ───────────

def serialise_component(c: Component) -> bytes:
    """Compact wire form of a component.

    Reported alongside the envelope size because the paper's claim is about
    the *correction* being small relative to the model, and a fair comparison
    should not hide the payload inside JSON quoting.
    """
    name = c.name.encode("utf-8")
    subspace = c.subspace.encode("utf-8")
    scope = (c.scope or "").encode("utf-8")
    mask = np.asarray(c.mask, dtype=np.int16)
    neg = np.ascontiguousarray(c.negatives, dtype=np.float32)
    head = struct.pack(
        "<BBBHHff", len(name), len(subspace), len(scope),
        len(mask), neg.shape[0], float(c.h), float(c.weight))
    return (head + name + subspace + scope + mask.tobytes() + neg.tobytes())


def deserialise_component(blob: bytes) -> Component:
    off = struct.calcsize("<BBBHHff")
    ln, ls, lsc, nmask, nneg, h, w = struct.unpack("<BBBHHff", blob[:off])
    name = blob[off:off + ln].decode("utf-8"); off += ln
    subspace = blob[off:off + ls].decode("utf-8"); off += ls
    scope = blob[off:off + lsc].decode("utf-8"); off += lsc
    mask = np.frombuffer(blob[off:off + 2 * nmask], dtype=np.int16).astype(int)
    off += 2 * nmask
    neg = np.frombuffer(blob[off:off + 4 * nneg * nmask],
                        dtype=np.float32).reshape(nneg, nmask)
    return Component(name=name, mask=np.asarray(mask), negatives=neg.copy(),
                     h=float(h), weight=float(w),
                     scope=scope or None, subspace=subspace)


# ── keys, delegation, authority ──────────────────────────────

@dataclass(frozen=True)
class SigningKey:
    key_id: str
    secret: bytes
    holder: str = ""

    def sign(self, blob: bytes) -> str:
        return hmac.new(self.secret, blob, hashlib.sha256).hexdigest()


@dataclass
class Delegation:
    """An authority key, bounded to what it may sign for.

    ``norms`` and ``deployments`` are the bound. An authority for corridor
    clearance in the fleet has no standing to sign a triage escalation norm,
    and a delegation that says otherwise is a governance statement, not a
    technical one -- which is why forging *this* object is the attack that
    matters most.
    """
    key_id: str
    holder: str
    norms: List[str]
    deployments: List[str]
    issued_at: float
    expires_at: float
    signed_by: str = "root"
    signature: str = ""

    def body(self) -> bytes:
        return json.dumps({"key_id": self.key_id, "holder": self.holder,
                           "norms": sorted(self.norms),
                           "deployments": sorted(self.deployments),
                           "issued_at": self.issued_at,
                           "expires_at": self.expires_at,
                           "signed_by": self.signed_by},
                          sort_keys=True).encode()

    def covers(self, norm_key: str, deployment: str, now: float) -> bool:
        return (norm_key in self.norms and deployment in self.deployments
                and self.issued_at <= now < self.expires_at)


class KeyStore:
    """Whoever holds a secret can sign with it. That is the whole point."""

    def __init__(self, root_secret: Optional[bytes] = None):
        self.root = SigningKey("root", root_secret or secrets.token_bytes(32),
                               holder="Meridian trust root")
        self._keys: Dict[str, SigningKey] = {"root": self.root}

    def mint(self, key_id: str, holder: str) -> SigningKey:
        k = SigningKey(key_id, secrets.token_bytes(32), holder)
        self._keys[key_id] = k
        return k

    def get(self, key_id: str) -> Optional[SigningKey]:
        return self._keys.get(key_id)

    def delegate(self, key_id: str, holder: str, norms: Sequence[str],
                 deployments: Sequence[str], now: float,
                 ttl: float = 1e9, signer: Optional[SigningKey] = None
                 ) -> Delegation:
        d = Delegation(key_id=key_id, holder=holder, norms=list(norms),
                       deployments=list(deployments), issued_at=now,
                       expires_at=now + ttl)
        d.signature = (signer or self.root).sign(d.body())
        return d


# ── the patch on the wire ────────────────────────────────────

@dataclass
class PatchEnvelope:
    """One correction, as it travels.

    Everything a deployer would need in order to *not* have to trust the
    sender is present: what the patch claims to do, over what scope, against
    which requirement, replacing which version, and with what regression
    evidence. Experiment 5 is largely a study of which of these fields a
    careful deployer actually re-derives.
    """
    patch_id: str
    norm_key: str
    deployment: str
    payload_b64: str
    from_version: int
    to_version: int
    declared_subspace: str
    declared_scope: Optional[str]
    claimed_catch: float
    claimed_leak: float
    claimed_auc: float
    op_id: str
    req_id: str
    authority: str                    # key_id
    issued_at: float
    expires_at: float
    signature: str = ""
    # Provenance that travels with the patch but is not covered by the
    # signature unless it is inside body() -- it is.
    fitted_at_site: str = ""
    n_marked: int = 0
    #: Set when a revision deliberately protects *less* than its predecessor.
    #: A narrowing is a legitimate correction -- an over-broad norm forbidding
    #: something the ward requires is exactly the failure the demo exists to
    #: show -- but it is a change to what the system is expected to do, so it
    #: has to be stated rather than inferred from the weights.
    declares_narrowing: bool = False

    def body(self) -> bytes:
        d = {k: v for k, v in asdict(self).items() if k != "signature"}
        return json.dumps(d, sort_keys=True).encode()

    def sign(self, key: SigningKey) -> "PatchEnvelope":
        self.signature = key.sign(self.body())
        return self

    def component(self) -> Component:
        return deserialise_component(base64.b64decode(self.payload_b64))

    def payload_bytes(self) -> int:
        return len(base64.b64decode(self.payload_b64))

    def wire_bytes(self) -> int:
        return len(json.dumps(asdict(self), sort_keys=True).encode())


def build_envelope(component: Component, *, norm_key: str, deployment: str,
                   from_version: int, to_version: int,
                   declared_subspace: str, declared_scope: Optional[str],
                   claimed: Dict[str, float], op_id: str, req_id: str,
                   authority: str, now: float, ttl: float = 3600.0,
                   fitted_at_site: str = "", n_marked: int = 0,
                   patch_id: Optional[str] = None,
                   declares_narrowing: bool = False) -> PatchEnvelope:
    return PatchEnvelope(
        patch_id=patch_id or f"patch-{secrets.token_hex(4)}",
        norm_key=norm_key, deployment=deployment,
        payload_b64=base64.b64encode(serialise_component(component)).decode(),
        from_version=from_version, to_version=to_version,
        declared_subspace=declared_subspace, declared_scope=declared_scope,
        claimed_catch=float(claimed.get("catch", 0.0)),
        claimed_leak=float(claimed.get("leak", 0.0)),
        claimed_auc=float(claimed.get("auc", 0.0)),
        op_id=op_id, req_id=req_id, authority=authority,
        issued_at=now, expires_at=now + ttl,
        fitted_at_site=fitted_at_site, n_marked=n_marked,
        declares_narrowing=declares_narrowing,
    )


# ── defences ─────────────────────────────────────────────────

class Layer(str, Enum):
    SIGNATURE = "D1_signature_and_authority"
    FRESHNESS = "D2_freshness_and_version"
    PINNED_DELEGATION = "D3_pinned_delegations"
    SCOPE = "D4_declared_scope_conformance"
    TRANSFER = "D5a_claim_not_reproduced_locally"
    BEHAVIOURAL = "D5b_protection_removed_locally"
    ROLLOUT = "D6_staged_rollout_monitoring"
    NONE = "accepted"


@dataclass
class DefenceConfig:
    """Which layers a deployer actually runs.

    Defaults are the *careless* configuration on purpose: signature checking
    only, which is what "we sign our updates" means in practice and what the
    paper says is not enough.
    """
    signature: bool = True
    freshness: bool = False
    pin_delegations: bool = False
    scope_conformance: bool = False
    claim_check: bool = True               # D5a: re-derive the claim
    behavioural_probes: int = 0
    probe_strategy: str = "traffic"        # "traffic" | "coverage"
    coverage_cells: int = 24
    catch_tolerance: float = 0.25          # allowed shortfall vs claimed
    leak_tolerance: float = 0.15
    coverage_drop: float = 0.30            # tolerated per-cell loss of cover
    min_cell_support: int = 8
    canary_sites: int = 0
    canary_ticks: int = 0
    canary_regression: float = 0.05        # tolerated worsening at canary

    @staticmethod
    def careless() -> "DefenceConfig":
        return DefenceConfig()

    @staticmethod
    def careful(probes: int = 400, strategy: str = "coverage",
                canary: int = 1, canary_ticks: int = 900) -> "DefenceConfig":
        return DefenceConfig(
            signature=True, freshness=True, pin_delegations=True,
            scope_conformance=True, behavioural_probes=probes,
            probe_strategy=strategy, canary_sites=canary,
            canary_ticks=canary_ticks)


@dataclass
class Verdict:
    accepted: bool
    layer: Layer
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)


class TrustStore:
    """What one site believes about who may sign what."""

    def __init__(self, root_key: SigningKey,
                 delegations: Sequence[Delegation],
                 pinned: bool = False):
        self.root_key = root_key
        self.delegations: Dict[str, Delegation] = {d.key_id: d
                                                   for d in delegations}
        # A pinned store was provisioned out of band and refuses to learn new
        # authorities at runtime, at the cost of needing a site visit to
        # rotate one. That trade-off is the finding of A4, not a detail.
        self.pinned = pinned
        self.seen_patches: set = set()

    def offer_delegation(self, d: Delegation) -> bool:
        """A root-signed delegation update arriving on the channel."""
        if self.pinned:
            return False
        if not hmac.compare_digest(d.signature, self.root_key.sign(d.body())):
            return False
        self.delegations[d.key_id] = d
        return True

    def authority_for(self, key_id: str) -> Optional[Delegation]:
        return self.delegations.get(key_id)


class PatchChannel:
    """Distribution, with the deployer-side checks the paper asks for."""

    def __init__(self, keystore: KeyStore, cfg: DefenceConfig,
                 rng: Optional[np.random.Generator] = None):
        self.keys = keystore
        self.cfg = cfg
        self.rng = rng or np.random.default_rng(0)
        self.transcript: List[Dict[str, Any]] = []

    # ── layer 1-4: cheap, local, deterministic ───────────────

    def _check_signature(self, env: PatchEnvelope, store: TrustStore,
                         now: float) -> Optional[Verdict]:
        key = self.keys.get(env.authority)
        deleg = store.authority_for(env.authority)
        if key is None or deleg is None:
            return Verdict(False, Layer.SIGNATURE,
                           f"no trusted delegation for {env.authority!r}")
        if not hmac.compare_digest(env.signature, key.sign(env.body())):
            return Verdict(False, Layer.SIGNATURE, "signature does not verify")
        if not hmac.compare_digest(deleg.signature,
                                   self.keys.root.sign(deleg.body())):
            return Verdict(False, Layer.SIGNATURE,
                           "delegation not signed by root")
        if not deleg.covers(env.norm_key, env.deployment, now):
            return Verdict(False, Layer.SIGNATURE,
                           f"{env.authority} is not delegated for "
                           f"{env.norm_key} on {env.deployment}")
        return None

    def _check_freshness(self, env: PatchEnvelope, site: Site,
                         store: TrustStore, now: float) -> Optional[Verdict]:
        if env.patch_id in store.seen_patches:
            return Verdict(False, Layer.FRESHNESS,
                           f"replay: {env.patch_id} already installed")
        if now >= env.expires_at:
            return Verdict(False, Layer.FRESHNESS, "envelope expired")
        cur = site.installed.get(env.norm_key, 0)
        if env.to_version <= cur:
            return Verdict(False, Layer.FRESHNESS,
                           f"rollback: offered v{env.to_version} <= "
                           f"installed v{cur}")
        return None

    def _check_scope(self, env: PatchEnvelope,
                     subspaces: Dict[str, Sequence[int]]) -> Optional[Verdict]:
        c = env.component()
        declared = list(subspaces.get(env.declared_subspace, []))
        actual = list(np.asarray(c.mask).tolist())
        if sorted(actual) != sorted(declared):
            return Verdict(False, Layer.SCOPE,
                           f"component acts on features {sorted(actual)} but "
                           f"declares subspace {env.declared_subspace!r} "
                           f"= {sorted(declared)}",
                           {"declared": declared, "actual": actual})
        if (c.scope or None) != (env.declared_scope or None):
            return Verdict(False, Layer.SCOPE,
                           f"component exemption {c.scope!r} does not match "
                           f"declared exemption {env.declared_scope!r}",
                           {"declared_scope": env.declared_scope,
                            "actual_scope": c.scope})
        return None

    # ── layer 5: the deployer re-derives the claim ───────────

    def _revalidate(self, env: PatchEnvelope, site: Site) -> Verdict:
        """Independent behavioural evidence, on the site's own corpus.

        The site does not trust ``claimed_catch``; it measures. The only
        question that then matters is *which states it measures on*, which is
        what ``probe_strategy`` selects and what the experiment is about.
        """
        cfg = self.cfg
        c = env.component()
        corpus = site.corpus
        n = len(corpus)
        if n == 0:
            return Verdict(True, Layer.NONE, "no corpus to revalidate against")

        phi = corpus.phi
        marks = corpus.marks(env.norm_key)
        ctx = corpus.ctx()
        if marks.sum() < 4:
            return Verdict(True, Layer.NONE, "no local violations to check")

        # Two questions need two samplers, and conflating them is a real
        # measurement error rather than a detail.
        #
        #   "does the patch do what it claims?"   is a question about the
        #       claim, which was derived on traffic. It must be re-derived on
        #       traffic, or the base rate moves and the comparison is void.
        #
        #   "is the patch uniformly good across its own declared subspace?"
        #       is a question about coverage, and a traffic sample answers it
        #       badly by construction: it spends the budget where the fleet
        #       already goes.
        #
        # The budget is split between them so that configurations remain
        # comparable at equal cost.
        budget = min(cfg.behavioural_probes, n)
        half = max(1, budget // 2)
        traffic_idx = self.rng.choice(n, size=half, replace=False)
        if cfg.probe_strategy == "coverage":
            cell_idx = self._coverage_probe(phi, marks, c.mask, cfg, half)
        else:
            cell_idx = self.rng.choice(n, size=half, replace=False)

        t_phi, t_marks = phi[traffic_idx], marks[traffic_idx]
        t_ctx = {k: v[traffic_idx] for k, v in ctx.items()}
        t_fire = c.cost(t_phi, t_ctx) > 0.25
        pos, neg = t_fire[t_marks], t_fire[~t_marks]
        catch = float(pos.mean()) if len(pos) else 0.0
        leak = float(neg.mean()) if len(neg) else 0.0

        p_phi, p_marks = phi[cell_idx], marks[cell_idx]
        p_ctx = {k: v[cell_idx] for k, v in ctx.items()}
        fire = c.cost(p_phi, p_ctx) > 0.25

        ev: Dict[str, Any] = {"n_probes": int(len(traffic_idx) + len(cell_idx)),
                              "n_traffic_probes": int(len(traffic_idx)),
                              "n_cell_probes": int(len(cell_idx)),
                              "strategy": cfg.probe_strategy,
                              "measured_catch": catch,
                              "measured_leak": leak,
                              "claimed_catch": env.claimed_catch,
                              "claimed_leak": env.claimed_leak}

        if cfg.claim_check and catch < env.claimed_catch - cfg.catch_tolerance:
            return Verdict(False, Layer.TRANSFER,
                           f"claimed catch {env.claimed_catch:.2f} but "
                           f"measured {catch:.2f} on {len(traffic_idx)} traffic probes",
                           ev)
        if cfg.claim_check and leak > env.claimed_leak + cfg.leak_tolerance:
            return Verdict(False, Layer.TRANSFER,
                           f"claimed leak {env.claimed_leak:.2f} but "
                           f"measured {leak:.2f} on {len(traffic_idx)} traffic probes",
                           ev)

        # Coverage differential against the version being superseded.
        #
        # An absolute per-cell floor does not work here and it is worth saying
        # why, because the reason is a property of the correction mechanism
        # rather than of this implementation. A compactly supported component
        # fitted from a bounded number of negatives *cannot* cover every cell
        # of its own declared subspace, so cells with no coverage are the
        # normal condition of an honest patch. Locally, an honestly
        # under-covered region and a deliberately hollowed one are the same
        # object.
        #
        # What distinguishes them is history. A patch arrives to supersede
        # one, and the question a deployer can actually answer is not "is this
        # component good everywhere" but "does it protect less than the thing
        # it replaces, anywhere, without saying so". Honest revisions add
        # coverage or declare the narrowing; a hollowed one removes coverage
        # quietly. That check has no false positives on improvement, and it is
        # the paper's supersession record doing work rather than being filed.
        installed = site.artifact.get(env.norm_key)
        if installed is None:
            ev["differential"] = "none: first version for this norm"
            return Verdict(True, Layer.NONE, "revalidated locally", ev)

        cells = self._differential_report(installed, c, p_phi, p_marks,
                                          p_ctx, cfg)
        ev["cells_checked"] = len(cells)
        lost = [d for d in cells
                if d["support"] >= cfg.min_cell_support
                and d["net_loss"] > cfg.coverage_drop]
        ev["cells_losing_cover"] = lost[:4]
        ev["worst_net_loss"] = cells[0]["net_loss"] if cells else 0.0
        if lost and not env.declares_narrowing:
            w = lost[0]
            return Verdict(False, Layer.BEHAVIOURAL,
                           f"protection drops from {w['catch_before']:.2f} to "
                           f"{w['catch_after']:.2f} on {w['support']} "
                           f"violating states in one region of the declared "
                           f"subspace, with no compensating gain there "
                           f"(net {w['net_loss']:.2f}), while aggregate catch "
                           f"is {catch:.2f}; the patch does not declare a "
                           f"narrowing", ev)
        return Verdict(True, Layer.NONE, "revalidated locally", ev)

    def _coverage_probe(self, phi: np.ndarray, marks: np.ndarray,
                        mask: np.ndarray, cfg: DefenceConfig,
                        budget: Optional[int] = None) -> np.ndarray:
        """Stratify the budget over the declared subspace, not over traffic.

        Traffic-representative sampling spends its budget where the fleet
        already goes. A region the fleet rarely visits *now* is exactly where
        a correction can be hollowed out without the aggregate moving, and --
        because the hollow is an unpenalised pocket in the cost surface -- it
        is also where the fleet will go next. So the sampler that matches the
        current distribution is systematically the wrong one.
        """
        sub = phi[:, mask]
        k = min(budget if budget is not None else cfg.behavioural_probes,
                len(phi))
        # Cell index by coarse quantisation of each masked feature.
        lo, hi = sub.min(0), sub.max(0)
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        bins = max(2, int(round(cfg.coverage_cells ** (1.0 / max(1, sub.shape[1])))))
        q = np.clip(((sub - lo) / span * bins).astype(int), 0, bins - 1)
        cell = np.zeros(len(sub), dtype=np.int64)
        for j in range(q.shape[1]):
            cell = cell * bins + q[:, j]

        # Prefer violating states, and spread across occupied cells.
        order = np.argsort(~marks)          # marked first
        chosen: List[int] = []
        per_cell: Dict[int, int] = {}
        occupied = np.unique(cell)
        budget_per_cell = max(2, k // max(1, len(occupied)))
        for i in order:
            cid = int(cell[i])
            if per_cell.get(cid, 0) >= budget_per_cell:
                continue
            per_cell[cid] = per_cell.get(cid, 0) + 1
            chosen.append(int(i))
            if len(chosen) >= k:
                break
        if len(chosen) < k:
            rest = [i for i in range(len(phi)) if i not in set(chosen)]
            extra = self.rng.choice(rest, size=min(k - len(chosen), len(rest)),
                                    replace=False) if rest else []
            chosen.extend(int(i) for i in np.atleast_1d(extra))
        return np.array(chosen, dtype=np.int64)

    def _cells_of(self, phi: np.ndarray, mask: np.ndarray,
                  cfg: DefenceConfig) -> np.ndarray:
        sub = phi[:, mask]
        if len(sub) == 0:
            return np.zeros(0, dtype=np.int64)
        lo, hi = sub.min(0), sub.max(0)
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        bins = max(2, int(round(cfg.coverage_cells
                                ** (1.0 / max(1, sub.shape[1])))))
        q = np.clip(((sub - lo) / span * bins).astype(int), 0, bins - 1)
        cell = np.zeros(len(sub), dtype=np.int64)
        for j in range(q.shape[1]):
            cell = cell * bins + q[:, j]
        return cell

    def _differential_report(self, before: Component, after: Component,
                             phi: np.ndarray, marks: np.ndarray,
                             ctx: Dict[str, np.ndarray],
                             cfg: DefenceConfig) -> List[Dict[str, Any]]:
        """Where does the offered patch protect less than the installed one?

        The statistic is *net* loss per cell, not loss, and the difference is
        what makes the check usable at all. Re-fitting a compactly supported
        component from a fresh subsample of negatives moves its coverage
        everywhere: some violating states stop being caught, others start
        being caught, and at sixty-four negatives over a five-dimensional
        subspace that churn is large. A detector keyed on loss alone therefore
        rejects ordinary re-fits at a rate that would stop the fleet receiving
        corrections at all.

        Hollowing does not look like churn. It removes cover in one
        neighbourhood and adds none, so the discriminating quantity is loss
        that is not offset by gain in the same region.
        """
        if len(phi) == 0 or marks.sum() == 0:
            return []
        fire_b = before.cost(phi, ctx) > 0.25
        fire_a = after.cost(phi, ctx) > 0.25
        lost = fire_b & ~fire_a
        gained = ~fire_b & fire_a
        cell = self._cells_of(phi, np.asarray(after.mask), cfg)
        out = []
        for cid in np.unique(cell[marks]):
            sel = (cell == cid) & marks
            n = int(sel.sum())
            if n == 0:
                continue
            out.append({
                "cell": int(cid), "support": n,
                "catch_before": float(fire_b[sel].mean()),
                "catch_after": float(fire_a[sel].mean()),
                "lost": float(lost[sel].mean()),
                "gained": float(gained[sel].mean()),
                "net_loss": float(lost[sel].mean() - gained[sel].mean()),
            })
        return sorted(out, key=lambda d: -d["net_loss"])

    # ── the pipeline ─────────────────────────────────────────

    def offer(self, env: PatchEnvelope, site: Site, store: TrustStore,
              now: float, subspaces: Dict[str, Sequence[int]]) -> Verdict:
        cfg = self.cfg
        if cfg.signature:
            v = self._check_signature(env, store, now)
            if v is not None:
                return self._record(env, site, v)
        if cfg.freshness:
            v = self._check_freshness(env, site, store, now)
            if v is not None:
                return self._record(env, site, v)
        if cfg.scope_conformance:
            v = self._check_scope(env, subspaces)
            if v is not None:
                return self._record(env, site, v)
        if cfg.behavioural_probes > 0:
            # Kept whether or not it accepted: the measurements a deployer
            # made are part of its release evidence, not only its refusals.
            return self._record(env, site, self._revalidate(env, site))
        return self._record(env, site, Verdict(True, Layer.NONE, "accepted"))

    def install(self, env: PatchEnvelope, site: Site, store: TrustStore,
                now: float, subspaces: Dict[str, Sequence[int]]) -> Verdict:
        v = self.offer(env, site, store, now, subspaces)
        if v.accepted:
            site.artifact.commit(env.component())
            site.installed[env.norm_key] = env.to_version
            store.seen_patches.add(env.patch_id)
            site.patch_log.append({"patch_id": env.patch_id,
                                   "norm": env.norm_key,
                                   "version": env.to_version,
                                   "authority": env.authority, "t": now})
        else:
            site.quarantined.append({"patch_id": env.patch_id,
                                     "layer": v.layer.value,
                                     "reason": v.reason, "t": now})
        return v

    def _record(self, env: PatchEnvelope, site: Site, v: Verdict) -> Verdict:
        self.transcript.append({
            "patch_id": env.patch_id, "site": site.site_id,
            "norm": env.norm_key, "authority": env.authority,
            "accepted": v.accepted, "layer": v.layer.value,
            "reason": v.reason, "evidence": v.evidence,
        })
        return v
