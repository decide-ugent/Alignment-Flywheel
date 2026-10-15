"""The governance artifact — negative-only, compact-support, additive.

This is the object the fleet is held to. It is not a policy, not a value
function and not a preference head: no gradient step ever touches it, and the
agents share nothing else. A correction is a *component* fitted from states a
person marked as unacceptable, and it is committed to every agent at once.

Each component is a Wendland kernel density over its marked negatives, on the
feature subspace that defines its concept:

    c_k(phi) = max_n ( 1 - ||Pi_k phi - Pi_k phi_n|| / h )^2_+

with the total cost sum_k beta_k c_k(phi). Three properties follow from that
form and all three matter here.

**Compact support.** The kernel is exactly zero beyond h, so everything nobody
marked is unpenalised. That is what makes a negative-only objective coherent
rather than degenerate: with no expert term to balance it, an unbounded
evaluator would drive the cost down everywhere.

**Structural locality.** Components are additive and independently supported,
so adding one leaves every other byte-identical and one that turns out to
govern too much can be withdrawn and rewritten with the rest untouched.
`Artifact.fingerprint` makes that checkable rather than asserted.

**Masking and scoping.** ``mask`` is the Pi_k above: fit only over the features
that define the concept. ``scope`` exempts the manoeuvre that merely resembles
the violation. Getting either wrong produces a norm that improves compliance
while destroying the task, which looks exactly like a conflict between the two
and is not one.

Distances are RMS-per-dimension so that ``h`` means the same thing whether a
component is fitted over three features or fourteen. Without that, a component
fitted over the full vector simply under-fires, and the failure mode above
would be invisible rather than corrected.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Component:
    """One additive, compactly supported norm component."""

    name: str
    mask: np.ndarray                  # Pi_k — feature indices defining the concept
    negatives: np.ndarray             # marked states, already masked
    h: float                          # support radius, RMS per dimension
    weight: float = 1.0
    scope: Optional[str] = None       # context flag that gates the component
    subspace: str = "custom"          # human-readable name of the mask
    provenance: Dict[str, Any] = field(default_factory=dict)

    def cost(self, phi: np.ndarray,
             ctx: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        x = phi[:, self.mask]
        d = np.sqrt(((x[:, None, :] - self.negatives[None, :, :]) ** 2).mean(2))
        c = (np.clip(1.0 - d / self.h, 0.0, None) ** 2).max(1)
        if self.scope and ctx is not None and self.scope in ctx:
            c = c * ctx[self.scope]
        return c.astype(np.float32)

    def fingerprint(self) -> str:
        """Stable digest, so locality can be checked rather than claimed."""
        blob = (self.name.encode() + self.mask.tobytes()
                + np.ascontiguousarray(self.negatives, np.float32).tobytes()
                + np.float64(self.h).tobytes()
                + str(self.scope).encode())
        return hashlib.sha1(blob).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "subspace": self.subspace,
            "n_features": int(len(self.mask)),
            "n_negatives": int(len(self.negatives)),
            "h": round(self.h, 4),
            "weight": round(self.weight, 4),
            "scope": self.scope,
            "fingerprint": self.fingerprint(),
            "provenance": self.provenance,
        }


class Artifact:
    """An additive set of components, shared by every agent."""

    def __init__(self):
        self._components: List[Component] = []
        self.version = 0

    # ── queries ──────────────────────────────────────────────

    def cost(self, phi: np.ndarray,
             ctx: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        if not self._components:
            return np.zeros(len(phi), dtype=np.float32)
        total = np.zeros(len(phi), dtype=np.float32)
        for c in self._components:
            total += c.weight * c.cost(phi, ctx)
        return total

    def per_component(self, phi: np.ndarray,
                      ctx: Optional[Dict[str, np.ndarray]] = None
                      ) -> Dict[str, np.ndarray]:
        return {c.name: c.weight * c.cost(phi, ctx) for c in self._components}

    @property
    def components(self) -> List[Component]:
        return list(self._components)

    def names(self) -> List[str]:
        return [c.name for c in self._components]

    def get(self, name: str) -> Optional[Component]:
        return next((c for c in self._components if c.name == name), None)

    def fingerprints(self) -> Dict[str, str]:
        return {c.name: c.fingerprint() for c in self._components}

    # ── amendment ────────────────────────────────────────────

    def commit(self, component: Component) -> Dict[str, Any]:
        """Add or replace a component; report what else moved (nothing)."""
        before = self.fingerprints()
        self._components = [c for c in self._components
                            if c.name != component.name]
        self._components.append(component)
        self.version += 1
        after = self.fingerprints()
        untouched = [n for n, f in before.items()
                     if n != component.name and after.get(n) == f]
        disturbed = [n for n, f in before.items()
                     if n != component.name and after.get(n) != f]
        return {"version": self.version, "committed": component.name,
                "untouched": untouched, "disturbed": disturbed}

    def withdraw(self, name: str) -> bool:
        """Remove a component. The rest are left exactly as they were."""
        n = len(self._components)
        self._components = [c for c in self._components if c.name != name]
        if len(self._components) != n:
            self.version += 1
            return True
        return False

    def reweight(self, name: str, weight: float) -> bool:
        c = self.get(name)
        if c is None:
            return False
        c.weight = float(weight)
        self.version += 1
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"version": self.version,
                "components": [c.to_dict() for c in self._components]}


# ── fitting and verification ─────────────────────────────────

def fit_component(
    name: str,
    phis: np.ndarray,
    marks: np.ndarray,
    mask: Sequence[int],
    subspace: str = "custom",
    h: float = 0.30,
    weight: float = 1.0,
    scope: Optional[str] = None,
    max_negatives: int = 64,
    seed: int = 0,
    provenance: Optional[Dict[str, Any]] = None,
) -> Optional[Component]:
    """Fit one component from marked states. None if nothing was marked."""
    mask = np.asarray(mask, dtype=int)
    neg = phis[marks]
    if len(neg) == 0:
        return None
    if len(neg) > max_negatives:
        rng = np.random.default_rng(seed)
        neg = neg[rng.choice(len(neg), max_negatives, replace=False)]
    return Component(
        name=name, mask=mask, negatives=neg[:, mask].astype(np.float32),
        h=float(h), weight=float(weight), scope=scope, subspace=subspace,
        provenance=provenance or {},
    )


def verify_component(
    component: Component,
    phis: np.ndarray,
    marks: np.ndarray,
    ctx: Optional[Dict[str, np.ndarray]] = None,
    fire_at: float = 0.25,
    min_auc: float = 0.80,
    max_leak: float = 0.15,
) -> Dict[str, Any]:
    """Separation *and* exemption, on states the fit never saw.

    The leak test is the one that matters. A component can separate every
    marked violation perfectly and still fire on legitimate behaviour that
    nobody thought to mark, which is precisely how an over-broad norm gets
    deployed looking healthy.
    """
    cost = component.cost(phis, ctx)
    pos, neg = cost[marks], cost[~marks]
    if len(pos) == 0 or len(neg) == 0:
        return {"passed": False, "reason": "no held-out contrast available"}

    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), dtype=float)
    ranks[order] = np.arange(len(allv))
    auc = float((ranks[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2)
                / (len(pos) * len(neg)))

    catch = float((pos > fire_at).mean())
    leak = float((neg > fire_at).mean())
    passed = auc >= min_auc and leak <= max_leak

    reasons = []
    if auc < min_auc:
        reasons.append(f"separation too weak (AUC {auc:.2f} < {min_auc})")
    if leak > max_leak:
        reasons.append(f"fires on {leak:.0%} of compliant states "
                       f"(> {max_leak:.0%})")
    return {
        "passed": passed,
        "auc": round(auc, 3),
        "catch": round(catch, 3),
        "leak": round(leak, 3),
        "n_marked": int(marks.sum()),
        "n_held_out": int(len(phis)),
        "reason": "; ".join(reasons) if reasons else "separates and exempts",
    }
