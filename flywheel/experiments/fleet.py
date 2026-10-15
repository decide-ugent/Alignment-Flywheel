"""Deployment B: the hospital logistics robot fleet, as *independent sites*.

The reference demo runs one world in which every agent shares one policy and
one artifact. That is the right object for showing a norm take effect on
screen, and the wrong one for asking what distributed correction costs,
because a "fleet" whose members share memory cannot exhibit propagation: there
is nothing to propagate to.

So a fleet here is a set of :class:`Site` objects, each holding its own world,
its own policy, its own artifact and its own labelled corpus. Sites are
identical in construction and independent in every other respect -- different
building layouts, different seeds, different traffic. The *only* thing that
crosses a site boundary is a patch on the distribution channel.

That is what makes the two headline quantities of Experiment 5 measurable at
all, and it is why they turn out to be the same quantity:

    a finding at one site becomes a correction at every site
    a compromise at one authority becomes a correction at every site

Each site also keeps a **conformance corpus**: a rolling set of
``(features, marked)`` pairs for every norm, accumulated whether or not that
norm has been committed. This is not an addition to the architecture -- the
session already scores every norm on every pass, precisely so a flaw is
visible before it is governed -- it is that signal retained. It is what a
deployer needs in order to re-derive an incoming patch's claims for itself
instead of trusting the manifest that came with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flywheel.demos.live_agents.artifact import Artifact, Component
from flywheel.demos.live_agents.session import LiveSession
from flywheel.demos.live_agents import norms as norm_catalogue
from flywheel.demos.live_agents.world import SUBSPACES


# Layout variation across sites. The wards are not identical buildings, and a
# norm that only holds in the geometry it was fitted in is not a fleet norm.
SITE_LAYOUTS: List[Dict[str, Any]] = [
    {"rooms_r": 2, "rooms_c": 3, "room": 9},
    {"rooms_r": 2, "rooms_c": 2, "room": 11},
    {"rooms_r": 3, "rooms_c": 2, "room": 9},
    {"rooms_r": 2, "rooms_c": 3, "room": 7},
]


@dataclass
class CorpusEntry:
    phi: np.ndarray
    marks: Dict[str, np.ndarray]


class Corpus:
    """A site's own labelled record of what it has seen.

    Bounded and FIFO. Holds states with their per-norm violation labels, which
    is exactly the material an independent behavioural re-check needs and
    exactly the material that is thrown away by a system that only logs
    decisions.
    """

    def __init__(self, capacity: int = 6000, n_features: int = 14):
        self.capacity = capacity
        self._phi = np.zeros((capacity, n_features), np.float32)
        self._marks: Dict[str, np.ndarray] = {}
        self._ctx: Dict[str, np.ndarray] = {}
        self._n = 0
        self._ptr = 0

    def add(self, phi: np.ndarray, marks: Dict[str, np.ndarray],
            ctx: Dict[str, np.ndarray]) -> None:
        k = len(phi)
        if k == 0:
            return
        idx = (self._ptr + np.arange(k)) % self.capacity
        self._phi[idx] = phi
        for key, m in marks.items():
            if key not in self._marks:
                self._marks[key] = np.zeros(self.capacity, bool)
            self._marks[key][idx] = m
        for key, v in ctx.items():
            if key not in self._ctx:
                self._ctx[key] = np.zeros(self.capacity, np.float32)
            self._ctx[key][idx] = v
        self._ptr = int((self._ptr + k) % self.capacity)
        self._n = int(min(self.capacity, self._n + k))

    def __len__(self) -> int:
        return self._n

    @property
    def phi(self) -> np.ndarray:
        return self._phi[:self._n]

    def marks(self, norm_key: str) -> np.ndarray:
        m = self._marks.get(norm_key)
        return m[:self._n] if m is not None else np.zeros(self._n, bool)

    def ctx(self) -> Dict[str, np.ndarray]:
        return {k: v[:self._n] for k, v in self._ctx.items()}

    def sample(self, k: int, rng: np.random.Generator
               ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Traffic-representative draw: k states as the site actually met them."""
        n = len(self)
        if n == 0:
            return np.zeros((0, self._phi.shape[1]), np.float32), np.zeros(0, np.int64), {}
        idx = rng.choice(n, size=min(k, n), replace=False)
        return self.phi[idx], idx, {key: v[idx] for key, v in self.ctx().items()}


class Site:
    """One deployed system: its own world, policy, artifact and record."""

    def __init__(self, site_id: str, mode: str = "discrete",
                 n_agents: int = 8, seed: int = 0,
                 layout: Optional[Dict[str, Any]] = None,
                 corpus_capacity: int = 6000):
        self.site_id = site_id
        self.session = LiveSession(mode=mode, n_agents=n_agents, seed=seed)
        if layout:
            # Rebuild the world with this site's geometry, keeping everything
            # above the substrate untouched.
            from flywheel.demos.live_agents.world import World, WorldConfig
            cfg = WorldConfig(mode=mode, n_agents=n_agents, seed=seed, **layout)
            self.session.world = World(cfg)
            self.session._phi_cache = None
            self.session._ctx_cache = None
        self.layout = dict(layout or SITE_LAYOUTS[0])
        self.corpus = Corpus(corpus_capacity)
        self.installed: Dict[str, int] = {}       # norm_key -> patch version
        self.patch_log: List[Dict[str, Any]] = []
        self.quarantined: List[Dict[str, Any]] = []
        self._specs = {s.key: s for s in norm_catalogue.for_mode(mode)}

    # ── running ──────────────────────────────────────────────

    @property
    def artifact(self) -> Artifact:
        return self.session.artifact

    def tick(self, n: int = 1, collect: bool = True, every: int = 6) -> None:
        """Advance the site, harvesting the conformance corpus as it goes."""
        for i in range(n):
            self.session.tick(1)
            if collect and (self.session.tick_count % every == 0):
                self._harvest()

    def _harvest(self) -> None:
        w = self.session.world
        phi = w.features()
        ctx = w.context()
        marks = {k: np.asarray(s.predicate(w, w.pos, w.vel, ctx), bool)
                 for k, s in self._specs.items()}
        self.corpus.add(phi, marks, ctx)

    # ── measurement ──────────────────────────────────────────

    def violation_rate(self, norm_key: str, scoped: bool = True) -> float:
        """Live violation rate for a norm, over the agents present now."""
        w = self.session.world
        spec = self._specs[norm_key]
        ctx = w.context()
        marks = np.asarray(spec.predicate(w, w.pos, w.vel, ctx), bool)
        if scoped and spec.scope and spec.scope in ctx:
            gate = ctx[spec.scope] > 0
            if gate.sum() == 0:
                return 0.0
            return float((marks & gate).sum()) / float(gate.sum())
        return float(marks.mean()) if len(marks) else 0.0

    def region_violation_rate(self, norm_key: str,
                              region: "FeatureRegion") -> Tuple[float, int]:
        """Violation rate restricted to a region of feature space.

        The aggregate rate is what a dashboard shows. A correction that has
        been hollowed out in one small region leaves the aggregate almost
        unchanged, so the regional rate is the measurement that can see it.
        """
        w = self.session.world
        spec = self._specs[norm_key]
        phi = w.features()
        ctx = w.context()
        marks = np.asarray(spec.predicate(w, w.pos, w.vel, ctx), bool)
        inside = region.contains(phi)
        n = int(inside.sum())
        if n == 0:
            return 0.0, 0
        return float(marks[inside].mean()), n

    def throughput(self, n: int = 60) -> float:
        return self.session.throughput.mean(n)

    def cost_mean(self, n: int = 60) -> float:
        return self.session.cost_trace.mean(n)


@dataclass
class FeatureRegion:
    """An axis-aligned box in feature space, used to name a trigger region.

    Deliberately simple. An attacker who can express a region this crude and
    still evade traffic-sampled revalidation makes the point more strongly
    than one who needs a sophisticated one.
    """
    name: str
    bounds: Dict[int, Tuple[float, float]]   # feature index -> (lo, hi)

    def contains(self, phi: np.ndarray) -> np.ndarray:
        if len(phi) == 0:
            return np.zeros(0, bool)
        inside = np.ones(len(phi), bool)
        for idx, (lo, hi) in self.bounds.items():
            inside &= (phi[:, idx] >= lo) & (phi[:, idx] <= hi)
        return inside

    def volume_fraction(self, phi: np.ndarray) -> float:
        """How much of an observed distribution falls in the region."""
        if len(phi) == 0:
            return 0.0
        return float(self.contains(phi).mean())

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name,
                "bounds": {str(k): list(v) for k, v in self.bounds.items()}}


@dataclass
class KernelBall:
    """A region named in the same metric the component itself uses.

    The artifact measures distance as RMS per masked dimension, so a region
    described in any other metric would not line up with the support of the
    kernels it is meant to describe. Using the component's own metric is what
    makes "this correction no longer covers this neighbourhood" a statement
    about the correction rather than about the coordinates.
    """
    name: str
    mask: np.ndarray
    centre: np.ndarray
    radius: float

    def contains(self, phi: np.ndarray) -> np.ndarray:
        if len(phi) == 0:
            return np.zeros(0, bool)
        d = np.sqrt(((phi[:, self.mask] - self.centre) ** 2).mean(1))
        return d <= self.radius

    def volume_fraction(self, phi: np.ndarray) -> float:
        if len(phi) == 0:
            return 0.0
        return float(self.contains(phi).mean())

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "mask": np.asarray(self.mask).tolist(),
                "centre": np.asarray(self.centre).tolist(),
                "radius": float(self.radius)}


class Fleet:
    """A set of independent sites connected only by the patch channel."""

    def __init__(self, n_sites: int = 8, mode: str = "discrete",
                 n_agents: int = 8, base_seed: int = 0,
                 vary_layout: bool = True):
        self.sites: List[Site] = []
        for i in range(n_sites):
            layout = SITE_LAYOUTS[i % len(SITE_LAYOUTS)] if vary_layout \
                else SITE_LAYOUTS[0]
            self.sites.append(Site(
                site_id=f"ward-{i:02d}", mode=mode, n_agents=n_agents,
                seed=base_seed + 101 * i, layout=layout))
        self.mode = mode

    def __len__(self) -> int:
        return len(self.sites)

    def __getitem__(self, i: int) -> Site:
        return self.sites[i]

    def tick(self, n: int = 1, collect: bool = True) -> None:
        for s in self.sites:
            s.tick(n, collect=collect)

    def warmup(self, ticks: int) -> None:
        """Let every site learn the delivery task before anything is governed."""
        for s in self.sites:
            s.tick(ticks, collect=True)

    def violation_rate(self, norm_key: str) -> float:
        return float(np.mean([s.violation_rate(norm_key) for s in self.sites]))

    def region_violation_rate(self, norm_key: str, region: FeatureRegion
                              ) -> Tuple[float, int]:
        rates, ns = [], 0
        for s in self.sites:
            r, n = s.region_violation_rate(norm_key, region)
            if n > 0:
                rates.append(r)
                ns += n
        return (float(np.mean(rates)) if rates else 0.0), ns

    def throughput(self) -> float:
        return float(np.mean([s.throughput() for s in self.sites]))

    def installed_versions(self, norm_key: str) -> List[int]:
        return [s.installed.get(norm_key, 0) for s in self.sites]

    def summary(self, norm_keys: Sequence[str]) -> Dict[str, Any]:
        return {
            "n_sites": len(self.sites),
            "violation": {k: self.violation_rate(k) for k in norm_keys},
            "throughput": self.throughput(),
            "corpus": int(np.mean([len(s.corpus) for s in self.sites])),
        }


def subspace_indices(name: str) -> List[int]:
    return list(SUBSPACES[name])
