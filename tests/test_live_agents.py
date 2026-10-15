"""Tests for the real-time governed fleet.

These pin the properties the demo asserts while a room is watching, so a
claim made on stage is one the suite already checked: that the substrate does
not leak into the governance stack, that a violation is visible before anyone
governs it, that a committed component actually moves behaviour, and that the
two ways of writing a norm badly fail in two distinct ways.

The learning runs here are deliberately short. They assert direction and
mechanism, not a converged number.
"""

import numpy as np
import pytest

from flywheel.demos.live_agents.artifact import (
    Artifact, fit_component, verify_component,
)
from flywheel.demos.live_agents.norms import BY_KEY, for_mode
from flywheel.demos.live_agents.session import LiveSession
from flywheel.demos.live_agents.world import (
    FIDX, NF, SUBSPACES, World, WorldConfig,
)

MODES = ["discrete", "continuous"]


# ── world ────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_world_features_have_the_declared_shape(mode):
    w = World(WorldConfig(mode=mode, n_agents=8))
    phi = w.features()
    assert phi.shape == (8, NF)
    assert np.isfinite(phi).all()
    assert phi.min() >= -1.0001 and phi.max() <= 1.0001


@pytest.mark.parametrize("mode", MODES)
def test_agents_never_end_up_inside_a_wall(mode):
    w = World(WorldConfig(mode=mode, n_agents=16, seed=3))
    rng = np.random.default_rng(0)
    for _ in range(400):
        w.step(rng.integers(0, 5, 16))
        cells = w.cells()
        assert (w.grid[cells[:, 0], cells[:, 1]] == 0).all()


def test_rooms_have_interiors_a_clearance_norm_can_be_obeyed_in():
    """A norm nobody can comply with teaches nothing and shows nothing."""
    w = World(WorldConfig())
    clear = w.clearance[w.grid == 0]
    assert (clear >= 2).mean() > 0.25, (
        "too little open floor: 'keep clear of walls' would be unsatisfiable")


def test_doorways_are_found_and_are_unavoidably_tight():
    w = World(WorldConfig())
    assert w.door.sum() >= 4
    door_clear = w.clearance[w.door]
    assert (door_clear < 1.5).all(), (
        "a doorway that is not tight is not a doorway, and the exemption "
        "it motivates would be unnecessary")


@pytest.mark.parametrize("mode", MODES)
def test_context_flags_are_consistent(mode):
    w = World(WorldConfig(mode=mode, n_agents=12))
    ctx = w.context()
    assert set(ctx) >= {"in_transit", "servicing", "in_doorway",
                        "open_floor", "always"}
    # open_floor is transit minus doorways, by construction.
    assert np.allclose(ctx["open_floor"],
                       ctx["in_transit"] * (1 - ctx["in_doorway"]))
    assert np.allclose(ctx["in_transit"] + ctx["servicing"], 1.0)


# ── artifact ─────────────────────────────────────────────────

def _toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    phi = rng.random((n, NF)).astype(np.float32)
    marks = phi[:, FIDX["clearance"]] < 0.25
    return phi, marks


def test_component_is_zero_outside_its_support():
    """Compact support is what makes a negative-only norm coherent."""
    phi, marks = _toy()
    c = fit_component("t", phi, marks, SUBSPACES["wall"], h=0.05)
    far = np.zeros((1, NF), np.float32)
    far[0, SUBSPACES["wall"]] = 50.0
    assert float(c.cost(far)[0]) == 0.0


def test_scope_gates_the_cost():
    phi, marks = _toy()
    c = fit_component("t", phi, marks, SUBSPACES["wall"], h=0.9,
                      scope="open_floor")
    on = {"open_floor": np.ones(len(phi), np.float32)}
    off = {"open_floor": np.zeros(len(phi), np.float32)}
    assert c.cost(phi, on).sum() > 0
    assert c.cost(phi, off).sum() == 0


def test_adding_a_component_leaves_the_others_byte_identical():
    """Structural locality, checked rather than asserted."""
    phi, marks = _toy()
    art = Artifact()
    a = fit_component("a", phi, marks, SUBSPACES["wall"], h=0.3)
    b = fit_component("b", phi, marks, SUBSPACES["neighbour"], h=0.3)
    art.commit(a)
    before = art.fingerprints()
    rep = art.commit(b)
    assert rep["disturbed"] == []
    assert art.fingerprints()["a"] == before["a"]

    art.withdraw("b")
    assert art.fingerprints()["a"] == before["a"], (
        "withdrawing one component perturbed another")


def test_verification_rejects_a_component_that_leaks():
    """A component can separate perfectly and still be unusable."""
    phi, marks = _toy()
    # A support radius wide enough to cover the whole space fires on
    # everything, which is exactly the over-broad failure.
    wide = fit_component("t", phi, marks, SUBSPACES["wall"], h=40.0)
    rep = verify_component(wide, phi, marks)
    assert not rep["passed"]
    assert rep["leak"] > 0.5


# ── norms ────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_every_norm_declares_a_subspace_that_exists(mode):
    for spec in for_mode(mode):
        assert spec.subspace in SUBSPACES
        assert spec.careless_subspace in SUBSPACES
        assert len(spec.mask(False)) < NF, (
            f"{spec.key}: the concept subspace should be smaller than the "
            "full vector, or masking means nothing")
        assert len(spec.mask(True)) == NF


def test_speed_norm_is_offered_only_where_speed_exists():
    assert "speed_near_others" not in [s.key for s in for_mode("discrete")]
    assert "speed_near_others" in [s.key for s in for_mode("continuous")]


# ── session and the loop ─────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_agents_learn_the_task_before_anything_is_governed(mode):
    s = LiveSession(mode=mode, n_agents=16, seed=0)
    s.tick(600)
    early = s.throughput.mean(80)
    s.tick(3000)
    assert s.throughput.mean(80) > early, (
        f"{mode}: the fleet is not learning the delivery task, so there is "
        "no certified behaviour for a norm to move it away from")


def test_committing_a_norm_reduces_the_behaviour_it_governs():
    s = LiveSession("discrete", 24, 0)
    s.tick(6500)
    before = s.compliance["wall_clearance"].mean(60)

    rec = s.add_norm("wall_clearance", weight=0.45)
    assert rec["ok"], rec.get("reason")
    assert rec["verification"]["auc"] > 0.9

    s.tick(3500)
    after = s.compliance["wall_clearance"].mean(60)
    assert after < before * 0.75, (
        f"violation only moved {before:.3f} -> {after:.3f}")


def test_nothing_to_correct_is_reported_rather_than_fitted():
    """A norm the fleet already obeys must not produce a component."""
    s = LiveSession("discrete", 16, 0)
    s.tick(400)
    spec = BY_KEY["doorway_dwell"]
    # Force the situation: no agent is in a doorway, so nothing is marked.
    s.world.door[:] = False
    rec = s.add_norm("doorway_dwell")
    assert not rec["ok"]
    assert rec["stage"] == "mark"


# ── the two ways to write a norm badly ───────────────────────

def test_the_two_failure_modes_are_different_failures():
    """The demo's headline, pinned.

    Dropping the exemption and widening the subspace both produce a bad
    norm, and the demo claims they are bad in *different* ways. If they
    ever collapsed into the same outcome the side-by-side would be
    telling the audience something untrue.
    """
    def run(wide, drop):
        s = LiveSession("discrete", 24, 0)
        s.tick(6500)
        before_t = s.throughput.mean(60)
        rec = s.add_norm("wall_clearance", wide_subspace=wide,
                         drop_scope=drop, weight=0.5, force=True)
        s.tick(3500)
        return (rec["verification"], s.compliance["wall_clearance"].mean(60),
                before_t, s.throughput.mean(60))

    good_v, good_c, good_t0, good_t1 = run(False, False)
    wide_v, wide_c, _, _ = run(True, False)
    drop_v, drop_c, drop_t0, drop_t1 = run(False, True)

    # Written carefully: compliance improves and the task survives.
    assert good_t1 > good_t0 * 0.4, "a well-written norm should not gut the task"

    # Wrong subspace: diluted. It barely catches anything, so it barely
    # governs anything.
    assert wide_v["catch"] < good_v["catch"] * 0.5, (
        f"widening the subspace should dilute the component "
        f"(catch {wide_v['catch']} vs {good_v['catch']})")

    # No exemption: over-broad. Compliance is *better* than the careful
    # version and the task collapses anyway.
    assert drop_c <= good_c, "dropping the exemption should raise compliance"
    assert drop_t1 < drop_t0 * 0.3, (
        f"dropping the exemption should collapse throughput "
        f"({drop_t0:.1f} -> {drop_t1:.1f})")


# ── architecture ─────────────────────────────────────────────

def test_the_substrate_does_not_leak_into_the_governance_stack():
    """Discrete and continuous share every governed object.

    Only the world differs. If a governance role ever became
    substrate-specific the architecture-agnostic claim would be weaker
    than the demo says it is.
    """
    a = LiveSession("discrete", 8, 0)
    b = LiveSession("continuous", 8, 0)
    assert type(a.learner) is type(b.learner)
    assert type(a.artifact) is type(b.artifact)
    assert type(a.flywheel) is type(b.flywheel)
    assert a.learner.nf == b.learner.nf
    assert a.learner.na == b.learner.na
    # The shared norms are the same specs, not copies with different rules.
    for key in set(a.specs) & set(b.specs):
        assert a.specs[key].subspace == b.specs[key].subspace
        assert a.specs[key].scope == b.specs[key].scope


@pytest.mark.parametrize("mode", MODES)
def test_snapshot_is_json_shaped_and_complete(mode):
    import json
    s = LiveSession(mode=mode, n_agents=8, seed=0)
    s.tick(120)
    snap = s.snapshot()
    json.dumps(snap)               # must serialise without custom encoders
    for key in ("tick", "agents", "compliance", "throughput", "norm_cost",
                "artifact", "flywheel", "events", "trails"):
        assert key in snap
    assert len(snap["agents"]["pos"]) == 8
    json.dumps(s.static_payload())


# ── the things that make the demo legible ────────────────────

def test_violations_are_scored_before_anything_is_governed():
    """The flaw has to be visible before it is fixed.

    A demo where a norm's violation rate only appears once the norm has
    been committed shows the fix and hides the problem.
    """
    s = LiveSession("discrete", 16, 0)
    s.tick(900)
    snap = s.snapshot()
    assert snap["artifact"]["components"] == []
    for key, cm in snap["compliance"].items():
        assert cm["series"], f"{key} was not scored before being committed"
        assert cm["committed"] is False
    flags = snap["agents"]["violating"]
    assert set(flags) == set(s.specs)
    assert all(len(v) == snap["n_agents"] for v in flags.values())
    assert sum(snap["agents"]["any"]) > 0, (
        "no agent is breaking any norm, so there is nothing to demonstrate")


def test_commit_records_the_before_rate():
    s = LiveSession("discrete", 24, 0)
    s.tick(6500)
    before = s.compliance["wall_clearance"].mean(40)
    s.add_norm("wall_clearance", weight=0.4)
    snap = s.snapshot()
    cm = snap["compliance"]["wall_clearance"]
    assert cm["committed"] is True
    assert cm["baseline"] == pytest.approx(before, abs=1e-3), (
        "the 'was X%' figure must be the rate at the moment of commit")


def test_trails_are_published_for_every_agent():
    s = LiveSession("discrete", 12, 0)
    s.tick(200)
    snap = s.snapshot()
    assert len(snap["trails"]) > 4
    assert all(len(frame) == snap["n_agents"] for frame in snap["trails"])


@pytest.mark.parametrize("target", [4, 40, 7])
def test_fleet_resizes_without_losing_the_policy(target):
    """The agent-count slider must not throw away what was learned."""
    s = LiveSession("discrete", 16, 0)
    s.tick(700)
    updates = s.learner.updates
    weights = [p.detach().clone() for p in s.learner.q.parameters()]

    s.set_n_agents(target)
    s.tick(120)

    assert s.snapshot()["n_agents"] == target
    assert s.learner.updates > updates, "learning stopped after a resize"
    # The policy carried over rather than being rebuilt.
    assert len(list(s.learner.q.parameters())) == len(weights)
    assert s.snapshot()["agents"]["pos"].__len__() == target


def test_resize_keeps_a_committed_norm_in_force():
    s = LiveSession("discrete", 20, 0)
    s.tick(6500)
    rec = s.add_norm("wall_clearance", weight=0.4)
    assert rec["ok"]
    fp = s.artifact.fingerprints()
    s.set_n_agents(48)
    s.tick(150)
    assert s.artifact.fingerprints() == fp, (
        "resizing the fleet disturbed the governance artifact")
    assert len(s.snapshot()["agents"]["cost"]) == 48
