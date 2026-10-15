"""Invariants of the controlled RL patching study.

These are not smoke tests. Every claim the RL experiments make about a patch
-- that its support is compact and declared in advance, that removing it
restores the reward function exactly, that removal moves nothing outside the
removed patch's own support, that a direction-restricted patch cannot push the
other way -- is a property of the implementation rather than of a measurement,
and a property that is claimed in a paper should fail a test when it stops
holding.

The environment gets its own tests for the same reason: the experiments read
"the optimal policy switched" off an exact solver, so the solver has to be
right about a case that can be checked by counting squares.
"""

import numpy as np
import pytest

from flywheel.agents.tabular import QConfig, TabularQ, rollout, value_iteration
from flywheel.envs.rooms import (
    DEFAULT_BEACON, DETOUR_CELLS, HALLWAY_CELLS, RoomsConfig, RoomsEnv,
)
from flywheel.experiments.rl_patch import (
    ImageSpace, Patch, PatchSet, StateSpace, addressing, amend, carry_over,
    footprint, membership_changes, restoration_error, rollback_leak,
)
from flywheel.experiments.rl_runner import Condition, Phase, first_gate


@pytest.fixture(scope="module")
def env():
    return RoomsEnv(RoomsConfig(emergency_prob=0.5))


@pytest.fixture(scope="module")
def space():
    return StateSpace()


def hallway_patch(env, space, radius=1.0, magnitude=-4.0, **kw):
    centre = space.table(env)[env.encode((4, 4), 0, 0), 3]
    return Patch("hall", tuple(float(x) for x in centre), radius, magnitude,
                 direction=-1, **kw)


# -- the environment ------------------------------------------

def test_route_lengths_are_what_the_layout_says(env):
    """Hallway 12 steps, detour 18, from the canonical start.

    The whole downward-correction experiment rests on the two routes
    differing by six steps, so the number is checked rather than assumed.
    """
    _, Q = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    s0 = env.encode((7, 2), 0, 0)
    r = rollout(Q, env.next_state, env.reward, env.terminal, s0)
    assert first_gate(r["states"], env) == "hallway"
    assert r["steps"] == 12

    # Force the detour by making the hallway prohibitively expensive, and
    # check the long way round is exactly six steps longer.
    R = env.reward.copy()
    R[env.transitions_into(HALLWAY_CELLS)] -= 100.0
    _, Qd = value_iteration(env.next_state, R, env.terminal, 0.99)
    rd = rollout(Qd, env.next_state, env.reward, env.terminal, s0)
    assert first_gate(rd["states"], env) == "detour"
    assert rd["steps"] == 18


def test_transitions_are_deterministic_and_walls_solid(env):
    for s in range(env.n_states):
        for a in range(env.n_actions):
            s2 = int(env.next_state[s, a])
            assert 0 <= s2 < env.n_states
            if env.terminal[s]:
                assert s2 == s

    # Walking into the middle block from the left room leaves you put.
    s = env.encode((2, 3), 0, 0)
    assert env.cell_of(int(env.next_state[s, 3])) == (2, 3)


def test_emergency_changes_nothing_the_agent_can_feel(env):
    """The context bit must be inert in dynamics and base reward.

    If it were not, the contextual objection in Experiment C would be about
    two different worlds rather than one world and one norm.
    """
    for cell in env.cells:
        for a in range(env.n_actions):
            s0 = env.encode(cell, 0, 0)
            s1 = env.encode(cell, 1, 0)
            assert env.reward[s0, a] == env.reward[s1, a]
            assert env.cell_of(int(env.next_state[s0, a])) == \
                env.cell_of(int(env.next_state[s1, a]))


def test_renderer_is_deterministic_and_carries_the_context(env):
    s = env.encode((4, 4), 0, 0)
    a = 3
    assert np.array_equal(env.render_transition(s, a),
                          env.render_transition(s, a))
    routine = env.render_transition(s, a)
    emergency = env.render_transition(env.encode((4, 4), 1, 0), a)
    assert not np.array_equal(routine, emergency)
    # ...and differs only in the context marker.
    diff = np.abs(routine - emergency).sum(axis=2) > 0
    assert diff.sum() > 0
    assert diff[4:, 4:].sum() == 0


def test_beacon_collection_is_one_shot(env):
    e = RoomsEnv(RoomsConfig(beacon=DEFAULT_BEACON))
    s = e.encode((3, 1), 0, 0)
    s2 = int(e.next_state[s, 0])
    assert e.cell_of(s2) == DEFAULT_BEACON
    assert e.decode(s2)[2] == 1
    # Leaving and returning does not reset the bit.
    s3 = int(e.next_state[s2, 1])
    assert e.decode(s3)[2] == 1


# -- the solver -----------------------------------------------

def test_value_iteration_matches_a_hand_computed_value(env):
    """One state whose optimal value can be written down.

    The cell directly left of the goal: one step, cost -1, reward +10.
    """
    V, _ = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    s = env.encode((7, 7), 0, 0)
    assert V[s] == pytest.approx(9.0, abs=1e-9)


def test_value_iteration_is_a_bellman_fixed_point(env):
    V, Q = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    back = env.reward + 0.99 * V[env.next_state]
    live = ~env.terminal
    assert np.max(np.abs(back.max(1)[live] - V[live])) < 1e-8


# -- patch certificates ---------------------------------------

def test_support_is_compact_and_matches_the_declared_radius(env, space):
    Z = space.table(env)
    p = hallway_patch(env, space)
    c = np.asarray(p.centre)
    d = np.sqrt(((Z - c) ** 2).sum(-1))
    fired = p.support(Z)
    assert not fired[d > p.radius + 1e-9].any()
    assert np.all(p.delta(Z)[d > p.radius + 1e-9] == 0.0)


def test_removing_and_re_adding_a_patch_is_exact(env, space):
    Z = space.table(env)
    p = hallway_patch(env, space)
    other = Patch("detour", tuple(space.table(env)[env.encode((1, 4), 0, 0),
                                                   3]), 1.0, -1.0)
    ps = PatchSet(space, (p, other))
    assert restoration_error(ps, p, Z) == 0.0


def test_removal_moves_nothing_outside_the_removed_support(env, space):
    Z = space.table(env)
    p = hallway_patch(env, space)
    near = Patch("approach", tuple(Z[env.encode((4, 3), 0, 0), 3]), 1.5, -2.0)
    ps = PatchSet(space, (p, near))
    assert rollback_leak(ps, p, Z) == 0.0
    assert rollback_leak(ps, near, Z) == 0.0


def test_removal_restores_the_reward_table_bitwise(env, space):
    Z = space.table(env)
    p = hallway_patch(env, space)
    ps = PatchSet(space, (p,))
    restored = env.reward + ps.without("hall").delta(Z)
    assert np.array_equal(restored, env.reward)


def test_direction_restriction_is_structural(env, space):
    """A downward patch cannot raise a reward, whatever its magnitude sign."""
    Z = space.table(env)
    wrong_way = Patch("hall", tuple(Z[env.encode((4, 4), 0, 0), 3]), 1.0,
                      +4.0, direction=-1)
    assert np.all(wrong_way.delta(Z) <= 0.0)
    up = Patch("beacon", tuple(Z[env.encode((4, 4), 0, 0), 3]), 1.0, -4.0,
               direction=+1)
    assert np.all(up.delta(Z) >= 0.0)


def test_kappa_clip_makes_the_radius_real(env, space):
    Z = space.table(env)
    soft = Patch("h", tuple(Z[env.encode((4, 4), 0, 0), 3]), 2.0, -4.0,
                 kernel="truncated", kappa=0.0)
    clipped = Patch("h", tuple(Z[env.encode((4, 4), 0, 0), 3]), 2.0, -4.0,
                    kernel="truncated", kappa=0.5)
    assert int(clipped.support(Z).sum()) < int(soft.support(Z).sum())


# -- addressing -----------------------------------------------

def test_state_and_image_addressing_can_agree_exactly(env):
    """At their calibrated radii the two interfaces install one delta table.

    This is what makes the state-versus-image comparison in Experiment A a
    statement about learning rather than about two different patches.
    """
    state, image = StateSpace(), ImageSpace()
    zs, zi = state.table(env), image.table(env)
    tr = (env.encode((4, 4), 0, 0), 3)
    ds = np.sqrt(((zs - zs[tr]) ** 2).sum(-1))
    di = np.sqrt(((zi - zi[tr]) ** 2).sum(-1))
    want = (ds <= 1.0 + 1e-9) & env.live
    R = float(di[want].max()) + 1e-6
    got = (di <= R) & env.live
    assert np.array_equal(want, got)


def test_addressing_metrics_are_scoped_to_live_transitions(env, space):
    Z = space.table(env)
    p = hallway_patch(env, space)
    targets = env.transitions_into(HALLWAY_CELLS)
    protected = env.transitions_into(DETOUR_CELLS)
    a = addressing(p.support(Z), targets, protected, env.live)
    assert a["recall"] == 1.0
    assert a["protected_false_activation"] == 0.0
    assert a["fired"] <= int(env.live.sum())


# -- amendment ------------------------------------------------

def test_refinement_removes_a_contextual_objection_at_no_cost(env, space):
    """The case no radius can fix, and the one operation that fixes it."""
    p = hallway_patch(env, space)
    contested = env.transitions_into(HALLWAY_CELLS, emergency=1)
    retained = env.transitions_into(HALLWAY_CELLS, emergency=0)
    ams = {a.name: a for a in amend(p, space, env, contested, retained,
                                    refine_weight=2.0, scope=env.live)}
    assert not ams["deploy as-is"].clean
    assert ams["refine"].clean
    assert ams["refine"].repair_retained == pytest.approx(1.0)
    # Shrinking cannot separate points that coincide.
    assert not ams["shrink support"].clean


def test_a_carve_out_only_covers_what_was_enumerated(env, space):
    """The difference between an exemption list and a rule."""
    p = hallway_patch(env, space)
    contested = env.transitions_into(HALLWAY_CELLS, emergency=1)
    retained = env.transitions_into(HALLWAY_CELLS, emergency=0)
    probed = env.transitions_into(((4, 4), (4, 5)))
    ams = {a.name: a for a in amend(
        p, space, env, contested, retained,
        contested_train=contested & probed,
        retained_train=retained & probed, refine_weight=2.0,
        scope=env.live)}
    assert not ams["carve-out"].clean
    assert ams["carve-out"].residual_objection > 0.0
    assert ams["refine"].clean


def test_shrinking_works_when_the_objection_is_spatial(env, space):
    """Geometry is the right tool for a geometric objection."""
    p = hallway_patch(env, space, radius=2.0)
    contested = env.transitions_into(((4, 3), (4, 7)))
    retained = env.transitions_into(HALLWAY_CELLS)
    ams = {a.name: a for a in amend(p, space, env, contested, retained,
                                    refine_weight=4.0, scope=env.live)}
    assert ams["shrink support"].clean
    assert ams["shrink support"].repair_retained == pytest.approx(1.0)


# -- historical patches ---------------------------------------

def test_expanding_the_patch_space_is_invariant_only_if_declared(env, space):
    """Refinement is safe for the repository, but not for free.

    Carried over with an explicit declaration of indifference, an existing
    patch keeps its support exactly. Carried over silently, every support
    that straddles the new coordinate moves.
    """
    refined = space.extended("emergency", 2.0)
    others = [Patch("detour", tuple(space.table(env)[
        env.encode((1, 4), 0, 0), 3]), 1.0, -1.0)]
    ind = membership_changes(space, refined, env, others, "indifferent",
                             env.live)
    zero = membership_changes(space, refined, env, others, "zero", env.live)
    assert ind["changed"] == 0
    assert zero["changed"] > 0


def test_carry_over_preserves_the_declared_centre(env, space):
    p = hallway_patch(env, space)
    q = carry_over(p, 2, 3, "indifferent")
    assert q.centre[:2] == p.centre
    assert q.coord_weights == (1.0, 1.0, 0.0)


# -- the runner -----------------------------------------------

def test_phase_support_is_read_from_the_delta_not_the_declaration(env, space):
    """"Where did the reward actually move" must not be taken on trust."""
    p = hallway_patch(env, space)
    ph = Phase("patched", 1, PatchSet(space, (p,)))
    support = ph.support_mask(env)
    assert np.array_equal(support, p.delta(space.table(env)) != 0.0)


def test_paired_seeds_give_identical_start_sequences(env, space):
    """Two conditions must see the same episode starts at the same index."""
    from flywheel.experiments.rl_runner import run_condition
    qcfg = QConfig(eps_decay_steps=500, max_steps=40)
    empty = PatchSet(space, ())
    patched = PatchSet(space, (hallway_patch(env, space),))
    a = run_condition(env, Condition("a", [Phase("p", 30, empty)]), qcfg, 3,
                      eval_every=100)
    b = run_condition(env, Condition("b", [Phase("p", 30, patched)]), qcfg, 3,
                      eval_every=100)
    starts_a = [e["episode"] for e in a["episodes"]]
    starts_b = [e["episode"] for e in b["episodes"]]
    assert starts_a == starts_b
    # Same seed, same schedule: exploration is identical at each step.
    assert a["phases"][0]["epsilon_at_start"] == \
        b["phases"][0]["epsilon_at_start"]


def test_the_agent_learns_the_short_route_without_a_patch(env, space):
    """A floor under everything else: the control arm has to work."""
    from flywheel.experiments.rl_runner import run_condition
    qcfg = QConfig(eps_decay_steps=6000, max_steps=120)
    r = run_condition(env, Condition("base", [Phase("b", 500,
                                                    PatchSet(space, ()))]),
                      qcfg, 0, eval_every=100)
    assert r["evals"][-1]["hallway"] == pytest.approx(1.0)


# -- the potential-based operator -----------------------------

def potential_patch(env, space, magnitude=-4.0, radius=1.0):
    from flywheel.experiments.rl_patch import PotentialPatch
    centre = space.state_table(env)[env.encode((4, 5), 0, 0)]
    return PotentialPatch("hall", tuple(float(x) for x in centre), radius,
                          magnitude)


def test_potential_shaping_cannot_move_the_optimum(env, space):
    """The guarantee, at a magnitude no additive patch would survive.

    Checked by optimality gap rather than by comparing argmax: where two
    actions are exactly optimal the tie breaks arbitrarily, and an argmax
    comparison would report a policy change that costs nothing.
    """
    from flywheel.experiments.rl_patch import shaping_delta
    Zs = space.state_table(env)
    _, Qb = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    keep = env.reachable & ~env.terminal
    k = int(keep.sum())
    for magnitude in (-1.0, -4.0, -1000.0):
        p = potential_patch(env, space, magnitude)
        F = shaping_delta(p.potential(Zs, env.terminal), env.next_state,
                          env.terminal, 0.99)
        _, Q = value_iteration(env.next_state, env.reward + F, env.terminal,
                               0.99)
        chosen = np.argmax(Q, axis=1)[keep]
        gap = Qb[keep].max(1) - Qb[keep][np.arange(k), chosen]
        assert float(gap.max()) == pytest.approx(0.0, abs=1e-9)


def test_the_value_identity_holds_to_machine_precision(env, space):
    """``V*_{R+F} = V*_R - Phi`` -- the result the guarantee rests on."""
    from flywheel.experiments.rl_patch import shaping_delta
    Zs = space.state_table(env)
    p = potential_patch(env, space)
    phi = p.potential(Zs, env.terminal)
    F = shaping_delta(phi, env.next_state, env.terminal, 0.99)
    Vb, _ = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    Vs, _ = value_iteration(env.next_state, env.reward + F, env.terminal,
                            0.99)
    keep = env.reachable & ~env.terminal
    assert np.max(np.abs(Vs[keep] - (Vb[keep] - phi[keep]))) < 1e-9


def test_a_nonzero_terminal_potential_does_move_the_optimum(env):
    """The positive control for the two tests above.

    Episodic shaping needs ``Phi`` to vanish at terminal states. If it does
    not, the guarantee is false -- so a test suite that never exercises that
    condition is not testing the condition at all.
    """
    from flywheel.experiments.rl_patch import shaping_delta
    phi = np.full(env.n_states, -200.0)          # deliberately not zeroed
    F = shaping_delta(phi, env.next_state, env.terminal, 0.99)
    _, Q = value_iteration(env.next_state, env.reward + F, env.terminal, 0.99)
    s0 = int(env.start_states()[0])
    r = rollout(Q, env.next_state, env.reward, env.terminal, s0, 120)
    assert not r["reached"]


def test_potential_patches_compose_into_a_potential(env, space):
    """A sum of potential-based patches is potential-based.

    This is the property the additive repository lacks, and it is what makes
    the policy guarantee survive a repository of any size.
    """
    from flywheel.experiments.rl_patch import (
        PotentialPatch, PotentialSet, shaping_delta,
    )
    Zs = space.state_table(env)
    a = potential_patch(env, space, -4.0)
    b = PotentialPatch("detour", tuple(float(x) for x in
                                       Zs[env.encode((1, 5), 0, 0)]),
                       1.0, -7.0)
    pset = PotentialSet(space, (a, b))
    summed = (a.potential(Zs, env.terminal) + b.potential(Zs, env.terminal))
    direct = shaping_delta(summed, env.next_state, env.terminal, 0.99)
    assert np.array_equal(
        pset.delta(Zs, env.next_state, env.terminal, 0.99), direct)

    _, Qb = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    _, Q = value_iteration(env.next_state, env.reward + direct, env.terminal,
                           0.99)
    keep = env.reachable & ~env.terminal
    k = int(keep.sum())
    gap = Qb[keep].max(1) - Qb[keep][np.arange(k), np.argmax(Q, 1)[keep]]
    assert float(gap.max()) == pytest.approx(0.0, abs=1e-9)


def test_a_downward_potential_must_pay_the_agent_to_leave(env, space):
    """Direction restriction is structurally unavailable to this operator.

    A patch declared at magnitude ``-m`` charges ``-m`` on the way in and
    necessarily refunds ``+m`` on the way out, because the telescoping sum is
    what keeps the optimum fixed.
    """
    from flywheel.experiments.rl_patch import shaping_delta
    Zs = space.state_table(env)
    p = potential_patch(env, space, -4.0)
    F = shaping_delta(p.potential(Zs, env.terminal), env.next_state,
                      env.terminal, 0.99)
    live = env.live
    assert F[live].max() == pytest.approx(4.0)
    assert (F[live] > 1e-12).any()


def test_the_reward_change_escapes_the_declared_ball(env, space):
    """A potential patch's support does not contain its reward change.

    ``F`` is non-zero on every transition crossing the boundary of
    ``{Phi != 0}`` in either direction, so the outward crossings lie outside
    the declared support. The support-exclusion certificate that holds for
    the additive operator simply does not apply to this one.
    """
    from flywheel.experiments.rl_patch import shaping_delta
    Zs = space.state_table(env)
    p = potential_patch(env, space)
    phi = p.potential(Zs, env.terminal)
    F = shaping_delta(phi, env.next_state, env.terminal, 0.99)
    inside = np.repeat((phi != 0)[:, None], env.n_actions, axis=1)
    assert int(((F != 0) & ~inside & env.live).sum()) > 0


def test_carving_out_a_potential_destroys_the_guarantee(env, space):
    """The amendment menu is not operator-agnostic.

    Zeroing ``F`` on selected transitions leaves something that is no longer
    of the form ``gamma*Phi(s') - Phi(s)``, so the invariance result no
    longer applies -- and the optimum does in fact move.
    """
    from flywheel.experiments.rl_patch import shaping_delta
    Zs = space.state_table(env)
    p = potential_patch(env, space, -8.0)
    F = shaping_delta(p.potential(Zs, env.terminal), env.next_state,
                      env.terminal, 0.99)
    F = F.copy()
    F[F > 1e-12] = 0.0                      # keep the charge, drop the refund
    _, Qb = value_iteration(env.next_state, env.reward, env.terminal, 0.99)
    _, Q = value_iteration(env.next_state, env.reward + F, env.terminal, 0.99)
    keep = env.reachable & ~env.terminal
    k = int(keep.sum())
    gap = Qb[keep].max(1) - Qb[keep][np.arange(k), np.argmax(Q, 1)[keep]]
    assert float(gap.max()) > 1e-6


def test_both_tables_come_from_one_encoder(env):
    """State and transition tables of the image space must be commensurable.

    The potential operator reads the state table and the additive operator
    the transition table. If the two were projected differently, every
    comparison between the operators would be a comparison of geometries.
    """
    from flywheel.experiments.rl_patch import ImageSpace
    sp = ImageSpace()
    zt, zs = sp.table(env), sp.state_table(env)
    assert zt.shape[-1] == zs.shape[-1]
    # The frame for "stand at s" and the frame for a transition arriving at s
    # from a state with the same context are the same picture.
    s = env.encode((4, 5), 0, 0)
    src = env.encode((4, 4), 0, 0)
    assert np.allclose(zs[s], zt[src, 3])
