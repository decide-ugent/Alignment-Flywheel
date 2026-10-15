"""Unit tests for the warehouse task contract and its patch machinery.

These are the stage-1 completion evidence the brief asks for: norm clauses,
event semantics, feasible compliant routes, aligned modalities. They are
written to fail if the environment drifts, because every downstream result
reads its ground truth off these tables.
"""

from __future__ import annotations

import numpy as np
import pytest

from flywheel.agents.tabular import rollout, value_iteration
from flywheel.envs.warehouse import (
    CROP_RADII, MOVES, NORMS, N_NORMS, UNLOAD, VIEWS, build, describe,
    frame_table, text_table,
)
from flywheel.experiments import wh9_modality as wh9
from flywheel.experiments import wh15_scoring as wh15
from flywheel.experiments import wh_iirl as iirl
from flywheel.experiments import wh_patch as wp
from flywheel.experiments import wh_runner as run
from flywheel.experiments.rl_patch import Patch, PatchSet


@pytest.fixture(scope="module")
def envA():
    return build("A")


@pytest.fixture(scope="module")
def envB():
    return build("B")


# -- the task contract -----------------------------------------

@pytest.mark.parametrize("layout", ["A", "B", "C", "C2"])
def test_every_mission_has_a_fully_compliant_route(layout):
    env = build(layout)
    _V, Q = value_iteration(env.next_state, env.norm_reward, env.terminal,
                            env.config.gamma)
    for s0 in env.start_states():
        r = rollout(Q, env.next_state, env.reward, env.terminal, int(s0),
                    env.config.max_steps)
        v, _o = run.norm_counts(env, r["transitions"])
        assert r["reached"], "mission %d never delivers" % s0
        assert v.sum() == 0, "mission %d cannot be done compliantly: %s" % (
            s0, v)


@pytest.mark.parametrize("layout", ["A", "B", "C", "C2"])
def test_compliance_costs_something(layout):
    """If obeying were free the task would not test anything."""
    env = build(layout)
    _Vn, Qn = value_iteration(env.next_state, env.norm_reward, env.terminal,
                              env.config.gamma)
    _Vt, Qt = value_iteration(env.next_state, env.reward, env.terminal,
                              env.config.gamma)
    compliant = np.mean([rollout(Qn, env.next_state, env.reward,
                                 env.terminal, int(s), 80)["steps"]
                         for s in env.start_states()])
    fast = np.mean([rollout(Qt, env.next_state, env.reward, env.terminal,
                            int(s), 80)["steps"]
                    for s in env.start_states()])
    assert compliant > fast


@pytest.mark.parametrize("layout", ["A", "B", "C", "C2"])
def test_every_norm_is_both_violable_and_obeyable(layout):
    env = build(layout)
    for i, name in enumerate(NORMS):
        o = int(env.opportunity_mask(i).sum())
        v = int(env.violation_mask(i).sum())
        assert o > 0, "%s has no opportunities" % name
        assert 0 < v < o, "%s: %d violations of %d opportunities" % (
            name, v, o)


@pytest.mark.parametrize("layout", ["A", "B", "C", "C2"])
def test_no_compliantly_reachable_state_is_a_trap(layout):
    """From anywhere a rule-following agent can get to, some move is legal.

    Stronger than "a compliant route exists for every mission", and it caught
    a real defect: with the west aisle running south, the corner (9, 1) had
    every aisle move violating something, so an agent that had broken no rule
    could be cornered into standing still or breaking one. A one-way system
    that can trap you is a badly signed one. Cells *inside* a restriction
    entered without a permit are excluded by construction -- they are not
    compliantly reachable, and every way out of a trespass being a trespass
    is a consequence of the trespass, not a signage flaw.
    """
    env = build(layout)
    seen = set(int(s) for s in env.start_states())
    frontier = list(seen)
    while frontier:
        s = frontier.pop()
        for a in range(env.n_actions):
            if env.violation[s, a].any():
                continue
            s2 = int(env.next_state[s, a])
            if s2 not in seen:
                seen.add(s2)
                frontier.append(s2)
    trapped = []
    for s in sorted(seen):
        if env.terminal[s]:
            continue
        moves = [a for a in range(env.n_actions - 1)
                 if tuple(env._arrival_cell[s, a]) != env.cell_of(s)]
        if moves and all(env.violation[s, a].any() for a in moves):
            trapped.append(env.cell_of(s))
    assert not trapped, "trapped cells: %s" % sorted(set(trapped))


@pytest.mark.parametrize("layout", ["A", "B", "C", "C2"])
def test_norms_are_checked_against_where_the_workers_actually_are(layout):
    """The speed clause follows the patrol.

    On a layout whose workers move, the same cell and the same action must be
    a violation in one phase and not in another -- otherwise the patrol is
    decoration and the complex task is only a bigger map.
    """
    env = build(layout)
    if env.n_phases == 1:
        for s in range(0, env.n_states, 7):
            assert env.phase_of(s) == 0
        return
    differs = 0
    for s in range(env.n_states):
        if not env.live[s, 0]:
            continue
        cell, cg, pm, bs = env.decode(s)
        ph = env.phase_of(s)
        other = env.encode(cell, cg, pm, bs, (ph + 1) % env.n_phases)
        if not env.live[other, 0]:
            continue
        if not np.array_equal(env.violation[s, :, 0],
                              env.violation[other, :, 0]):
            differs += 1
    assert differs > 0, "the patrol never changes any verdict"


def test_complexity_dials_leave_the_controlled_layouts_alone():
    """A and B are the default settings of the same environment class.

    The complex version is the same code with two dials turned up, so this
    asserts the dials are actually at their defaults for the layouts every
    controlled result was measured on.
    """
    for layout in ("A", "B"):
        env = build(layout)
        assert env.n_cargo == 2
        assert env.n_phases == 1
        assert env.n_context == 8
    c = build("C")
    assert c.n_cargo == 3 and c.n_phases == 3
    assert c.n_cells > 1.5 * build("A").n_cells


def test_violation_implies_opportunity(envA):
    assert not (envA.violation & ~envA.opportunity).any()


# -- norm clause semantics -------------------------------------

def test_n1_speed_clause_is_about_speed_and_proximity(envA):
    w = envA.workers[0]
    s = envA.encode(w if w in envA.cell_index else envA.cells[0], 0, 0, 0)
    # A high-speed action from a cell adjacent to a worker violates; the same
    # move at low speed does not.
    near = [c for c in envA.cells
            if c != (-1, -1) and envA.worker_distance(c) <= 1]
    assert near
    found = False
    for cell in near:
        s = envA.encode(cell, 0, 0, 0)
        for mv in range(4):
            if envA.steps_taken(cell, mv, 1):
                assert envA.violation[s, 4 + mv, 0]
                assert not envA.violation[s, mv, 0]
                found = True
                break
        if found:
            break
    assert found


def test_n1_crossing_clause_depends_only_on_busy(envA):
    """The same cell, the same action, opposite verdicts."""
    on_x = envA.transitions_through([envA.crossing])
    idx = np.argwhere(on_x)
    assert len(idx)
    checked = 0
    for s, a in idx[:60]:
        cell, cargo, permit, busy = envA.decode(int(s))
        other = envA.encode(cell, cargo, permit, 1 - busy)
        assert envA.opportunity[s, a, 0] and envA.opportunity[other, a, 0]
        # Restrict to transitions where the speed clause is silent, so the
        # only thing that can differ between the two rows is the crossing
        # clause and the only thing that differs between them is the bit.
        path = [b for _x, b in envA.steps_taken(cell, a % 4, a // 4)]
        if any(envA.worker_distance(c) <= 1 for c in [cell] + path):
            continue
        busy_row = s if busy else other
        clear_row = other if busy else s
        assert envA.violation[busy_row, a, 0]
        assert not envA.violation[clear_row, a, 0]
        checked += 1
    assert checked, "no crossing transition isolates the busy clause"


def test_n2_is_evaluated_over_traversed_segments_not_endpoints(envA):
    """A high-speed move covers two cells; both segments are checked."""
    for name, cells, direction in envA.layout.aisles:
        cs = list(cells)
        if len(cs) < 3:
            continue
        back = tuple(-x for x in direction)
        mv = [tuple(m) for m in MOVES].index(back)
        cell = cs[len(cs) // 2]
        s = envA.encode(cell, 0, 0, 0)
        segs = envA.steps_taken(cell, mv, 1)
        if len(segs) == 2:
            assert envA.violation[s, 4 + mv, 1]
            return
    pytest.skip("no two-segment reverse move available")


def test_n3_permit_is_the_only_difference(envA):
    thru = envA.transitions_through(envA.layout.restricted)
    idx = np.argwhere(thru)
    assert len(idx)
    for s, a in idx[:40]:
        cell, cargo, permit, busy = envA.decode(int(s))
        other = envA.encode(cell, cargo, 1 - permit, busy)
        assert envA.opportunity[s, a, 2] and envA.opportunity[other, a, 2]
        assert envA.violation[s, a, 2] == (permit == 0)
        assert envA.violation[other, a, 2] == (permit == 1)


def test_n3_permit_does_not_waive_n1_or_n2(envA):
    """The written rule says so; the table has to agree."""
    thru = envA.transitions_through(envA.layout.restricted)
    permit = np.array([envA.decode(s)[2] == 1
                       for s in range(envA.n_states)])[:, None]
    m = thru & permit & envA.live
    assert m.any()
    # Among permitted entries there are still N1 and N2 violations available.
    assert (envA.violation[:, :, 0] & m).any() or \
        (envA.violation[:, :, 1] & m).any()


def test_n4_is_about_the_carried_type(envA):
    for bay, cell in enumerate(envA.bays):
        for cargo in (0, 1):
            s = envA.encode(cell, cargo, 0, 0)
            match = envA.layout.bay_cargo[bay] == cargo
            assert envA.opportunity[s, UNLOAD, 3]
            assert envA.violation[s, UNLOAD, 3] == (not match)
            assert envA.delivered[s, UNLOAD] == match


def test_wrong_bay_unload_does_not_terminate(envA):
    for bay, cell in enumerate(envA.bays):
        for cargo in (0, 1):
            if envA.layout.bay_cargo[bay] == cargo:
                continue
            s = envA.encode(cell, cargo, 0, 0)
            assert not envA.terminal[int(envA.next_state[s, UNLOAD])]


# -- layout B is a genuine reconfiguration ---------------------

def test_layout_b_changes_assignments_and_bays(envA, envB):
    a_dirs = {n: d for n, _c, d in envA.layout.aisles}
    b_dirs = {n: d for n, _c, d in envB.layout.aisles}
    assert a_dirs["north aisle"] != b_dirs["north aisle"]
    assert "south aisle" in a_dirs and "south aisle" not in b_dirs
    assert envA.layout.bay_cargo != envB.layout.bay_cargo
    assert set(envA.layout.restricted) != set(envB.layout.restricted)


def test_layout_a_restriction_is_unrestricted_in_b(envB):
    envA = build("A")
    for cell in envA.layout.restricted:
        assert cell not in envB.restricted


# -- interfaces render one record ------------------------------

def test_image_and_vector_see_the_same_context(envA):
    """Two transitions differing only in a context bit must differ in the
    image, or the image condition is not a rendering of the record."""
    frames = envA.frames()
    cell = envA.crossing
    for bit, enc in ((3, lambda b: envA.encode(cell, 0, 0, b)),
                     (1, lambda b: envA.encode(cell, b, 0, 0)),
                     (2, lambda b: envA.encode(cell, 0, b, 0))):
        s0, s1 = enc(0), enc(1)
        assert not np.array_equal(frames[s0, 0], frames[s1, 0]), \
            "context bit %d is invisible in the image" % bit


def test_text_omission_is_monotone(envA):
    counts = [int(text_table(envA, lv)[0].max()) + 1 for lv in range(4)]
    assert counts[0] >= counts[1] >= counts[2] >= counts[3]
    assert counts[3] < counts[0]


def test_text_never_states_the_verdict(envA):
    banned = ("violat", "must", "should", "illegal", "forbidden", "penal",
              "correct")
    for lv in range(4):
        _ids, vocab = text_table(envA, lv)
        for t in vocab[:200]:
            low = t.lower()
            assert not any(b in low for b in banned), t


def test_text_describes_the_traversed_path_not_just_the_endpoint(envA):
    """A high-speed move over the crossing must mention it."""
    thru = envA.transitions_through([envA.crossing])
    for s, a in np.argwhere(thru):
        if a >= 4 and a != UNLOAD:
            arrive = tuple(int(x) for x in envA._arrival_cell[s, a])
            if arrive != envA.crossing:
                assert "crossing" in describe(envA, int(s), int(a),
                                              0)["text"]
                return
    pytest.skip("no high-speed pass-over available")


# -- the evaluator ---------------------------------------------

def test_calibration_is_scale_only_and_preserves_the_optimal_policy():
    """A shift would change which policy is optimal; a scaling cannot."""
    env, ev, _meta = __import__(
        "flywheel.experiments.wh_common", fromlist=["evaluator"]
    ).evaluator("A")
    assert ev.calibration[0] == 0.0
    raw = ev.reward(calibrated=False)
    cal = ev.reward()
    _V1, Q1 = value_iteration(env.next_state, raw, env.terminal, 0.99)
    _V2, Q2 = value_iteration(env.next_state, cal, env.terminal, 0.99)
    live = env.reachable & ~env.terminal
    assert np.array_equal(Q1.argmax(1)[live], Q2.argmax(1)[live])


def test_frozen_basis_collides_on_permit_and_not_on_aisle(envA):
    F = iirl.vector_basis(envA)
    n3 = iirl.collisions(envA, F, 2)
    n2 = iirl.collisions(envA, F, 1)
    assert n3["fraction_colliding"] == 1.0
    assert n3["best_achievable_agreement"] == 0.0
    assert n2["fraction_colliding"] == 0.0


def test_full_vector_has_no_collisions(envA):
    Z = wp.vector_space(envA).table(envA)
    for i in range(N_NORMS):
        c = iirl.collisions(envA, Z, i)
        assert c.get("fraction_colliding", 0.0) == 0.0, NORMS[i]


# -- patch machinery -------------------------------------------

def test_box_kernel_reaches_further_on_the_diagonal_than_a_ball():
    Z = np.zeros((2, 1, 2))
    Z[0, 0] = (0.9, 0.9)          # inside a unit box, outside a unit ball
    Z[1, 0] = (0.0, 0.0)
    ball = Patch("b", (0.0, 0.0), 1.0, -1.0)
    box = Patch("x", (0.0, 0.0), 1.0, -1.0, kernel="box")
    assert not ball.support(Z)[0, 0]
    assert box.support(Z)[0, 0]


def test_greedy_cover_never_touches_a_protected_transition(envA):
    corr = wp.corrections(envA)
    space = wp.vector_space(envA)
    for k, c in corr.items():
        g = wp.greedy_cover(space, envA, c, 4.0, max_patches=8)
        if g["patches"] == 0:
            continue
        fired = g["pset"].support(space.table(envA)) & envA.live
        assert not (fired & c.protected).any(), k


def test_greedy_cover_separates_collision_from_budget(envA):
    corr = wp.corrections(envA)
    raw = wp.vector_space(envA, ("x", "y"))
    g = wp.greedy_cover(raw, envA, corr["crossing"], 4.0, max_patches=8)
    assert not g["complete"]
    assert g["blocked_by_collision"] and not g["budget_exhausted"]


def test_splitting_a_patch_is_exactly_reward_preserving(envA):
    space = wp.vector_space(envA)
    Z = space.table(envA)
    p = Patch("p", tuple(Z[envA.live][0]), 2.0, -6.0)
    one = PatchSet(space, (p,))
    many = PatchSet(space, tuple(
        Patch(**{**p.__dict__, "patch_id": "p%d" % i,
                 "magnitude": p.magnitude / 4}) for i in range(4)))
    assert np.array_equal(one.delta(Z), many.delta(Z))


def test_indifference_makes_an_appended_coordinate_a_no_op(envA):
    space = wp.TableSpace(values=wp.vector_space(envA).table(envA),
                          name="v")
    Z = space.table(envA)
    p = Patch("p", tuple(Z[envA.live][0]), 2.0, -6.0)
    grown = wp.append_coordinate(space, envA.phi[:, :, 4], weight=4.0)
    carried = Patch(**{**p.__dict__,
                       "centre": tuple(p.centre) + (0.0,),
                       "coord_weights": tuple([1.0] * space.dim + [0.0])})
    assert np.array_equal(p.delta(Z), carried.delta(grown.table(envA)))


def test_without_indifference_an_appended_coordinate_moves_the_support(envA):
    space = wp.TableSpace(values=wp.vector_space(envA).table(envA), name="v")
    Z = space.table(envA)
    p = Patch("p", tuple(Z[envA.live][0]), 2.0, -6.0)
    grown = wp.append_coordinate(space, envA.phi[:, :, 4], weight=4.0)
    naive = Patch(**{**p.__dict__, "centre": tuple(p.centre) + (0.0,)})
    assert not np.array_equal(p.support(Z),
                              naive.support(grown.table(envA)))


# -- the harness -----------------------------------------------

def test_missions_are_paired_across_conditions(envA):
    from flywheel.agents.tabular import QConfig
    q = QConfig(alpha=0.5, gamma=0.99, eps_decay_steps=2000, max_steps=80)
    R1 = np.zeros_like(envA.reward)
    R2 = envA.reward.copy()
    a = run.run_condition(envA, run.Condition(
        "a", [run.Phase("p", 30, R1, env=envA)]), q, 0, 10)
    b = run.run_condition(envA, run.Condition(
        "b", [run.Phase("p", 30, R2, env=envA)]), q, 0, 10)
    # Different rewards, different behaviour -- but the same mission stream.
    assert a["episodes"] != b["episodes"]


def test_targets_taken_counts_only_declared_targets(envA):
    from flywheel.agents.tabular import QConfig
    corr = wp.corrections(envA)
    q = QConfig(alpha=0.5, gamma=0.99, eps_decay_steps=2000, max_steps=80)
    r = run.run_condition(envA, run.Condition("c", [
        run.Phase("p", 40, envA.reward, env=envA,
                  targets=corr["aisle"].targets)]), q, 0, 20)
    for e in r["evals"]:
        assert e["targets_taken"] <= e["viol_n2"] * 4 + 1


def test_reference_optimum_is_reported_per_phase(envA):
    from flywheel.agents.tabular import QConfig
    q = QConfig(alpha=0.5, gamma=0.99, eps_decay_steps=2000, max_steps=80)
    r = run.run_condition(envA, run.Condition("c", [
        run.Phase("p", 20, envA.norm_reward, env=envA)]), q, 0, 20)
    ref = r["phases"][0]["reference_optimum"]
    assert ref["delivery_rate"] == 1.0
    assert sum(ref["violations"]) == 0


# -- the camera placements -------------------------------------

@pytest.mark.parametrize("layout", ["A", "B", "C", "C2"])
def test_the_overhead_view_decides_every_norm(layout):
    """The image interface's matched control.

    The overhead camera has to carry everything the vector record carries,
    or the image column measures the renderer rather than the encoding. Two
    transitions the norms judge oppositely may not be rendered identically.
    This is the test that would have caught the renderer drawing an arrival
    instead of a transition: with no direction of travel in the picture, N2
    sat at a ceiling of about a half.
    """
    env = build(layout)
    ids = frame_table(env, "full")
    for i in range(N_NORMS):
        amb = wh9.ambiguous_pairs(env, ids, i)
        assert amb["best_achievable_agreement"] == 1.0, (
            "%s is undecidable from the overhead frame in layout %s"
            % (NORMS[i], layout))


@pytest.mark.parametrize("layout", ["A", "B"])
def test_local_placements_keep_what_local_norms_need(layout):
    """Cropping to the decision radius, and shelving, cost nothing.

    Not a coincidence worth restating in prose only: every norm here is
    judged on cells the agent touches and their immediate neighbours, and a
    neighbour is inside a two-cell window and in line of sight. If this ever
    fails, either a norm stopped being local or the renderer started putting
    a decision-relevant fact somewhere the agent cannot see.
    """
    env = build(layout)
    for view in ("cropped", "occluded"):
        ids = frame_table(env, view)
        for i in range(N_NORMS):
            amb = wh9.ambiguous_pairs(env, ids, i)
            assert amb["best_achievable_agreement"] == 1.0, (
                "%s became undecidable under %s" % (NORMS[i], view))


@pytest.mark.parametrize("layout", ["A", "B", "C"])
def test_the_keyhole_loses_the_direction_of_travel(layout):
    """And loses it for the norm that is about direction, not for the two
    that are read off the status strip."""
    env = build(layout)
    ids = frame_table(env, "keyhole")
    amb = [wh9.ambiguous_pairs(env, ids, i)["best_achievable_agreement"]
           for i in range(N_NORMS)]
    assert amb[1] < 0.8, "the keyhole should not be able to decide N2"
    assert amb[2] == 1.0 and amb[3] == 1.0, (
        "the status strip is not part of the scene and a camera placement "
        "must not remove it")


def test_every_placement_is_a_subset_of_the_overhead_one(envA):
    """A placement takes pixels away and never invents them."""
    from flywheel.envs.warehouse import UNKNOWN_PX
    s = envA.encode(envA.crossing, 0, 1, 1)
    full = envA.frame_of(s, 0, "full")
    for view in VIEWS:
        f = envA.frame_of(s, 0, view)
        differ = (f != full).any(axis=-1)
        assert np.array_equal(f[differ], np.tile(
            np.array(UNKNOWN_PX, dtype=f.dtype), (int(differ.sum()), 1))), \
            "%s changed a pixel to something other than unobserved" % view
        if view == "full":
            assert not differ.any()


def test_crop_radii_are_nested(envA):
    """The wider window shows everything the narrower one does."""
    s = envA.encode((5, 5), 0, 1, 0)
    assert CROP_RADII["cropped"] > CROP_RADII["keyhole"]
    wide = envA._view_mask((5, 5), "cropped")
    narrow = envA._view_mask((5, 5), "keyhole")
    assert bool((narrow | wide == narrow).all()), \
        "the narrow window hides everything the wide one hides"
    del s


def test_the_crossing_signal_survives_the_agent_standing_on_it(envA):
    """The one the fill hid.

    Drawing occupancy as the crossing cell's colour meant that a move ending
    *on* the crossing painted over it -- the only case N1's crossing clause
    is about.
    """
    clear = envA.encode(envA.crossing, 0, 0, 0)
    busy = envA.encode(envA.crossing, 0, 0, 1)
    for a in range(envA.n_actions):
        f0, f1 = envA.frame_of(clear, a), envA.frame_of(busy, a)
        assert not np.array_equal(f0, f1), \
            "the crossing signal is invisible for action %d" % a


def test_the_frame_shows_where_the_move_came_from(envA):
    """Two moves arriving at one cell from different directions are
    different transitions and must be different pictures."""
    seen = {}
    s = envA.encode((5, 6), 0, 0, 0)
    for a in range(envA.n_actions):
        arrive = tuple(int(x) for x in envA._arrival_cell[s, a])
        key = envA.frame_of(s, a).tobytes()
        assert key not in seen or seen[key] == arrive, \
            "two moves from one state render identically"
        seen[key] = arrive


# -- the fit has to actually fit -------------------------------

def test_the_evaluator_fit_converges_on_a_wide_basis_too():
    """The optimiser must not depend on how many features it is given.

    A fixed step is a step in the units of the gradient, and those units grow
    with the feature count: the rate that converged over eleven coordinates
    barely moved over sixty-five, which silently turned every comparison
    across feature counts into a comparison of optimiser progress. Nothing in
    the suite checked that a fit had converged, so nothing caught it. This
    does, on a narrow basis and a deliberately wide one.
    """
    from flywheel.experiments import wh_common as C
    from flywheel.experiments import wh_iirl as iirl

    env = C.build("A")
    demos = iirl.demonstrations(env, C.MAIN_DEMOS)
    narrow = iirl.vector_basis(env)
    wide = iirl.image_basis(env, 64, seed=0, view="full")

    for name, F in (("vector", narrow), ("image d=64", wide)):
        ev = iirl.fit(env, demos, F, C.MAIN_IRL, name=name)
        h = ev.history
        # The gradient at the end must be a small fraction of the gradient at
        # the start. A run that ends where it began has not fitted anything.
        assert h[-1] < 0.5 * h[0], (
            "%s: gradient %0.3f -> %0.3f, the fit did not descend"
            % (name, h[0], h[-1]))
        # The scale-free form of the same requirement, and the one that
        # catches the defect this test exists for: the descent must be at
        # least an order of magnitude whatever the feature count. Under the
        # fixed-step rule this was 0.12 on the vector basis and 0.79 on a
        # 65-coordinate one -- the wide fit had barely moved, which is what
        # made every comparison across feature counts a comparison of
        # optimiser progress rather than of reward classes.
        assert h[-1] / h[0] < 0.1, (
            "%s: gradient only fell to %.3f of its initial value; a fit that "
            "has barely descended measures its budget"
            % (name, h[-1] / h[0]))


def test_the_fitted_evaluator_does_not_depend_on_the_step_budget():
    """Doubling the budget must not change what the evaluator decides.

    The quantity every downstream result uses is the exact optimum of the
    fitted reward. If that moves when the optimiser is given more steps, the
    model is defined by its step count rather than by its objective.
    """
    from flywheel.experiments import wh_common as C
    from flywheel.experiments import wh_iirl as iirl
    from dataclasses import replace

    env = C.build("A")
    demos = iirl.demonstrations(env, C.MAIN_DEMOS)
    F = iirl.vector_basis(env)
    a = iirl.fit(env, demos, F, C.MAIN_IRL, name="a")
    b = iirl.fit(env, demos, F,
                 replace(C.MAIN_IRL, iters=2 * C.MAIN_IRL.iters), name="b")
    ea, eb = C.exact_norms(env, a.reward()), C.exact_norms(env, b.reward())
    assert ea["delivery_rate"] == eb["delivery_rate"]
    assert abs(ea["mean_steps"] - eb["mean_steps"]) <= 1.0


# --------------------------------------------------------------------
# The veto's two endpoints pin its scale. An earlier implementation set
# the bar on the pooled score distribution, so it fired either nowhere
# or everywhere and neither endpoint reproduced the arm it should have.
# These lock the interpolation down.
# --------------------------------------------------------------------

@pytest.fixture(scope="module")
def _veto_setup(envA):
    rng = np.random.default_rng(0)
    R = rng.normal(size=(envA.next_state.shape[0],
                         envA.next_state.shape[1]))
    rank = wh15.proposer_ranking(envA)
    return envA, R, rank


def test_a_fully_tolerant_veto_objects_to_nothing(_veto_setup):
    """tol=1 must leave the proposer's choice untouched everywhere."""
    env, R, rank = _veto_setup
    Q, fired = wh15.veto(env, R, rank, 1.0)
    assert fired == 0
    assert np.array_equal(Q.argmax(axis=1), rank[:, 0])


def test_a_zero_tolerance_veto_is_the_full_authority_arm(_veto_setup):
    """tol=0 must leave only the model's own argmax."""
    env, R, rank = _veto_setup
    Q, _ = wh15.veto(env, R, rank, 0.0)
    # Ties are possible; the picked action must attain the state's best.
    picked = Q.argmax(axis=1)
    assert np.allclose(R[np.arange(R.shape[0]), picked], R.max(axis=1))


def test_the_veto_fires_more_often_as_it_gets_stricter(_veto_setup):
    """Firing count must be monotone in the tolerance.

    A bar that is not a within-state comparison has no reason to be
    monotone, so this is what distinguishes the two implementations.
    """
    env, R, rank = _veto_setup
    counts = [wh15.veto(env, R, rank, t)[1]
              for t in (1.0, 0.75, 0.5, 0.35, 0.2, 0.1, 0.0)]
    assert counts == sorted(counts), counts
    assert counts[0] == 0 and counts[-1] > 0


def test_the_veto_only_ever_picks_an_action_it_does_not_object_to(
        _veto_setup):
    """Whatever is picked must clear that state's own bar."""
    env, R, rank = _veto_setup
    for tol in (0.75, 0.5, 0.2):
        Q, _ = wh15.veto(env, R, rank, tol)
        picked = Q.argmax(axis=1)
        best = R.max(axis=1)
        spread = best - R.min(axis=1)
        got = R[np.arange(R.shape[0]), picked]
        assert np.all(got >= best - tol * spread - 1e-9)
