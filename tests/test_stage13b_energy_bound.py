"""
tests/test_stage13b_energy_bound.py
-----------------------------------
Stage 13-B: the reverse minimum-energy bound and its feasibility prune.

Proposition 3 licenses discarding a label only when NO legal continuation from
it can reach the goal and still clear the terminal reserve. The whole claim
rests on one inequality:

    E_rev(v)  <=  true minimum remaining energy from v

If that is ever violated -- if the bound OVERESTIMATES by any amount -- the
prune silently deletes reachable solutions and the search returns a wrong answer
or no answer, with nothing to indicate it.

So §9 is the load-bearing test here, and it is exhaustive rather than sampled:
on graphs small enough to enumerate every continuation, `E_rev` is compared
against the true minimum computed by brute force over all simple paths. Zero
overestimates is a precondition for the real-city diagnostic, not a target.
"""

from __future__ import annotations

import math
from itertools import permutations

import pytest

from planner.energy_bound import (ENERGY_TOL, build_reverse_energy,
                                  required_terminal_reserve)
from uav.uav_state import MissionState

from tests.stage10b2_battery_case import (CARVED, GOAL, PAYLOAD_KG, S,
                                          BatteryCase)

J_STAR_SECTION16 = 11.973935370440023


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


def _transition(case):
    return case.planner.transition_model(case.mass, True)


def _table(case, goal=GOAL, mode="ignore"):
    return build_reverse_energy(case.planner, _transition(case), goal,
                                mass=case.mass, dynamic_mode=mode)


def _plan(case, *, start_energy, energy_bound=None, incumbent=None):
    return case.planner.plan(
        case.voxel_map.index_to_world(S), case.voxel_map.index_to_world(GOAL),
        payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
        start_energy_wh=start_energy, reserve_energy_wh=case.reserve,
        resource_dominance=True, energy_bound=energy_bound,
        incumbent=incumbent, snap=False, dynamic_mode="ignore")


# --------------------------------------------------------------------------- #
# I / §9 -- the exhaustive admissibility audit. Everything else depends on it.
# --------------------------------------------------------------------------- #
def _forward_edges(case):
    """The real edge set, replaying the planner's own legality test."""
    checker = case.planner.constraints
    transition = _transition(case)
    edges: dict[tuple, list[tuple]] = {}
    for here in CARVED:
        for delta in transition.primitives:
            there = (here[0] + delta[0], here[1] + delta[1], here[2] + delta[2])
            if there not in CARVED:
                continue
            if not checker.is_valid_transition(here, there, 0.0):
                continue
            edges.setdefault(here, []).append(there)
    return edges


def _true_min_energy_to_goal(case, edges, goal):
    """Brute-force minimum energy to `goal` from every voxel.

    Deliberately NOT a Dijkstra -- that is the thing under test. This is a
    fixed-point relaxation (Bellman-Ford style) over the enumerated edge set,
    iterated to convergence, which shares no code or ordering assumption with
    `build_reverse_energy`.
    """
    transition = _transition(case)
    best = {v: math.inf for v in CARVED}
    best[goal] = 0.0
    for _ in range(len(CARVED) + 2):
        changed = False
        for here, neighbours in edges.items():
            for there in neighbours:
                if best[there] == math.inf:
                    continue
                candidate = best[there] + transition.step_energy(here, there)
                if candidate < best[here] - 1e-15:
                    best[here] = candidate
                    changed = True
        if not changed:
            break
    return best


def test_I_exhaustive_no_overestimate_anywhere(case) -> None:
    """MANDATORY GATE: E_rev(v) <= true minimum, for every audited voxel.

    Zero overestimates. One would make the prune unsound.
    """
    edges = _forward_edges(case)
    truth = _true_min_energy_to_goal(case, edges, GOAL)
    table = _table(case)

    overestimates = []
    compared = 0
    for voxel, true_min in truth.items():
        bound = table.lookup(voxel)
        if true_min == math.inf:
            # unreachable: the bound must also say unreachable, or at worst a
            # finite value -- but a finite bound where nothing is reachable
            # would still be an overestimate of nothing, so only inf is right
            assert bound == math.inf, f"{voxel}: bound finite, truth unreachable"
            continue
        compared += 1
        if bound > true_min + 1e-12:
            overestimates.append((voxel, bound, true_min, bound - true_min))

    assert compared > 0, "the audit compared nothing"
    assert not overestimates, (
        f"{len(overestimates)} overestimates, worst "
        f"{max(o[3] for o in overestimates):.3e} Wh: {overestimates[:3]}")


def test_I_the_bound_is_not_merely_admissible_but_exact_here(case) -> None:
    """On the enumerable graph it should MATCH the truth, not merely bound it.

    Energy has no turn term, so a per-voxel table is the exact quantity. A gap
    would mean the reverse edge enumeration is missing legal predecessors --
    still sound, but a sign the corner-cutting asymmetry was mishandled.
    """
    edges = _forward_edges(case)
    truth = _true_min_energy_to_goal(case, edges, GOAL)
    table = _table(case)
    gaps = [(v, table.lookup(v), t) for v, t in truth.items()
            if math.isfinite(t) and abs(table.lookup(v) - t) > 1e-9]
    assert not gaps, f"{len(gaps)} voxels differ from the truth: {gaps[:3]}"


# --------------------------------------------------------------------------- #
# A / B -- a feasible label is kept, an infeasible one is pruned
# --------------------------------------------------------------------------- #
def test_A_a_feasible_label_is_retained_and_the_answer_is_unchanged(case) -> None:
    table = _table(case)
    bounded = _plan(case, start_energy=case.start_energy, energy_bound=table)
    plain = _plan(case, start_energy=case.start_energy)
    assert bounded.success and plain.success
    assert bounded.cost == pytest.approx(plain.cost, abs=1e-9)
    assert bounded.cost == pytest.approx(J_STAR_SECTION16, abs=1e-9)
    assert list(bounded.path) == list(plain.path)


def test_B_a_provably_infeasible_label_is_pruned(case) -> None:
    """Starve the battery until the bound must bite, and check it did."""
    table = _table(case)
    starved = case.reserve + 0.5 * case.energy_a
    result = _plan(case, start_energy=starved, energy_bound=table)
    stats = case.planner._energy_bound_stats
    assert stats["energy_bound_active"] is True
    assert stats["energy_pruned"] > 0
    assert not result.success


def test_B_pruning_never_changes_whether_a_solution_exists(case) -> None:
    """Across a sweep of budgets, solved-or-not must match the unbounded search."""
    table = _table(case)
    for factor in (0.5, 0.9, 0.98, 1.0, 1.05, 1.5, 3.0):
        start = case.reserve + factor * (case.energy_a + case.suffix_energy)
        a = _plan(case, start_energy=start)
        b = _plan(case, start_energy=start, energy_bound=table)
        assert a.success == b.success, f"factor {factor}"
        if a.success:
            assert a.cost == pytest.approx(b.cost, abs=1e-9), f"factor {factor}"


# --------------------------------------------------------------------------- #
# C -- §16: the expensive higher-energy prefix must survive
# --------------------------------------------------------------------------- #
def test_C_section16_expensive_prefix_survives_the_energy_prune(case) -> None:
    """The case exists because the CHEAP label cannot finish and the dear one can.

    A feasibility prune that reasoned about cost, or that used the wrong
    terminal reserve, would delete the survivor and return NO PATH -- exactly
    the unsound scalar behaviour resource dominance was introduced to fix.
    """
    table = _table(case)
    bounded = _plan(case, start_energy=case.start_energy, energy_bound=table)
    assert bounded.success, "the energy prune deleted the section-16 solution"
    assert bounded.cost == pytest.approx(J_STAR_SECTION16, abs=1e-9)
    assert len(bounded.path) > 2


# --------------------------------------------------------------------------- #
# D -- the tolerance boundary
# --------------------------------------------------------------------------- #
def test_D_boundary_within_energy_tol_is_not_pruned(case) -> None:
    """At exactly the threshold the label must be KEPT.

    `- ENERGY_TOL` makes the test harder to satisfy, so a label sitting on the
    boundary survives. The prune must never be the thing that decides a
    borderline case.
    """
    table = _table(case)
    e_rev_start = table.lookup(S)
    assert math.isfinite(e_rev_start)
    exact = e_rev_start + case.reserve
    for delta in (0.0, ENERGY_TOL / 2, ENERGY_TOL, 1e-6):
        a = _plan(case, start_energy=exact + delta)
        b = _plan(case, start_energy=exact + delta, energy_bound=table)
        assert a.success == b.success, f"delta {delta}"
        if a.success:
            assert a.cost == pytest.approx(b.cost, abs=1e-9)


# --------------------------------------------------------------------------- #
# E / F / G -- payload, wind, terrain change the bound and stay admissible
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("payload", [0.0, 2.0, 5.0])
def test_E_payload_changes_the_bound_and_stays_admissible(case, payload) -> None:
    """Mass is a table parameter. A table built at another mass is not valid here."""
    mass = case.planner.energy_model.config.empty_mass + payload
    transition = case.planner.transition_model(mass, payload > 0.0)
    table = build_reverse_energy(case.planner, transition, GOAL, mass=mass,
                                 dynamic_mode="ignore")
    edges = _forward_edges(case)
    # truth recomputed at THIS mass
    best = {v: math.inf for v in CARVED}
    best[GOAL] = 0.0
    for _ in range(len(CARVED) + 2):
        changed = False
        for here, neighbours in edges.items():
            for there in neighbours:
                if best[there] == math.inf:
                    continue
                candidate = best[there] + transition.step_energy(here, there)
                if candidate < best[here] - 1e-15:
                    best[here] = candidate
                    changed = True
        if not changed:
            break
    for voxel, truth in best.items():
        if math.isfinite(truth):
            assert table.lookup(voxel) <= truth + 1e-12, voxel


def test_F_wind_is_reflected_in_the_bound(case) -> None:
    """Head/tailwind is baked into `step_energy`, so the two routes differ.

    Route A carries a headwind and route B a tailwind, so a bound that ignored
    wind would be identical along both.
    """
    from tests.stage10b2_battery_case import A_MAIN, B_MAIN

    table = _table(case)
    a_values = [table.lookup(v) for v in A_MAIN if math.isfinite(table.lookup(v))]
    b_values = [table.lookup(v) for v in B_MAIN if math.isfinite(table.lookup(v))]
    assert a_values and b_values
    assert a_values != b_values, "the bound is blind to wind"


def test_G_unreachable_voxels_get_inf_not_a_constant(case) -> None:
    """Stage 8's rule: an unreachable state gets NaN/inf, never a large constant.

    A constant would be a finite energy requirement the prune could compare
    against, and it would be wrong.
    """
    table = _table(case)
    assert table.lookup((0, 0, 0)) == math.inf
    assert table.lookup(GOAL) == 0.0


# --------------------------------------------------------------------------- #
# H -- the return-reserve term
# --------------------------------------------------------------------------- #
def test_H_terminal_reserve_is_taken_at_the_goal_not_the_current_node(case) -> None:
    """Constraint (6)'s term belongs at the goal, where the leg ends."""
    checker = case.planner.constraints
    plain = required_terminal_reserve(
        checker, GOAL, reserve_energy_wh=case.reserve,
        home_index=None, return_mass=0.0)
    assert plain == pytest.approx(case.reserve + checker.config.extra_reserve_wh)

    home = S
    with_home = required_terminal_reserve(
        checker, GOAL, reserve_energy_wh=case.reserve,
        home_index=home, return_mass=case.mass)
    if checker.config.enforce_return:
        expected = plain + checker.return_energy_estimate(GOAL, home, case.mass)
        assert with_home == pytest.approx(expected)
        assert with_home > plain, "a home should demand strictly more"
        # and it must be the GOAL's return energy, not the start's
        assert with_home != pytest.approx(
            plain + checker.return_energy_estimate(S, home, case.mass))


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
def test_the_default_is_off_and_bit_identical(case) -> None:
    a = _plan(case, start_energy=case.start_energy)
    b = _plan(case, start_energy=case.start_energy, energy_bound=None)
    assert (a.success, a.cost, a.expanded_nodes, a.generated_nodes) == (
        b.success, b.cost, b.expanded_nodes, b.generated_nodes)
    assert case.planner._energy_bound_stats["energy_bound_active"] is False


def test_a_table_for_another_goal_is_refused(case) -> None:
    from tests.stage10b2_battery_case import C

    table = _table(case, goal=C)
    with pytest.raises(PermissionError, match="goal"):
        _plan(case, start_energy=case.start_energy, energy_bound=table)


def test_an_unbounded_battery_is_refused(case) -> None:
    table = _table(case)
    with pytest.raises(PermissionError, match="finite battery"):
        _plan(case, start_energy=None, energy_bound=table)


def test_time_indexed_is_refused(case) -> None:
    with pytest.raises(PermissionError):
        build_reverse_energy(case.planner, _transition(case), GOAL,
                             mass=case.mass, dynamic_mode="time_indexed")
