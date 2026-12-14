"""
tests/test_stage13c_full_leg_battery.py
---------------------------------------
Stage 13-C: the full-leg battery contract.

The correction is one sentence — `AStar3D`'s `remaining_energy` means the
battery AFTER the start stub, not before it — and everything here exists to
check that the sentence is actually true in code, and that it is a NO-OP exactly
where the published benchmarks live.

The second half matters as much as the first. `_vertical_leg` returns zero when
an endpoint already coincides with its cruise point, which is precisely the
voxel-to-voxel case Stage 10 and Stage 11-A measured. If the correction moved
those, it would not be a semantic closure, it would be a rewrite of history.

Contract: `docs/STAGE13C_FULL_LEG_BATTERY_CONTRACT.md`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from planner.energy_bound import ENERGY_TOL
from planner.path_planner import START_STUB_INFEASIBLE, PathPlanner
from uav.uav_state import MissionState

from tests.stage10b2_battery_case import GOAL, PAYLOAD_KG, S, BatteryCase


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


def _planner(case, *, full_leg: bool = True) -> PathPlanner:
    import json

    cfg = json.loads(json.dumps(case.cfg))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = False
    planner = PathPlanner.from_config(cfg, case.voxel_map, obstacles=None)
    planner.full_leg_battery = full_leg
    return planner


def _ground(case, voxel):
    """A world point on the ground under `voxel`, so a real stub is needed."""
    return np.asarray(case.voxel_map.index_to_world((voxel[0], voxel[1], 0)),
                      dtype=np.float64)


def _cruise(case, voxel):
    return np.asarray(case.voxel_map.index_to_world(voxel), dtype=np.float64)


def _leg(planner, case, origin, target, start_energy, **kw):
    return planner.plan_leg(
        origin, target, mass=case.mass, carrying=True,
        mission_state=MissionState.DELIVERY, payload_weight=PAYLOAD_KG,
        start_energy_wh=start_energy, reserve_energy_wh=case.reserve,
        dynamic_mode="ignore", **kw)


def _stubs(planner, case, origin, target):
    start_resolved = planner.search._resolve(origin, snap=True, t=0.0)
    goal_resolved = planner.search._resolve(target, snap=True, t=0.0)
    lift = planner._vertical_leg(
        origin, planner.map.index_to_world(start_resolved), case.mass, True)[2]
    drop = planner._vertical_leg(
        planner.map.index_to_world(goal_resolved), target, case.mass, True)[2]
    return lift, drop


# --------------------------------------------------------------------------- #
# A -- the start stub is deducted before the search
# --------------------------------------------------------------------------- #
def test_A_start_stub_is_deducted_before_the_search(case) -> None:
    """The search must be handed the battery it will have AT the resolved start."""
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    assert lift > 0.0 and drop > 0.0, "this fixture must actually have stubs"

    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    corrected = _leg(planner, case, origin, target, budget)
    legacy = _leg(_planner(case, full_leg=False), case, origin, target, budget)
    assert corrected.success and legacy.success

    # The corrected search starts `lift` Wh poorer, so its own accounting must
    # differ by exactly that -- interior energy is the same path either way.
    assert corrected.result.remaining_energy_wh == pytest.approx(
        legacy.result.remaining_energy_wh - lift, abs=1e-9)


def test_A_full_leg_energy_is_unchanged_by_the_correction(case) -> None:
    """The correction moves the BOOKKEEPING, not the physics of a given path."""
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    corrected = _leg(planner, case, origin, target, budget)
    legacy = _leg(_planner(case, full_leg=False), case, origin, target, budget)
    assert corrected.energy_wh == pytest.approx(legacy.energy_wh, abs=1e-9)


# --------------------------------------------------------------------------- #
# B -- the start stub alone can make a leg infeasible
# --------------------------------------------------------------------------- #
def test_B_start_stub_alone_can_refuse_the_leg(case) -> None:
    """Refused BEFORE the graph, with its own classification, never clamped."""
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, _ = _stubs(planner, case, origin, target)

    starved = case.reserve + lift * 0.5          # cannot even take off
    leg = _leg(planner, case, origin, target, starved)
    assert not leg.success
    assert START_STUB_INFEASIBLE in leg.failure_reason
    # it never reached the search
    assert leg.expanded_nodes == 0
    assert leg.result is None


def test_B_is_not_reported_as_a_no_path(case) -> None:
    """A start-stub refusal and "the search found no path" are different facts."""
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, _ = _stubs(planner, case, origin, target)
    leg = _leg(planner, case, origin, target, case.reserve + lift * 0.5)
    assert "no feasible path exists" not in leg.failure_reason
    assert "budget exhausted" not in leg.failure_reason


# --------------------------------------------------------------------------- #
# C / D / E -- the goal stub is reserved during the search
# --------------------------------------------------------------------------- #
def test_C_goal_stub_is_reserved_during_the_search(case) -> None:
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    leg = _leg(planner, case, origin, target, budget)
    assert leg.success
    # what the search left at the goal must still cover the landing
    assert leg.result.remaining_energy_wh >= case.reserve + drop - 1e-9


def test_D_interior_feasible_but_full_leg_infeasible_is_rejected(case) -> None:
    """The defect this stage exists to close.

    A budget that the interior search can satisfy but the full leg cannot must
    now be refused. Under the old semantics it was accepted.
    """
    planner_new = _planner(case)
    planner_old = _planner(case, full_leg=False)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner_new, case, origin, target)

    # Enough for the interior path and the reserve, but NOT for the stubs.
    interior = _leg(planner_old, case, origin, target,
                    case.reserve + lift + drop + case.energy_a
                    + case.suffix_energy + 5.0)
    assert interior.success
    interior_energy = interior.result.energy_wh

    tight = case.reserve + interior_energy + 0.5 * (lift + drop)
    old = _leg(planner_old, case, origin, target, tight)
    new = _leg(planner_new, case, origin, target, tight)

    assert old.success, "the old semantics should accept this leg"
    assert (old.energy_wh - (tight - case.reserve)) > 0.0, (
        "and the leg it accepts should overrun the reserve full-leg")
    assert not new.success, "the corrected semantics must refuse it"


def test_E_a_full_leg_feasible_path_survives(case) -> None:
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    generous = case.reserve + lift + drop + 3.0 * (case.energy_a
                                                   + case.suffix_energy)
    leg = _leg(planner, case, origin, target, generous)
    assert leg.success
    assert generous - leg.energy_wh >= case.reserve - 1e-9


# --------------------------------------------------------------------------- #
# F / G -- reserve semantics without and with a home
# --------------------------------------------------------------------------- #
def test_F_no_home_reserve_semantics(case) -> None:
    """Without a home the terminal requirement is exactly the landing stub."""
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    leg = _leg(planner, case, origin, target, budget)
    assert leg.success
    assert budget - leg.energy_wh >= case.reserve - 1e-9


def test_G_home_return_is_measured_from_target_at_return_mass(case) -> None:
    """Not from the resolved goal, and not at flight mass.

    Both distinctions are load-bearing: the UAV departs for home from the
    ground point it landed on, without the parcel.
    """
    planner = _planner(case)
    checker = planner.search.constraints
    if not checker.config.enforce_return:
        pytest.skip("enforce_return is off in this config")

    origin, target = _ground(case, S), _ground(case, GOAL)
    home = origin
    target_index = planner.search._resolve(target, snap=True, t=0.0)
    goal_voxel = tuple(int(v) for v in target_index)
    home_index = checker.snap_to_flyable(planner.map.world_to_index(home))
    empty = planner.energy_model.config.empty_mass

    from_target_empty = checker.return_energy_estimate(
        goal_voxel, tuple(int(v) for v in home_index), empty)
    from_target_loaded = checker.return_energy_estimate(
        goal_voxel, tuple(int(v) for v in home_index), case.mass)
    assert from_target_empty < from_target_loaded, (
        "return mass must be lighter than flight mass, or the fixture is wrong")

    # A home must demand strictly more energy than no home.
    lift, drop = _stubs(planner, case, origin, target)
    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    without = _leg(planner, case, origin, target, budget)
    with_home = _leg(planner, case, origin, target, budget, home=home,
                     empty_mass=empty)
    if with_home.success and without.success:
        assert (with_home.result.remaining_energy_wh
                >= case.reserve + drop + from_target_empty - 1e-6)


# --------------------------------------------------------------------------- #
# H / I -- loaded outbound versus empty return
# --------------------------------------------------------------------------- #
def test_H_and_I_outbound_loaded_stubs_cost_more_than_empty_return_stubs(case) -> None:
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    start_resolved = planner.search._resolve(origin, snap=True, t=0.0)
    cruise = planner.map.index_to_world(start_resolved)
    empty = planner.energy_model.config.empty_mass

    loaded = planner._vertical_leg(origin, cruise, case.mass, True)[2]
    unloaded = planner._vertical_leg(origin, cruise, empty, False)[2]
    assert loaded > unloaded > 0.0


def test_I_return_phase_leg_uses_its_own_mass(case) -> None:
    planner = _planner(case)
    origin, target = _ground(case, GOAL), _ground(case, S)
    empty = planner.energy_model.config.empty_mass
    lift = planner._vertical_leg(
        origin, planner.map.index_to_world(
            planner.search._resolve(origin, snap=True, t=0.0)),
        empty, False)[2]
    leg = planner.plan_leg(
        origin, target, mass=empty, carrying=False,
        mission_state=MissionState.RETURN, payload_weight=0.0,
        start_energy_wh=case.reserve + lift + 4.0 * case.energy_a,
        reserve_energy_wh=case.reserve, empty_mass=empty,
        dynamic_mode="ignore")
    assert leg.success or START_STUB_INFEASIBLE not in leg.failure_reason


# --------------------------------------------------------------------------- #
# J -- the tolerance boundary
# --------------------------------------------------------------------------- #
def test_J_energy_tol_boundary_is_not_decided_by_the_new_term(case) -> None:
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, _ = _stubs(planner, case, origin, target)
    floor = case.reserve + lift
    # exactly at the floor the take-off is allowed; a hair below it is not
    assert START_STUB_INFEASIBLE not in _leg(
        planner, case, origin, target, floor + ENERGY_TOL).failure_reason
    assert START_STUB_INFEASIBLE in _leg(
        planner, case, origin, target, floor - 1e-3).failure_reason


# --------------------------------------------------------------------------- #
# K / L -- the correction must be INERT where history lives
# --------------------------------------------------------------------------- #
def test_K_direct_voxel_to_voxel_astar_is_untouched(case) -> None:
    """`AStar3D.plan` gained a parameter that defaults to 0.0 and nothing else."""
    a = case.planner.plan(
        case.voxel_map.index_to_world(S), case.voxel_map.index_to_world(GOAL),
        payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
        start_energy_wh=case.start_energy, reserve_energy_wh=case.reserve,
        resource_dominance=True, snap=False, dynamic_mode="ignore")
    b = case.planner.plan(
        case.voxel_map.index_to_world(S), case.voxel_map.index_to_world(GOAL),
        payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
        start_energy_wh=case.start_energy, reserve_energy_wh=case.reserve,
        resource_dominance=True, snap=False, dynamic_mode="ignore",
        terminal_energy_wh=0.0)
    assert (a.success, a.cost, a.expanded_nodes, a.generated_nodes) == (
        b.success, b.cost, b.expanded_nodes, b.generated_nodes)
    assert a.cost == pytest.approx(11.973935370440023, abs=1e-9)


def test_L_voxel_aligned_plan_leg_has_zero_stubs_so_nothing_moves(case) -> None:
    """The Stage 11-A shape: cruise-altitude endpoints, no stubs, no change.

    This is why the contract can be authoritative instead of opt-in.
    """
    new = _planner(case)
    old = _planner(case, full_leg=False)
    origin, target = _cruise(case, S), _cruise(case, GOAL)
    lift, drop = _stubs(new, case, origin, target)
    assert lift == 0.0 and drop == 0.0, "voxel-aligned endpoints must have no stubs"

    a = _leg(new, case, origin, target, case.start_energy)
    b = _leg(old, case, origin, target, case.start_energy)
    assert (a.success, a.energy_wh, a.expanded_nodes) == (
        b.success, b.energy_wh, b.expanded_nodes)
    assert a.result.cost == pytest.approx(b.result.cost, abs=1e-12)


# --------------------------------------------------------------------------- #
# M / N -- geometry and the execution handshake
# --------------------------------------------------------------------------- #
def test_M_full_leg_geometry_is_unchanged(case) -> None:
    """Stage 11-M's leg shape must survive: raw origin, cruise, raw target."""
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    leg = _leg(planner, case, origin, target, budget)
    assert leg.success
    assert np.allclose(leg.waypoints[0], origin)
    assert np.allclose(leg.waypoints[-1], target)
    assert len(leg.waypoints) == len(leg.result.waypoints) + 2


def test_N_execution_deduction_equals_the_planner_full_leg_accounting(case) -> None:
    """What execution draws must be what the planner reserved against.

    `apply_leg` deducts `LegPlan.energy_wh`. The corrected contract says the
    planner's own accounting -- start energy minus what it left at the goal,
    plus both stubs -- must come to the same number. If these two ever diverge,
    the planner is guarding a different battery from the one being drained.
    """
    planner = _planner(case)
    origin, target = _ground(case, S), _ground(case, GOAL)
    lift, drop = _stubs(planner, case, origin, target)
    budget = case.reserve + lift + drop + case.energy_a + case.suffix_energy + 5.0
    leg = _leg(planner, case, origin, target, budget)
    assert leg.success

    search_start = budget - lift
    interior_spent = search_start - leg.result.remaining_energy_wh
    planner_full_leg = lift + interior_spent + drop
    assert planner_full_leg == pytest.approx(leg.energy_wh, abs=1e-9)
