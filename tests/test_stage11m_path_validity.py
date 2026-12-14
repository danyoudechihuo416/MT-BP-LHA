"""
tests/test_stage11m_path_validity.py
------------------------------------
Stage 11-M: the authoritative end-to-end path validator.

The rule under test is narrow and easy to get wrong in the permissive direction.
`plan_leg` returns `[origin_world, *search.waypoints, target_world]`, and the two
outer points are RAW mission endpoints -- a depot sits on the ground, below
`min_agl`, so it is deliberately not a flyable voxel. A naive flyability sweep
therefore fails a perfectly legal path, which is why Stage 11-C never measured
validity at all.

The exception granted is exactly the one the execution model already takes: a
mission endpoint may attach to the voxel `AStar3D._resolve` picked for it, and to
nothing else. The most important tests here are the ones proving that exception
does NOT leak inward -- `test_a_low_altitude_interior_waypoint_is_still_invalid`
and `test_a_terminal_that_is_not_the_resolved_voxel_is_refused`. A validator that
passes everything is worth less than no validator, because it launders the
result.

There is no separate no-fly-zone layer in this project. Restricted airspace is
expressed through the `flyable` mask -- inflated static occupancy plus the
altitude band -- so the restricted-airspace test excludes a region exactly the
way a NFZ would, and `is_valid_voxel` is the check.
"""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.path_validity import validate_leg_path
from uav.uav_state import MissionState


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _planner():
    from planner.path_planner import PathPlanner
    from tests.stage10b2_battery_case import build_voxel_map, scenario_config

    cfg = scenario_config()
    scenario = build_voxel_map(cfg)
    return PathPlanner.from_config(cfg, scenario.voxel_map), scenario.voxel_map


def _real_leg(planner, voxel_map, dynamic_mode="ignore"):
    """A genuine planned leg: the thing the validator must accept."""
    from tests.stage10b2_battery_case import GOAL, S

    origin = voxel_map.index_to_world(S)
    target = voxel_map.index_to_world(GOAL)
    leg = planner.plan_leg(
        origin, target, mass=planner.energy_model.config.empty_mass + 2.0,
        carrying=True, mission_state=MissionState.DELIVERY, payload_weight=2.0,
        start_energy_wh=200.0, reserve_energy_wh=104.0,
        dynamic_mode=dynamic_mode)
    assert leg.success
    return leg, origin, target


def _kinds(report):
    return {v.kind for v in report.violations}


def _set_voxel(checker, index, *, flyable):
    """Open or close one voxel through the checker's own grids.

    The Stage 10-B2.1 fixture is a deliberate 0.3%-flyable corridor, so the
    geometry a test needs mostly does not exist in it and has to be built.
    """
    ix, iy, iz = index
    checker.inflated[ix, iy, iz] = not flyable
    checker.altitude_ok_grid[ix, iy, iz] = flyable
    _rebuild(checker)


def _rebuild(checker):
    checker.flyable = (~checker.inflated) & checker.altitude_ok_grid
    checker.flyable_bytes = np.ascontiguousarray(checker.flyable).tobytes()
    checker.free_bytes = np.ascontiguousarray(~checker.inflated).tobytes()


def _block_voxel(checker, index, *, family):
    """Invalidate one voxel through the checker's own grids.

    `family="collision"` grows the inflated occupancy; `family="altitude"` clears
    the altitude band. Both feed `flyable`, and the byte tables are rebuilt so the
    fast and numpy paths cannot disagree.
    """
    ix, iy, iz = index
    if family == "collision":
        checker.inflated[ix, iy, iz] = True
    else:
        checker.altitude_ok_grid[ix, iy, iz] = False
    _rebuild(checker)


# --------------------------------------------------------------------------- #
# A. the path a real plan produces must validate
# --------------------------------------------------------------------------- #
class TestNormalAirborneTransitions:
    def test_a_real_planned_leg_is_valid_end_to_end(self):
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)

        report = validate_leg_path(leg.waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert report.valid, [str(v) for v in report.violations]
        assert report.interior_voxels == len(leg.waypoints) - 2
        assert report.takeoff_authorised and report.landing_authorised

    def test_a_non_adjacent_step_is_refused(self):
        """The search only ever emits 26-neighbour steps; a gap means the record
        is not the path that was flown."""
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        waypoints = list(leg.waypoints)
        del waypoints[5:8]                         # tear a hole in the cruise

        report = validate_leg_path(waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "non_adjacent" in _kinds(report)

    def test_a_malformed_path_is_refused_rather_than_skipped(self):
        planner, voxel_map = _planner()
        _, origin, target = _real_leg(planner, voxel_map)

        report = validate_leg_path([origin, target], planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "malformed_path" in _kinds(report)


# --------------------------------------------------------------------------- #
# B. each constraint family, one at a time
# --------------------------------------------------------------------------- #
class TestConstraintFamilies:
    def test_a_static_collision_on_an_interior_voxel_is_refused(self):
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in leg.waypoints[1:-1]]
        _block_voxel(planner.search.constraints, interior[len(interior) // 2],
                     family="collision")

        report = validate_leg_path(leg.waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "invalid_voxel" in _kinds(report)
        assert any("static collision" in v.detail for v in report.violations)

    def test_a_restricted_airspace_voxel_is_refused(self):
        """Restricted airspace == a region the `flyable` mask excludes.

        This project has no separate NFZ layer; a NFZ would be imposed exactly
        this way, and `is_valid_voxel` is what would enforce it.
        """
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in leg.waypoints[1:-1]]
        for voxel in interior[3:6]:                # a restricted slab
            _block_voxel(planner.search.constraints, voxel, family="collision")

        report = validate_leg_path(leg.waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "invalid_voxel" in _kinds(report)

    def test_a_terrain_min_agl_violation_on_an_interior_voxel_is_refused(self):
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in leg.waypoints[1:-1]]
        _block_voxel(planner.search.constraints, interior[4], family="altitude")

        report = validate_leg_path(leg.waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert any("min_agl" in v.detail for v in report.violations)

    def test_a_corner_cutting_step_is_refused(self):
        """A diagonal that squeezes between two occupied voxels.

        `is_valid_transition` owns this rule; the validator never re-derives it.
        """
        planner, voxel_map = _planner()
        checker = planner.search.constraints
        from tests.stage10b2_battery_case import S

        a = (S[0], S[1], S[2])
        b = (a[0] + 1, a[1] - 1, a[2])             # a legal 26-neighbour diagonal
        assert checker.config.forbid_corner_cutting
        # The fixture is a narrow corridor, so the diagonal target is opened
        # deliberately: the rule under test is the corner cut, not whether this
        # particular map happens to contain one.
        _set_voxel(checker, b, flyable=True)
        assert checker.is_valid_voxel(a) and checker.is_valid_voxel(b)
        # Occupy both axis-aligned intermediates so only the diagonal remains.
        _set_voxel(checker, (a[0] + 1, a[1], a[2]), flyable=False)
        _set_voxel(checker, (a[0], a[1] - 1, a[2]), flyable=False)
        assert not checker.is_valid_transition(a, b)

        origin = voxel_map.index_to_world(a)
        target = voxel_map.index_to_world(b)
        waypoints = [origin, voxel_map.index_to_world(a),
                     voxel_map.index_to_world(b), target]

        report = validate_leg_path(waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "blocked_transition" in _kinds(report)
        assert any("corner cutting" in v.detail for v in report.violations)

    def test_a_swept_mask_dynamic_conflict_is_refused(self):
        """Under `swept_mask` the stamped union is the authority on movers."""
        from environment.dynamic_obstacle import (DynamicObstacleManager,
                                                  LinearObstacle)

        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in leg.waypoints[1:-1]]
        blocked = interior[len(interior) // 2]
        centre = np.asarray(voxel_map.index_to_world(blocked), dtype=np.float64)
        low = np.asarray(voxel_map.spec.origin, dtype=np.float64)
        high = low + np.asarray(voxel_map.shape, dtype=np.float64) * voxel_map.voxel_size

        # A parked sphere: zero velocity, so its swept volume is its own body and
        # the conflict is deterministic rather than a function of the horizon.
        planner.search.constraints.obstacles = DynamicObstacleManager(
            obstacles=[LinearObstacle(0, centre, (0.0, 0.0, 0.0),
                                      float(voxel_map.voxel_size),
                                      low, high)])

        report = validate_leg_path(leg.waypoints, planner, origin, target,
                                   dynamic_mode="swept_mask")
        assert not report.valid
        assert "invalid_voxel" in _kinds(report)
        assert any("dynamic obstacle" in v.detail for v in report.violations)


# --------------------------------------------------------------------------- #
# C. the terminal exception, and its limits
# --------------------------------------------------------------------------- #
class TestAuthorisedTerminalTransitions:
    def test_a_ground_depot_below_min_agl_is_an_authorised_takeoff(self):
        """The whole reason this module exists.

        The raw endpoint is NOT a flyable voxel and the path is still legal,
        because the execution model prices a stub from it to the resolved voxel.
        """
        planner, voxel_map = _planner()
        checker = planner.search.constraints
        from tests.stage10b2_battery_case import GOAL, S

        ground = np.asarray(voxel_map.index_to_world((S[0], S[1], 0)),
                            dtype=np.float64)
        raw = tuple(int(v) for v in voxel_map.world_to_index(ground))
        assert not checker.is_flyable_fast(*raw), (
            "the fixture no longer has an unflyable ground voxel -- this test "
            "is not exercising the case it was written for")

        target = voxel_map.index_to_world(GOAL)
        leg = planner.plan_leg(
            ground, target, mass=planner.energy_model.config.empty_mass + 2.0,
            carrying=True, mission_state=MissionState.DELIVERY,
            payload_weight=2.0, start_energy_wh=200.0, reserve_energy_wh=104.0,
            dynamic_mode="ignore")
        assert leg.success

        report = validate_leg_path(leg.waypoints, planner, ground, target,
                                   dynamic_mode="ignore")
        assert report.valid, [str(v) for v in report.violations]
        assert report.takeoff_authorised

    def test_a_ground_depot_below_min_agl_is_an_authorised_landing(self):
        planner, voxel_map = _planner()
        from tests.stage10b2_battery_case import GOAL, S

        origin = voxel_map.index_to_world(S)
        ground = np.asarray(voxel_map.index_to_world((GOAL[0], GOAL[1], 0)),
                            dtype=np.float64)
        leg = planner.plan_leg(
            origin, ground, mass=planner.energy_model.config.empty_mass,
            carrying=False, mission_state=MissionState.RETURN,
            payload_weight=0.0, start_energy_wh=200.0, reserve_energy_wh=104.0,
            dynamic_mode="ignore")
        assert leg.success

        report = validate_leg_path(leg.waypoints, planner, origin, ground,
                                   dynamic_mode="ignore")
        assert report.valid, [str(v) for v in report.violations]
        assert report.landing_authorised

    def test_a_low_altitude_interior_waypoint_is_still_invalid(self):
        """The terminal allowance must NOT legalise a low-altitude shortcut.

        This is the test that stops the exception from becoming a loophole: the
        same ground voxel that is fine as an endpoint is a violation in the
        middle of a leg.
        """
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in leg.waypoints[1:-1]]
        middle = interior[len(interior) // 2]
        ground = (middle[0], middle[1], 0)
        assert not planner.search.constraints.is_flyable_fast(*ground)

        waypoints = list(leg.waypoints)
        waypoints[1 + len(interior) // 2] = voxel_map.index_to_world(ground)

        report = validate_leg_path(waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "invalid_voxel" in _kinds(report)
        assert any("min_agl" in v.detail or "static collision" in v.detail
                   for v in report.violations)

    def test_a_terminal_that_is_not_the_resolved_voxel_is_refused(self):
        """An endpoint may attach to its OWN resolved voxel and no other.

        Accepting any nearby flyable voxel would be the same error as Stage
        11-C1's anchor bug, where raw and resolved endpoints silently differed.
        """
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in leg.waypoints[1:-1]]
        # Another voxel the path itself uses: unambiguously flyable, and
        # unambiguously not the resolved terminal.
        elsewhere = interior[3]
        assert planner.search.constraints.is_valid_voxel(elsewhere)
        assert elsewhere != interior[0]

        waypoints = list(leg.waypoints)
        waypoints[1] = voxel_map.index_to_world(elsewhere)

        report = validate_leg_path(waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert "terminal_mismatch" in _kinds(report)
        assert not report.takeoff_authorised


# --------------------------------------------------------------------------- #
# D. battery semantics
# --------------------------------------------------------------------------- #
class TestReserveSemantics:
    def test_a_reserve_breach_is_refused(self):
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)

        report = validate_leg_path(
            leg.waypoints, planner, origin, target, dynamic_mode="ignore",
            start_energy_wh=104.0 + leg.energy_wh - 0.5,
            reserve_energy_wh=104.0, energy_used_wh=leg.energy_wh)
        assert not report.valid
        assert "reserve_violation" in _kinds(report)

    def test_energy_exactly_at_the_reserve_is_accepted(self):
        """The reserve is a floor, not a strict inequality."""
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)

        report = validate_leg_path(
            leg.waypoints, planner, origin, target, dynamic_mode="ignore",
            start_energy_wh=104.0 + leg.energy_wh,
            reserve_energy_wh=104.0, energy_used_wh=leg.energy_wh)
        assert report.valid, [str(v) for v in report.violations]


# --------------------------------------------------------------------------- #
# E. the validator is not more permissive than the simulator
# --------------------------------------------------------------------------- #
class TestNoLooserThanTheSimulator:
    def test_every_violation_kind_is_reported_not_swallowed(self):
        """A validator whose failure path is untested launders the result."""
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        waypoints = list(leg.waypoints)
        interior = [tuple(int(v) for v in voxel_map.world_to_index(np.asarray(p)))
                    for p in waypoints[1:-1]]
        waypoints[1] = voxel_map.index_to_world(interior[3])
        del waypoints[6:8]

        report = validate_leg_path(waypoints, planner, origin, target,
                                   dynamic_mode="ignore")
        assert not report.valid
        assert {"terminal_mismatch", "non_adjacent"} <= _kinds(report)
        assert len(report.violations) >= 2

    def test_the_dynamic_view_is_installed_before_any_resolution(self):
        """Resolving under a stale view is the Stage 11-C1R defect."""
        planner, voxel_map = _planner()
        leg, origin, target = _real_leg(planner, voxel_map)
        order: list[str] = []
        real_prepare = planner.search.prepare_dynamic
        real_resolve = planner.search._resolve

        planner.search.prepare_dynamic = lambda t0=0.0, dynamic_mode=None: (
            order.append("prepare") or real_prepare(t0, dynamic_mode))
        planner.search._resolve = lambda point, snap=True, t=0.0: (
            order.append("resolve") or real_resolve(point, snap, t))
        try:
            validate_leg_path(leg.waypoints, planner, origin, target,
                              dynamic_mode="ignore")
        finally:
            planner.search.prepare_dynamic = real_prepare
            planner.search._resolve = real_resolve

        assert order and order[0] == "prepare", order[:4]


# --------------------------------------------------------------------------- #
# F. metric definitions
# --------------------------------------------------------------------------- #
class TestMetricDenominators:
    def test_every_paper_facing_rate_declares_its_denominator(self):
        from evaluation.system_metrics import METRIC_DEFINITIONS

        for name, spec in METRIC_DEFINITIONS.items():
            for field in ("numerator", "denominator", "population",
                          "comparable_across_arms", "source"):
                assert field in spec, f"{name} does not declare {field}"

    def test_the_historical_attempt_conditional_rates_are_marked_incomparable(self):
        from evaluation.system_metrics import METRIC_DEFINITIONS

        for name in ("delivery_rate", "task_completion_rate",
                     "attempt_success_rate"):
            assert METRIC_DEFINITIONS[name]["comparable_across_arms"] is False
        assert METRIC_DEFINITIONS[
            "task_completion_rate_assigned"]["comparable_across_arms"] is True

    def test_the_derived_rates_use_the_denominators_they_claim(self):
        from evaluation.system_metrics import derive_completion_metrics

        arm = {"tasks_delivered": 9.0, "tasks_total": 10.0,
               "assigned_count": 12, "unassigned_count": 0,
               "total_energy_wh": 120.0}
        out = derive_completion_metrics(arm)
        assert out["task_completion_rate_assigned"] == pytest.approx(9.0 / 12.0)
        assert out["attempt_success_rate"] == pytest.approx(9.0 / 10.0)
        assert out["energy_per_assigned_task_wh"] == pytest.approx(10.0)

    def test_episode_metrics_is_not_modified_by_the_derived_layer(self):
        """Rule 7: one scoring path. The derived layer only divides."""
        import inspect

        from evaluation.metrics import episode_metrics

        source = inspect.getsource(episode_metrics)
        assert "total = len(missions)" in source, (
            "episode_metrics changed -- historical Stage 5/6.6/11-C numbers "
            "would silently move")
