"""
tests/test_stage12b_certificate.py
----------------------------------
Stage 12-B: the certified resource-inactivity screen.

Proposition 1 says that if the exact optimum of the relaxed (no-battery) problem
is battery feasible, it is also an exact optimum of the finite-battery problem.
The proposition is easy; every way of getting it wrong lives in the
implementation, so that is what these tests attack.

The two that matter most:

* `test_C_the_section16_counterexample_is_not_accepted` -- the canonical case
  where the relaxed optimum is 0.6 Wh short. Accepting it would return an
  UNFLYABLE path while claiming exactness, which is worse than any slowdown the
  screen could ever save.
* `test_a_violation_strictly_inside_a_path_is_caught` -- the return-reserve
  constraint subtracts a home-distance term that is NOT monotone along a path, so
  a final-node check can pass while an interior node is already infeasible. This
  is why every prefix is replayed.
"""

from __future__ import annotations

import numpy as np
import pytest

from planner.resource_certificate import (RESOURCE_SAFE_SCREEN_MODES,
                                          certified_resource_inactivity_screen,
                                          certify_relaxed_path, replay_energy)
from tests.stage10b2_battery_case import (GOAL, PAYLOAD_KG, RESERVE_WH, S,
                                          BatteryCase, build_planner,
                                          build_voxel_map, scenario_config)
from uav.uav_state import MissionState

#: The finite-battery optimum of the section-16 counterexample, measured by an
#: independent resource-aware exact solver at Stage 10-B2.1.
J_STAR_SECTION16 = 11.973935


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _planner():
    from planner.path_planner import PathPlanner

    cfg = scenario_config()
    cfg.setdefault("execution", {})["resource_dominance"] = True
    scenario = build_voxel_map(cfg)
    planner = PathPlanner.from_config(cfg, scenario.voxel_map)
    return planner, scenario.voxel_map


def _screen(planner, voxel_map, start_energy_wh, **kwargs):
    kwargs.setdefault("dynamic_mode", "ignore")
    return certified_resource_inactivity_screen(
        planner, voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
        mass=planner.energy_model.config.empty_mass + PAYLOAD_KG,
        carrying=True, mission_state=MissionState.DELIVERY,
        payload_weight=PAYLOAD_KG, start_energy_wh=start_energy_wh,
        reserve_energy_wh=RESERVE_WH, **kwargs)


def _out_and_back():
    """A path that flies away from home and comes back. Home is its first node."""
    z, y = 6, 6
    path = ([(x, y, z) for x in range(2, 12)]
            + [(x, y, z) for x in range(10, 1, -1)])
    return path, path[0]


def _slack_profile(transition, checker, path, home, return_mass):
    """`remaining - E_return - reserve` at every node of `path`."""
    total = sum(transition.step_energy(a, b) for a, b in zip(path, path[1:]))
    remaining, left = [RESERVE_WH + total + 1.0], RESERVE_WH + total + 1.0
    for a, b in zip(path, path[1:]):
        left -= transition.step_energy(a, b)
        remaining.append(left)
    return [remaining[i]
            - checker.return_energy_estimate(path[i], home, return_mass)
            - RESERVE_WH for i in range(len(path))]


def _relaxed_total_energy(planner, voxel_map):
    """Energy of the relaxed optimum, replayed through the planner's own model."""
    mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
    leg = planner.plan_leg(
        voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL), mass=mass,
        carrying=True, mission_state=MissionState.DELIVERY,
        payload_weight=PAYLOAD_KG, start_energy_wh=None,
        reserve_energy_wh=RESERVE_WH, dynamic_mode="ignore")
    assert leg.success
    replay = certify_relaxed_path(
        planner.search, leg.result, mass=mass, carrying=True,
        start_energy_wh=1e9, reserve_energy_wh=0.0)
    return leg, replay.total_energy_wh


# --------------------------------------------------------------------------- #
# the replay reproduces the search's own arithmetic
# --------------------------------------------------------------------------- #
class TestReplayFidelity:
    def test_the_replay_total_equals_the_planners_reported_energy(self):
        """If the replay cannot reproduce the search's sum it certifies nothing.

        The search prices edges with the tabulated `_Primitive.energy`, not with
        `ConstraintChecker.edge_cost`. A replay built on the latter would be a
        second energy model, close enough to look right and wrong exactly at the
        reserve boundary.
        """
        planner, voxel_map = _planner()
        leg, total = _relaxed_total_energy(planner, voxel_map)
        assert total == pytest.approx(leg.result.energy_wh, abs=1e-9)

    def test_a_replay_that_disagrees_refuses_the_certificate(self, monkeypatch):
        planner, voxel_map = _planner()
        leg, _ = _relaxed_total_energy(planner, voxel_map)

        from planner.astar3d import TransitionModel

        original = TransitionModel.step_energy
        monkeypatch.setattr(TransitionModel, "step_energy",
                            lambda self, a, b: original(self, a, b) + 0.01)

        replay = certify_relaxed_path(
            planner.search, leg.result,
            mass=planner.energy_model.config.empty_mass + PAYLOAD_KG,
            carrying=True, start_energy_wh=1e9, reserve_energy_wh=0.0)
        assert replay.feasible is False
        assert "disagrees" in replay.first_violation_reason


# --------------------------------------------------------------------------- #
# A -- slack battery: accepted, and exact
# --------------------------------------------------------------------------- #
class TestSlackBattery:
    def test_A_a_slack_battery_is_accepted(self):
        planner, voxel_map = _planner()
        _, total = _relaxed_total_energy(planner, voxel_map)

        out = _screen(planner, voxel_map, RESERVE_WH + total + 50.0)
        assert out.accepted is True
        assert out.fallback_used is False
        assert out.replay.feasible is True
        assert out.result.success

    def test_A_the_accepted_cost_equals_an_independent_exact_solver(self):
        """The screen's whole claim: accepted means EXACT, not near-optimal."""
        case = BatteryCase()
        planner, voxel_map = _planner()
        _, total = _relaxed_total_energy(planner, voxel_map)
        slack = RESERVE_WH + total + 50.0

        out = _screen(planner, voxel_map, slack)
        assert out.accepted is True

        from tests.stage10b2_battery_case import exact_battery_reference

        reference = exact_battery_reference(case.planner, case.mass, slack,
                                            RESERVE_WH)
        assert reference is not None
        assert out.relaxed_cost == pytest.approx(reference[0], abs=1e-9)


# --------------------------------------------------------------------------- #
# B / C / D -- binding battery: the screen must NOT accept
# --------------------------------------------------------------------------- #
class TestBindingBattery:
    def test_B_a_binding_battery_forces_the_fallback(self):
        case = BatteryCase()
        planner, voxel_map = _planner()

        out = _screen(planner, voxel_map, case.start_energy)
        assert out.accepted is False
        assert out.fallback_used is True
        assert out.replay.feasible is False
        assert out.replay.first_violation_at is not None

    def test_C_the_section16_counterexample_is_not_accepted(self):
        """The canonical case. Accepting it returns an unflyable path."""
        case = BatteryCase()
        planner, voxel_map = _planner()

        out = _screen(planner, voxel_map, case.start_energy)
        assert out.accepted is False, (
            "the relaxed optimum is 0.6 Wh short; accepting it would claim "
            "exactness for a path the UAV cannot fly")
        assert out.fallback_used is True
        assert out.result.success
        assert out.result.result.cost == pytest.approx(J_STAR_SECTION16,
                                                       abs=1e-5)

    def test_D_a_costlier_feasible_path_is_what_the_fallback_returns(self):
        """Adversarial: cheapest infeasible, a more expensive one feasible."""
        case = BatteryCase()
        planner, voxel_map = _planner()

        out = _screen(planner, voxel_map, case.start_energy)
        assert out.fallback_used is True
        assert out.relaxed_cost is not None
        assert out.result.result.cost > out.relaxed_cost + 1e-9, (
            "the fallback must return a strictly costlier path -- if it matched "
            "the relaxed optimum the counterexample would not be binding")

    def test_the_relaxed_path_is_never_returned_after_a_rejection(self):
        case = BatteryCase()
        planner, voxel_map = _planner()

        out = _screen(planner, voxel_map, case.start_energy)
        relaxed_leg = planner.plan_leg(
            voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
            mass=planner.energy_model.config.empty_mass + PAYLOAD_KG,
            carrying=True, mission_state=MissionState.DELIVERY,
            payload_weight=PAYLOAD_KG, start_energy_wh=None,
            reserve_energy_wh=RESERVE_WH, dynamic_mode="ignore")
        assert list(out.result.result.path) != list(relaxed_leg.result.path)


# --------------------------------------------------------------------------- #
# E / F -- the reserve boundary
# --------------------------------------------------------------------------- #
class TestReserveBoundary:
    def test_E_exactly_reserve_feasible_is_accepted(self):
        """The reserve is a floor. Sitting exactly on it is legal."""
        planner, voxel_map = _planner()
        _, total = _relaxed_total_energy(planner, voxel_map)

        out = _screen(planner, voxel_map, RESERVE_WH + total)
        assert out.accepted is True, (
            f"min slack was {out.replay.min_slack_wh!r}; the boundary must be "
            "inclusive within the search's own 1e-9")
        assert out.replay.min_slack_wh == pytest.approx(0.0, abs=1e-9)

    def test_F_just_below_the_reserve_is_rejected(self):
        planner, voxel_map = _planner()
        _, total = _relaxed_total_energy(planner, voxel_map)

        out = _screen(planner, voxel_map, RESERVE_WH + total - 1e-3)
        assert out.accepted is False
        assert out.fallback_used is True


# --------------------------------------------------------------------------- #
# G -- nothing to certify
# --------------------------------------------------------------------------- #
class TestUnreachable:
    def test_G_an_unreachable_goal_returns_an_ordinary_no_path(self):
        planner, voxel_map = _planner()
        checker = planner.search.constraints
        # Seal the corridor: now not even the relaxed problem has a path.
        checker.altitude_ok_grid[:] = False
        checker.flyable = (~checker.inflated) & checker.altitude_ok_grid
        checker.flyable_bytes = np.ascontiguousarray(checker.flyable).tobytes()

        out = _screen(planner, voxel_map, 10_000.0)
        assert out.relaxed_success is False
        assert out.accepted is False
        assert out.fallback_used is False, (
            "no battery can rescue a leg with no geometric path; running the "
            "expensive search would only rediscover that")
        assert out.result.success is False


# --------------------------------------------------------------------------- #
# H -- dynamic scope
# --------------------------------------------------------------------------- #
class TestDynamicScope:
    @pytest.mark.parametrize("mode", list(RESOURCE_SAFE_SCREEN_MODES))
    def test_H_the_proved_modes_are_accepted(self, mode):
        planner, voxel_map = _planner()
        _, total = _relaxed_total_energy(planner, voxel_map)
        out = certified_resource_inactivity_screen(
            planner, voxel_map.index_to_world(S),
            voxel_map.index_to_world(GOAL),
            mass=planner.energy_model.config.empty_mass + PAYLOAD_KG,
            carrying=True, mission_state=MissionState.DELIVERY,
            payload_weight=PAYLOAD_KG,
            start_energy_wh=RESERVE_WH + total + 50.0,
            reserve_energy_wh=RESERVE_WH, dynamic_mode=mode)
        assert out.relaxed_success is True

    def test_H_time_indexed_is_refused_not_downgraded(self):
        planner, voxel_map = _planner()
        with pytest.raises(PermissionError, match="proved scope"):
            _screen(planner, voxel_map, 10_000.0, dynamic_mode="time_indexed")

    def test_an_unbounded_battery_has_nothing_to_certify(self):
        planner, voxel_map = _planner()
        with pytest.raises(ValueError, match="no finite battery"):
            _screen(planner, voxel_map, None)


# --------------------------------------------------------------------------- #
# the non-monotone return constraint
# --------------------------------------------------------------------------- #
class TestEveryPrefixIsChecked:
    def test_the_corridor_fixture_cannot_produce_an_interior_violation(self):
        """Documenting WHY the next test has to build its own geometry.

        Constraint (6) can only bind strictly inside a path when the
        straight-line return bound rises faster than `remaining` falls and then
        drops again. On the section-16 corridor the route's detour is 20 m
        against a 180 m span, so the return bound is dominated by the monotone
        x-distance and the binding node is always an endpoint. Measured over
        every candidate home on the grid: zero interior minima.
        """
        planner, voxel_map = _planner()
        leg, total = _relaxed_total_energy(planner, voxel_map)
        path = [tuple(int(v) for v in p) for p in leg.result.path]
        checker = planner.search.constraints
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)
        empty = planner.energy_model.config.empty_mass

        remaining, left = [RESERVE_WH + total], RESERVE_WH + total
        for a, b in zip(path, path[1:]):
            left -= transition.step_energy(a, b)
            remaining.append(left)

        nx, ny, _ = voxel_map.shape
        interior = 0
        for hy in range(ny):
            for hx in range(0, nx, 3):
                home = (hx, hy, path[0][2])
                slack = [remaining[i]
                         - checker.return_energy_estimate(path[i], home, empty)
                         - RESERVE_WH for i in range(len(path))]
                index = int(np.argmin(slack))
                if 0 < index < len(path) - 1:
                    interior += 1
        assert interior == 0, (
            "the fixture now CAN produce an interior binding node -- the next "
            "test should use it instead of a constructed path")

    def test_constraint_6_is_monotone_when_the_return_is_no_heavier(self):
        """Lemma 1, checked: on an outbound leg the FINAL node binds.

        One step toward home shortens the straight-line return by at most one
        step length, so the bound falls by at most the energy of that step AT
        THE RETURN MASS. The step itself costs the energy of that step at the
        FLIGHT mass. When `return_mass <= mass` the second is the larger, so the
        slack is non-increasing and the last node is the tightest.

        This is why the corridor fixture cannot produce an interior violation --
        and precisely why the implementation must NOT lean on it, since the
        hypothesis fails as soon as the return is heavier.
        """
        planner, voxel_map = _planner()
        checker = planner.search.constraints
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)
        path, home = _out_and_back()

        slack = _slack_profile(transition, checker, path, home,
                               return_mass=planner.energy_model.config.empty_mass)
        assert int(np.argmin(slack)) == len(path) - 1
        assert all(b <= a + 1e-12 for a, b in zip(slack, slack[1:])), (
            "slack must be non-increasing when the return is no heavier")

    def test_a_violation_strictly_inside_a_path_is_caught(self):
        """And when Lemma 1's hypothesis fails, the interior really does bind.

        With a heavier return mass -- a pickup leg, say -- the straight-line
        return bound falls FASTER than the flight consumes, so the slack rises
        after the turnaround. The minimum lands strictly inside, and a
        total-energy certificate or a final-node check would accept a path that
        is already infeasible halfway along.

        `replay_energy` is the unit under test; it judges arithmetic, and the
        transition model, checker and return estimate are all the real ones.
        """
        planner, voxel_map = _planner()
        checker = planner.search.constraints
        assert checker.config.enforce_return, "this test needs constraint (6)"
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)
        path, home = _out_and_back()

        total = sum(transition.step_energy(a, b) for a, b in zip(path, path[1:]))
        start = RESERVE_WH + total + 1.0
        replay = replay_energy(
            transition, checker, path, start_energy_wh=start,
            reserve_energy_wh=RESERVE_WH, home_index=home,
            return_mass=2.0 * mass)

        assert replay.remaining_wh[-1] >= RESERVE_WH - 1e-9, (
            "the final node must pass, or this is not the interior case")
        assert replay.feasible is False
        assert replay.first_violation_at is not None
        assert 0 < replay.first_violation_at < len(path) - 1, (
            f"expected an interior violation, got index "
            f"{replay.first_violation_at} of {len(path)}")
        assert "return leg" in replay.first_violation_reason

    def test_the_root_state_is_judged_too(self):
        """The search checks the start with `node_feasible` before any edge."""
        planner, voxel_map = _planner()
        leg, _ = _relaxed_total_energy(planner, voxel_map)
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)

        replay = replay_energy(
            transition, planner.search.constraints, list(leg.result.path),
            start_energy_wh=RESERVE_WH - 1.0, reserve_energy_wh=RESERVE_WH)
        assert replay.feasible is False
        assert replay.first_violation_at == 0
        assert "start state" in replay.first_violation_reason


# --------------------------------------------------------------------------- #
# the frozen planner is untouched
# --------------------------------------------------------------------------- #
class TestFinalPlannerUntouched:
    def test_plan_leg_does_not_use_the_screen(self):
        """Stage 12-B implements a candidate; it does not adopt one."""
        import inspect

        from planner.path_planner import PathPlanner

        source = inspect.getsource(PathPlanner.plan_leg)
        assert "certified_resource_inactivity_screen" not in source
        assert "resource_certificate" not in source

    def test_the_screen_never_relaxes_the_reserve(self):
        import inspect

        import planner.resource_certificate as module

        source = inspect.getsource(module)
        # The only tolerance in the comparison is the search's own 1e-9.
        assert "RESERVE_EPSILON_WH = 1e-9" in source
        assert "reserve_total = float(reserve_energy_wh) + float(" in source


# --------------------------------------------------------------------------- #
# Stage 12-B data hardening: FABDEM + the four-level height hierarchy
# --------------------------------------------------------------------------- #
class TestHeightHierarchy:
    """The order is frozen. Reordering it after seeing a city is the failure."""

    def _policy(self):
        from environment.real_city import HeightPolicy

        return HeightPolicy(floor_height_m=3.0, fallback_height_m=9.0)

    def test_the_four_levels_are_in_the_frozen_order(self):
        from environment.real_city import HEIGHT_SOURCES

        assert HEIGHT_SOURCES == ("osm_height", "osm_levels", "gba_estimated",
                                  "fallback")

    def test_an_osm_height_tag_beats_everything(self):
        from environment.real_city.osm_buildings import resolve_height

        value, source = resolve_height({"height": "42", "building:levels": "3"},
                                       self._policy(), gba_height=88.0)
        assert (value, source) == (42.0, "osm_height")

    def test_levels_beat_gba(self):
        from environment.real_city.osm_buildings import resolve_height

        value, source = resolve_height({"building:levels": "5"}, self._policy(),
                                       gba_height=88.0)
        assert (value, source) == (15.0, "osm_levels")

    def test_gba_is_used_only_where_osm_is_silent(self):
        from environment.real_city.osm_buildings import resolve_height

        value, source = resolve_height({}, self._policy(), gba_height=27.0)
        assert (value, source) == (27.0, "gba_estimated")

    def test_the_fallback_is_last_and_deterministic(self):
        from environment.real_city.osm_buildings import resolve_height

        first = resolve_height({}, self._policy())
        second = resolve_height({}, self._policy())
        assert first == second == (9.0, "fallback")

    def test_a_gba_nodata_height_does_not_win(self):
        from environment.real_city.osm_buildings import resolve_height

        value, source = resolve_height({}, self._policy(), gba_height=-999.0)
        assert source == "fallback", (
            "GBA marks missing heights -999; treating that as a height would "
            "put buildings underground")

    def test_gba_is_never_called_when_osm_already_answers(self):
        """Structural, not conventional: the order cannot be quietly reordered."""
        from environment.real_city.gba import Lod1GbaHeights
        from environment.real_city.osm_buildings import parse_overpass_json
        from tests.real_city_fixtures import overpass_document, square_way

        calls = []

        class _Spy(Lod1GbaHeights):
            def height_for(self, exterior):
                calls.append(tuple(exterior[0]))
                return 55.0

        source = _Spy([(114.0579, 22.5431, 55.0)])
        document = overpass_document([
            square_way(1, 114.0579, 22.5431, tags={"height": "30"}),
            square_way(2, 114.0579, 22.5431, tags={"building:levels": "4"}),
            square_way(3, 114.0579, 22.5431),
        ])
        features, _ = parse_overpass_json(document, self._policy(), gba=source)
        sources = [f.height_source for f in features]
        assert sources == ["osm_height", "osm_levels", "gba_estimated"]
        assert len(calls) == 1, (
            "GBA was consulted for a building OSM had already answered")

    def test_an_lod1_match_beyond_the_radius_is_refused(self):
        """A wrong building's height is worse than the honest fallback."""
        from environment.real_city.gba import LOD1_MATCH_RADIUS_M, Lod1GbaHeights

        near = Lod1GbaHeights([(114.05790, 22.54310, 40.0)])
        far = Lod1GbaHeights([(114.06500, 22.54310, 40.0)])
        ring = [(114.0579, 22.5431), (114.0580, 22.5431),
                (114.0580, 22.5432), (114.0579, 22.5432)]
        assert near.height_for(ring) == pytest.approx(40.0)
        assert far.height_for(ring) is None
        assert LOD1_MATCH_RADIUS_M == 15.0

    def test_the_matching_statistic_is_one_frozen_choice(self):
        from environment.real_city.gba import GBA_MATCH_STATISTIC

        assert GBA_MATCH_STATISTIC == "footprint_median", (
            "one statistic for all three cities; picking per-city would make "
            "the height distribution a free parameter")

    def test_gba_wording_never_claims_ground_truth(self):
        from environment.real_city.gba import HEIGHT_SOURCE_WORDING

        text = HEIGHT_SOURCE_WORDING["gba_estimated"].lower()
        assert "estimate" in text
        for forbidden in ("ground truth", "surveyed", "cadastral"):
            assert f"not {forbidden}" in text or forbidden not in text.replace(
                f"not {forbidden}", "")


class TestFabdem:
    def test_the_tile_and_archive_names_match_the_published_layout(self):
        from environment.real_city.fabdem import archive_name, tile_name

        assert tile_name(22.5431, 114.0579) == "N22E114_FABDEM_V1-2.tif"
        assert archive_name(22.5431, 114.0579) == "N20E110-N30E120_FABDEM_V1-2.zip"
        assert tile_name(29.5630, 106.5516) == "N29E106_FABDEM_V1-2.tif"
        assert archive_name(29.5630, 106.5516) == "N20E100-N30E110_FABDEM_V1-2.zip"
        assert tile_name(31.2304, 121.4737) == "N31E121_FABDEM_V1-2.tif"
        assert archive_name(31.2304, 121.4737) == "N30E120-N40E130_FABDEM_V1-2.zip"

    def test_a_bbox_spanning_a_tile_corner_asks_for_all_four(self):
        """(22.9, 113.9)-(23.1, 114.1) straddles both a lat and a lon boundary."""
        from environment.real_city.fabdem import archives_for_bbox

        pairs = archives_for_bbox((22.9, 113.9, 23.1, 114.1))
        assert {tile for _, tile in pairs} == {
            "N22E113_FABDEM_V1-2.tif", "N22E114_FABDEM_V1-2.tif",
            "N23E113_FABDEM_V1-2.tif", "N23E114_FABDEM_V1-2.tif"}
        assert {archive for archive, _ in pairs} == {
            "N20E110-N30E120_FABDEM_V1-2.zip"}

    def test_a_small_bbox_asks_for_exactly_one_tile(self):
        from environment.real_city.fabdem import archives_for_bbox

        assert archives_for_bbox((22.5403, 114.0549, 22.5459, 114.0609)) == [
            ("N20E110-N30E120_FABDEM_V1-2.zip", "N22E114_FABDEM_V1-2.tif")]

    def test_the_provider_records_bare_earth_and_the_native_resolution(self):
        from environment.real_city.fabdem import NATIVE_RESOLUTION_M, FabdemSource

        record = FabdemSource().as_dict()
        assert record["terrain_model"] == "bare earth (DTM)"
        assert record["nominal_resolution_m"] == NATIVE_RESOLUTION_M == 30.0
        assert "does not create 10 m terrain" in record["resolution_caveat"]
        assert "CC BY-NC-SA" in record["licence"]
        assert "Hawker" in record["citation"]

    def test_the_provider_goes_through_the_existing_dem_api(self):
        """No parallel real-city path: it must be a DEMProvider like any other."""
        from environment.real_city.fabdem import FabdemProvider

        assert hasattr(FabdemProvider, "sample")
        import inspect

        source = inspect.getsource(FabdemProvider.sample)
        assert "RasterDEM" in source, (
            "the provider must delegate to the one authoritative raster path")


class TestExtentDesignIsContentBlind:
    """The extent must not be chosen from which allocator it favours."""

    def test_no_allocator_quantity_may_enter_the_selection(self):
        from evaluation.stage12b_extent_design import (FORBIDDEN_INPUTS,
                                                       SELECTION_CRITERIA)

        joined = " ".join(SELECTION_CRITERIA).lower()
        for word in ("transformer", "greedy", "allocator", "delivered"):
            assert word not in joined, (
                f"{word!r} appears in a selection criterion; the map size would "
                "then be a function of the result it is meant to measure")
        assert any("transformer" in f for f in FORBIDDEN_INPUTS)
        assert any("greedy" in f for f in FORBIDDEN_INPUTS)

    def test_an_unmeasured_criterion_is_not_a_pass(self):
        from evaluation.stage12b_extent_design import evaluate_extent

        verdict = evaluate_extent({"extent_m": 900.0,
                                   "planner_expansions": 120_000})
        assert verdict["within_400k_cap"] is True
        assert verdict["unknown_criteria"], (
            "missing criteria must be reported, not silently treated as met")

    def test_nothing_is_selected_in_this_stage(self):
        from evaluation.stage12b_extent_design import design_record

        record = design_record()
        assert "NOT RUN" in record["status"]
        assert "no extent selected" in record["status"]
        assert record["extent_grid_m"] == [600.0, 900.0, 1200.0]


class TestEdgeCostWouldChangeTheDecision:
    """Section 5: the replay must use the SAME energy the pruning uses.

    `ConstraintChecker.edge_cost` calls the energy model directly; the search
    uses the tabulated `_Primitive.energy(airspeed)`. On the fixture path they
    differ by 5.4e-05 Wh -- invisible anywhere except at the reserve boundary,
    where it is the whole answer.
    """

    def _totals(self):
        planner, voxel_map = _planner()
        leg, _ = _relaxed_total_energy(planner, voxel_map)
        path = [tuple(int(v) for v in p) for p in leg.result.path]
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)
        checker = planner.search.constraints
        tabulated = sum(transition.step_energy(a, b)
                        for a, b in zip(path, path[1:]))
        edge_cost = sum(checker.edge_cost(a, b, mass, True).energy_wh
                        for a, b in zip(path, path[1:]))
        return planner, voxel_map, leg, path, transition, checker, tabulated, edge_cost

    def test_the_two_energy_models_really_do_differ(self):
        *_, leg, _, _, _, tabulated, edge_cost = self._totals()
        assert tabulated != edge_cost
        assert abs(tabulated - edge_cost) > 1e-6, (
            "if these ever agree exactly, the boundary test below is vacuous")
        assert tabulated == pytest.approx(leg.result.energy_wh, abs=1e-12), (
            "the TABULATED sum is the planner's own reported energy -- that is "
            "what makes it the authoritative one")

    def test_switching_to_edge_cost_would_flip_a_reserve_boundary_verdict(self):
        """The concrete failure `step_energy` exists to prevent."""
        (planner, voxel_map, leg, path, transition, checker,
         tabulated, edge_cost) = self._totals()
        gap = tabulated - edge_cost
        assert gap > 0, "edge_cost is the cheaper of the two on this path"

        # Sit inside the window where the two disagree about feasibility.
        offset = gap / 2.0
        start = RESERVE_WH + tabulated - offset

        truthful = replay_energy(transition, checker, path,
                                 start_energy_wh=start,
                                 reserve_energy_wh=RESERVE_WH)
        assert truthful.feasible is False, (
            "under the energy the search actually prunes with, this path ends "
            "below the reserve")

        # The same replay driven by edge_cost instead.
        remaining = start
        for a, b in zip(path, path[1:]):
            remaining -= checker.edge_cost(a, b,
                                           planner.energy_model.config.empty_mass
                                           + PAYLOAD_KG, True).energy_wh
        assert remaining >= RESERVE_WH - 1e-9, (
            "edge_cost would call the very same path feasible")

        assert truthful.feasible is not (remaining >= RESERVE_WH - 1e-9), (
            "the two models must disagree here -- that disagreement is the "
            "reason the certificate may not use edge_cost as a surrogate")

    def test_the_certificate_refuses_a_replay_that_does_not_match_the_planner(self):
        """Belt and braces: even a correct-looking replay is refused if its
        total does not reproduce the planner's own."""
        planner, voxel_map = _planner()
        leg, _ = _relaxed_total_energy(planner, voxel_map)
        replay = certify_relaxed_path(
            planner.search, leg.result,
            mass=planner.energy_model.config.empty_mass + PAYLOAD_KG,
            carrying=True, start_energy_wh=1e9, reserve_energy_wh=0.0)
        assert replay.feasible is True
        assert replay.total_energy_wh == pytest.approx(leg.result.energy_wh,
                                                       abs=1e-12)


class TestLemma1IsNotAShortcut:
    """Section 6: the lemma is explanatory, never a production optimisation."""

    def test_the_production_replay_checks_every_prefix_unconditionally(self):
        """Scans the CODE, not the docstring -- the docstring should discuss
        monotonicity; the executable path must not exploit it."""
        import ast
        import inspect

        from planner import resource_certificate

        tree = ast.parse(inspect.getsource(resource_certificate.replay_energy)
                         .lstrip())
        function = tree.body[0]
        body = function.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)):
            body = body[1:]                       # drop the docstring
        code = chr(10).join(ast.unparse(node) for node in body)

        assert "for position in range(1, len(voxels))" in code, (
            "the replay must walk every node, not jump to the last one")
        for shortcut in ("return_mass <=", "return_mass <", "Lemma"):
            assert shortcut not in code, (
                f"{shortcut!r} is in the executable replay -- Lemma 1 is "
                "theoretical evidence and must not become a code path")
        loops = [n for n in ast.walk(function) if isinstance(n, ast.For)]
        assert loops, "no prefix loop at all"
        for loop in loops:
            assert not any(isinstance(n, ast.Break) for n in ast.walk(loop)), (
                "the prefix walk must not stop early -- constraint (6) can "
                "bind after an earlier node has already passed")

    def test_the_replay_records_one_remaining_value_per_node(self):
        planner, voxel_map = _planner()
        leg, _ = _relaxed_total_energy(planner, voxel_map)
        path = [tuple(int(v) for v in p) for p in leg.result.path]
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)
        replay = replay_energy(transition, planner.search.constraints, path,
                               start_energy_wh=1e9, reserve_energy_wh=0.0)
        assert len(replay.remaining_wh) == len(path)
