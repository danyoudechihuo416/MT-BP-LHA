"""
tests/test_stage12c_scale_and_fallback.py
-----------------------------------------
Stage 12-C: the frozen rules, pinned.

Two rules in this stage decide things that are easy to decide dishonestly, and
both are pinned here rather than trusted:

* the formal extent must be chosen from map and planner feasibility ALONE. An
  extent picked after seeing which allocator it favours makes the experiment's
  headline a function of its own configuration.
* the real-city fallback diagnostic's battery must be CONSTRUCTED from
  `E_min` and `E_obj`, never chosen after looking at a route, and `alpha` is one
  frozen constant for every city.

No test here touches the network: the scale rules are data, and the
minimum-energy search is exercised on the offline Stage 10-B2.1 fixture.
"""

from __future__ import annotations

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# Part A -- the scale design
# --------------------------------------------------------------------------- #
class TestScaleDesignIsContentBlind:
    def test_no_allocator_quantity_may_enter_the_selection(self):
        from evaluation.stage12c_scale_design import (FORBIDDEN_INPUTS,
                                                      SELECTION_RULE)

        joined = " ".join(SELECTION_RULE["eligibility"]).lower()
        for word in ("transformer", "greedy", "allocator", "delivered",
                     "imbalance", "deadline"):
            assert word not in joined, (
                f"{word!r} appears in an eligibility criterion; the map size "
                "would then depend on the result it is meant to measure")
        for expected in ("transformer result", "greedy result",
                         "workload balance"):
            assert expected in FORBIDDEN_INPUTS

    def test_the_extent_grid_is_exactly_three_frozen_sizes(self):
        from evaluation.stage12c_scale_design import EXTENT_GRID_M

        assert EXTENT_GRID_M == (600.0, 900.0, 1200.0)

    def test_the_tie_break_takes_the_largest_not_the_fastest(self):
        from evaluation.stage12c_scale_design import SELECTION_RULE

        text = SELECTION_RULE["tie_break"].lower()
        assert "largest" in text
        assert "never the" in text and "fastest" in text

    def test_selection_picks_the_largest_eligible_extent(self):
        """Mechanically, and not the quickest one."""
        from evaluation.stage12c_scale_design import EXTENT_GRID_M, select_extent

        def rows(extent, ok):
            out = []
            for index in range(15):
                probes = [{"within_400k": ok, "planned": True,
                           "path_valid": ok, "wall_s": 10.0,
                           "total_expansions": 1000,
                           "certificate_accepted": True,
                           "fallback_used": False}]
                out.append({"ordinal": index, "extent_m": extent,
                            "imported": True, "flyable_fraction": 0.7,
                            "dem_nodata_fraction": 0.0,
                            "terminals_available": 2,
                            "map_memory_mb": 10.0, "probes": probes})
            return out

        # 600 and 1200 eligible, 900 not: the rule must still take 1200.
        records = rows(600.0, True) + rows(900.0, False) + rows(1200.0, True)
        verdict = select_extent(records)
        assert verdict["selected_extent_m"] == 1200.0
        assert verdict["eligible_extents_m"] == [1200.0, 600.0]

    def test_no_eligible_extent_stops_rather_than_relaxing(self):
        from evaluation.stage12c_scale_design import select_extent

        records = [{"ordinal": 0, "extent_m": 600.0, "imported": True,
                    "flyable_fraction": 0.1, "dem_nodata_fraction": 0.0,
                    "terminals_available": 2, "map_memory_mb": 1.0,
                    "probes": []}]
        verdict = select_extent(records)
        assert verdict["selected_extent_m"] is None
        assert "NO EXTENT ELIGIBLE" in verdict["outcome"]
        assert "not widened" in verdict["outcome"]


class TestSubareaRuleIsDeterministic:
    def test_five_fixed_offsets_identical_at_every_extent(self):
        from evaluation.stage12c_scale_design import (SUBAREA_NAMES,
                                                      SUBAREA_OFFSETS_M)

        assert len(SUBAREA_OFFSETS_M) == len(SUBAREA_NAMES) == 5
        assert SUBAREA_OFFSETS_M[0] == (0.0, 0.0)
        assert {abs(a) + abs(b) for a, b in SUBAREA_OFFSETS_M[1:]} == {1500.0}

    def test_the_same_subarea_is_the_same_place_at_every_extent(self):
        """The extents must be compared over identical ground."""
        from evaluation.stage12c_scale_design import subarea_record

        for subarea in range(5):
            records = [subarea_record("shenzhen", extent, subarea)
                       for extent in (600.0, 900.0, 1200.0)]
            lats = {round(r.center_lat, 9) for r in records}
            lons = {round(r.center_lon, 9) for r in records}
            assert len(lats) == 1 and len(lons) == 1, (
                "a subarea centre moved with the extent, so the three extents "
                "would be compared over different ground")

    def test_the_offsets_really_are_1500_m_on_the_ground(self):
        from pyproj import Transformer

        from environment.real_city import utm_epsg
        from evaluation.stage12c_scale_design import subarea_record

        centre = subarea_record("chongqing", 600.0, 0)
        north = subarea_record("chongqing", 600.0, 1)
        epsg = utm_epsg(centre.center_lat, centre.center_lon)
        forward = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}",
                                       always_xy=True)
        x0, y0 = forward.transform(centre.center_lon, centre.center_lat)
        x1, y1 = forward.transform(north.center_lon, north.center_lat)
        assert abs(np.hypot(x1 - x0, y1 - y0) - 1500.0) < 1.0

    def test_ordinals_are_unique_and_inside_the_registered_block(self):
        from evaluation.stage12c_scale_design import (BLOCK, CITIES,
                                                      EXTENT_GRID_M,
                                                      SUBAREA_OFFSETS_M,
                                                      ordinal_for)

        seen = {ordinal_for(c, e, s) for c in CITIES for e in EXTENT_GRID_M
                for s in range(len(SUBAREA_OFFSETS_M))}
        assert len(seen) == len(CITIES) * len(EXTENT_GRID_M) * len(SUBAREA_OFFSETS_M)
        assert min(seen) >= BLOCK[0] and max(seen) < BLOCK[1]


# --------------------------------------------------------------------------- #
# Part B -- the fallback diagnostic
# --------------------------------------------------------------------------- #
class TestFallbackDiagnosticIsConstructedNotChosen:
    def test_alpha_is_one_frozen_constant(self):
        from evaluation.stage12c_fallback_audit import ALPHA, MANIFEST

        assert ALPHA == 0.5
        assert "never tuned per city" in MANIFEST["alpha_frozen"]

    def test_the_budget_rule_brackets_the_two_energies(self):
        """E_min < E_budget < E_obj is what makes the case work at all."""
        from evaluation.stage12c_fallback_audit import ALPHA

        e_min, e_obj = 12.0, 20.0
        budget = e_min + ALPHA * (e_obj - e_min)
        assert e_min < budget < e_obj
        assert budget == pytest.approx(16.0)

    def test_the_first_qualifying_case_is_taken_not_the_nicest(self):
        from evaluation.stage12c_fallback_audit import MANIFEST

        assert "FIRST case in the frozen order" in MANIFEST["case_choice"]
        assert "never the" in MANIFEST["case_choice"]

    def test_the_not_observed_outcome_forbids_manufacturing_one(self):
        from evaluation.stage12c_fallback_audit import MANIFEST

        block = MANIFEST["if_not_observed"]
        assert block["outcome"] == "REAL_CITY_FALLBACK_FEASIBLE_BRANCH_NOT_OBSERVED"
        for forbidden in ("alter objective weights", "change wind", "tune alpha",
                          "manufacture a route"):
            assert forbidden in block["forbidden_remedies"]


class TestMinimumEnergyPath:
    """The diagnostic's `E_min` must be a different OBJECTIVE, not a second
    physics model: same legality test, same tabulated energy."""

    def _fixture(self):
        from planner.path_planner import PathPlanner
        from tests.stage10b2_battery_case import (build_voxel_map,
                                                  scenario_config)

        cfg = scenario_config()
        scenario = build_voxel_map(cfg)
        return PathPlanner.from_config(cfg, scenario.voxel_map), scenario.voxel_map

    def test_it_finds_a_path_and_prices_it_with_step_energy(self):
        from evaluation.stage12c_fallback_audit import minimum_energy_path
        from tests.stage10b2_battery_case import GOAL, PAYLOAD_KG, S

        planner, _ = self._fixture()
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)

        path, energy, settled = minimum_energy_path(
            planner.search, transition, S, GOAL, dynamic_mode="ignore")
        assert path is not None
        assert path[0] == S and path[-1] == GOAL
        replayed = sum(transition.step_energy(a, b)
                       for a, b in zip(path, path[1:]))
        assert energy == pytest.approx(replayed, abs=1e-12)
        assert settled > 0

    def test_it_never_beats_the_objective_optimum_on_energy(self):
        """The whole construction rests on E_min <= E_obj."""
        from evaluation.stage12c_fallback_audit import minimum_energy_path
        from tests.stage10b2_battery_case import GOAL, PAYLOAD_KG, S
        from uav.uav_state import MissionState

        planner, voxel_map = self._fixture()
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)

        leg = planner.plan_leg(
            voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
            mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
            payload_weight=PAYLOAD_KG, start_energy_wh=None,
            reserve_energy_wh=104.0, dynamic_mode="ignore")
        assert leg.success
        e_obj = sum(transition.step_energy(a, b)
                    for a, b in zip(leg.result.path, leg.result.path[1:]))

        _, e_min, _ = minimum_energy_path(
            planner.search, transition, leg.result.path[0],
            leg.result.path[-1], dynamic_mode="ignore")
        assert e_min <= e_obj + 1e-12, (
            "a minimum-energy search that beats itself means the two are not "
            "over the same feasible set")

    def test_it_walks_only_legal_transitions(self):
        from evaluation.stage12c_fallback_audit import minimum_energy_path
        from tests.stage10b2_battery_case import GOAL, PAYLOAD_KG, S

        planner, _ = self._fixture()
        checker = planner.search.constraints
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        transition = planner.search.transition_model(mass=mass, carrying=True)
        path, _, _ = minimum_energy_path(planner.search, transition, S, GOAL,
                                         dynamic_mode="ignore")
        assert path is not None
        for here, there in zip(path, path[1:]):
            assert checker.is_valid_transition(here, there, 0.0)


class TestFinalPlannerStillUntouched:
    def test_stage_12c_adopts_nothing(self):
        import inspect

        from planner.path_planner import PathPlanner

        source = inspect.getsource(PathPlanner.plan_leg)
        assert "resource_certificate" not in source
        assert "certified_resource_inactivity_screen" not in source


class TestV1AffordabilityVerdict:
    """The affordability rule was frozen before the run; pin all four outcomes.

    The one that matters most is `AFFORDABILITY_INCONCLUSIVE`. Without it an
    ambiguous result falls through to READY, which is how an audit quietly
    becomes a rubber stamp -- and no numeric gate was pre-registered here, so
    there would have been nothing legitimate to decide the ambiguous case with.
    """

    def _summary(self, exhausted, cities, subareas_each, *, probes=45,
                 invalid=0, unsolved=None):
        unsolved = exhausted if unsolved is None else unsolved
        return {
            "overall": {
                "probes": probes, "solved_count": probes - unsolved,
                "budget_exhausted_count": exhausted,
                "correctness_failures": invalid,
                "path_validation_rate": 0.5 if invalid else 1.0,
            },
            "by_city": {c: {"subareas_with_any_exhaustion":
                            [f"s{i}" for i in range(subareas_each)]}
                        for c in cities},
            "cities_with_budget_exhaustion": list(cities),
        }

    def test_no_exhaustion_is_ready(self):
        from evaluation.stage12c_v1_feasibility import classify

        verdict = classify(self._summary(0, [], 0))
        assert verdict["outcome"] == "FORMAL_V1_READY"
        assert verdict["clearly_affordable"] is True

    def test_an_isolated_capped_leg_is_inconclusive_not_ready(self):
        from evaluation.stage12c_v1_feasibility import classify

        verdict = classify(self._summary(1, ["shanghai"], 1))
        assert verdict["outcome"] == "AFFORDABILITY_INCONCLUSIVE", (
            "one capped leg is not a pattern, and it is not affordability "
            "either -- forcing it either way would need a cutoff nobody "
            "registered")
        assert "FRESH" in verdict["next_step_if_inconclusive"]
        assert "not re-select" in verdict["next_step_if_inconclusive"].lower() \
            or "do NOT re-select" in verdict["next_step_if_inconclusive"]

    def test_exhaustion_across_cities_is_blocked(self):
        from evaluation.stage12c_v1_feasibility import classify

        verdict = classify(self._summary(4, ["shenzhen", "shanghai"], 1))
        assert verdict["outcome"] == "FORMAL_EXPERIMENT_BLOCKED_BY_V1_COMPUTE"
        assert verdict["systematic"] is True

    def test_exhaustion_repeated_within_one_city_is_blocked(self):
        from evaluation.stage12c_v1_feasibility import classify

        verdict = classify(self._summary(3, ["shanghai"], 2))
        assert verdict["outcome"] == "FORMAL_EXPERIMENT_BLOCKED_BY_V1_COMPUTE"

    def test_an_invalid_returned_path_outranks_everything(self):
        from evaluation.stage12c_v1_feasibility import classify

        verdict = classify(self._summary(0, [], 0, invalid=1))
        assert verdict["outcome"] == "CORRECTNESS_FAILURE"

    def test_no_percentage_cutoff_is_applied(self):
        """Checks the EXECUTABLE semantics, not the prose.

        A naive substring scan fails on the very string that explains the
        thresholds are not used, so this looks for an actual numeric comparison
        against a rate instead.
        """
        import ast
        import inspect

        from evaluation import stage12c_v1_feasibility as module

        tree = ast.parse(inspect.getsource(module.classify).lstrip())
        compared = [
            node.value
            for cmp in ast.walk(tree) if isinstance(cmp, ast.Compare)
            for node in [*cmp.comparators, cmp.left]
            if isinstance(node, ast.Constant) and isinstance(node.value, float)
        ]
        assert not [v for v in compared if 0.0 < v < 1.0], (
            f"classify compares against a rate {compared} -- no percentage "
            "gate was pre-registered for this audit, and the scale rule's "
            "0.90/0.95 governed EXTENT eligibility under the screen")

    def test_the_screen_figure_is_reference_only(self):
        from evaluation.stage12c_v1_feasibility import summarise

        import json
        import pathlib

        path = (pathlib.Path("experiments/results/stage12c_scale")
                / "v1_feasibility_900m_summary.json")
        if not path.exists():
            import pytest

            pytest.skip("audit summary not present in this checkout")
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["screen_reference"]["role"].startswith(
            "COMPUTATIONAL-PATH REFERENCE ONLY")
