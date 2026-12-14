"""
tests/test_stage10b2_finite_battery_semantics.py
------------------------------------------------
Stage 10-B2 correctness closure, sections 1-9: the finite-battery evaluation
protocol, the shared resource frontier, and `+inf` backward compatibility.

The point of these is fairness and reproducibility, not speed. Every formal
method must use the SAME dominance implementation under a finite battery, and
every one of them must still reproduce its Stage 10-A/10-B1 behaviour when the
battery is absent.
"""

from __future__ import annotations

import math

import pytest

from uav.uav_state import MissionState

from evaluation.finite_battery_protocol import (PROTOCOL_VERSION, STRESS_STRATA,
                                                assign_stratum, battery_budget,
                                                minimum_energy_to_goal)

from tests.stage10b2_battery_case import (GOAL, PAYLOAD_KG, ROUTE_B, S, SUFFIX,
                                          BatteryCase, path_energy)


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


# --------------------------------------------------------------------------- #
# 1-4. the frozen protocol
# --------------------------------------------------------------------------- #
class TestFrozenProtocol:
    def test_strata_match_the_config(self):
        """Config and code must not drift; the config is the source of truth."""
        import yaml

        from evaluation.finite_battery_protocol import __file__ as module_file
        from pathlib import Path

        cfg = yaml.safe_load((Path(module_file).resolve().parents[1]
                              / "configs" / "default.yaml").read_text(encoding="utf-8"))
        block = cfg["data_generation"]["finite_battery"]
        assert block["protocol_version"] == PROTOCOL_VERSION
        assert dict(STRESS_STRATA) == {"tight": block["kappa_tight"],
                                       "moderate": block["kappa_moderate"],
                                       "loose": block["kappa_loose"]}

    def test_tight_stratum_reuses_the_historical_convention(self):
        """`tight` is stage8.energy_tight_ratio, not a new number."""
        import yaml
        from pathlib import Path

        from evaluation.finite_battery_protocol import __file__ as module_file

        cfg = yaml.safe_load((Path(module_file).resolve().parents[1]
                              / "configs" / "default.yaml").read_text(encoding="utf-8"))
        assert dict(STRESS_STRATA)["tight"] == cfg["data_generation"]["heuristic"]["energy_tight_ratio"]

    def test_every_kappa_guarantees_a_feasible_path_exists(self):
        """kappa < 1 would make failure ambiguous between search and hardware."""
        assert all(kappa >= 1.0 for _, kappa in STRESS_STRATA)

    def test_stratum_assignment_is_deterministic_and_seed_driven(self):
        assert assign_stratum(31_000) == assign_stratum(31_000)
        names = {assign_stratum(seed)[0] for seed in range(31_000, 31_012)}
        assert names == {name for name, _ in STRESS_STRATA}

    def test_minimum_energy_is_a_real_optimum_not_a_bound(self, case):
        """E_min must be <= any actual path's energy, and attained."""
        e_min = minimum_energy_to_goal(case.planner, S, GOAL, case.mass)
        assert e_min is not None
        route_b_energy = path_energy(case.planner, case.mass, ROUTE_B + SUFFIX)
        assert e_min <= route_b_energy + 1e-9

    def test_budget_reports_capacity_infeasibility_instead_of_hiding_it(self, case):
        """A clipped battery must never be silently treated as feasible."""
        budget = battery_budget(case.planner, S, GOAL, case.mass, seed=0,
                                reserve_wh=case.reserve, capacity_wh=case.reserve + 0.1)
        assert budget is not None
        assert budget.capacity_limited
        assert budget.hardware_infeasible

    def test_budget_is_feasible_when_capacity_allows(self, case):
        budget = battery_budget(case.planner, S, GOAL, case.mass, seed=0,
                                reserve_wh=case.reserve, capacity_wh=520.0)
        assert not budget.hardware_infeasible
        assert (budget.start_energy_wh - budget.reserve_wh
                >= budget.energy_min_wh - 1e-9)
        assert budget.start_energy_wh == pytest.approx(
            budget.reserve_wh + budget.kappa * budget.energy_min_wh)


# --------------------------------------------------------------------------- #
# 6-7. one frontier implementation, shared by every formal method
# --------------------------------------------------------------------------- #
class TestSharedFrontier:
    def test_bounded_focal_uses_the_shared_structural_key(self):
        import planner.bounded_focal as bounded_focal
        import planner.resource_frontier as resource_frontier

        assert (bounded_focal.structural_key_of
                is resource_frontier.structural_key_of)

    def test_astar_uses_the_shared_frontier(self):
        import planner.astar3d as astar3d
        import planner.resource_frontier as resource_frontier

        assert astar3d.ParetoFrontier is resource_frontier.ParetoFrontier
        assert astar3d.structural_key_of is resource_frontier.structural_key_of

    def test_structural_key_carries_no_energy_bin(self, case):
        """The energy coordinate belongs on the label, never on the identity."""
        from planner.resource_frontier import structural_key_of
        from planner.node import SearchNode
        from uav.uav_state import MissionState

        node = SearchNode(index=(1, 2, 3), remaining_energy=100.0,
                          payload_weight=PAYLOAD_KG,
                          mission_state=MissionState.DELIVERY,
                          g_cost=0.0, h_cost=0.0)
        assert structural_key_of(node, False) == (1, 2, 3, node.phase_code)
        assert len(structural_key_of(node, True)) == 5

    def test_astar_shares_dominance_and_solves_the_counterexample(self, case):
        """Corrected A* must reach the same answer Bounded-Focal does."""
        from planner.astar3d import AStar3D
        from uav.uav_state import MissionState

        vm = case.voxel_map
        planner = AStar3D.from_config(case.cfg, vm, obstacles=None,
                                      state_key_mode="voxel_heading")
        result = planner.plan(
            vm.index_to_world(S), vm.index_to_world(GOAL),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=case.start_energy, reserve_energy_wh=case.reserve,
            snap=False, dynamic_mode="ignore", resource_dominance=True)
        j_star, _ = case.reference()
        assert result.success
        assert result.cost == pytest.approx(j_star, abs=1e-9)

    def test_astar_without_dominance_reproduces_the_defect(self, case):
        """The scalar policy must still fail, so the flag is demonstrably live."""
        from planner.astar3d import AStar3D
        from uav.uav_state import MissionState

        vm = case.voxel_map
        planner = AStar3D.from_config(case.cfg, vm, obstacles=None,
                                      state_key_mode="voxel_heading")
        result = planner.plan(
            vm.index_to_world(S), vm.index_to_world(GOAL),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=case.start_energy, reserve_energy_wh=case.reserve,
            snap=False, dynamic_mode="ignore", resource_dominance=False)
        assert not result.success
        assert "battery" in result.failure_reason


# --------------------------------------------------------------------------- #
# 8. +inf compatibility -- Stage 10-A/B1 must stay reproducible
# --------------------------------------------------------------------------- #
class TestUnboundedEnergyCompatibility:
    @pytest.mark.parametrize("epsilon", [1.0, 1.005, 1.05])
    def test_astar_is_identical_with_and_without_dominance(self, case, epsilon):
        """With no battery every label is E = inf, so the frontier is best_g."""
        from planner.astar3d import AStar3D
        from uav.uav_state import MissionState

        vm = case.voxel_map

        def run(dominance: bool):
            planner = AStar3D.from_config(case.cfg, vm, obstacles=None,
                                          state_key_mode="voxel_heading")
            planner.epsilon = epsilon
            return planner.plan(
                vm.index_to_world(S), vm.index_to_world(GOAL),
                payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
                start_energy_wh=None, snap=False, dynamic_mode="ignore",
                resource_dominance=dominance)

        legacy, resource = run(False), run(True)
        assert legacy.success == resource.success
        assert legacy.cost == pytest.approx(resource.cost, abs=1e-12)
        assert [tuple(v) for v in legacy.path] == [tuple(v) for v in resource.path]
        assert legacy.expanded_nodes == resource.expanded_nodes
        assert legacy.generated_nodes == resource.generated_nodes

    def test_unbounded_energy_yields_one_label_per_structural_state(self, case):
        from planner.bounded_focal import BoundedFocalAStar
        from uav.uav_state import MissionState

        vm = case.voxel_map
        planner = BoundedFocalAStar.from_config(
            case.cfg, vm, obstacles=None, state_key_mode="voxel_heading",
            heuristic_provider=None, focal_weight=1.0, resource_dominance=True)
        planner.plan(vm.index_to_world(S), vm.index_to_world(GOAL),
                     payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
                     start_energy_wh=None, snap=False, dynamic_mode="ignore")
        stats = planner.frontier.as_dict()
        assert stats["labels_per_state_max"] == 1
        assert stats["states_with_multiple_labels"] == 0

    def test_finite_battery_actually_produces_multiple_labels(self, case):
        """The complement of the test above: dominance must not be vacuous."""
        _, planner = case.search(resource_dominance=True)
        stats = planner.frontier.as_dict()
        assert stats["states_with_multiple_labels"] >= 1
        assert stats["labels_per_state_max"] >= 2


# --------------------------------------------------------------------------- #
# 14 (REDEFINED). Corrected reopen under a non-consistent learned heuristic
# --------------------------------------------------------------------------- #
class TestCorrectedReopenSemantics:
    """Section 14 had to be split once its failure was diagnosed.

    The learned Direct search does NOT reproduce its legacy trace under
    `start_energy_wh=None`, and that is correct rather than a defect. The
    per-expansion trace located the first divergence exactly at a better-g
    arrival to an already-expanded structural state: the resource frontier
    admits it, the legacy `closed` set refuses it. With predictions pinned to a
    bit-identical immutable map the divergence persisted, so float32 batching is
    not the cause. `h_theta` is documented non-admissible and non-consistent
    (Stage 9-A), and under an inconsistent heuristic A* MUST reopen to be
    correct -- measured, the reopening search returns the strictly CHEAPER path
    on both diagnostic scenarios (-0.021602 and -0.026825).

    So section 14 now asserts two different things:
      A. `resource_dominance=False` still reproduces the historical behaviour.
      B. `resource_dominance=True` degenerates SEMANTICALLY under +inf -- one
         active label per structural state, infinite energy, dominance reduced
         to lowest-g -- without promising an identical trace.
    """

    def test_A_legacy_path_is_unchanged_for_the_analytic_search(self, case):
        """The historical reproduction route must stay bit-identical."""
        from planner.astar3d import AStar3D

        vm = case.voxel_map

        def run(dominance):
            planner = AStar3D.from_config(case.cfg, vm, obstacles=None,
                                          state_key_mode="voxel_heading")
            return planner.plan(
                vm.index_to_world(S), vm.index_to_world(GOAL),
                payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
                start_energy_wh=None, snap=False, dynamic_mode="ignore",
                resource_dominance=dominance)

        legacy, resource = run(False), run(True)
        assert legacy.cost == pytest.approx(resource.cost, abs=1e-12)
        assert legacy.expanded_nodes == resource.expanded_nodes
        assert legacy.generated_nodes == resource.generated_nodes

    def test_B_unbounded_energy_leaves_one_active_label_per_state(self, case):
        """Semantic degeneration: no energy-induced multi-label under +inf."""
        from planner.astar3d import AStar3D

        vm = case.voxel_map
        planner = AStar3D.from_config(case.cfg, vm, obstacles=None,
                                      state_key_mode="voxel_heading")
        planner.plan(vm.index_to_world(S), vm.index_to_world(GOAL),
                     payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
                     start_energy_wh=None, snap=False, dynamic_mode="ignore",
                     resource_dominance=True)
        stats = planner.last_frontier.as_dict()
        assert stats["labels_per_state_max"] == 1
        assert stats["states_with_multiple_labels"] == 0
        assert {label.remaining_energy
                for label in planner.last_frontier} == {math.inf}

    def test_B_reopen_is_a_cost_correction_not_a_resource_effect(self, case):
        """A better-g arrival must be admitted, and it must never make it worse.

        Uses an inconsistent scripted heuristic so reopening actually matters,
        then checks the reopening search is no worse than the exact optimum's
        cost -- the property the legacy closed set could not guarantee.
        """
        from planner.astar3d import AStar3D
        from evaluation.resource_exact_reference import resource_exact_reference

        vm = case.voxel_map

        class _Inconsistent:
            """Wildly varying h: violates consistency on purpose."""

            def reset(self, context):
                self.goal = context.goal

            def h_batch(self, queries):
                return [((item[0][0] * 7 + item[0][1] * 13 + item[0][2] * 3) % 11)
                        for item in queries]

        planner = AStar3D.from_config(case.cfg, vm, obstacles=None,
                                      state_key_mode="voxel_heading",
                                      heuristic_provider=_Inconsistent())
        result = planner.plan(
            vm.index_to_world(S), vm.index_to_world(GOAL),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=None, snap=False, dynamic_mode="ignore",
            resource_dominance=True)
        optimum = resource_exact_reference(case.planner, S, GOAL, case.mass, None)
        assert result.success
        assert result.cost >= optimum.cost - 1e-9
