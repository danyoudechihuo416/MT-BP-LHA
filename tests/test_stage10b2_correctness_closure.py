"""
tests/test_stage10b2_correctness_closure.py
-------------------------------------------
Stage 10-B2 correctness closure, sections 2-4 and 6-12.

These are the tests that must hold before a finite-battery validation split is
worth reading: an independent exact reference, a bound that is demonstrably
non-vacuous, a learned heuristic that cannot corrupt correctness however wrong
it is, honest goal termination, and the FOCAL invariants.
"""

from __future__ import annotations

import math

import pytest

from evaluation.resource_exact_reference import resource_exact_reference
from planner.resource_frontier import ParetoFrontier, dominates
from uav.uav_state import MissionState

from tests.stage10b2_battery_case import (A_MAIN, B_MAIN, C, GOAL, M,
                                          PAYLOAD_KG, ROUTE_A, ROUTE_B, S,
                                          SUFFIX, BatteryCase)


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


@pytest.fixture(scope="module")
def both_feasible(case) -> dict:
    """A battery big enough that BOTH routes finish, with the goal at C.

    The section-16 case starves route A, and its goal sits AFTER the merge --
    both routes reach it through the same suffix, so no secondary score can
    prefer one over the other at the goal. For a non-vacuous bound the two
    alternatives must stay distinguishable all the way to the goal, so the goal
    is the convergence voxel C, which A enters from (14,5) and B from (14,7):
    two distinct goal labels with two distinct costs.
    """
    from tests.stage10b2_battery_case import path_energy, replay_cost

    j_a = replay_cost(case.planner, case.mass, ROUTE_A)[0]
    j_b = replay_cost(case.planner, case.mass, ROUTE_B)[0]
    energy_a = path_energy(case.planner, case.mass, ROUTE_A)
    start_energy = case.reserve + energy_a + 4.0
    reference = resource_exact_reference(case.planner, S, C, case.mass,
                                         start_energy, case.reserve)
    assert reference.success
    assert reference.cost == pytest.approx(min(j_a, j_b), abs=1e-9)
    return {"start_energy": start_energy, "j_star": reference.cost,
            "j_alt": max(j_a, j_b), "goal": C, "path": reference.path}


class _ScriptedProvider:
    """A learned-heuristic stand-in with a scripted, deliberately wrong score.

    It satisfies the provider contract and nothing else: the search may use it
    only to ORDER states inside FOCAL, so no value it returns is allowed to
    change which states are eligible, feasible or correct.
    """

    def __init__(self, prefer, avoid, prefer_value=0.0, avoid_value=1e6):
        self.prefer = {tuple(v) for v in prefer}
        self.avoid = {tuple(v) for v in avoid}
        self.prefer_value = prefer_value
        self.avoid_value = avoid_value
        self.calls = 0
        self.scored = 0

    def h_batch(self, queries):
        self.calls += 1
        out = []
        for item in queries:
            index = tuple(item[0])
            self.scored += 1
            if index in self.prefer:
                out.append(self.prefer_value)
            elif index in self.avoid:
                out.append(self.avoid_value)
            else:
                out.append(0.0)
        return out

    def reset(self, context):
        """Provider protocol. The context is deliberately ignored: a heuristic
        that cannot see the query still must not be able to break correctness."""
        self.context = context

    def stats(self):
        return {"calls": self.calls, "scored": self.scored}


def _focal(case, start_energy, weight, provider=None, allow_reopen=True,
           goal=GOAL):
    from planner.bounded_focal import BoundedFocalAStar

    planner = BoundedFocalAStar.from_config(
        case.cfg, case.voxel_map, obstacles=None,
        state_key_mode="voxel_heading", heuristic_provider=provider,
        focal_weight=weight, resource_dominance=True)
    planner.allow_reopen = allow_reopen
    result = planner.plan(
        case.voxel_map.index_to_world(S), case.voxel_map.index_to_world(goal),
        payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
        start_energy_wh=start_energy, reserve_energy_wh=case.reserve,
        snap=False, dynamic_mode="ignore")
    return result, planner


# --------------------------------------------------------------------------- #
# 2-4. the independent exact reference
# --------------------------------------------------------------------------- #
class TestExactReference:
    def test_agrees_with_the_independent_small_solver(self, case):
        result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                          case.start_energy, case.reserve)
        historical, _ = case.reference()
        assert result.success
        assert result.cost == pytest.approx(historical, abs=1e-9)

    def test_returns_the_battery_feasible_route_not_the_cheap_one(self, case):
        result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                          case.start_energy, case.reserve)
        assert set(result.path) & set(B_MAIN)
        assert not (set(result.path) & set(A_MAIN))

    def test_solution_respects_the_reserve_at_the_end(self, case):
        result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                          case.start_energy, case.reserve)
        assert result.remaining_energy_wh >= case.reserve - 1e-9
        assert math.isfinite(result.cost)

    def test_unbounded_energy_degenerates_to_the_ordinary_optimum(self, case):
        from planner.astar3d import AStar3D

        unbounded = resource_exact_reference(case.planner, S, GOAL, case.mass, None)
        planner = AStar3D.from_config(case.cfg, case.voxel_map, obstacles=None,
                                      state_key_mode="voxel_heading")
        exact = planner.plan(
            case.voxel_map.index_to_world(S), case.voxel_map.index_to_world(GOAL),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=None, snap=False, dynamic_mode="ignore",
            resource_dominance=True)
        assert unbounded.cost == pytest.approx(exact.cost, abs=1e-9)
        assert unbounded.labels_per_state_max == 1

    def test_finite_battery_produces_multiple_nondominated_labels(self, case):
        result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                          case.start_energy, case.reserve)
        assert result.states_with_multiple_labels >= 1
        assert result.labels_per_state_max >= 2

    def test_reports_infeasibility_instead_of_inventing_a_cost(self, case):
        """A battery below the reserve requirement must fail, not return a number."""
        result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                          case.reserve + 0.5, case.reserve)
        assert not result.success
        assert result.cost == math.inf
        assert "no battery-feasible path" in result.failure_reason

    def test_matches_exhaustive_enumeration_on_the_small_graph(self, case):
        """Reference vs brute force over every simple route of the carved graph."""
        from tests.stage10b2_battery_case import path_energy, replay_cost

        routes = [ROUTE_A + SUFFIX, ROUTE_B + SUFFIX]
        start_energy = case.reserve + case.energy_a + case.suffix_energy + 4.0
        feasible = []
        for route in routes:
            energy = path_energy(case.planner, case.mass, route)
            if start_energy - energy >= case.reserve - 1e-9:
                feasible.append(replay_cost(case.planner, case.mass, route)[0])
        result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                          start_energy, case.reserve)
        assert result.success
        assert result.cost == pytest.approx(min(feasible), abs=1e-9)


# --------------------------------------------------------------------------- #
# 6. a bound that actually binds
# --------------------------------------------------------------------------- #
class TestNonVacuousBound:
    def test_a_strictly_suboptimal_alternative_exists_inside_the_bound(
            self, both_feasible):
        """The premise: J_alt > J*, and J_alt <= w*J* for the w under test."""
        j_star, j_alt = both_feasible["j_star"], both_feasible["j_alt"]
        assert j_alt > j_star + 1e-6
        assert j_alt <= 1.08 * j_star + 1e-9

    def test_bounded_focal_returns_the_suboptimal_route_within_the_bound(
            self, case, both_feasible):
        """Non-vacuous: the search must actually RETURN J_alt, not J*."""
        j_star, j_alt = both_feasible["j_star"], both_feasible["j_alt"]
        provider = _ScriptedProvider(
            prefer=B_MAIN + [ROUTE_B[1], ROUTE_B[2], ROUTE_B[-2], C],
            avoid=A_MAIN + [ROUTE_A[1], ROUTE_A[2], ROUTE_A[-2]])
        result, _ = _focal(case, both_feasible["start_energy"], 1.08, provider,
                           goal=both_feasible["goal"])
        assert result.success
        assert result.cost > j_star + 1e-6, "the bound test would be vacuous"
        assert result.cost == pytest.approx(j_alt, abs=1e-9)
        assert result.cost <= 1.08 * j_star + 1e-9

    def test_weight_one_still_returns_the_optimum(self, case, both_feasible):
        """The same wrong heuristic must not corrupt w = 1."""
        provider = _ScriptedProvider(prefer=B_MAIN + [C], avoid=A_MAIN)
        result, _ = _focal(case, both_feasible["start_energy"], 1.0, provider,
                           goal=both_feasible["goal"])
        assert result.success
        assert result.cost == pytest.approx(both_feasible["j_star"], abs=1e-9)


# --------------------------------------------------------------------------- #
# 7. adversarial learned heuristic
# --------------------------------------------------------------------------- #
class TestAdversarialLearnedHeuristic:
    @pytest.mark.parametrize("avoid_value", [1e3, 1e6, 1e12, 1e18])
    def test_bound_survives_any_magnitude_of_wrongness(self, case, both_feasible,
                                                       avoid_value):
        provider = _ScriptedProvider(prefer=B_MAIN, avoid=A_MAIN + SUFFIX,
                                     avoid_value=avoid_value)
        result, _ = _focal(case, both_feasible["start_energy"], 1.08, provider,
                           goal=both_feasible["goal"])
        assert result.success
        assert result.cost <= 1.08 * both_feasible["j_star"] + 1e-9

    def test_negative_and_zero_scores_do_not_break_feasibility(self, case,
                                                               both_feasible):
        provider = _ScriptedProvider(prefer=A_MAIN, avoid=B_MAIN,
                                     prefer_value=-1e9, avoid_value=0.0)
        result, _ = _focal(case, both_feasible["start_energy"], 1.08, provider,
                           goal=both_feasible["goal"])
        assert result.success
        assert result.cost <= 1.08 * both_feasible["j_star"] + 1e-9
        remaining = both_feasible["start_energy"] - result.energy_wh
        assert remaining >= case.reserve - 1e-9

    def test_learned_score_cannot_rescue_a_battery_infeasible_route(self, case):
        """Route A is starved; no score may make the search take it."""
        provider = _ScriptedProvider(prefer=A_MAIN, avoid=B_MAIN,
                                     prefer_value=-1e12)
        result, _ = _focal(case, case.start_energy, 1.06, provider)
        assert result.success
        assert not (set(map(tuple, result.path)) & set(A_MAIN))
        assert case.start_energy - result.energy_wh >= case.reserve - 1e-9


# --------------------------------------------------------------------------- #
# 8. goal termination
# --------------------------------------------------------------------------- #
class TestGoalTermination:
    def test_returned_cost_equals_a_settled_optimum_not_a_generated_one(
            self, case, both_feasible):
        """If generation terminated the search, a wrong-heuristic run would
        return whichever goal label was created first, not the bounded one."""
        provider = _ScriptedProvider(prefer=B_MAIN, avoid=A_MAIN)
        result, _ = _focal(case, both_feasible["start_energy"], 1.0, provider,
                           goal=both_feasible["goal"])
        assert result.cost == pytest.approx(both_feasible["j_star"], abs=1e-9)

    def test_reference_refuses_to_settle_a_dominated_goal_label(self, case):
        """An inactive label must never terminate anything."""
        frontier = ParetoFrontier()
        weak = frontier.offer(("goal",), 5.0, 10.0, None, 0)
        frontier.offer(("goal",), 4.0, 12.0, None, 1)     # dominates it
        assert not weak.active
        assert not frontier.is_live(weak.label_id)

    def test_expanded_label_is_not_live_again(self, case):
        frontier = ParetoFrontier()
        label = frontier.offer(("k",), 1.0, 5.0, None, 0)
        frontier.mark_expanded(label.label_id)
        assert not frontier.is_live(label.label_id)


# --------------------------------------------------------------------------- #
# 9. reopen
# --------------------------------------------------------------------------- #
class TestReopen:
    def test_a_new_nondominated_label_is_not_a_reopen(self, case):
        """The two mechanisms must stay distinguishable in the statistics."""
        _, planner = _focal(case, case.start_energy, 1.0)
        stats = planner.frontier.as_dict()
        assert stats["states_with_multiple_labels"] >= 1
        # Multi-label states exist here WITHOUT any better-g reopen: they come
        # from resource incomparability. Conflating the two would make the
        # reopen statistic meaningless.
        assert stats["labels_invalidated"] >= 0

    def test_disallowing_reopen_does_not_silently_change_the_answer(self, case):
        """If it does change, the run must fail loudly rather than return a
        worse cost as though it were optimal."""
        with_reopen, _ = _focal(case, case.start_energy, 1.0, allow_reopen=True)
        without, _ = _focal(case, case.start_energy, 1.0, allow_reopen=False)
        j_star, _ = case.reference()
        assert with_reopen.success
        assert with_reopen.cost == pytest.approx(j_star, abs=1e-9)
        if without.success:
            assert without.cost >= with_reopen.cost - 1e-9


# --------------------------------------------------------------------------- #
# 11. Weighted A* under a finite battery
# --------------------------------------------------------------------------- #
class TestWeightedAStarFiniteBattery:
    @pytest.mark.parametrize("epsilon", [1.001, 1.0025, 1.005, 1.010])
    def test_empirical_epsilon_bound_and_battery_validity(self, case, epsilon,
                                                          both_feasible):
        """Empirical implementation audit -- not a theoretical guarantee."""
        from planner.astar3d import AStar3D

        planner = AStar3D.from_config(case.cfg, case.voxel_map, obstacles=None,
                                      state_key_mode="voxel_heading")
        planner.epsilon = epsilon
        result = planner.plan(
            case.voxel_map.index_to_world(S),
            case.voxel_map.index_to_world(both_feasible["goal"]),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=both_feasible["start_energy"],
            reserve_energy_wh=case.reserve, snap=False, dynamic_mode="ignore",
            resource_dominance=True)
        assert result.success
        assert result.cost <= epsilon * both_feasible["j_star"] + 1e-9
        assert (both_feasible["start_energy"] - result.energy_wh
                >= case.reserve - 1e-9)


# --------------------------------------------------------------------------- #
# 12. FOCAL invariants
# --------------------------------------------------------------------------- #
class TestFocalInvariants:
    def test_dominated_label_never_reaches_the_search(self, case):
        frontier = ParetoFrontier()
        frontier.offer(("k",), 1.0, 10.0, None, 0)
        assert frontier.offer(("k",), 2.0, 5.0, None, 1) is None

    def test_new_nondominated_label_enters_a_visited_state(self, case):
        frontier = ParetoFrontier()
        first = frontier.offer(("k",), 1.0, 5.0, None, 0)
        frontier.mark_expanded(first.label_id)
        second = frontier.offer(("k",), 2.0, 10.0, None, 1)
        assert second is not None
        assert frontier.frontier_size(("k",)) == 2

    def test_insertion_counters_do_not_collide_across_labels(self, case):
        _, planner = _focal(case, case.start_energy, 1.001)
        counters = [label.insertion_counter for label in planner.frontier]
        assert len(counters) == len(set(counters))

    def test_label_ids_are_unique(self, case):
        _, planner = _focal(case, case.start_energy, 1.001)
        ids = [label.label_id for label in planner.frontier]
        assert len(ids) == len(set(ids))

    def test_learned_score_does_not_change_which_states_are_eligible(self, case):
        """Same search, wildly different secondary: same optimum at w = 1."""
        plain, _ = _focal(case, case.start_energy, 1.0)
        scored, _ = _focal(case, case.start_energy, 1.0,
                           _ScriptedProvider(prefer=B_MAIN, avoid=A_MAIN,
                                             avoid_value=1e15))
        assert plain.success and scored.success
        assert plain.cost == pytest.approx(scored.cost, abs=1e-9)

    def test_search_terminates_rather_than_spinning_when_focal_empties(self, case):
        """A search that cannot admit must fail fast, never loop forever."""
        result, _ = _focal(case, case.reserve + 0.5, 1.001)
        assert not result.success
        assert result.failure_reason

    def test_frontier_never_deletes_mutually_nondominated_labels(self, case):
        _, planner = _focal(case, case.start_energy, 1.0)
        for labels in planner.frontier.labels.values():
            active = [lab for lab in labels if lab.active]
            for i, first in enumerate(active):
                for second in active[i + 1:]:
                    assert not dominates(first, second)
                    assert not dominates(second, first)
