"""
tests/test_stage10b2_resource_dominance.py
------------------------------------------
Stage 10-B2.1: battery-resource Pareto dominance in Bounded-Focal BP-LHA*.

The load-bearing test here is `TestSection16BatteryBindingEndToEnd`. Everything
else checks a piece of the mechanism; that class checks that the mechanism is
NECESSARY -- on a scenario where the pre-B2.1 scalar `best_g` policy provably
throws away the only label that can finish.
"""

from __future__ import annotations

import math

import pytest

from planner.resource_labels import (COST_TOL, ENERGY_TOL,
                                     RESOURCE_SAFE_DYNAMIC_MODES, ParetoFrontier,
                                     ResourceLabel, assert_resource_scope,
                                     dominates)

from tests.stage10b2_battery_case import (A_DEFICIT_WH, A_MAIN, B_MAIN, C, CARVED,
                                          GOAL, M, ROUTE_A, ROUTE_B, S, SUFFIX,
                                          BatteryCase, actual_edges)


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


# --------------------------------------------------------------------------- #
# 1-4. the dominance relation itself
# --------------------------------------------------------------------------- #
class TestDominanceRelation:
    def test_cheaper_and_fuller_dominates(self):
        assert dominates((1.0, 10.0), (2.0, 5.0))

    def test_cheaper_but_emptier_does_not_dominate(self):
        """The exact case the audit found: neither label may delete the other."""
        assert not dominates((1.0, 5.0), (2.0, 10.0))
        assert not dominates((2.0, 10.0), (1.0, 5.0))

    def test_costlier_and_fuller_does_not_dominate(self):
        assert not dominates((2.0, 10.0), (1.0, 9.0))

    def test_exact_tie_does_not_dominate(self):
        """Ties are handled by `offer`'s weak test, not by `dominates`."""
        assert not dominates((1.0, 5.0), (1.0, 5.0))

    def test_strictness_needs_more_than_tolerance(self):
        assert not dominates((1.0, 5.0), (1.0 + COST_TOL / 2, 5.0))
        assert not dominates((1.0, 5.0 + ENERGY_TOL / 2), (1.0, 5.0))


# --------------------------------------------------------------------------- #
# 5-7. the frontier container
# --------------------------------------------------------------------------- #
class TestParetoFrontier:
    def test_keeps_both_incomparable_labels(self):
        frontier = ParetoFrontier()
        assert frontier.offer(("k",), 1.0, 5.0, None, 0) is not None
        assert frontier.offer(("k",), 2.0, 10.0, None, 1) is not None
        assert frontier.frontier_size(("k",)) == 2

    def test_dominated_offer_is_rejected(self):
        frontier = ParetoFrontier()
        frontier.offer(("k",), 1.0, 10.0, None, 0)
        assert frontier.offer(("k",), 2.0, 5.0, None, 1) is None
        assert frontier.stats.labels_rejected == 1

    def test_dominating_offer_invalidates_the_old_label(self):
        frontier = ParetoFrontier()
        weak = frontier.offer(("k",), 2.0, 5.0, None, 0)
        frontier.offer(("k",), 1.0, 10.0, None, 1)
        assert not weak.active
        assert frontier.frontier_size(("k",)) == 1

    def test_infinite_energy_degenerates_to_best_g(self):
        """With no battery, the frontier must reproduce the scalar policy."""
        frontier = ParetoFrontier()
        frontier.offer(("k",), 1.0, math.inf, None, 0)
        assert frontier.offer(("k",), 2.0, math.inf, None, 1) is None
        assert frontier.offer(("k",), 1.0, math.inf, None, 2) is None
        assert frontier.offer(("k",), 0.5, math.inf, None, 3) is not None
        assert frontier.frontier_size(("k",)) == 1


# --------------------------------------------------------------------------- #
# 8. scope: the proof does not cover time-indexed dynamics
# --------------------------------------------------------------------------- #
class TestScope:
    @pytest.mark.parametrize("mode", RESOURCE_SAFE_DYNAMIC_MODES)
    def test_static_modes_are_allowed(self, mode):
        assert_resource_scope(mode)

    def test_time_indexed_is_refused(self):
        with pytest.raises(PermissionError, match="time_indexed"):
            assert_resource_scope("time_indexed")


# --------------------------------------------------------------------------- #
# 9-12. topology audit -- geometry before physics
# --------------------------------------------------------------------------- #
class TestTopology:
    def test_every_carved_voxel_is_flyable(self, case):
        free, _, _ = actual_edges(case.planner)
        assert len(free) == len(CARVED)

    def test_no_edge_between_the_two_branch_bodies(self, case):
        """26-connectivity must not splice the branches -- attempt 1's defect."""
        _, edges, _ = actual_edges(case.planner)
        a_body, b_body = set(A_MAIN), set(B_MAIN)
        cross = [(u, v) for (u, v) in edges
                 if (u in a_body and v in b_body) or (u in b_body and v in a_body)]
        assert cross == []

    def test_all_intended_edges_exist_and_are_axis_aligned(self, case):
        _, edges, _ = actual_edges(case.planner)
        chains = (ROUTE_A, ROUTE_B, [C, M], SUFFIX)
        for chain in chains:
            for here, there in zip(chain, chain[1:]):
                assert (here, there) in edges, f"missing intended edge {here}->{there}"
                assert sum(abs(there[i] - here[i]) for i in range(3)) == 1

    def test_fork_and_convergence_are_the_only_contacts(self, case):
        _, edges, _ = actual_edges(case.planner)
        outgoing = {}
        for here, there in edges:
            outgoing.setdefault(here, set()).add(there)
        assert outgoing[S] == {ROUTE_A[1], ROUTE_B[1]}
        assert outgoing[C] == {ROUTE_A[-2], ROUTE_B[-2], M}


# --------------------------------------------------------------------------- #
# 13-16. the merge relationship
# --------------------------------------------------------------------------- #
class TestMergeRelationship:
    def test_both_prefixes_reach_m_with_the_same_incoming_heading(self, case):
        assert case.heading_a == case.heading_b == (1, 0, 0)

    def test_same_structural_key_at_m(self, case):
        """One `ResourceStructuralKey`, and it carries no energy coordinate."""
        from planner.bounded_focal import structural_key_of

        _, planner = case.search(resource_dominance=True)
        key = case.merge_key()
        assert key in planner.frontier.labels
        assert len(key) == 5     # x, y, z, phase, heading -- no energy bin

    def test_route_a_is_cheaper_but_emptier(self, case):
        assert case.g_a < case.g_b
        assert case.energy_a > case.energy_b
        assert case.g_b - case.g_a >= 0.10
        assert case.energy_a - case.energy_b >= 0.50

    def test_the_two_labels_are_mutually_non_dominated(self, case):
        a = (case.g_a, case.remaining_a)
        b = (case.g_b, case.remaining_b)
        assert not dominates(a, b)
        assert not dominates(b, a)

    def test_the_orthogonal_mechanisms_are_the_ones_claimed(self, case):
        """Wind alone sets the energy order; risk alone sets the cost order."""
        a, b = case.decomposition["A"], case.decomposition["B"]
        assert a["energy"] > b["energy"]            # headwind against tailwind
        assert b["risk"] > a["risk"]                # risk corridor on B only
        assert a["risk"] == pytest.approx(0.0)
        assert a["time"] == pytest.approx(b["time"])   # equal-length branches
        assert a["turn"] == pytest.approx(b["turn"])   # equal turn counts


# --------------------------------------------------------------------------- #
# 17-18. the battery is genuinely binding, and not at a knife edge
# --------------------------------------------------------------------------- #
class TestBatteryThreshold:
    def test_route_a_reaches_m_legally_then_cannot_finish(self, case):
        usable = case.remaining_a - case.reserve
        assert usable > 0.0, "A must not be rejected before the merge"
        assert usable < case.suffix_energy
        deficit = case.suffix_energy - usable
        assert deficit == pytest.approx(A_DEFICIT_WH, abs=1e-9)
        assert deficit >= 0.2

    def test_route_b_finishes_with_a_real_margin(self, case):
        surplus = (case.remaining_b - case.reserve) - case.suffix_energy
        assert surplus >= 0.5


# --------------------------------------------------------------------------- #
# 19-24. section 16 proper: dominance is NECESSARY, not merely harmless
# --------------------------------------------------------------------------- #
class TestSection16BatteryBindingEndToEnd:
    def test_scalar_best_g_swallows_the_only_viable_label(self, case):
        """The defect, reproduced: B is discarded for costing more."""
        _, planner = case.search(resource_dominance=False)
        labels = planner.frontier.labels.get(case.merge_key(), [])
        assert len(labels) == 1
        kept = labels[0]
        assert kept.g_cost == pytest.approx(case.g_a, abs=1e-6)
        assert kept.remaining_energy == math.inf
        assert not any(lab.g_cost == pytest.approx(case.g_b, abs=1e-6)
                       for lab in labels)

    def test_scalar_best_g_fails_end_to_end_for_the_right_reason(self, case):
        result, _ = case.search(resource_dominance=False)
        assert not result.success
        # It must die on the battery, not on geometry or the expansion budget.
        assert "battery" in result.failure_reason
        assert "reserve" in result.failure_reason

    def test_dominance_keeps_both_labels_at_the_merge(self, case):
        _, planner = case.search(resource_dominance=True)
        key = case.merge_key()
        assert planner.frontier.frontier_size(key) >= 2
        costs = sorted(lab.g_cost for lab in planner.frontier.active_labels(key))
        assert costs[0] == pytest.approx(case.g_a, abs=1e-6)
        assert costs[1] == pytest.approx(case.g_b, abs=1e-6)

    def test_dominance_solves_the_scenario_through_route_b(self, case):
        result, _ = case.search(resource_dominance=True)
        assert result.success
        voxels = {tuple(v) for v in result.path}
        assert voxels & set(B_MAIN), "the solution must use the B corridor"
        assert not (voxels & set(A_MAIN))

    def test_solution_respects_the_reserve(self, case):
        result, _ = case.search(resource_dominance=True)
        assert case.start_energy - result.energy_wh >= case.reserve - 1e-9

    def test_matches_an_independent_resource_aware_optimum(self, case):
        """w = 1 must be EXACT against a separately implemented solver."""
        reference = case.reference()
        assert reference is not None, "the exhaustive solver found no feasible route"
        j_star, path = reference
        assert set(path) & set(B_MAIN)
        result, _ = case.search(resource_dominance=True, focal_weight=1.0)
        assert result.success
        assert result.cost == pytest.approx(j_star, abs=1e-9)

    @pytest.mark.parametrize("weight", [1.001, 1.005, 1.010])
    def test_bounded_suboptimality_holds_under_a_finite_battery(self, case, weight):
        j_star, _ = case.reference()
        result, _ = case.search(resource_dominance=True, focal_weight=weight)
        assert result.success
        assert result.cost <= weight * j_star + 1e-9
