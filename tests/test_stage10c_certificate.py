"""
tests/test_stage10c_certificate.py
----------------------------------
Stage 10-C0: the certificate must hold however wrong the learned heuristic is.

The whole point of the Stage 10-C design is that quality stops depending on the
learned heuristic. `h_theta` picks what to expand next; the analytic anchor
supplies `L_min`; the return condition compares the incumbent against `L_min`.
So an adversarial `h_theta` may make the search slow, or make the first
incumbent terrible, and still cannot cause an uncertified answer to be returned.

These run on the finite-battery enumerable graph from Stage 10-B2.1, whose exact
`J*` comes from the independent resource-aware reference.
"""

from __future__ import annotations

import math

import pytest

from evaluation.resource_exact_reference import resource_exact_reference
from evaluation.stage10c_certified import certified_anytime_search

from tests.stage10b2_battery_case import (A_MAIN, B_MAIN, C, GOAL, ROUTE_A, S,
                                          BatteryCase)

DELTAS = (0.0, 0.001, 0.005, 0.01)


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


@pytest.fixture(scope="module")
def both_feasible(case) -> dict:
    """Battery large enough that both routes finish, goal at the convergence C.

    Same construction the Stage 10-B2.1 bound tests use: after the merge both
    routes share a suffix, so a secondary score cannot distinguish them at the
    goal. At C they arrive from different voxels and remain distinguishable.
    """
    from tests.stage10b2_battery_case import path_energy, replay_cost

    start_energy = case.reserve + path_energy(case.planner, case.mass, ROUTE_A) + 4.0
    reference = resource_exact_reference(case.planner, S, C, case.mass,
                                         start_energy, case.reserve)
    assert reference.success
    return {"start_energy": start_energy, "j_star": reference.cost,
            "j_alt": max(replay_cost(case.planner, case.mass, ROUTE_A)[0],
                         replay_cost(case.planner, case.mass, C and ROUTE_A)[0]),
            "goal": C}


class _Adversarial:
    """A deliberately terrible expansion priority.

    It steers hard towards whichever corridor is NOT on the optimal route and
    returns values orders of magnitude away from any real cost-to-go. It may
    only make the search slow.
    """

    def __init__(self, prefer, avoid, prefer_value=-1e9, avoid_value=1e9):
        self.prefer = {tuple(v) for v in prefer}
        self.avoid = {tuple(v) for v in avoid}
        self.prefer_value = prefer_value
        self.avoid_value = avoid_value
        self.calls = 0

    def reset(self, context):
        self.context = context

    def h_batch(self, queries):
        self.calls += 1
        out = []
        for item in queries:
            index = tuple(item[0])
            out.append(self.prefer_value if index in self.prefer
                       else (self.avoid_value if index in self.avoid else 0.0))
        return out


def _search(case, goal, start_energy, delta, provider=None, cap=400_000):
    return certified_anytime_search(
        case.planner, S, goal, case.mass, start_energy, case.reserve,
        delta=delta, provider=provider, max_expansions=cap)


# --------------------------------------------------------------------------- #
# the certificate itself
# --------------------------------------------------------------------------- #
class TestCertificateHolds:
    @pytest.mark.parametrize("delta", DELTAS)
    def test_returned_cost_is_within_the_certified_factor(self, case, delta):
        exact = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                         case.start_energy, case.reserve)
        result = _search(case, GOAL, case.start_energy, delta)
        assert result.certified
        assert result.cost <= (1.0 + delta) * exact.cost + 1e-9

    def test_delta_zero_is_exact(self, case):
        exact = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                         case.start_energy, case.reserve)
        result = _search(case, GOAL, case.start_energy, 0.0)
        assert result.certified
        assert result.cost == pytest.approx(exact.cost, abs=1e-9)

    @pytest.mark.parametrize("delta", DELTAS)
    def test_certificate_survives_an_adversarial_priority(self, case, delta):
        """The load-bearing test: quality must not depend on h_theta."""
        exact = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                         case.start_energy, case.reserve)
        provider = _Adversarial(prefer=A_MAIN, avoid=B_MAIN)
        result = _search(case, GOAL, case.start_energy, delta, provider)
        assert result.certified
        assert result.cost <= (1.0 + delta) * exact.cost + 1e-9
        assert provider.calls > 0, "the adversarial priority was never consulted"

    @pytest.mark.parametrize("magnitude", [1e3, 1e9, 1e18])
    def test_delta_zero_stays_exact_at_any_wrongness(self, case, magnitude):
        exact = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                         case.start_energy, case.reserve)
        provider = _Adversarial(prefer=A_MAIN, avoid=B_MAIN,
                                prefer_value=-magnitude, avoid_value=magnitude)
        result = _search(case, GOAL, case.start_energy, 0.0, provider)
        assert result.cost == pytest.approx(exact.cost, abs=1e-9)

    def test_certified_path_respects_the_battery(self, case):
        result = _search(case, GOAL, case.start_energy, 0.0)
        assert result.certified
        assert (case.start_energy - result.energy_wh
                >= case.reserve - 1e-9)
        assert result.remaining_energy_wh >= case.reserve - 1e-9


# --------------------------------------------------------------------------- #
# the certificate must be able to REFUSE
# --------------------------------------------------------------------------- #
class TestCertificateRefuses:
    def test_a_premature_incumbent_is_not_returned(self, case, both_feasible):
        """Returning the first incumbent would violate the bound; it is withheld.

        The adversarial priority drives the search down the costlier corridor,
        so the first incumbent found is route B at 10.2036 while the optimum is
        route A at 9.5357 -- a ratio of 1.0700. At delta = 0 the certificate must
        refuse that incumbent and keep searching until the optimum is proved.
        """
        goal, start_energy = both_feasible["goal"], both_feasible["start_energy"]
        j_star = both_feasible["j_star"]
        provider = _Adversarial(prefer=B_MAIN, avoid=A_MAIN)
        result = _search(case, goal, start_energy, 0.0, provider)
        assert result.certified
        assert result.first_incumbent_cost > j_star + 1e-6, (
            "the adversarial priority did not produce a premature incumbent, so "
            "this test would not be exercising the refusal path")
        assert result.cost == pytest.approx(j_star, abs=1e-9)
        assert result.expansions_to_certificate >= result.expansions_to_first_incumbent

    def test_an_exhausted_budget_returns_no_certificate(self, case):
        """Without a certificate there is no answer -- not an uncertified one."""
        result = _search(case, GOAL, case.start_energy, 0.0, cap=1)
        assert not result.certified
        assert result.cost == math.inf
        assert result.path == ()
        assert result.failure_reason

    def test_infeasible_battery_reports_failure(self, case):
        result = _search(case, GOAL, case.reserve + 0.5, 0.0)
        assert not result.certified
        assert "no battery-feasible path" in result.failure_reason


# --------------------------------------------------------------------------- #
# the bound itself
# --------------------------------------------------------------------------- #
class TestLowerBound:
    def test_the_true_invariant_is_min_of_incumbent_and_bound(self, case):
        """`J* >= min(J_inc, L_min)` -- NOT `L_min <= J*` unconditionally.

        Once an incumbent equal to the optimum has been found and every cheaper
        label expanded, the labels still on OPEN legitimately have an anchor `f`
        ABOVE `J*`; that rise is precisely what closes the certificate. An
        earlier version of this test asserted the unconditional form and failed
        with `L_min = 12.1473` against `J* = 11.9739` -- the test was wrong, not
        the bound.
        """
        exact = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                         case.start_energy, case.reserve)
        for delta in DELTAS:
            result = _search(case, GOAL, case.start_energy, delta)
            assert min(result.cost, result.lower_bound) <= exact.cost + 1e-9

    def test_bound_is_below_the_optimum_when_the_incumbent_is_not(
            self, case, both_feasible):
        """When the incumbent is premature, `L_min` must still be under `J*`.

        This is the only situation where the bound has work to do. Under an
        A*-style priority the first incumbent is already optimal and OPEN has
        legitimately risen above `J*` by then, so the honest place to check the
        bound is a run whose first incumbent is wrong: some label on the true
        optimal route is still open, and `h_analytic` is admissible, so its
        anchor `f` cannot exceed `J*`.
        """
        goal, start_energy = both_feasible["goal"], both_feasible["start_energy"]
        j_star = both_feasible["j_star"]
        provider = _Adversarial(prefer=B_MAIN, avoid=A_MAIN)
        result = _search(case, goal, start_energy, 0.0, provider)
        assert result.trace, "no trace point was recorded"
        _, _, first_cost, first_bound = result.trace[0]
        assert first_cost > j_star + 1e-6, "the incumbent was not premature"
        assert first_bound <= j_star + 1e-9

    def test_ratio_at_return_respects_delta(self, case):
        for delta in DELTAS:
            result = _search(case, GOAL, case.start_energy, delta)
            assert result.certified
            assert result.ratio <= 1.0 + delta + 1e-9

    def test_larger_delta_never_costs_more_expansions(self, case):
        """A looser certificate must not be harder to obtain."""
        costs = [_search(case, GOAL, case.start_energy, d).expansions_to_certificate
                 for d in DELTAS]
        assert costs == sorted(costs, reverse=True) or len(set(costs)) == 1
