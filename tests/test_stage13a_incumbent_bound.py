"""
tests/test_stage13a_incumbent_bound.py
--------------------------------------
Stage 13-A: exact incumbent branch-and-bound for the finite-battery search.

The claim under test is narrow and absolute: pruning every label with
`g + h_A1 >= J_inc - COST_TOL` returns the same optimum the unbounded search
returns. Not "close to", not "usually" -- the same, to within the project's
float-noise tolerance.

So these tests are mostly about the ways the bound could be WRONG rather than
slow: an incumbent seeded from an infeasible path, an inadmissible `h` smuggled
in through `epsilon` or a learned provider, an optimum that needs a label the
bound would like to discard, and the boundary where `J_inc` equals the optimum
exactly.

The section-16 counterexample runs first, because it is the one case in this
project where a search can be confidently, silently wrong.
"""

from __future__ import annotations

import json
import math

import pytest

from planner.incumbent_bound import (COST_TOL, FeasibleIncumbent,
                                     build_min_energy_incumbent,
                                     objective_cost_of_path)
from planner.path_planner import PathPlanner
from uav.uav_state import MissionState

from tests.stage10b2_battery_case import GOAL, PAYLOAD_KG, S, BatteryCase

J_STAR_SECTION16 = 11.973935370440023


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


def _search(case):
    return case.planner


def _transition(case):
    return case.planner.transition_model(case.mass, True)


def _plan(case, *, start_energy, incumbent=None, epsilon=1.0, provider=None):
    """One finite-battery resource search over the section-16 map."""
    search = case.planner
    saved_eps, saved_provider = search.epsilon, search.heuristic_provider
    search.epsilon = epsilon
    search.heuristic_provider = provider
    try:
        return search.plan(
            case.voxel_map.index_to_world(S),
            case.voxel_map.index_to_world(GOAL),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=start_energy, reserve_energy_wh=case.reserve,
            resource_dominance=True, incumbent=incumbent, snap=False,
            dynamic_mode="ignore")
    finally:
        search.epsilon, search.heuristic_provider = saved_eps, saved_provider


def _incumbent(case, start_energy):
    return build_min_energy_incumbent(
        case.planner, _transition(case), S, GOAL,
        start_energy_wh=start_energy, reserve_energy_wh=case.reserve,
        dynamic_mode="ignore")


# --------------------------------------------------------------------------- #
# A -- the section-16 counterexample still recovers J*
# --------------------------------------------------------------------------- #
def test_A_section16_still_recovers_the_exact_optimum(case) -> None:
    """The one case where a search can be silently wrong. It must not be."""
    incumbent, info = _incumbent(case, case.start_energy)
    assert incumbent is not None, info["reason"]

    bounded = _plan(case, start_energy=case.start_energy, incumbent=incumbent)
    assert bounded.success
    assert bounded.cost == pytest.approx(J_STAR_SECTION16, abs=1e-9)

    # and identical to the same search without the bound
    plain = _plan(case, start_energy=case.start_energy)
    assert plain.success
    assert bounded.cost == pytest.approx(plain.cost, abs=COST_TOL)
    assert list(bounded.path) == list(plain.path)


# --------------------------------------------------------------------------- #
# B / C -- is the seed already optimal, or does the search have to improve it?
# --------------------------------------------------------------------------- #
def test_B_and_C_the_seed_is_recorded_as_seed_or_improvement(case) -> None:
    """Whichever it is, the record must say so rather than imply the other.

    `P_E` minimises ENERGY and the objective also prices time, risk and turning,
    so the seed is optimal only by coincidence. The point of the assertion is
    that `initial_incumbent_cost` and `final_cost` are both reported and agree
    with the unbounded optimum.
    """
    incumbent, info = _incumbent(case, case.start_energy)
    assert incumbent is not None, info["reason"]
    plain = _plan(case, start_energy=case.start_energy)

    bounded = _plan(case, start_energy=case.start_energy, incumbent=incumbent)
    stats = case.planner._bound_stats
    assert stats["bound_active"] is True
    assert stats["optimality_proved"] is True
    assert stats["initial_incumbent_cost"] == pytest.approx(incumbent.cost)
    assert stats["final_cost"] == pytest.approx(plain.cost, abs=1e-9)

    # The seed can never be cheaper than the true optimum.
    assert incumbent.cost >= plain.cost - 1e-9
    if incumbent.cost > plain.cost + 1e-9:
        # objective-suboptimal seed: the search MUST have improved on it
        assert stats["returned"] == "search"
        assert stats["incumbent_improved"] is True
    else:
        assert bounded.cost == pytest.approx(incumbent.cost, abs=1e-9)


def test_C_an_objective_suboptimal_incumbent_is_improved_upon(case) -> None:
    """Hand the search a deliberately bad but FEASIBLE incumbent.

    Constructed from the real minimum-energy path with its cost inflated, which
    keeps (P1) true -- the path is still feasible -- while making (P2)'s J_inc
    loose. The optimum must come back unchanged.
    """
    real, info = _incumbent(case, case.start_energy)
    assert real is not None, info["reason"]
    plain = _plan(case, start_energy=case.start_energy)

    loose = FeasibleIncumbent(
        cost=real.cost + 5.0, path=real.path, energy_wh=real.energy_wh,
        min_slack_wh=real.min_slack_wh, source="inflated-for-test")
    bounded = _plan(case, start_energy=case.start_energy, incumbent=loose)
    assert bounded.success
    assert bounded.cost == pytest.approx(plain.cost, abs=1e-9)
    assert case.planner._bound_stats["incumbent_improved"] is True


# --------------------------------------------------------------------------- #
# D -- an infeasible P_E must not seed anything
# --------------------------------------------------------------------------- #
def test_D_an_infeasible_minimum_energy_path_yields_no_incumbent(case) -> None:
    """Below `E_min` nothing is feasible, so (P1) fails and there is no bound.

    This is the assumption the whole proposition rests on. Seeding from an
    infeasible path would let the search discard a genuinely optimal label with
    nothing in hand to replace it.
    """
    starved = case.reserve + 0.5 * case.energy_a
    incumbent, info = _incumbent(case, starved)
    assert incumbent is None
    assert "INFEASIBLE" in info["reason"] or "no minimum-energy path" in info["reason"]
    assert info["incumbent"] is None
    # and the replay says WHERE it broke, not merely that it did
    if "replay" in info:
        assert info["replay"]["feasible"] is False
        assert info["replay"]["first_violation_at"] is not None


def test_D_the_search_is_untouched_when_there_is_no_incumbent(case) -> None:
    starved = case.reserve + 0.5 * case.energy_a
    incumbent, _ = _incumbent(case, starved)
    assert incumbent is None
    result = _plan(case, start_energy=starved, incumbent=incumbent)
    assert case.planner._bound_stats["bound_active"] is False
    # Whatever it returns, it is what the unbounded search returns.
    plain = _plan(case, start_energy=starved)
    assert result.success == plain.success
    assert result.expanded_nodes == plain.expanded_nodes


# --------------------------------------------------------------------------- #
# E -- multiple improvements, and the counter is honest
# --------------------------------------------------------------------------- #
def test_E_incumbent_improvements_are_counted(case) -> None:
    real, _ = _incumbent(case, case.start_energy)
    plain = _plan(case, start_energy=case.start_energy)
    for inflation in (0.5, 2.0, 25.0):
        loose = FeasibleIncumbent(
            cost=real.cost + inflation, path=real.path,
            energy_wh=real.energy_wh, min_slack_wh=real.min_slack_wh,
            source="inflated-for-test")
        bounded = _plan(case, start_energy=case.start_energy, incumbent=loose)
        stats = case.planner._bound_stats
        assert bounded.cost == pytest.approx(plain.cost, abs=1e-9), inflation
        assert stats["incumbent_improvements"] >= 1, inflation


# --------------------------------------------------------------------------- #
# F -- the tolerance boundary
# --------------------------------------------------------------------------- #
def test_F_an_incumbent_exactly_at_the_optimum_returns_the_optimum(case) -> None:
    """J_inc == J*: every optimal label is pruned and the incumbent IS the answer.

    This is the branch that would silently return NO PATH if the search reported
    an empty OPEN as failure instead of returning what it already held.
    """
    plain = _plan(case, start_energy=case.start_energy)
    real, _ = _incumbent(case, case.start_energy)
    tight = FeasibleIncumbent(
        cost=plain.cost, path=real.path, energy_wh=real.energy_wh,
        min_slack_wh=real.min_slack_wh, source="exact-for-test")
    bounded = _plan(case, start_energy=case.start_energy, incumbent=tight)
    assert bounded.success, "an exhausted OPEN must return the incumbent"
    assert bounded.cost == pytest.approx(plain.cost, abs=1e-9)
    stats = case.planner._bound_stats
    assert stats["optimality_proved"] is True
    assert stats["bound_pruned"] > 0


def test_F_a_hair_below_the_optimum_still_returns_a_correct_cost(case) -> None:
    """J_inc just under J* is NOT a feasible incumbent in the proposition's sense.

    It cannot arise from `build_min_energy_incumbent`, which only ever reports
    the replayed cost of a real path. Constructed here to pin the failure MODE:
    the bound prunes everything and the returned cost is the stated J_inc, which
    is why (P2) insists J_inc be the true cost of the incumbent path and not an
    estimate of it.
    """
    plain = _plan(case, start_energy=case.start_energy)
    real, _ = _incumbent(case, case.start_energy)
    understated = FeasibleIncumbent(
        cost=plain.cost - 1e-6, path=real.path, energy_wh=real.energy_wh,
        min_slack_wh=real.min_slack_wh, source="understated-for-test")
    bounded = _plan(case, start_energy=case.start_energy,
                    incumbent=understated)
    assert bounded.success
    # It returns the incumbent PATH, whose real cost is the honest quantity.
    assert bounded.cost == pytest.approx(
        objective_cost_of_path(_transition(case), real.path), abs=1e-9)


# --------------------------------------------------------------------------- #
# G -- the adversarial Pareto case: a higher-g, higher-energy label is needed
# --------------------------------------------------------------------------- #
def test_G_a_higher_g_higher_energy_label_survives_the_bound(case) -> None:
    """Section 16 IS this case, and the bound must not undo it.

    At the shared structural key the cheap-but-empty label cannot finish and the
    dear-but-full one can. Resource dominance keeps both; the objective bound
    must not then discard the survivor, because its `g` is higher.
    """
    incumbent, _ = _incumbent(case, case.start_energy)
    bounded = _plan(case, start_energy=case.start_energy, incumbent=incumbent)
    assert bounded.success
    assert bounded.cost == pytest.approx(J_STAR_SECTION16, abs=1e-9)
    # The scalar policy returns NO PATH here; the bounded resource search must
    # not reproduce that failure.
    assert len(bounded.path) > 2


# --------------------------------------------------------------------------- #
# admissibility guards -- the two ways h stops being a lower bound
# --------------------------------------------------------------------------- #
def test_a_weighted_epsilon_is_refused_not_silently_accepted(case) -> None:
    incumbent, _ = _incumbent(case, case.start_energy)
    with pytest.raises(PermissionError, match="epsilon"):
        _plan(case, start_energy=case.start_energy, incumbent=incumbent,
              epsilon=1.01)


def test_a_learned_provider_is_refused(case) -> None:
    class _Provider:
        def reset(self, *_a, **_k) -> None: ...
        def h_batch(self, items): return [0.0] * len(items)

    incumbent, _ = _incumbent(case, case.start_energy)
    with pytest.raises(PermissionError, match="admissible"):
        _plan(case, start_energy=case.start_energy, incumbent=incumbent,
              provider=_Provider())


# --------------------------------------------------------------------------- #
# the default must change nothing
# --------------------------------------------------------------------------- #
def test_the_default_is_off_and_bit_identical(case) -> None:
    """`incumbent=None` must leave the search exactly as Stage 12-D measured it."""
    a = _plan(case, start_energy=case.start_energy)
    b = _plan(case, start_energy=case.start_energy, incumbent=None)
    assert a.success == b.success
    assert a.cost == b.cost
    assert a.expanded_nodes == b.expanded_nodes
    assert a.generated_nodes == b.generated_nodes
    assert list(a.path) == list(b.path)
    assert case.planner._bound_stats == {"bound_active": False}


def test_one_minimum_energy_implementation() -> None:
    """The Stage 12-C numbers must stay attributable to the code that made them."""
    from evaluation.stage12c_fallback_audit import minimum_energy_path as a
    from planner.min_energy import minimum_energy_path as b

    assert a is b


def test_objective_cost_matches_the_search_on_a_real_path(case) -> None:
    """`objective_cost_of_path` is the search's own charging, not a second one."""
    plain = _plan(case, start_energy=case.start_energy)
    assert plain.success
    replayed = objective_cost_of_path(_transition(case), plain.path)
    assert replayed == pytest.approx(plain.cost, abs=1e-9)


# --------------------------------------------------------------------------- #
# the flag must stay opt-in all the way down
# --------------------------------------------------------------------------- #
def test_plan_leg_forwards_the_incumbent_and_defaults_to_none() -> None:
    """`PathPlanner.plan_leg` is where the closed loop enters the search.

    Stage 11-C found `resource_dominance` and the A1 anchor silently NOT
    forwarded here, so the closed loop ran a different planner than the one
    being reported. The same mistake with an objective bound would be worse: it
    would be a silent loss of pruning rather than a silent change of policy, and
    nothing would look wrong.
    """
    import inspect

    from planner.path_planner import PathPlanner

    parameter = inspect.signature(PathPlanner.plan_leg).parameters["incumbent"]
    assert parameter.default is None

    source = inspect.getsource(PathPlanner.plan_leg)
    assert "incumbent=incumbent" in source, (
        "plan_leg accepts an incumbent but does not pass it to the search")


def test_the_proposition_is_written_down_where_the_code_is() -> None:
    """A pruning rule whose proof lives only in a commit message rots."""
    import planner.incumbent_bound as module

    doc = module.__doc__ or ""
    assert "PROPOSITION 2" in doc
    assert "admissible" in doc
    # the tolerance must be stated, not implied
    assert "COST_TOL" in doc and "one-sided" in doc
