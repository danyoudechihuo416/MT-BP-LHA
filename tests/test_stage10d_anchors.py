"""
tests/test_stage10d_anchors.py
------------------------------
Stage 10-D0: every anchor tier must be a genuine lower bound.

An anchor that overestimates anywhere destroys the certificate outright -- it
would licence returning a solution that is not within `(1+delta)` of the
optimum. So these tests demand ZERO overestimates against the independent
resource-aware exact reference, not a small mean error.

The wind and turn cases are checked explicitly: those are the two terms A1
relaxes or A0 ignores, and they are where a plausible-looking bound goes wrong.
"""

from __future__ import annotations

import math

import pytest

from evaluation.resource_exact_reference import resource_exact_reference
from evaluation.stage10d_anchors import build_a0, build_a1, build_a2

from tests.stage10b2_battery_case import (A_MAIN, B_MAIN, C, CARVED, GOAL, S,
                                          BatteryCase)

TOL = 1e-9


class _Build:
    """The minimal `ScenarioBuild` surface the anchor builders need."""

    def __init__(self, case: BatteryCase, goal):
        self.planner = case.planner
        self.scenario = case.scenario
        self.mass = case.mass
        self.carrying = True
        self.payload_kg = 2.0
        self.start_index = S
        self.goal_index = tuple(goal)
        self.reserve_wh = case.reserve
        self.battery_capacity_wh = 520.0


@pytest.fixture(scope="module")
def case() -> BatteryCase:
    return BatteryCase()


@pytest.fixture(scope="module")
def anchors(case) -> dict:
    build = _Build(case, GOAL)
    return {"A0": build_a0(build, GOAL),
            "A1": build_a1(build, GOAL),
            "A2": build_a2(build, GOAL)}


@pytest.fixture(scope="module")
def optimum(case) -> float:
    result = resource_exact_reference(case.planner, S, GOAL, case.mass,
                                      case.start_energy, case.reserve)
    assert result.success
    return result.cost


# --------------------------------------------------------------------------- #
# admissibility at the query state
# --------------------------------------------------------------------------- #
class TestAdmissibleAtStart:
    @pytest.mark.parametrize("tier", ["A0", "A1", "A2"])
    def test_anchor_does_not_exceed_the_battery_optimum(self, anchors, optimum,
                                                        tier):
        assert anchors[tier].lookup(S) <= optimum + TOL

    def test_tiers_are_ordered_a0_le_a1_le_a2(self, anchors):
        """Each tier relaxes strictly less than the one before it."""
        a0, a1, a2 = (anchors[t].lookup(S) for t in ("A0", "A1", "A2"))
        assert a0 <= a1 + TOL
        assert a1 <= a2 + TOL

    def test_a2_is_strictly_tighter_than_a0_here(self, anchors):
        """If they matched, this whole study would have nothing to measure."""
        assert anchors["A2"].lookup(S) > anchors["A0"].lookup(S) + 1e-6


# --------------------------------------------------------------------------- #
# admissibility everywhere reachable
# --------------------------------------------------------------------------- #
class TestAdmissibleEverywhere:
    @pytest.mark.parametrize("tier", ["A0", "A1", "A2"])
    def test_zero_overestimates_over_every_carved_voxel(self, case, anchors, tier):
        """Each anchor at `v` must not exceed the true battery optimum from `v`.

        The optimum from `v` is recomputed by the independent reference with a
        battery generous enough that the constraint does not bind, which is the
        strongest form of the test: `h <= J*_static <= J*_battery`.
        """
        anchor = anchors[tier]
        violations = []
        for voxel in CARVED:
            reference = resource_exact_reference(
                case.planner, voxel, GOAL, case.mass, 520.0, 0.0)
            if not reference.success:
                continue
            value = anchor.lookup(voxel)
            if math.isfinite(value) and value > reference.cost + TOL:
                violations.append((voxel, value, reference.cost))
        assert violations == [], f"{tier} overestimates at {violations[:3]}"

    def test_a2_matches_the_exact_static_optimum(self, case, anchors):
        """A2 claims exactness, so it must be equal, not merely below."""
        anchor = anchors["A2"]
        for voxel in (S, C, *A_MAIN[:3], *B_MAIN[:3]):
            reference = resource_exact_reference(
                case.planner, voxel, GOAL, case.mass, 520.0, 0.0)
            if not reference.success:
                continue
            assert anchor.lookup(voxel) == pytest.approx(reference.cost, abs=1e-9)


# --------------------------------------------------------------------------- #
# the two terms the relaxations touch
# --------------------------------------------------------------------------- #
class TestWindAndTurn:
    def test_wind_is_respected_by_a1_and_a2_but_not_a0(self, anchors, case):
        """The B corridor has a tailwind and the A corridor a headwind.

        A0 cannot see either -- it is a distance times a constant. A1 and A2
        integrate the real per-edge energy at airspeed, so they must separate
        the two corridors.
        """
        a0 = [anchors["A0"].lookup(v) for v in (A_MAIN[0], B_MAIN[0])]
        a1 = [anchors["A1"].lookup(v) for v in (A_MAIN[0], B_MAIN[0])]
        assert a0[0] == pytest.approx(a0[1], rel=0.35), (
            "A0 should be nearly wind-blind between the two corridors")
        assert abs(a1[0] - a1[1]) > 1e-3, "A1 did not see the wind field"

    def test_a1_drops_only_the_turn_term(self, case, anchors):
        """A1 <= A2 everywhere, and the slack is the turn cost it relaxed."""
        for voxel in CARVED:
            a1, a2 = anchors["A1"].lookup(voxel), anchors["A2"].lookup(voxel)
            if math.isfinite(a1) and math.isfinite(a2):
                assert a1 <= a2 + TOL

    def test_turn_cost_is_present_in_a2_and_absent_from_a1(self, anchors):
        """At least one state must show the relaxation actually costs something."""
        gaps = [anchors["A2"].lookup(v) - anchors["A1"].lookup(v)
                for v in CARVED
                if math.isfinite(anchors["A1"].lookup(v))
                and math.isfinite(anchors["A2"].lookup(v))]
        assert max(gaps) > 0.0, "A1 and A2 are identical; the turn relaxation is inert"


# --------------------------------------------------------------------------- #
# coverage honesty
# --------------------------------------------------------------------------- #
class TestCoverage:
    def test_unsettled_states_report_infinity_not_a_small_number(self, case):
        """A truncated build must not silently answer with an optimistic value."""
        build = _Build(case, GOAL)
        tiny = build_a1(build, GOAL, budget=3)
        far = [v for v in CARVED if tiny.lookup(v) == math.inf]
        assert far, "the budget was not actually restrictive"
        assert tiny.settled_states <= 3

    def test_build_cost_is_recorded(self, anchors):
        assert anchors["A0"].build_seconds == 0.0
        assert anchors["A1"].build_seconds > 0.0
        assert anchors["A2"].build_seconds > 0.0
        assert anchors["A2"].entries > anchors["A1"].entries
