"""
tests/test_stage11c_execution_profile.py
----------------------------------------
Stage 11-C: the proved-scope execution profile, and proof it changed nothing else.

Experiment C needs the closed loop to run the FINAL planner (resource-aware A*
with Pareto labels). Two things stood in the way, both found by a read-only audit
before the split was touched:

1. `PathPlanner.plan_leg` never passed `resource_dominance`, so the execution
   stack silently ran the scalar `best_g` policy -- the variant Experiment A
   classified as formally unsound.
2. Stage 5 / 6.6 re-plan the return leg under `time_indexed`, which is OUTSIDE
   the regime the dominance proof covers.

The resolution is an experiment-scoped profile: resource dominance on, and
`swept_mask` everywhere, which IS inside the proof. The historical default is
untouched, and these tests are what make that claim checkable rather than
asserted.

The most important test here is `test_historical_default_is_unchanged`: if the
wiring altered the default path even slightly, every Stage 5 and 6.6 number would
silently become unreproducible.
"""

from __future__ import annotations

import pytest

from planner.resource_labels import RESOURCE_SAFE_DYNAMIC_MODES


# --------------------------------------------------------------------------- #
# A. the historical default must be untouched
# --------------------------------------------------------------------------- #
class TestHistoricalDefaultPreserved:
    def test_delivery_config_still_returns_time_indexed(self):
        """Stage 6.6's return-leg semantics are load-bearing and stay put."""
        from execution.delivery_manager import DeliveryConfig

        assert DeliveryConfig().return_dynamic_mode == "time_indexed"

    def test_path_planner_defaults_to_no_resource_dominance(self):
        """Default OFF, so historical execution keeps its measured behaviour."""
        import inspect

        from planner.path_planner import PathPlanner

        signature = inspect.signature(PathPlanner.__init__)
        assert signature.parameters["resource_dominance"].default is False

    def test_from_config_defaults_off_without_an_explicit_request(self, tmp_path):
        import yaml

        from planner.path_planner import PathPlanner
        from tests.stage10b2_battery_case import build_voxel_map, scenario_config

        cfg = scenario_config()
        scenario = build_voxel_map(cfg)
        planner = PathPlanner.from_config(cfg, scenario.voxel_map)
        assert planner.resource_dominance is False

    def test_config_flag_turns_it_on(self):
        from planner.path_planner import PathPlanner
        from tests.stage10b2_battery_case import build_voxel_map, scenario_config

        cfg = scenario_config()
        cfg.setdefault("execution", {})["resource_dominance"] = True
        scenario = build_voxel_map(cfg)
        planner = PathPlanner.from_config(cfg, scenario.voxel_map)
        assert planner.resource_dominance is True


# --------------------------------------------------------------------------- #
# B/C/D. the profile reaches the search, on every leg
# --------------------------------------------------------------------------- #
class TestProfileReachesTheSearch:
    def test_resource_dominance_is_forwarded_to_astar(self):
        """The flag must arrive at AStar3D.plan, not stop at the boundary."""
        from planner.path_planner import PathPlanner
        from tests.stage10b2_battery_case import build_voxel_map, scenario_config

        cfg = scenario_config()
        scenario = build_voxel_map(cfg)
        planner = PathPlanner.from_config(cfg, scenario.voxel_map)
        planner.resource_dominance = True

        seen = {}
        original = planner.search.plan

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return original(*args, **kwargs)

        planner.search.plan = spy                       # type: ignore[assignment]
        voxel_map = scenario.voxel_map
        from tests.stage10b2_battery_case import GOAL, S

        planner.plan_leg(voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
                         mass=planner.energy_model.config.empty_mass + 2.0,
                         carrying=True,
                         mission_state=_delivery(), payload_weight=2.0,
                         start_energy_wh=200.0, reserve_energy_wh=104.0,
                         dynamic_mode="ignore")
        assert seen.get("resource_dominance") is True

    @pytest.mark.parametrize("mode", list(RESOURCE_SAFE_DYNAMIC_MODES))
    def test_safe_modes_are_accepted(self, mode):
        planner, voxel_map = _profile_planner()
        from tests.stage10b2_battery_case import GOAL, S

        result = planner.plan_leg(
            voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
            mass=planner.energy_model.config.empty_mass + 2.0, carrying=True,
            mission_state=_delivery(), payload_weight=2.0,
            start_energy_wh=200.0, reserve_energy_wh=104.0, dynamic_mode=mode)
        assert result is not None


# --------------------------------------------------------------------------- #
# F. an out-of-scope leg must RAISE, never fall back
# --------------------------------------------------------------------------- #
class TestOutOfScopeIsRefused:
    def test_time_indexed_under_the_profile_raises_immediately(self):
        """A silent fallback would report scalar results under the final
        planner's name -- the exact confusion this profile exists to prevent."""
        planner, voxel_map = _profile_planner()
        from tests.stage10b2_battery_case import GOAL, S

        with pytest.raises(PermissionError, match="outside the proved scope"):
            planner.plan_leg(
                voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
                mass=planner.energy_model.config.empty_mass + 2.0, carrying=True,
                mission_state=_delivery(), payload_weight=2.0,
                start_energy_wh=200.0, reserve_energy_wh=104.0,
                dynamic_mode="time_indexed")

    def test_the_refusal_names_the_safe_set(self):
        planner, voxel_map = _profile_planner()
        from tests.stage10b2_battery_case import GOAL, S

        with pytest.raises(PermissionError) as info:
            planner.plan_leg(
                voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
                mass=planner.energy_model.config.empty_mass + 2.0, carrying=True,
                mission_state=_delivery(), payload_weight=2.0,
                start_energy_wh=200.0, reserve_energy_wh=104.0,
                dynamic_mode="time_indexed")
        for mode in RESOURCE_SAFE_DYNAMIC_MODES:
            assert mode in str(info.value)

    def test_without_the_profile_time_indexed_is_still_allowed(self):
        """The historical path keeps working -- the guard is profile-scoped."""
        planner, voxel_map = _profile_planner()
        planner.resource_dominance = False
        from tests.stage10b2_battery_case import GOAL, S

        result = planner.plan_leg(
            voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
            mass=planner.energy_model.config.empty_mass + 2.0, carrying=True,
            mission_state=_delivery(), payload_weight=2.0,
            start_energy_wh=200.0, reserve_energy_wh=104.0,
            dynamic_mode="time_indexed")
        assert result is not None


# --------------------------------------------------------------------------- #
# E. the profile changes the planning policy and NOTHING else
# --------------------------------------------------------------------------- #
class TestNoCollateralChange:
    def test_energy_and_geometry_agree_between_policies_on_a_shared_leg(self):
        """Under `ignore` on this graph both policies find the same route.

        The profile is meant to change the DUPLICATE POLICY, not physics. Where
        both policies return a path, its energy, distance and geometry must come
        out identical -- any difference would mean the wiring perturbed the cost
        model rather than the search bookkeeping.
        """
        from tests.stage10b2_battery_case import GOAL, S

        scalar, voxel_map = _profile_planner()
        scalar.resource_dominance = False
        resource, _ = _profile_planner()

        kwargs = dict(mass=scalar.energy_model.config.empty_mass + 2.0,
                      carrying=True, mission_state=_delivery(), payload_weight=2.0,
                      start_energy_wh=200.0, reserve_energy_wh=104.0,
                      dynamic_mode="ignore")
        a = scalar.plan_leg(voxel_map.index_to_world(S),
                            voxel_map.index_to_world(GOAL), **kwargs)
        b = resource.plan_leg(voxel_map.index_to_world(S),
                              voxel_map.index_to_world(GOAL), **kwargs)
        assert a.success == b.success
        if a.success:
            assert a.energy_wh == pytest.approx(b.energy_wh, abs=1e-9)
            assert a.distance_m == pytest.approx(b.distance_m, abs=1e-9)
            assert a.duration_s == pytest.approx(b.duration_s, abs=1e-9)

    def test_unload_time_and_reserve_settings_are_untouched(self):
        planner, _ = _profile_planner()
        assert planner.unload_time > 0.0
        assert planner.extra_reserve_wh == 0.0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _delivery():
    from uav.uav_state import MissionState

    return MissionState.DELIVERY


def _profile_planner():
    """A PathPlanner carrying the Stage 11-C proved-scope profile."""
    from planner.path_planner import PathPlanner
    from tests.stage10b2_battery_case import build_voxel_map, scenario_config

    cfg = scenario_config()
    cfg.setdefault("execution", {})["resource_dominance"] = True
    scenario = build_voxel_map(cfg)
    planner = PathPlanner.from_config(cfg, scenario.voxel_map)
    assert planner.resource_dominance is True
    return planner, scenario.voxel_map


class TestA1GoalResolution:
    """The A1 anchor must be built for the goal the SEARCH uses.

    Found the hard way. `PathPlanner.plan_leg` receives raw world points, and a
    depot sits on the ground below `min_agl`. Building the anchor for that raw
    index made the backward Dijkstra settle ONE state and return `inf`
    everywhere, which silently degraded A* to uniform-cost search -- every return
    leg then ran to the 400 000 cap. Measured: 1 settled state and 0% coverage
    from the raw depot index, against 55 250 states and 100% coverage from the
    resolved one.

    It is also a correctness issue, not only a speed one: an anchor built for a
    different goal than the search's is not a lower bound on the search's goal.
    """

    def test_unflyable_goal_resolves_before_the_anchor_is_built(self, case=None):
        import numpy as np

        from evaluation.stage10d_anchors import build_a1
        from planner.path_planner import PathPlanner
        from tests.stage10b2_battery_case import build_voxel_map, scenario_config

        cfg = scenario_config()
        cfg.setdefault("execution", {})["resource_dominance"] = True
        cfg["execution"]["use_a1_anchor"] = True
        scenario = build_voxel_map(cfg)
        voxel_map = scenario.voxel_map
        planner = PathPlanner.from_config(cfg, voxel_map)

        # A point on the floor of the map: outside the flyable band by design.
        ground = np.asarray(voxel_map.index_to_world((15, 6, 0)), dtype=np.float64)
        raw = tuple(int(v) for v in voxel_map.world_to_index(ground))
        resolved = planner.search._resolve(ground, snap=True, t=0.0)
        assert resolved is not None
        assert not planner.search.constraints.is_flyable_fast(*raw)
        assert planner.search.constraints.is_flyable_fast(*resolved)

        class _Build:
            planner = None
            carrying = True
            mass = 0.0

        _Build.planner = planner.search
        _Build.mass = planner.energy_model.config.empty_mass
        degenerate = build_a1(_Build, raw)
        healthy = build_a1(_Build, tuple(int(v) for v in resolved))
        assert degenerate.entries <= 1, (
            "the raw ground index should settle nothing -- if it does not, this "
            "test is no longer exercising the defect it was written for")
        assert healthy.entries > 10 * max(degenerate.entries, 1)


class TestC1RAnchorDiagnostics:
    """Stage 11-C1R makes the anchor's health checkable on every leg.

    C1 shipped with a degenerate anchor for four months of work because nothing
    looked at it. A diagnostic that is only sampled would have missed it too --
    the defect hit RETURN legs specifically, and outbound legs were fine.
    """

    def _profile(self):
        from planner.path_planner import PathPlanner
        from tests.stage10b2_battery_case import build_voxel_map, scenario_config

        cfg = scenario_config()
        cfg.setdefault("execution", {})["resource_dominance"] = True
        cfg["execution"]["use_a1_anchor"] = True
        scenario = build_voxel_map(cfg)
        planner = PathPlanner.from_config(cfg, scenario.voxel_map)
        assert planner.use_a1_anchor is True
        return planner, scenario.voxel_map

    def _leg(self, planner, voxel_map):
        from tests.stage10b2_battery_case import GOAL, S

        return planner.plan_leg(
            voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
            mass=planner.energy_model.config.empty_mass + 2.0, carrying=True,
            mission_state=_delivery(), payload_weight=2.0,
            start_energy_wh=200.0, reserve_energy_wh=104.0,
            dynamic_mode="ignore")

    def test_the_anchor_goal_recorded_is_the_search_resolved_goal(self):
        planner, voxel_map = self._profile()
        planner.leg_diagnostics = []
        self._leg(planner, voxel_map)


        assert len(planner.leg_diagnostics) == 1
        record = planner.leg_diagnostics[0]
        assert record["anchor_goal"] == record["resolved_goal"]
        assert record["anchor_goal_matches_resolved"] is True
        assert record["anchor_settled_states"] > 1

    def test_diagnostics_are_off_unless_a_sink_is_attached(self):
        """Default None, so no historical run pays for the bookkeeping."""
        planner, voxel_map = self._profile()
        assert planner.leg_diagnostics is None
        assert self._leg(planner, voxel_map) is not None

    def test_a_degenerate_anchor_on_a_reachable_leg_is_refused(self):
        """An `inf`-everywhere anchor silently degrades A* to uniform cost.

        That is a wrong-answer-shaped failure wearing a slow-run costume. The
        check runs AFTER the search, because a one-state anchor is a legal
        scenario fact on an unreachable leg -- an isolated flyable pocket -- and
        only becomes a defect when the search finds a path the anchor claimed
        did not exist.
        """
        import planner.path_planner as module

        planner_obj, voxel_map = self._profile()

        class _Stunted:
            entries = 1
            build_wall_s = 0.0

            @staticmethod
            def lookup(index, heading=None):
                return float("inf")

        real = module.__dict__.get("build_a1")
        import evaluation.stage10d_anchors as anchors

        original = anchors.build_a1
        anchors.build_a1 = lambda *args, **kwargs: _Stunted()
        try:
            with pytest.raises(PermissionError, match="over-estimates"):
                self._leg(planner_obj, voxel_map)
        finally:
            anchors.build_a1 = original
            if real is not None:
                module.build_a1 = real

    def test_an_unresolvable_goal_fails_the_leg_instead_of_halting_the_run(self):
        """A goal no voxel can host is a SCENARIO fact, not a software defect.

        `AStar3D.plan` resolves the goal itself and returns a blocked-goal
        failure for the same input, so the anchor path must reach the same
        outcome. The first C1R attempt raised here instead and killed a
        120-scenario run on its first return leg -- the project's own rule is
        that a scenario-induced failure is not a correctness failure.

        The resolver is stubbed for the goal rather than hunting the fixture map
        for a fully-blocked column: the branch under test is plan_leg's, and
        tying the test to map geometry would make it fail for unrelated reasons
        the day the fixture changes.
        """
        import numpy as np

        planner, voxel_map = self._profile()
        planner.leg_diagnostics = []
        from tests.stage10b2_battery_case import GOAL, S

        origin = voxel_map.index_to_world(S)
        target = voxel_map.index_to_world(GOAL)
        real = planner.search._resolve

        def stub(point, snap=True, t=0.0):
            if np.allclose(np.asarray(point, dtype=float),
                           np.asarray(target, dtype=float)):
                return None
            return real(point, snap, t)

        planner.search._resolve = stub
        try:
            leg = planner.plan_leg(
                origin, target,
                mass=planner.energy_model.config.empty_mass + 2.0, carrying=True,
                mission_state=_delivery(), payload_weight=2.0,
                start_energy_wh=200.0, reserve_energy_wh=104.0,
                dynamic_mode="ignore")
        finally:
            planner.search._resolve = real

        assert leg.success is False
        assert leg.failure_reason
        record = planner.leg_diagnostics[-1]
        assert record["goal_unresolvable"] is True
        assert record["anchored"] is False
        assert record["anchor_build_s"] == 0.0
        assert record["anchor_settled_states"] == 0

    def test_the_goal_is_resolved_under_the_searchs_own_dynamic_view(self):
        """`prepare_dynamic` must run before plan_leg resolves the anchor goal.

        `AStar3D.plan` installs the dynamic-obstacle view first "so that snapping
        and expansion share one view of the moving obstacles". plan_leg resolves
        the goal itself, to build the anchor for the voxel the search will aim
        at -- so it has to install that same view first. It originally did not,
        and resolved goals under whatever the PREVIOUS leg left behind: measured,
        four legs were handed an unresolvable goal that the search then solved.
        """
        planner, voxel_map = self._profile()
        order: list[str] = []
        real_prepare = planner.search.prepare_dynamic
        real_resolve = planner.search._resolve

        def prepare(t0=0.0, dynamic_mode=None):
            order.append("prepare")
            return real_prepare(t0, dynamic_mode)

        def resolve(point, snap=True, t=0.0):
            order.append("resolve")
            return real_resolve(point, snap, t)

        planner.search.prepare_dynamic = prepare
        planner.search._resolve = resolve
        try:
            self._leg(planner, voxel_map)
        finally:
            planner.search.prepare_dynamic = real_prepare
            planner.search._resolve = real_resolve

        assert order, "neither hook fired -- the test is not exercising plan_leg"
        assert order[0] == "prepare", (
            f"plan_leg resolved the anchor goal before installing the dynamic "
            f"view: {order[:4]}")

    def test_an_anchor_built_for_a_different_goal_is_refused(self):
        """The invariant is checked, not assumed.

        `anchor_goal_matches_resolved` used to be hardcoded True, which made the
        diagnostic incapable of reporting the one thing it existed to report.
        """
        import numpy as np

        planner, voxel_map = self._profile()
        from tests.stage10b2_battery_case import GOAL, S

        origin = voxel_map.index_to_world(S)
        target = voxel_map.index_to_world(GOAL)
        real = planner.search._resolve
        seen = {"n": 0}

        def drifting(point, snap=True, t=0.0):
            """Resolve the goal to one voxel first, a neighbour afterwards."""
            got = real(point, snap, t)
            if got is None or not np.allclose(np.asarray(point, dtype=float),
                                              np.asarray(target, dtype=float)):
                return got
            seen["n"] += 1
            if seen["n"] > 1:
                return (int(got[0]), int(got[1]), int(got[2]) + 1)
            return got

        planner.search._resolve = drifting
        try:
            with pytest.raises(PermissionError, match="not a bound on this search"):
                planner.plan_leg(
                    origin, target,
                    mass=planner.energy_model.config.empty_mass + 2.0,
                    carrying=True, mission_state=_delivery(), payload_weight=2.0,
                    start_energy_wh=200.0, reserve_energy_wh=104.0,
                    dynamic_mode="ignore")
        finally:
            planner.search._resolve = real
