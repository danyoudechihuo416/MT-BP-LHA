"""
Stage 4 unit tests -- constraint-aware 3D A*.

  A. SearchNode          -- state identity, cost bookkeeping, path reconstruction
  B. ConstraintChecker   -- the six constraint families, one by one
  C. AStar3D             -- admissibility, optimality, connectivity, budgets
  D. Scenario 1          -- open environment: a path is found
  E. Scenario 2          -- building obstacles: the path goes around them
  F. Scenario 3          -- low battery: the task is refused
  G. Scenario 4          -- high payload: energy rises
  H. plan_path / chain   -- Task -> UAV -> 3D A* -> delivery path

The worlds here are built by hand rather than by `CityGenerator`, so each test
isolates exactly one effect and the whole file still runs in a few seconds.

Run with:  pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest

from environment.building import Building, BuildingGenerator
from environment.terrain import Terrain
from environment.voxel_map import VoxelGridSpec, VoxelMap
from planner.astar3d import (
    AStar3D,
    CostWeights,
    Dijkstra3D,
    WeightedAStar3D,
    build_planner,
)
from planner.constraints import ConstraintChecker, ConstraintConfig
from planner.node import SearchNode, path_indices, reconstruct_path
from planner.path_planner import PathPlanner, plan_path
from task_planning.task import Task
from uav.energy_model import EnergyModel
from uav.uav_state import MissionState, UAVState

TOLERANCE = 1e-6


# --------------------------------------------------------------------------- #
# hand-built worlds
# --------------------------------------------------------------------------- #
def _world(
    size: tuple[float, float, float] = (400.0, 400.0, 120.0),
    voxel: float = 10.0,
    buildings: tuple[Building, ...] = (),
    ground: float = 0.0,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
    risk: float = 0.0,
    clearance: float = 0.0,
) -> VoxelMap:
    spec = VoxelGridSpec(size_x=size[0], size_y=size[1], size_z=size[2],
                         voxel_size=voxel)
    voxel_map = VoxelMap(spec)
    Terrain.flat(spec, ground).stamp_into(voxel_map)
    BuildingGenerator.stamp_into(voxel_map, buildings, clearance=clearance)
    voxel_map.wind[..., 0] = wind[0]
    voxel_map.wind[..., 1] = wind[1]
    voxel_map.wind[..., 2] = wind[2]
    voxel_map.risk[...] = risk
    return voxel_map


def _checker(
    voxel_map: VoxelMap,
    model: EnergyModel,
    min_agl: float = 30.0,
    max_altitude: float = 100.0,
    clearance: float = 0.0,
    **overrides: object,
) -> ConstraintChecker:
    config = ConstraintConfig(
        min_agl=min_agl,
        max_altitude=max_altitude,
        safety_clearance=clearance,
        energy_state_bins=1,
        **overrides,  # type: ignore[arg-type]
    )
    return ConstraintChecker(voxel_map, model, config)


def _planner(
    voxel_map: VoxelMap,
    model: EnergyModel,
    checker: ConstraintChecker | None = None,
    cls: type[AStar3D] = AStar3D,
    **kwargs: object,
) -> AStar3D:
    checker = checker or _checker(voxel_map, model)
    return cls(voxel_map, model, checker,
               weights=CostWeights(w_energy=1.0, w_time=0.2, w_risk=0.4, w_turn=0.05),
               **kwargs)  # type: ignore[arg-type]


def _wall(y_ranges: tuple[tuple[float, float], ...],
          x_range: tuple[float, float] = (200.0, 210.0),
          height: float = 300.0) -> tuple[Building, ...]:
    """A tall wall across the map, split into the given y segments."""
    return tuple(
        Building(building_id=i, x_min=x_range[0], y_min=y0, x_max=x_range[1],
                 y_max=y1, height=height)
        for i, (y0, y1) in enumerate(y_ranges)
    )


# =========================================================================== #
# A. SearchNode
# =========================================================================== #
def test_node_carries_the_full_state() -> None:
    node = SearchNode(index=(1, 2, 3), remaining_energy=400.0, payload_weight=2.5,
                      mission_state=MissionState.DELIVERY, g_cost=10.0, h_cost=4.0)
    assert node.index == (1, 2, 3)
    assert node.remaining_energy == 400.0
    assert node.payload_weight == 2.5
    assert node.mission_state is MissionState.DELIVERY
    assert node.f_cost == 14.0
    assert node.total_mass_offset == 2.5


def test_return_phase_drops_the_payload_from_the_mass() -> None:
    node = SearchNode(index=(0, 0, 0), payload_weight=3.0,
                      mission_state=MissionState.RETURN)
    assert node.total_mass_offset == 0.0


def test_node_rejects_non_planning_phases() -> None:
    with pytest.raises(ValueError):
        SearchNode(index=(0, 0, 0), mission_state=MissionState.CHARGING)
    with pytest.raises(ValueError):
        SearchNode(index=(0, 0, 0), payload_weight=-1.0)


def test_node_ordering_prefers_low_f_then_low_h() -> None:
    cheap = SearchNode(index=(0, 0, 0), g_cost=1.0, h_cost=1.0)
    dear = SearchNode(index=(1, 0, 0), g_cost=5.0, h_cost=1.0)
    closer = SearchNode(index=(2, 0, 0), g_cost=1.5, h_cost=0.5)
    assert cheap < dear
    assert closer < cheap          # same f = 2.0, smaller h wins


def test_energy_binning_splits_states_only_when_asked() -> None:
    kwargs = dict(index=(4, 4, 4), energy_capacity=500.0)
    unbinned_full = SearchNode(**kwargs, remaining_energy=500.0, energy_bins=1)
    unbinned_low = SearchNode(**kwargs, remaining_energy=10.0, energy_bins=1)
    assert unbinned_full.key == unbinned_low.key

    binned_full = SearchNode(**kwargs, remaining_energy=500.0, energy_bins=10)
    binned_low = SearchNode(**kwargs, remaining_energy=10.0, energy_bins=10)
    assert binned_full.key != binned_low.key
    assert binned_full.energy_bin == 9
    assert binned_low.energy_bin == 0


def test_key_separates_the_two_mission_phases() -> None:
    out = SearchNode(index=(1, 1, 1), mission_state=MissionState.DELIVERY)
    back = SearchNode(index=(1, 1, 1), mission_state=MissionState.RETURN)
    assert out.key != back.key


def test_path_reconstruction() -> None:
    root = SearchNode(index=(0, 0, 0))
    middle = SearchNode(index=(1, 0, 0), parent=root)
    leaf = SearchNode(index=(2, 1, 0), parent=middle)
    assert path_indices(leaf) == [(0, 0, 0), (1, 0, 0), (2, 1, 0)]
    assert [n.index for n in reconstruct_path(leaf)] == path_indices(leaf)
    assert leaf.depth == 2
    assert leaf.direction_from_parent() == (1, 1, 0)
    assert root.direction_from_parent() is None


# =========================================================================== #
# B. ConstraintChecker -- the six families
# =========================================================================== #
def test_collision_constraint_blocks_building_volume(energy_model: EnergyModel) -> None:
    building = Building(building_id=0, x_min=100.0, y_min=100.0, x_max=150.0,
                        y_max=150.0, height=80.0)
    voxel_map = _world(buildings=(building,))
    checker = _checker(voxel_map, energy_model)
    inside = voxel_map.world_to_index((120.0, 120.0, 50.0))
    beside = voxel_map.world_to_index((300.0, 300.0, 50.0))
    assert not checker.collision_free(inside)
    assert checker.collision_free(beside)
    assert not checker.is_valid_voxel(inside)


def test_out_of_bounds_is_never_valid(energy_model: EnergyModel) -> None:
    checker = _checker(_world(), energy_model)
    assert not checker.collision_free((-1, 0, 5))
    assert not checker.is_valid_voxel((999, 0, 5))


def test_altitude_constraint_enforces_the_band(energy_model: EnergyModel) -> None:
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model, min_agl=30.0, max_altitude=80.0)
    altitudes = voxel_map.altitude_grid()
    for iz, altitude in enumerate(altitudes):
        expected = 30.0 <= float(altitude) <= 80.0
        assert checker.altitude_ok((5, 5, iz)) is expected


def test_altitude_band_follows_the_terrain(energy_model: EnergyModel) -> None:
    """min_agl is height above ground, so a plateau raises the floor with it."""
    low = _checker(_world(ground=0.0), energy_model, min_agl=30.0, max_altitude=100.0)
    high = _checker(_world(ground=40.0), energy_model, min_agl=30.0, max_altitude=100.0)
    index = (5, 5, 4)      # centre altitude 45 m
    assert low.altitude_ok(index)
    assert not high.altitude_ok(index)     # only 5 m above a 40 m plateau


def test_safety_clearance_inflates_obstacles(energy_model: EnergyModel) -> None:
    building = Building(building_id=0, x_min=100.0, y_min=100.0, x_max=150.0,
                        y_max=150.0, height=80.0)
    voxel_map = _world(buildings=(building,))
    tight = _checker(voxel_map, energy_model, clearance=0.0)
    padded = _checker(voxel_map, energy_model, clearance=25.0)
    assert padded.inflation_voxels > tight.inflation_voxels
    assert int(padded.inflated.sum()) > int(tight.inflated.sum())
    just_outside = voxel_map.world_to_index((165.0, 120.0, 50.0))
    assert tight.collision_free(just_outside)
    assert not padded.collision_free(just_outside)


def test_corner_cutting_is_forbidden(energy_model: EnergyModel) -> None:
    """A diagonal step may not squeeze between two occupied voxels."""
    voxel_map = _world()
    voxel_map.occupied[5, 4, 5] = True
    voxel_map.occupied[4, 5, 5] = True
    checker = _checker(voxel_map, energy_model)
    assert checker.is_valid_voxel((5, 5, 5))
    assert not checker.is_valid_transition((4, 4, 5), (5, 5, 5))

    permissive = _checker(voxel_map, energy_model, forbid_corner_cutting=False)
    assert permissive.is_valid_transition((4, 4, 5), (5, 5, 5))


def test_battery_constraint_rejects_below_reserve(energy_model: EnergyModel) -> None:
    checker = _checker(_world(), energy_model)
    assert checker.energy_ok(200.0, reserve_energy=104.0)
    assert not checker.energy_ok(100.0, reserve_energy=104.0)
    assert checker.energy_ok(float("inf"), reserve_energy=104.0)


def test_payload_raises_the_edge_energy(energy_model: EnergyModel) -> None:
    """(5): the same geometry costs more with cargo, via the Stage-2 model."""
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model)
    light = checker.edge_cost((5, 5, 5), (6, 5, 5), mass=7.0, carrying_payload=False)
    heavy = checker.edge_cost((5, 5, 5), (6, 5, 5), mass=12.0, carrying_payload=True)
    assert abs(light.distance_m - heavy.distance_m) < TOLERANCE
    assert heavy.energy_wh > light.energy_wh


def test_return_constraint_uses_a_straight_line_lower_bound(
    energy_model: EnergyModel,
) -> None:
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model)
    home = voxel_map.world_to_index((50.0, 50.0, 50.0))
    far = voxel_map.world_to_index((350.0, 350.0, 50.0))
    needed = checker.return_energy_estimate(far, home, return_mass=7.0)
    assert needed > 0.0
    assert checker.return_feasible(far, needed + 104.0 + 1.0, home, 7.0, 104.0)
    assert not checker.return_feasible(far, needed + 104.0 - 1.0, home, 7.0, 104.0)


def test_return_constraint_can_be_disabled(energy_model: EnergyModel) -> None:
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model, enforce_return=False)
    home = voxel_map.world_to_index((50.0, 50.0, 50.0))
    far = voxel_map.world_to_index((350.0, 350.0, 50.0))
    assert checker.return_feasible(far, 1.0, home, 7.0, 104.0)


def test_return_cache_matches_the_direct_computation(energy_model: EnergyModel) -> None:
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model)
    home = voxel_map.world_to_index((50.0, 50.0, 50.0))
    checker.prepare_return_cache(home, 7.0)
    for index in [(10, 10, 5), (30, 20, 6), (10, 10, 5)]:
        assert abs(checker.return_energy_cached(index)
                   - checker.return_energy_estimate(index, home, 7.0)) < 1e-9


def test_snap_lifts_a_ground_point_into_the_flyable_band(
    energy_model: EnergyModel,
) -> None:
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model, min_agl=30.0)
    pad = voxel_map.world_to_index((50.0, 50.0, 5.0))
    assert not checker.is_valid_voxel(pad)
    snapped = checker.snap_to_flyable(pad)
    assert snapped is not None
    assert checker.is_valid_voxel(snapped)
    assert voxel_map.height_agl(snapped) >= 30.0


def test_snap_gives_up_inside_a_solid_block(energy_model: EnergyModel) -> None:
    big = Building(building_id=0, x_min=0.0, y_min=0.0, x_max=400.0, y_max=400.0,
                   height=300.0)
    voxel_map = _world(buildings=(big,))
    checker = _checker(voxel_map, energy_model)
    assert checker.snap_to_flyable((5, 5, 5)) is None


def test_dynamic_mask_blocks_the_swept_volume(energy_model: EnergyModel) -> None:
    from environment.dynamic_obstacle import DynamicObstacleManager, LinearObstacle

    voxel_map = _world()
    obstacle = LinearObstacle(0, (200.0, 200.0, 50.0), (5.0, 0.0, 0.0), 25.0,
                              (0.0, 0.0, 30.0), (400.0, 400.0, 100.0))
    manager = DynamicObstacleManager(obstacles=[obstacle])
    checker = ConstraintChecker(voxel_map, energy_model,
                               ConstraintConfig(energy_state_bins=1), manager)
    ratio = checker.prepare_dynamic_mask(0.0, horizon=20.0, samples=6)
    assert ratio > 0.0
    centre = voxel_map.world_to_index((200.0, 200.0, 50.0))
    assert not checker.is_dynamic_free_fast(checker.linear(*centre))
    far = voxel_map.world_to_index((50.0, 50.0, 50.0))
    assert checker.is_dynamic_free_fast(checker.linear(*far))
    # the union covers where the obstacle will be, not only where it is now
    ahead = voxel_map.world_to_index((285.0, 200.0, 50.0))
    assert not checker.is_dynamic_free_fast(checker.linear(*ahead))


def test_checker_summary_and_config_validation(energy_model: EnergyModel) -> None:
    checker = _checker(_world(), energy_model)
    summary = checker.summary()
    assert 0.0 < summary["flyable_ratio"] <= 1.0
    with pytest.raises(ValueError):
        ConstraintConfig(min_agl=100.0, max_altitude=50.0)
    with pytest.raises(ValueError):
        ConstraintConfig(return_estimate="telepathy")


# =========================================================================== #
# C. AStar3D properties
# =========================================================================== #
def test_planner_rejects_bad_arguments(energy_model: EnergyModel) -> None:
    voxel_map = _world()
    checker = _checker(voxel_map, energy_model)
    with pytest.raises(ValueError):
        AStar3D(voxel_map, energy_model, checker, connectivity=7)
    with pytest.raises(ValueError):
        AStar3D(voxel_map, energy_model, checker, heuristic="magic")
    with pytest.raises(ValueError):
        AStar3D(voxel_map, energy_model, checker, epsilon=0.5)


def test_heuristic_is_admissible(energy_model: EnergyModel) -> None:
    """h(start) must never exceed the true optimal cost. Optimality depends on it."""
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    search = _planner(voxel_map, energy_model)
    start, goal = (50.0, 50.0, 45.0), (250.0, 250.0, 45.0)
    result = search.plan(start, goal)
    assert result.success
    h0 = search.heuristic(voxel_map.world_to_index(start),
                          voxel_map.world_to_index(goal),
                          energy_model.config.empty_mass)
    assert h0 <= result.cost + 1e-9, f"h={h0:.3f} exceeds true cost {result.cost:.3f}"


@pytest.mark.parametrize("heuristic", ["euclidean", "euclidean_energy", "octile3d"])
def test_every_heuristic_stays_admissible(energy_model: EnergyModel,
                                          heuristic: str) -> None:
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    search = _planner(voxel_map, energy_model, heuristic=heuristic)
    start, goal = (50.0, 50.0, 45.0), (250.0, 150.0, 45.0)
    result = search.plan(start, goal)
    assert result.success
    h0 = search.heuristic(voxel_map.world_to_index(start),
                          voxel_map.world_to_index(goal),
                          energy_model.config.empty_mass)
    assert h0 <= result.cost + 1e-9


def test_astar_matches_dijkstra_cost(energy_model: EnergyModel) -> None:
    """With an admissible h and epsilon = 1, A* must find the optimal cost."""
    voxel_map = _world(size=(200.0, 200.0, 100.0))
    checker = _checker(voxel_map, energy_model)
    start, goal = (25.0, 25.0, 45.0), (175.0, 175.0, 45.0)
    optimal = _planner(voxel_map, energy_model, checker, cls=Dijkstra3D).plan(start, goal)
    guided = _planner(voxel_map, energy_model, checker).plan(start, goal)
    assert optimal.success and guided.success
    assert abs(optimal.cost - guided.cost) < 1e-6
    assert guided.expanded_nodes <= optimal.expanded_nodes


def test_dijkstra_ignores_a_configured_heuristic(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(200.0, 200.0, 100.0))
    search = _planner(voxel_map, energy_model, cls=Dijkstra3D,
                      heuristic="euclidean_energy")
    assert search.heuristic_name == "zero"
    assert search.heuristic((0, 0, 0), (9, 9, 9), 7.0) == 0.0


def test_weighted_astar_is_faster_and_bounded(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    checker = _checker(voxel_map, energy_model)
    start, goal = (25.0, 25.0, 45.0), (275.0, 275.0, 45.0)
    exact = _planner(voxel_map, energy_model, checker).plan(start, goal)
    fast = _planner(voxel_map, energy_model, checker, cls=WeightedAStar3D,
                    epsilon=3.0).plan(start, goal)
    assert exact.success and fast.success
    assert fast.expanded_nodes <= exact.expanded_nodes
    assert fast.cost <= 3.0 * exact.cost + 1e-6      # the epsilon bound


def test_six_connectivity_gives_a_longer_path(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(200.0, 200.0, 100.0))
    checker = _checker(voxel_map, energy_model)
    start, goal = (25.0, 25.0, 45.0), (175.0, 175.0, 45.0)
    full = _planner(voxel_map, energy_model, checker, connectivity=26).plan(start, goal)
    axis = _planner(voxel_map, energy_model, checker, connectivity=6).plan(start, goal)
    assert full.success and axis.success
    assert axis.distance_m > full.distance_m


def test_unreachable_goal_fails_cleanly(energy_model: EnergyModel) -> None:
    """A goal walled off on every side must be reported, not searched forever."""
    box = (
        Building(0, 200.0, 150.0, 210.0, 250.0, 300.0),
        Building(1, 250.0, 150.0, 260.0, 250.0, 300.0),
        Building(2, 200.0, 150.0, 260.0, 160.0, 300.0),
        Building(3, 200.0, 240.0, 260.0, 250.0, 300.0),
    )
    voxel_map = _world(buildings=box)
    search = _planner(voxel_map, energy_model)
    result = search.plan((50.0, 50.0, 45.0), (230.0, 200.0, 45.0))
    assert not result.success
    assert result.failure_reason


def test_expansion_budget_is_respected(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    search = _planner(voxel_map, energy_model, cls=Dijkstra3D, max_expansions=200)
    result = search.plan((25.0, 25.0, 45.0), (375.0, 375.0, 45.0))
    assert not result.success
    assert "budget" in result.failure_reason
    assert result.expanded_nodes <= 200


def test_planner_avoids_high_risk_regions(energy_model: EnergyModel) -> None:
    """The risk field must actually bend the path, not just ride along in the cost."""
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    # A costly PATCH, not a band: a band spanning the whole map would leave no
    # alternative and the test would prove nothing.
    voxel_map.risk[10:20, 10:20, :] = 1.0
    checker = _checker(voxel_map, energy_model)
    start, goal = (150.0, 50.0, 45.0), (150.0, 250.0, 45.0)

    avoiding = AStar3D(voxel_map, energy_model, checker,
                       weights=CostWeights(w_energy=1.0, w_time=0.2, w_risk=8.0)
                       ).plan(start, goal)
    indifferent = AStar3D(voxel_map, energy_model, checker,
                          weights=CostWeights(w_energy=1.0, w_time=0.2, w_risk=0.0)
                          ).plan(start, goal)
    assert avoiding.success and indifferent.success
    assert avoiding.risk_accum < indifferent.risk_accum
    assert avoiding.distance_m >= indifferent.distance_m - 1e-6


def test_result_is_serialisable(energy_model: EnergyModel) -> None:
    import json

    voxel_map = _world(size=(200.0, 200.0, 100.0))
    result = _planner(voxel_map, energy_model).plan((25.0, 25.0, 45.0),
                                                    (175.0, 175.0, 45.0))
    json.dumps(result.as_dict())
    assert result.waypoint_count == len(result.path)
    assert result.mean_speed > 0.0


def test_build_planner_variants(config: dict, energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(200.0, 200.0, 100.0))
    assert isinstance(build_planner(config, voxel_map, energy_model,
                                    variant="dijkstra"), Dijkstra3D)
    assert isinstance(build_planner(config, voxel_map, energy_model,
                                    variant="weighted_astar"), WeightedAStar3D)
    with pytest.raises(ValueError):
        build_planner(config, voxel_map, energy_model, variant="nonsense")
    with pytest.raises(NotImplementedError):
        build_planner(config, voxel_map, energy_model, variant="bp_lha")


# =========================================================================== #
# D. Scenario 1 -- open environment
# =========================================================================== #
def test_scenario1_open_environment_finds_a_path(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    search = _planner(voxel_map, energy_model)
    start, goal = (50.0, 50.0, 45.0), (350.0, 350.0, 45.0)
    result = search.plan(start, goal)

    assert result.success, result.failure_reason
    assert result.path[0] == voxel_map.world_to_index(start)
    assert result.path[-1] == voxel_map.world_to_index(goal)
    assert result.energy_wh > 0.0
    assert result.duration_s > 0.0

    straight = float(np.linalg.norm(np.array(goal) - np.array(start)))
    # With nothing in the way the grid path is within a few percent of the line.
    assert result.distance_m >= straight - 1e-6
    assert result.distance_m < 1.10 * straight


def test_scenario1_every_waypoint_satisfies_the_constraints(
    energy_model: EnergyModel,
) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    checker = _checker(voxel_map, energy_model, min_agl=30.0, max_altitude=100.0)
    result = _planner(voxel_map, energy_model, checker).plan((50.0, 50.0, 45.0),
                                                             (350.0, 350.0, 45.0))
    assert result.success
    for index in result.path:
        assert checker.is_valid_voxel(index)
        assert voxel_map.height_agl(index) >= 30.0 - 1e-6
        assert float(voxel_map.index_to_world(index)[2]) <= 100.0 + 1e-6


def test_scenario1_steps_are_all_neighbours(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    result = _planner(voxel_map, energy_model).plan((25.0, 25.0, 45.0),
                                                    (275.0, 275.0, 45.0))
    assert result.success
    for a, b in zip(result.path, result.path[1:]):
        assert max(abs(b[i] - a[i]) for i in range(3)) == 1


# =========================================================================== #
# E. Scenario 2 -- building obstacles
# =========================================================================== #
def test_scenario2_path_detours_around_a_wall(energy_model: EnergyModel) -> None:
    """A wall taller than the ceiling forces a horizontal detour through the gap."""
    wall = _wall(((0.0, 260.0), (300.0, 400.0)))
    voxel_map = _world(buildings=wall)
    checker = _checker(voxel_map, energy_model, min_agl=30.0, max_altitude=100.0)
    search = _planner(voxel_map, energy_model, checker)
    start, goal = (100.0, 100.0, 45.0), (300.0, 100.0, 45.0)
    result = search.plan(start, goal)

    assert result.success, result.failure_reason
    straight = float(np.linalg.norm(np.array(goal) - np.array(start)))
    assert result.distance_m > 1.5 * straight, "the path did not detour"

    # and it went through the gap
    ys = [float(voxel_map.index_to_world(i)[1]) for i in result.path]
    assert max(ys) > 250.0


def test_scenario2_path_never_enters_a_building(energy_model: EnergyModel) -> None:
    wall = _wall(((0.0, 260.0), (300.0, 400.0)))
    voxel_map = _world(buildings=wall)
    checker = _checker(voxel_map, energy_model)
    result = _planner(voxel_map, energy_model, checker).plan((100.0, 100.0, 45.0),
                                                             (300.0, 100.0, 45.0))
    assert result.success
    for index in result.path:
        assert not voxel_map.is_occupied(index)
        assert checker.collision_free(index)


def test_scenario2_flies_over_a_low_building_instead_of_around(
    energy_model: EnergyModel,
) -> None:
    """When the obstacle is below the ceiling, climbing over it should win."""
    low_wall = _wall(((0.0, 400.0),), height=60.0)
    voxel_map = _world(buildings=low_wall)
    checker = _checker(voxel_map, energy_model, min_agl=30.0, max_altitude=110.0)
    result = _planner(voxel_map, energy_model, checker).plan((100.0, 200.0, 45.0),
                                                             (300.0, 200.0, 45.0))
    assert result.success
    altitudes = [float(voxel_map.index_to_world(i)[2]) for i in result.path]
    assert max(altitudes) > 60.0, "the path should have climbed over the wall"
    ys = [float(voxel_map.index_to_world(i)[1]) for i in result.path]
    assert max(ys) - min(ys) < 120.0, "it should not have gone around as well"


def test_scenario2_clearance_widens_the_corridor(energy_model: EnergyModel) -> None:
    """A bigger safety envelope must make the same gap harder or impossible."""
    wall = _wall(((0.0, 240.0), (280.0, 400.0)))     # a 40 m gap
    voxel_map = _world(buildings=wall)
    start, goal = (100.0, 100.0, 45.0), (300.0, 100.0, 45.0)

    tight = _planner(voxel_map, energy_model,
                     _checker(voxel_map, energy_model, clearance=0.0)).plan(start, goal)
    padded = _planner(voxel_map, energy_model,
                      _checker(voxel_map, energy_model, clearance=25.0)).plan(start, goal)
    assert tight.success
    assert (not padded.success) or padded.distance_m >= tight.distance_m


# =========================================================================== #
# F. Scenario 3 -- low battery
# =========================================================================== #
def _uav_with(config: dict, soc: float, position=(50.0, 50.0, 5.0)) -> UAVState:
    uav = UAVState.from_config(config, uav_id=0, home_base=position, position=position)
    uav.battery.reset(soc)
    return uav


def test_scenario3_low_battery_task_is_refused(config: dict,
                                               energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    checker = _checker(voxel_map, energy_model)
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model, checker), unload_time=20.0)
    task = Task(task_id=0, location=np.array([350.0, 350.0, 45.0]),
                payload_weight=2.0, priority=1, deadline=3600.0)

    healthy = engine.plan(_uav_with(config, 1.0), task)
    assert healthy.feasible, healthy.failure_reason

    # Derive the threshold from the plan instead of guessing a SoC: the round trip
    # needs `energy_total + reserve`, so anything below that must be refused.
    required = healthy.energy_total_wh + healthy.reserve_wh
    capacity = healthy.reserve_wh / config["uav"]["battery"]["reserve_soc"]
    starved = engine.plan(_uav_with(config, (required - 2.0) / capacity), task)
    assert not starved.feasible
    assert starved.margin_wh < 0.0 or "batter" in starved.failure_reason.lower()


def test_scenario3_refusal_names_the_reason(config: dict,
                                            energy_model: EnergyModel) -> None:
    """A refusal must say whether geometry or energy was the blocker."""
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    search = _planner(voxel_map, energy_model)
    result = search.plan((50.0, 50.0, 45.0), (350.0, 350.0, 45.0),
                         payload_weight=2.0, start_energy_wh=108.0,
                         reserve_energy_wh=104.0, home=(50.0, 50.0, 45.0))
    assert not result.success
    assert "battery budget" in result.failure_reason
    assert "reserve" in result.failure_reason


def test_scenario3_overweight_task_is_refused_before_searching(
    config: dict, energy_model: EnergyModel
) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    uav = _uav_with(config, 1.0)
    heavy = Task(task_id=2, location=np.array([200.0, 200.0, 45.0]),
                 payload_weight=uav.maximum_payload + 2.0, priority=1, deadline=3600.0)
    verdict = engine.plan(uav, heavy)
    assert not verdict
    assert "capacity" in verdict.failure_reason
    assert verdict.expanded_nodes == 0, "capacity must be checked before any search"


def test_scenario3_reserve_is_never_planned_into(config: dict,
                                                 energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    uav = _uav_with(config, 1.0)
    task = Task(task_id=3, location=np.array([350.0, 350.0, 45.0]),
                payload_weight=3.0, priority=1, deadline=3600.0)
    plan = engine.plan(uav, task)
    assert plan.feasible
    assert plan.energy_total_wh + plan.reserve_wh <= uav.remaining_energy + 1e-9
    assert plan.margin_wh >= 0.0


def test_scenario3_search_prunes_states_below_the_reserve(
    config: dict, energy_model: EnergyModel
) -> None:
    """Constraint (4) must act inside the search, not as a post-hoc filter."""
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    search = _planner(voxel_map, energy_model)
    start, goal, home = (50.0, 50.0, 45.0), (350.0, 350.0, 45.0), (50.0, 50.0, 45.0)
    generous = search.plan(start, goal, start_energy_wh=520.0,
                           reserve_energy_wh=104.0, home=home)
    assert generous.success

    # One-way plus the straight-line trip home is the true requirement; a budget
    # just under it must be pruned inside the search.
    home_index = search.constraints.snap_to_flyable(voxel_map.world_to_index(home))
    back = search.constraints.return_energy_estimate(
        voxel_map.world_to_index(goal), home_index, energy_model.config.empty_mass
    )
    starved = search.plan(start, goal,
                          start_energy_wh=104.0 + generous.energy_wh + back - 1.0,
                          reserve_energy_wh=104.0, home=home)
    assert not starved.success
    assert "battery" in starved.failure_reason


# =========================================================================== #
# G. Scenario 4 -- high payload
# =========================================================================== #
def test_scenario4_energy_rises_with_payload(energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    search = _planner(voxel_map, energy_model)
    start, goal = (50.0, 50.0, 45.0), (350.0, 350.0, 45.0)
    energies = []
    for payload in (0.0, 1.0, 2.5, 5.0):
        result = search.plan(start, goal, payload_weight=payload,
                             mission_state=MissionState.DELIVERY)
        assert result.success
        energies.append(result.energy_wh)
    assert energies == sorted(energies)
    assert all(b > a for a, b in zip(energies, energies[1:]))
    assert energies[-1] > 1.2 * energies[0]


def test_scenario4_the_return_leg_is_cheaper_than_the_outbound(
    config: dict, energy_model: EnergyModel
) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    uav = _uav_with(config, 1.0)
    task = Task(task_id=0, location=np.array([350.0, 350.0, 45.0]),
                payload_weight=5.0, priority=1, deadline=3600.0)
    plan = engine.plan(uav, task)
    assert plan.feasible
    assert plan.energy_out_wh > plan.energy_return_wh
    # similar geometry, so the whole difference is the cargo
    assert abs(plan.distance_out_m - plan.distance_return_m) < 0.35 * plan.distance_out_m


def test_scenario4_return_phase_ignores_the_payload_argument(
    energy_model: EnergyModel,
) -> None:
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    search = _planner(voxel_map, energy_model)
    start, goal = (250.0, 250.0, 45.0), (50.0, 50.0, 45.0)
    empty = search.plan(start, goal, payload_weight=0.0,
                        mission_state=MissionState.RETURN)
    claimed = search.plan(start, goal, payload_weight=5.0,
                         mission_state=MissionState.RETURN)
    assert empty.success and claimed.success
    assert abs(empty.energy_wh - claimed.energy_wh) < 1e-9


def test_scenario4_payload_shrinks_the_reachable_set(config: dict,
                                                     energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    search = _planner(voxel_map, energy_model)
    start, goal, home = (50.0, 50.0, 45.0), (350.0, 350.0, 45.0), (50.0, 50.0, 45.0)

    # Measure both requirements first, then pick a budget strictly between them --
    # that is precisely the range where the payload alone decides feasibility.
    unlimited = dict(reserve_energy_wh=0.0)
    light_need = search.plan(start, goal, payload_weight=0.0, **unlimited).energy_wh
    heavy_need = search.plan(start, goal, payload_weight=5.0, **unlimited).energy_wh
    assert heavy_need > light_need
    home_index = search.constraints.snap_to_flyable(voxel_map.world_to_index(home))
    back = search.constraints.return_energy_estimate(
        voxel_map.world_to_index(goal), home_index, energy_model.config.empty_mass
    )
    # out + return + reserve is the true requirement; the return leg is empty in
    # both cases, so only the outbound half differs.
    budget = 104.0 + back + 0.5 * (light_need + heavy_need)

    kwargs = dict(start_energy_wh=budget, reserve_energy_wh=104.0, home=home)
    light = search.plan(start, goal, payload_weight=0.0, **kwargs)
    heavy = search.plan(start, goal, payload_weight=5.0, **kwargs)
    assert light.success
    assert not heavy.success, "a heavy parcel must run out of battery sooner"


# =========================================================================== #
# H. plan_path and the full chain
# =========================================================================== #
def test_plan_path_endpoints_are_the_depot_and_the_parcel(
    config: dict, energy_model: EnergyModel
) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    uav = _uav_with(config, 1.0)
    task = Task(task_id=0, location=np.array([350.0, 350.0, 45.0]),
                payload_weight=2.0, priority=1, deadline=3600.0)
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    plan = engine.plan(uav, task)
    assert plan.feasible
    assert np.allclose(plan.outbound[0], uav.position)
    assert np.allclose(plan.outbound[-1], task.location)
    assert np.allclose(plan.inbound[0], task.location)
    assert np.allclose(plan.inbound[-1], uav.home_base)
    assert len(plan.path) == len(plan.outbound) + len(plan.inbound) - 1


def test_plan_path_totals_add_up(config: dict, energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    plan = engine.plan(
        _uav_with(config, 1.0),
        Task(task_id=0, location=np.array([300.0, 300.0, 45.0]),
             payload_weight=2.0, priority=1, deadline=3600.0),
    )
    assert plan.feasible
    assert abs(plan.energy_total_wh
               - (plan.energy_out_wh + plan.energy_hover_wh
                  + plan.energy_return_wh)) < 1e-9
    assert abs(plan.distance_total_m
               - (plan.distance_out_m + plan.distance_return_m)) < 1e-9
    assert plan.duration_hover_s == 20.0
    assert plan.expanded_nodes > 0
    import json

    json.dumps(plan.as_dict())


def test_plan_path_one_way_mode(config: dict, energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(400.0, 400.0, 120.0))
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    plan = engine.plan(
        _uav_with(config, 1.0),
        Task(task_id=0, location=np.array([300.0, 300.0, 45.0]),
             payload_weight=2.0, priority=1, deadline=3600.0),
        plan_return=False,
    )
    assert plan.feasible
    assert plan.inbound == []
    assert plan.energy_return_wh == 0.0


def test_plan_path_module_function(config: dict, energy_model: EnergyModel) -> None:
    voxel_map = _world(size=(300.0, 300.0, 100.0))
    uav = _uav_with(config, 1.0, position=(25.0, 25.0, 5.0))
    task = Task(task_id=0, location=np.array([250.0, 250.0, 45.0]),
                payload_weight=1.5, priority=1, deadline=3600.0)
    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    plan = plan_path(voxel_map, uav, task, planner=engine)
    assert plan.feasible
    assert plan.task_id == 0 and plan.uav_id == 0
    with pytest.raises(ValueError):
        plan_path(voxel_map, uav, task)      # neither cfg nor planner


def test_full_chain_task_to_uav_to_path(config: dict, energy_model: EnergyModel) -> None:
    """Task -> UAV selection -> 3D A* -> delivery path, the Stage-4 acceptance flow."""
    from task_planning import MultiUAVManager, build_assigner

    voxel_map = _world(size=(400.0, 400.0, 120.0))
    fleet = MultiUAVManager([
        UAVState.from_config(config, uav_id=0, home_base=(50.0, 50.0, 5.0),
                             position=(50.0, 50.0, 5.0)),
        UAVState.from_config(config, uav_id=1, home_base=(350.0, 50.0, 5.0),
                             position=(350.0, 50.0, 5.0)),
    ])
    tasks = [
        Task(task_id=0, location=np.array([100.0, 300.0, 45.0]), payload_weight=1.5,
             priority=2, deadline=3600.0),
        Task(task_id=1, location=np.array([320.0, 300.0, 45.0]), payload_weight=2.5,
             priority=1, deadline=3600.0),
    ]

    allocation = build_assigner(config, energy_model).assign(fleet, tasks)
    assert allocation.assigned_count == 2

    engine = PathPlanner(voxel_map, energy_model,
                         _planner(voxel_map, energy_model), unload_time=20.0)
    for task in tasks:
        uav_id = allocation.uav_of(task.task_id)
        assert uav_id is not None
        plan = engine.plan(fleet[uav_id], task)
        assert plan.feasible, plan.failure_reason
        assert plan.uav_id == uav_id and plan.task_id == task.task_id
        # the planned path is at least as long as the straight-line estimate
        straight = float(np.linalg.norm(task.location - fleet[uav_id].home_base))
        assert plan.distance_out_m >= straight - 1e-6


def test_path_figure_renders(config: dict, energy_model: EnergyModel,
                             small_city, tmp_path) -> None:  # noqa: ANN001
    from evaluation.visualization import save_path_figure

    checker = ConstraintChecker.from_config(config, small_city.voxel_map, energy_model)
    engine = PathPlanner(small_city.voxel_map, energy_model,
                         AStar3D(small_city.voxel_map, energy_model, checker),
                         unload_time=20.0)
    uav = UAVState.from_config(config, uav_id=0,
                               home_base=(60.0, 60.0, 5.0), position=(60.0, 60.0, 5.0))
    ground = small_city.terrain.height_at(320.0, 320.0)
    task = Task(task_id=0, location=np.array([320.0, 320.0, ground + 35.0]),
                payload_weight=1.0, priority=1, deadline=3600.0)
    plan = engine.plan(uav, task)
    figure = save_path_figure(small_city, plan, tmp_path / "path.png", dpi=60)
    assert figure.exists()
    assert figure.stat().st_size > 10_000
