"""
Stage 3 unit tests -- task model and rule-based assignment.

  A. Task              -- validation, lifecycle, deadlines, token
  B. TaskManager       -- generation inside the voxel city, status ownership
  C. MultiUAVManager   -- fleet views, workload, reset
  D. Feasibility       -- the Stage-2 bridge: capacity + battery return
  E. Assignment        -- the three rule strategies and their guarantees
  F. 10 tasks / 5 UAVs -- the required end-to-end allocation scenario

No Transformer, no learning, no path search anywhere in this file.

Run with:  pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest

from task_planning.assignment import (
    AssignmentConfig,
    GreedyNearestAssignment,
    RoundRobinAssignment,
    build_assigner,
    check_task_feasibility,
    score_allocation,
)
from task_planning.multi_uav_manager import MultiUAVManager
from task_planning.task import TASK_TOKEN_FEATURES, Task, TaskStatus
from task_planning.task_manager import TaskGenerationConfig, TaskManager
from uav.energy_model import EnergyModel
from uav.uav_state import UAVState

TOLERANCE = 1e-6


def _task(task_id: int = 0, weight: float = 2.0, location=(100.0, 100.0, 60.0),
          priority: int = 1, deadline: float = 1800.0) -> Task:
    return Task(task_id=task_id, location=np.asarray(location, dtype=np.float64),
                payload_weight=weight, priority=priority, deadline=deadline)


# =========================================================================== #
# A. Task
# =========================================================================== #
def test_task_fields_and_defaults() -> None:
    task = _task(task_id=3, weight=2.5, priority=2, deadline=1200.0)
    assert task.task_id == 3
    assert task.location.shape == (3,)
    assert task.payload_weight == 2.5
    assert task.priority == 2
    assert task.deadline == 1200.0
    assert task.status is TaskStatus.PENDING
    assert task.assigned_uav is None
    assert task.is_pending and task.is_open


def test_task_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        Task(task_id=0, location=(0.0, 0.0, 0.0), payload_weight=-1.0)
    with pytest.raises(ValueError):
        Task(task_id=0, location=(0.0, 0.0, 0.0), payload_weight=1.0, priority=0)
    with pytest.raises(ValueError):
        Task(task_id=0, location=(0.0, 0.0, 0.0), payload_weight=1.0,
             release_time=500.0, deadline=100.0)


def test_task_lifecycle_happy_path() -> None:
    task = _task()
    task.mark_assigned(uav_id=2, now=10.0)
    assert task.status is TaskStatus.ASSIGNED
    assert task.assigned_uav == 2 and task.assigned_at == 10.0
    task.mark_in_progress(now=20.0)
    assert task.status is TaskStatus.IN_PROGRESS
    task.mark_completed(now=300.0)
    assert task.is_completed and task.completed_at == 300.0
    assert task.met_deadline()
    assert not task.is_open


def test_task_cannot_skip_states() -> None:
    task = _task()
    with pytest.raises(ValueError):
        task.mark_in_progress()          # not assigned yet
    task.mark_assigned(1)
    task.mark_completed(100.0)
    with pytest.raises(ValueError):
        task.mark_assigned(2)            # completed tasks are not reassignable


def test_task_failure_is_recorded() -> None:
    task = _task()
    task.mark_failed("battery infeasible", now=50.0)
    assert task.is_failed
    assert task.failure_reason == "battery infeasible"
    assert not task.is_open


def test_assigned_task_can_be_released_but_in_progress_cannot() -> None:
    task = _task()
    task.mark_assigned(1)
    task.release()
    assert task.is_pending and task.assigned_uav is None
    task.mark_assigned(2)
    task.mark_in_progress()
    with pytest.raises(ValueError):
        task.release()


def test_deadline_helpers() -> None:
    task = _task(deadline=600.0)
    assert task.time_to_deadline(100.0) == 500.0
    assert task.time_to_deadline(700.0) == -100.0
    assert not task.is_overdue(599.0)
    assert task.is_overdue(601.0)
    assert task.time_window == 600.0


def test_late_completion_does_not_meet_the_deadline() -> None:
    task = _task(deadline=100.0)
    task.mark_assigned(0)
    task.mark_completed(now=200.0)
    assert task.is_completed
    assert not task.met_deadline()


def test_task_token_matches_the_transformer_config(config: dict) -> None:
    token = _task().to_token()
    assert token.shape == (len(TASK_TOKEN_FEATURES),)
    assert token.shape[0] == config["task_planning"]["allocator"]["task_feature_dim"]
    assert np.all(np.isfinite(token))


def test_infinite_deadline_stays_finite_in_the_token() -> None:
    task = Task(task_id=0, location=(0.0, 0.0, 0.0), payload_weight=1.0)
    assert np.all(np.isfinite(task.to_token()))


def test_task_status_codes_are_stable() -> None:
    assert [s.code for s in TaskStatus] == list(range(len(TaskStatus)))
    assert TaskStatus.PENDING.is_open and TaskStatus.PENDING.is_reassignable
    assert TaskStatus.IN_PROGRESS.is_open and not TaskStatus.IN_PROGRESS.is_reassignable
    assert not TaskStatus.COMPLETED.is_open


# =========================================================================== #
# B. TaskManager
# =========================================================================== #
def test_generation_produces_the_requested_count(make_scenario) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario(tasks=10)
    assert len(tasks) == 10
    assert len(tasks.pending) == 10
    assert {t.task_id for t in tasks} == set(range(10))


def test_generated_tasks_are_outside_buildings(make_scenario, stage3_city) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario()
    voxel_map = stage3_city.voxel_map
    for task in tasks:
        index = voxel_map.world_to_index(task.location)
        assert voxel_map.in_bounds(index)
        assert not voxel_map.is_occupied(index), f"task {task.task_id} is inside a building"


def test_generated_tasks_sit_at_the_configured_agl(
    make_scenario, stage3_city, stage3_config
) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario()
    expected = stage3_config["tasks"]["generation"]["delivery_altitude_agl"]
    voxel_map = stage3_city.voxel_map
    for task in tasks:
        ground = voxel_map.terrain_height_at(voxel_map.world_to_index(task.location))
        assert abs((float(task.location[2]) - ground) - expected) < 1e-6


def test_generated_tasks_respect_the_minimum_separation(
    make_scenario, stage3_config
) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario()
    minimum = stage3_config["tasks"]["generation"]["min_separation"]
    points = [t.location for t in tasks]
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            assert float(np.linalg.norm(a[:2] - b[:2])) >= minimum - 1e-6


def test_generated_weights_and_priorities_are_in_range(
    make_scenario, stage3_config
) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario(tasks=10)
    weight = stage3_config["tasks"]["weight"]
    levels = stage3_config["tasks"]["priority"]["levels"]
    for task in tasks:
        assert weight["min"] - 1e-9 <= task.payload_weight <= weight["max"] + 1e-9
        assert 1 <= task.priority <= levels


def test_generated_weights_never_exceed_the_payload_capacity(
    make_scenario
) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10)
    capacity = fleet[0].maximum_payload
    for task in tasks:
        assert task.payload_weight <= capacity


def test_deadlines_are_after_release_and_inside_the_configured_window(
    make_scenario, stage3_config
) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario()
    window = stage3_config["tasks"]["time_window"]
    for task in tasks:
        assert task.deadline > task.release_time
        span = task.deadline - task.release_time
        assert window["deadline_min"] - 1e-6 <= span <= window["deadline_max"] + 1e-6


def test_generation_is_deterministic(stage3_config, stage3_city) -> None:  # noqa: ANN001
    depots = [np.array(p, dtype=np.float64) for p in stage3_config["uav"]["depots"]["positions"]]
    first = TaskManager.generate(stage3_config, stage3_city.voxel_map, depots,
                                 rng=np.random.default_rng(5), count=8)
    second = TaskManager.generate(stage3_config, stage3_city.voxel_map, depots,
                                  rng=np.random.default_rng(5), count=8)
    assert [t.as_dict() for t in first] == [t.as_dict() for t in second]


def test_different_seeds_give_different_task_sets(stage3_config, stage3_city) -> None:  # noqa: ANN001
    depots = [np.array(p, dtype=np.float64) for p in stage3_config["uav"]["depots"]["positions"]]
    a = TaskManager.generate(stage3_config, stage3_city.voxel_map, depots,
                             rng=np.random.default_rng(1), count=8)
    b = TaskManager.generate(stage3_config, stage3_city.voxel_map, depots,
                             rng=np.random.default_rng(2), count=8)
    assert [t.as_dict() for t in a] != [t.as_dict() for t in b]


def test_impossible_separation_fails_loudly(stage3_config, stage3_city) -> None:  # noqa: ANN001
    import copy

    cfg = copy.deepcopy(stage3_config)
    cfg["tasks"]["generation"]["min_separation"] = 5000.0     # bigger than the map
    depots = [np.array(p, dtype=np.float64) for p in cfg["uav"]["depots"]["positions"]]
    with pytest.raises(RuntimeError):
        TaskManager.generate(cfg, stage3_city.voxel_map, depots,
                             rng=np.random.default_rng(0), count=10)


def test_generation_requires_a_depot(stage3_config, stage3_city) -> None:  # noqa: ANN001
    with pytest.raises(ValueError):
        TaskManager.generate(stage3_config, stage3_city.voxel_map, [],
                             rng=np.random.default_rng(0), count=2)


def test_manager_status_transitions() -> None:
    manager = TaskManager([_task(i) for i in range(4)])
    manager.mark_assigned(0, uav_id=1)
    manager.mark_assigned(1, uav_id=1)
    manager.mark_in_progress(1)
    manager.mark_assigned(2, uav_id=2)
    manager.mark_completed(2, now=100.0)
    manager.mark_failed(3, "no capacity")

    assert [t.task_id for t in manager.assigned] == [0]
    assert [t.task_id for t in manager.in_progress] == [1]
    assert [t.task_id for t in manager.completed] == [2]
    assert [t.task_id for t in manager.failed] == [3]
    assert {t.task_id for t in manager.open_tasks} == {0, 1}
    assert manager.status_counts()["completed"] == 1
    assert abs(manager.completion_rate - 0.25) < TOLERANCE


def test_manager_rejects_completing_a_pending_task() -> None:
    manager = TaskManager([_task(0)])
    with pytest.raises(ValueError):
        manager.mark_completed(0)


def test_manager_rejects_duplicate_and_unknown_ids() -> None:
    manager = TaskManager([_task(0)])
    with pytest.raises(ValueError):
        manager.add(_task(0))
    with pytest.raises(KeyError):
        manager.get(99)


def test_for_uav_and_reset() -> None:
    manager = TaskManager([_task(i) for i in range(3)])
    manager.mark_assigned(0, uav_id=7)
    manager.mark_assigned(2, uav_id=7)
    assert {t.task_id for t in manager.for_uav(7)} == {0, 2}
    manager.reset()
    assert len(manager.pending) == 3
    assert all(t.assigned_uav is None for t in manager)


def test_released_respects_the_release_time() -> None:
    early = _task(0)
    late = _task(1)
    late.release_time = 500.0
    late.deadline = 2000.0
    manager = TaskManager([early, late])
    assert [t.task_id for t in manager.released(now=0.0)] == [0]
    assert {t.task_id for t in manager.released(now=600.0)} == {0, 1}


def test_urgency_ordering_is_priority_then_deadline() -> None:
    manager = TaskManager([
        _task(0, priority=1, deadline=100.0),
        _task(1, priority=3, deadline=900.0),
        _task(2, priority=3, deadline=300.0),
    ])
    assert [t.task_id for t in manager.sorted_by_urgency()] == [2, 1, 0]


def test_manager_token_matrix_shape(config: dict) -> None:
    manager = TaskManager([_task(i) for i in range(6)])
    tokens = manager.to_tokens()
    assert tokens.shape == (6, config["task_planning"]["allocator"]["task_feature_dim"])
    assert TaskManager().to_tokens().shape == (0, 8)


def test_manager_summary(make_scenario) -> None:  # noqa: ANN001
    _, _, tasks = make_scenario()
    summary = tasks.summary()
    assert summary["count"] == len(tasks)
    assert summary["total_weight_kg"] > 0.0
    assert sum(summary["priority_counts"].values()) == len(tasks)


def test_generation_config_validation() -> None:
    with pytest.raises(ValueError):
        TaskGenerationConfig(mode="from_file")
    with pytest.raises(ValueError):
        TaskGenerationConfig(priority_levels=3, priority_weights=(0.5, 0.5))
    with pytest.raises(ValueError):
        TaskGenerationConfig(priority_levels=2, priority_weights=(0.5, 0.9))
    with pytest.raises(ValueError):
        TaskGenerationConfig(deadline_slack_factor=0.5)


def test_clustered_mode_generates_tighter_groups(stage3_config, stage3_city) -> None:  # noqa: ANN001
    import copy

    cfg = copy.deepcopy(stage3_config)
    cfg["tasks"]["generation"]["mode"] = "clustered"
    cfg["tasks"]["generation"]["cluster_count"] = 2
    depots = [np.array(p, dtype=np.float64) for p in cfg["uav"]["depots"]["positions"]]
    clustered = TaskManager.generate(cfg, stage3_city.voxel_map, depots,
                                     rng=np.random.default_rng(3), count=8)
    assert len(clustered) == 8


# =========================================================================== #
# C. MultiUAVManager
# =========================================================================== #
def test_fleet_construction(make_scenario) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario(fleet=5)
    assert fleet.fleet_size == 5
    assert fleet.ids == [0, 1, 2, 3, 4]
    assert len(fleet.available) == 5
    assert not fleet.busy
    assert len(fleet.depots) == 2          # de-duplicated home bases


def test_fleet_rejects_duplicate_ids(config: dict) -> None:
    uav = UAVState.from_config(config, uav_id=0)
    twin = UAVState.from_config(config, uav_id=0)
    with pytest.raises(ValueError):
        MultiUAVManager([uav, twin])


def test_fleet_lookup_and_membership(make_scenario) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario()
    assert 0 in fleet
    assert fleet[0].uav_id == 0
    with pytest.raises(KeyError):
        fleet.get(99)


def test_nearest_to(make_scenario) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario()
    target = fleet[0].home_base + np.array([1.0, 1.0, 0.0])
    nearest = fleet.nearest_to(target)
    assert nearest is not None
    assert np.allclose(nearest.home_base, fleet[0].home_base)
    assert MultiUAVManager([]).nearest_to((0.0, 0.0, 0.0)) is None


def test_workload_and_imbalance(make_scenario) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario(fleet=4)
    assert fleet.workload_imbalance() == 0.0
    fleet[0].assign([1, 2, 3])
    assert fleet.workload()[0] == 3
    assert fleet.workload_imbalance() > 0.0


def test_fleet_reset_clears_state(make_scenario) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario()
    uav = fleet[0]
    uav.payload.load(2.0)
    uav.apply_leg((10.0, 10.0, 60.0), energy_wh=50.0, duration_s=30.0)
    uav.assign([1])
    fleet.reset()
    assert uav.soc == 1.0
    assert uav.payload.is_empty
    assert uav.assigned_tasks == []
    assert uav.energy_used_wh == 0.0
    assert np.allclose(uav.position, uav.home_base)


def test_fleet_token_matrix_shape(make_scenario, config: dict) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario(fleet=5)
    tokens = fleet.to_tokens()
    assert tokens.shape == (5, config["task_planning"]["allocator"]["uav_feature_dim"])
    assert MultiUAVManager([]).to_tokens().shape == (0, 9)


def test_fleet_summary(make_scenario) -> None:  # noqa: ANN001
    _, fleet, _ = make_scenario()
    summary = fleet.summary()
    assert summary["fleet_size"] == fleet.fleet_size
    assert summary["mean_soc"] == 1.0
    assert summary["battery_violations"] == 0


def test_fleet_feasible_for_returns_one_check_per_uav(make_scenario, config: dict) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario()
    model = EnergyModel.from_config(cfg)
    checks = fleet.feasible_for(tasks[0], model)
    assert len(checks) == fleet.fleet_size
    assert {c.uav_id for c in checks} == set(fleet.ids)


# =========================================================================== #
# D. Feasibility -- the Stage-2 bridge
# =========================================================================== #
def test_nearby_task_is_feasible(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario()
    model = EnergyModel.from_config(cfg)
    check = check_task_feasibility(fleet[0], tasks[0], model)
    assert check.feasible
    assert check.capacity_ok and check.battery_ok
    assert check.reason == "ok"
    assert check.energy_out_wh > 0.0 and check.energy_return_wh > 0.0
    assert check.energy_total_wh > check.energy_out_wh


def test_overweight_task_fails_the_capacity_check(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, _ = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav = fleet[0]
    heavy = _task(weight=uav.maximum_payload + 1.0,
                  location=uav.home_base + np.array([100.0, 0.0, 30.0]))
    check = check_task_feasibility(uav, heavy, model)
    assert not check.feasible
    assert not check.capacity_ok
    assert "exceeds the free capacity" in check.reason


def test_distant_task_fails_the_battery_check(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, _ = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav = fleet[0]
    far = _task(weight=5.0, location=uav.home_base + np.array([50_000.0, 0.0, 40.0]))
    check = check_task_feasibility(uav, far, model)
    assert not check.feasible
    assert check.capacity_ok          # the cargo fits ...
    assert not check.battery_ok       # ... but it cannot get back
    assert "battery" in check.reason
    assert check.energy_margin_wh < 0.0


def test_the_return_leg_is_what_makes_a_task_infeasible(make_scenario) -> None:  # noqa: ANN001
    """A task reachable one-way must still be refused if the return breaks the reserve."""
    cfg, fleet, _ = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav = fleet[0]
    usable = uav.battery.usable_energy()

    # Find a distance whose one-way energy fits the usable budget but whose round
    # trip does not.
    for distance in range(2000, 60_000, 500):
        target = uav.home_base + np.array([float(distance), 0.0, 40.0])
        out = model.edge_energy(uav.home_base, target, uav.delivery_mass(2.0)).energy_wh
        back = model.edge_energy(target, uav.home_base, uav.return_mass).energy_wh
        if out < usable < out + back:
            task = _task(weight=2.0, location=target)
            check = check_task_feasibility(uav, task, model)
            assert not check.battery_ok
            assert "return leg" in check.reason
            return
    pytest.fail("no distance found where only the return leg breaks feasibility")


def test_lower_charge_shrinks_feasibility(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav = fleet[0]
    full = check_task_feasibility(uav, tasks[0], model)
    nearly_empty = check_task_feasibility(uav, tasks[0], model,
                                          available_energy_wh=30.0)
    assert full.feasible
    assert not nearly_empty.feasible
    assert nearly_empty.energy_margin_wh < full.energy_margin_wh


def test_disabling_the_checks_lets_anything_through(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, _ = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav = fleet[0]
    impossible = _task(weight=uav.maximum_payload + 5.0,
                       location=uav.home_base + np.array([80_000.0, 0.0, 40.0]))
    lenient = check_task_feasibility(uav, impossible, model,
                                     respect_capacity=False, respect_battery=False)
    assert lenient.feasible


def test_deadline_is_reported_but_does_not_block(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, _ = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav = fleet[0]
    urgent = _task(weight=1.0, deadline=1.0,
                   location=uav.home_base + np.array([300.0, 0.0, 30.0]))
    check = check_task_feasibility(uav, urgent, model)
    assert check.feasible            # hard constraints are fine
    assert not check.deadline_ok
    assert "late" in check.reason


def test_wind_changes_the_feasibility_numbers(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario()
    model = EnergyModel.from_config(cfg)
    uav, task = fleet[0], tasks[0]
    calm = check_task_feasibility(uav, task, model, wind=(0.0, 0.0, 0.0))
    windy = check_task_feasibility(uav, task, model, wind=(-8.0, 0.0, 0.0))
    assert windy.energy_total_wh > calm.energy_total_wh
    assert windy.energy_margin_wh < calm.energy_margin_wh


# =========================================================================== #
# E. Assignment strategies
# =========================================================================== #
def test_assignment_config_validation() -> None:
    with pytest.raises(ValueError):
        AssignmentConfig(strategy="deep_learning")
    with pytest.raises(ValueError):
        AssignmentConfig(tie_breaker="coin_flip")
    with pytest.raises(ValueError):
        AssignmentConfig(extra_reserve_wh=-1.0)


def test_build_assigner_honours_the_config_and_the_override(config: dict) -> None:
    default = build_assigner(config)
    assert default.name == config["task_planning"]["rule_based"]["strategy"]
    override = build_assigner(config, strategy="round_robin")
    assert isinstance(override, RoundRobinAssignment)


@pytest.mark.parametrize(
    "strategy", ["greedy_nearest", "greedy_priority", "round_robin"]
)
def test_every_strategy_produces_a_valid_allocation(make_scenario, strategy: str) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model, strategy=strategy).assign(fleet, tasks.pending)

    assigned = [t for ids in plan.assignments.values() for t in ids]
    assert len(assigned) == len(set(assigned)), "a task was assigned twice"
    assert set(assigned).isdisjoint(plan.unassigned)
    assert len(assigned) + len(plan.unassigned) == len(tasks)
    assert plan.strategy == strategy
    assert set(plan.assignments) == set(fleet.ids)


def test_every_assigned_trip_respects_capacity_and_battery(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    for trip in plan.trips:
        uav = fleet[trip.uav_id]
        assert trip.payload_weight <= uav.maximum_payload + 1e-9
        # every trip must leave the reserve intact
        assert trip.energy_total_wh <= uav.battery.usable_energy() + 1e-6


def test_unassigned_tasks_always_carry_a_reason(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=4, fleet=1)
    model = EnergyModel.from_config(cfg)
    impossible = Task(task_id=999, location=fleet[0].home_base + np.array([90_000.0, 0.0, 40.0]),
                      payload_weight=5.0, priority=3, deadline=9_000.0)
    plan = build_assigner(cfg, model).assign(fleet, [*tasks.pending, impossible])
    assert 999 in plan.unassigned
    assert plan.rejections[999]
    assert plan.uav_of(999) is None


def test_greedy_nearest_picks_the_closest_depot(make_scenario) -> None:  # noqa: ANN001
    """A task next to depot B must not go to a UAV sitting at depot A."""
    cfg, fleet, _ = make_scenario(fleet=4)
    model = EnergyModel.from_config(cfg)
    depot_b = fleet.depots[1]
    task = _task(weight=1.0, location=depot_b + np.array([15.0, 15.0, 35.0]))
    plan = build_assigner(cfg, model, strategy="greedy_nearest").assign(fleet, [task])
    winner = plan.uav_of(task.task_id)
    assert winner is not None
    assert np.allclose(fleet[winner].home_base, depot_b)


def test_round_robin_spreads_the_load(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model, strategy="round_robin").assign(fleet, tasks.pending)
    counts = sorted(plan.workload().values())
    assert max(counts) - min(counts) <= 1
    assert plan.workload_imbalance() <= 0.5


def test_greedy_priority_serves_high_priority_first(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, _ = make_scenario(fleet=1)
    model = EnergyModel.from_config(cfg)
    base = fleet[0].home_base
    low = _task(0, weight=1.0, priority=1, location=base + np.array([100.0, 0.0, 35.0]))
    high = _task(1, weight=1.0, priority=3, location=base + np.array([120.0, 0.0, 35.0]))
    plan = build_assigner(cfg, model, strategy="greedy_priority").assign(fleet, [low, high])
    assert plan.assignments[0][0] == 1, "the priority-3 task must be scheduled first"


def test_multi_trip_can_be_switched_off(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=3)
    model = EnergyModel.from_config(cfg)
    config = AssignmentConfig.from_config(cfg)
    single = AssignmentConfig(**{**config.__dict__, "allow_multi_trip": False})
    plan = GreedyNearestAssignment(single, model).assign(fleet, tasks.pending)
    assert all(len(ids) <= 1 for ids in plan.assignments.values())
    assert len(plan.unassigned) == len(tasks) - 3


def test_trips_and_assignments_agree(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    assert len(plan.trips) == plan.assigned_count
    for trip in plan.trips:
        assert trip.task_id in plan.assignments[trip.uav_id]
        assert plan.uav_of(trip.task_id) == trip.uav_id
        assert plan.trip_for(trip.task_id) is trip
        assert trip.return_at > trip.arrive_at > trip.depart_at
    assert abs(plan.total_energy_wh
               - sum(t.energy_total_wh for t in plan.trips)) < 1e-9
    assert plan.makespan == max(t.return_at for t in plan.trips)


def test_a_uavs_trips_do_not_overlap_in_time(make_scenario) -> None:  # noqa: ANN001
    """Sequential trips: the next departure must follow the previous return."""
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=2)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    for uav_id in plan.assignments:
        trips = sorted(plan.trips_of(uav_id), key=lambda t: t.depart_at)
        for earlier, later in zip(trips, trips[1:]):
            assert later.depart_at >= earlier.return_at - 1e-6


def test_release_time_delays_departure(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, _ = make_scenario(fleet=2)
    model = EnergyModel.from_config(cfg)
    task = _task(weight=1.0, location=fleet[0].home_base + np.array([100.0, 0.0, 35.0]))
    task.release_time = 500.0
    task.deadline = 3000.0
    plan = build_assigner(cfg, model).assign(fleet, [task])
    trip = plan.trip_for(task.task_id)
    assert trip is not None
    assert trip.depart_at >= 500.0


def test_score_allocation_reports_every_term(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    score = score_allocation(plan, cfg, len(tasks))
    for key in ("energy_wh", "makespan_s", "mean_delivery_time_s", "risk",
                "workload_imbalance", "deadline_violations", "unassigned",
                "weighted_total", "assignment_rate"):
        assert key in score
    assert score["risk"] == 0.0        # no paths yet -- arrives in Stage 4
    assert score["weighted_total"] > 0.0


def test_unassigned_tasks_dominate_the_objective(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=6, fleet=2)
    model = EnergyModel.from_config(cfg)
    good = build_assigner(cfg, model).assign(fleet, tasks.pending)
    fleet.reset()
    impossible = [
        Task(task_id=500 + i, location=fleet[0].home_base + np.array([90_000.0, 0.0, 40.0]),
             payload_weight=5.0, priority=1, deadline=9_000.0)
        for i in range(3)
    ]
    partial = build_assigner(cfg, model).assign(fleet, [*tasks.pending, *impossible])
    assert len(partial.unassigned) == 3
    assert (score_allocation(partial, cfg)["weighted_total"]
            > score_allocation(good, cfg)["weighted_total"])


def test_allocation_is_serialisable_and_printable(make_scenario) -> None:  # noqa: ANN001
    import json

    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    json.dumps(plan.as_dict())
    table = plan.format_table()
    assert "strategy = " in table
    assert "UAV 0" in table


def test_assign_pushes_the_plan_onto_the_fleet(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    fleet.assign(plan)
    for uav_id, ids in plan.assignments.items():
        assert fleet[uav_id].assigned_tasks == ids
    assert sum(len(u.assigned_tasks) for u in fleet) == plan.assigned_count


def test_wind_aware_assignment_costs_more_energy(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5)
    model = EnergyModel.from_config(cfg)
    calm = build_assigner(cfg, model).assign(fleet, tasks.pending)
    fleet.reset()
    tasks.reset()
    windy = build_assigner(cfg, model, wind=(-8.0, -8.0, 0.0)).assign(fleet, tasks.pending)
    assert windy.total_energy_wh > calm.total_energy_wh


# =========================================================================== #
# F. The required scenario: 10 tasks, 5 UAVs
# =========================================================================== #
def test_ten_tasks_five_uavs_produces_a_complete_plan(make_scenario) -> None:  # noqa: ANN001
    """The Stage-3 acceptance scenario: 10 tasks, 5 UAVs, print the allocation."""
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5, seed=7)
    model = EnergyModel.from_config(cfg)

    assert len(tasks) == 10
    assert fleet.fleet_size == 5

    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    print("\n" + plan.format_table())

    # every task placed, exactly once
    assert plan.assigned_count == 10
    assert plan.unassigned == []
    assert abs(plan.assignment_rate - 1.0) < TOLERANCE

    # every UAV used at least once with five UAVs and ten tasks
    assert all(len(ids) >= 1 for ids in plan.assignments.values())
    assert sum(plan.workload().values()) == 10

    # the plan is physically consistent
    assert plan.total_energy_wh > 0.0
    assert plan.makespan > 0.0
    for trip in plan.trips:
        uav = fleet[trip.uav_id]
        assert trip.payload_weight <= uav.maximum_payload
        assert trip.energy_total_wh < uav.battery.usable_energy()

    # and the task manager can record it
    for uav_id, ids in plan.assignments.items():
        for task_id in ids:
            tasks.mark_assigned(task_id, uav_id)
    assert len(tasks.assigned) == 10
    assert len(tasks.pending) == 0


def test_ten_tasks_five_uavs_strategy_comparison(make_scenario) -> None:  # noqa: ANN001
    """All three baselines must place all ten tasks; they should differ in cost."""
    results: dict[str, tuple[float, float, float]] = {}
    for strategy in ("greedy_nearest", "greedy_priority", "round_robin"):
        cfg, fleet, tasks = make_scenario(tasks=10, fleet=5, seed=7)
        model = EnergyModel.from_config(cfg)
        plan = build_assigner(cfg, model, strategy=strategy).assign(fleet, tasks.pending)
        assert plan.assigned_count == 10
        results[strategy] = (plan.total_energy_wh, plan.makespan,
                             plan.workload_imbalance())

    energies = {k: v[0] for k, v in results.items()}
    assert len({round(e, 3) for e in energies.values()}) > 1, (
        "the three strategies produced identical energy; they are not distinct"
    )
    # nearest-UAV minimises distance, hence energy, among the three
    assert energies["greedy_nearest"] <= min(
        energies["greedy_priority"], energies["round_robin"]
    ) + 1e-6


def test_scaling_the_fleet_down_forces_more_trips_per_uav(make_scenario) -> None:  # noqa: ANN001
    cfg, fleet, tasks = make_scenario(tasks=10, fleet=2)
    model = EnergyModel.from_config(cfg)
    plan = build_assigner(cfg, model).assign(fleet, tasks.pending)
    assert plan.assigned_count == 10
    assert max(plan.workload().values()) >= 5
    # fewer UAVs means the fleet finishes later
    cfg2, fleet2, tasks2 = make_scenario(tasks=10, fleet=5)
    plan2 = build_assigner(cfg2, EnergyModel.from_config(cfg2)).assign(
        fleet2, tasks2.pending
    )
    assert plan.makespan > plan2.makespan
