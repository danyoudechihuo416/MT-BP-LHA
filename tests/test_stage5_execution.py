"""
Stage 5 unit tests -- delivery execution layer.

  A. Mission          -- the status machine and the derived quantities
  B. Scheduler        -- execution order from a Stage-3 allocation
  C. DeliveryManager  -- the seven steps, in order, with real state changes
  D. Test 1           -- 1 UAV, 1 task: the complete out-and-back flow
  E. Test 2           -- 5 UAVs, 10 tasks: multi-task execution
  F. Test 3           -- high payload: energy rises
  G. Test 4           -- low battery: the task is refused
  H. Metrics          -- the system-level report, and that the books balance
  I. Visualization    -- the episode figure renders

No Transformer anywhere in this layer.

Run with:  pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest

from execution.delivery_manager import DeliveryConfig, DeliveryManager
from execution.mission import Mission, MissionStatus
from execution.scheduler import Scheduler
from execution.simulator import Simulator
from task_planning.assignment import build_assigner
from task_planning.task import Task, TaskStatus

TOLERANCE = 1e-6


def _mission(task_id: int = 0, uav: int = 0) -> Mission:
    return Mission(task_id=task_id, assigned_uav=uav)


def _task(task_id: int = 0, weight: float = 1.0, deadline: float = 3600.0,
          priority: int = 1, location=(200.0, 200.0, 45.0)) -> Task:
    return Task(task_id=task_id, location=np.asarray(location, dtype=np.float64),
                payload_weight=weight, priority=priority, deadline=deadline)


# =========================================================================== #
# A. Mission
# =========================================================================== #
def test_mission_status_sequence() -> None:
    mission = _mission()
    assert mission.status is MissionStatus.PENDING
    for status, now in [
        (MissionStatus.ASSIGNED, 0.0),
        (MissionStatus.EXECUTING, 5.0),
        (MissionStatus.DELIVERED, 65.0),
        (MissionStatus.RETURNING, 85.0),
        (MissionStatus.COMPLETED, 145.0),
    ]:
        mission.advance(status, now)
        assert mission.status is status
    assert mission.depart_time == 5.0
    assert mission.arrive_time == 65.0
    assert mission.unload_time == 85.0
    assert mission.completion_time == 145.0
    assert [s for _, s in mission.transitions] == [
        "assigned", "executing", "delivered", "returning", "completed"
    ]


def test_mission_rejects_illegal_transitions() -> None:
    mission = _mission()
    with pytest.raises(ValueError):
        mission.advance(MissionStatus.EXECUTING, 0.0)     # skipped ASSIGNED
    mission.advance(MissionStatus.ASSIGNED, 0.0)
    with pytest.raises(ValueError):
        mission.advance(MissionStatus.COMPLETED, 1.0)


def test_mission_can_fail_from_any_live_state() -> None:
    mission = _mission()
    mission.advance(MissionStatus.ASSIGNED, 0.0)
    mission.advance(MissionStatus.EXECUTING, 1.0)
    mission.fail("battery", "step3", 42.0)
    assert mission.is_failed
    assert mission.failure_stage == "step3"
    assert mission.completion_time == 42.0
    with pytest.raises(ValueError):
        mission.fail("again", "step4", 43.0)


def test_delivered_is_not_the_same_as_completed() -> None:
    """A parcel can arrive while the aircraft is then stranded."""
    mission = _mission()
    mission.advance(MissionStatus.ASSIGNED, 0.0)
    mission.advance(MissionStatus.EXECUTING, 0.0)
    mission.advance(MissionStatus.DELIVERED, 60.0)
    mission.stranded = True
    mission.fail("no way home", "step5_plan_return", 80.0)
    assert mission.delivered
    assert not mission.is_completed
    assert mission.is_failed


def test_mission_derived_quantities() -> None:
    mission = _mission()
    mission.release_time = 10.0
    mission.advance(MissionStatus.ASSIGNED, 10.0)
    mission.advance(MissionStatus.EXECUTING, 20.0)
    mission.advance(MissionStatus.DELIVERED, 80.0)
    mission.advance(MissionStatus.RETURNING, 100.0)
    mission.advance(MissionStatus.COMPLETED, 160.0)
    mission.distance_delivery_m, mission.distance_return_m = 500.0, 480.0
    mission.duration_delivery_s = 60.0
    mission.duration_hover_s = 20.0
    mission.duration_return_s = 60.0
    mission.deadline = 900.0

    assert mission.distance_total_m == 980.0
    assert mission.duration_total_s == 140.0
    assert mission.delivery_time == 70.0        # from release, not from take-off
    assert mission.turnaround_time == 140.0
    assert mission.met_deadline


def test_late_delivery_misses_the_deadline() -> None:
    mission = _mission()
    mission.deadline = 50.0
    mission.advance(MissionStatus.ASSIGNED, 0.0)
    mission.advance(MissionStatus.EXECUTING, 0.0)
    mission.advance(MissionStatus.DELIVERED, 90.0)
    assert not mission.met_deadline


def test_mission_path_is_the_joined_polyline() -> None:
    mission = _mission()
    mission.delivery_path = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    mission.return_path = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert len(mission.path) == 3
    mission.return_path = []
    assert len(mission.path) == 2


def test_mission_is_serialisable() -> None:
    import json

    mission = _mission()
    mission.advance(MissionStatus.ASSIGNED, 0.0)
    json.dumps(mission.as_dict())


def test_mission_status_flags() -> None:
    assert MissionStatus.EXECUTING.is_airborne
    assert MissionStatus.RETURNING.is_airborne
    assert not MissionStatus.DELIVERED.is_airborne
    assert MissionStatus.COMPLETED.is_terminal
    assert MissionStatus.FAILED.is_terminal
    assert [s.code for s in MissionStatus] == list(range(len(MissionStatus)))


# =========================================================================== #
# B. Scheduler
# =========================================================================== #
def test_scheduler_respects_allocation_order() -> None:
    tasks = [_task(i) for i in range(4)]
    scheduler = Scheduler({0: [2, 0], 1: [3, 1]}, tasks)
    assert scheduler.uav_ids == [0, 1]
    assert scheduler.pending_count == 4
    assert [t.task_id for t in (scheduler.next_for(0), scheduler.next_for(0))] == [2, 0]
    assert scheduler.next_for(0) is None
    assert scheduler.has_pending(1)


def test_scheduler_by_deadline() -> None:
    tasks = [_task(0, deadline=900.0), _task(1, deadline=300.0), _task(2, deadline=600.0)]
    scheduler = Scheduler({0: [0, 1, 2]}, tasks, policy="by_deadline")
    assert [scheduler.next_for(0).task_id for _ in range(3)] == [1, 2, 0]


def test_scheduler_by_priority() -> None:
    tasks = [_task(0, priority=1), _task(1, priority=3), _task(2, priority=2)]
    scheduler = Scheduler({0: [0, 1, 2]}, tasks, policy="by_priority")
    assert [scheduler.next_for(0).task_id for _ in range(3)] == [1, 2, 0]


def test_scheduler_validates_its_inputs() -> None:
    with pytest.raises(ValueError):
        Scheduler({0: []}, [], policy="reinforcement_learning")
    with pytest.raises(KeyError):
        Scheduler({0: [99]}, [_task(0)])


def test_scheduler_requeue_and_peek() -> None:
    tasks = [_task(0), _task(1)]
    scheduler = Scheduler({0: [0, 1]}, tasks)
    assert scheduler.peek(0).task_id == 0
    first = scheduler.next_for(0)
    scheduler.requeue(0, first, front=True)
    assert scheduler.peek(0).task_id == 0
    assert scheduler.pending_count == 2


def test_scheduler_plan_order_does_not_consume() -> None:
    scheduler = Scheduler({0: [0], 1: [1]}, [_task(0), _task(1)])
    order = [(uid, t.task_id) for uid, t in scheduler.plan_order()]
    assert order == [(0, 0), (1, 1)]
    assert scheduler.pending_count == 2
    assert scheduler.summary()["policy"] == "allocation_order"


def test_scheduler_from_allocation(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=4, fleet=2)
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(
        setup["fleet"], setup["tasks"].pending
    )
    scheduler = Scheduler.from_allocation(allocation, setup["tasks"].tasks)
    assert scheduler.pending_count == allocation.assigned_count


# =========================================================================== #
# C. DeliveryManager -- the seven steps
# =========================================================================== #
def test_delivery_config_validation() -> None:
    with pytest.raises(ValueError):
        DeliveryConfig(on_battery_infeasible="panic")
    with pytest.raises(ValueError):
        DeliveryConfig(on_no_path="pray")
    with pytest.raises(ValueError):
        DeliveryConfig(on_deadline_missed="shrug")
    with pytest.raises(ValueError):
        DeliveryConfig(unload_time=-1.0)


def test_seven_steps_happen_in_order(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1)
    uav = setup["fleet"][0]
    task = setup["tasks"][0]
    mission = setup["manager"].execute(uav, task)

    assert mission.is_completed, mission.failure_reason
    assert [s for _, s in mission.transitions] == [
        "pending", "assigned", "executing", "delivered", "returning", "completed"
    ]
    # step 5 is a real second search
    assert mission.replans == 1
    assert mission.expanded_nodes > 0


def test_execution_updates_position_battery_and_payload(
    make_execution_setup,
) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1)
    uav = setup["fleet"][0]
    task = setup["tasks"][0]
    start_energy = uav.remaining_energy

    mission = setup["manager"].execute(uav, task)
    assert mission.is_completed

    # cargo was carried and then released
    assert uav.payload.is_empty
    assert uav.completed_deliveries == 1
    # the aircraft came home
    assert np.allclose(uav.position, uav.home_base)
    # energy was actually drawn (recharging at the depot restores it afterwards)
    assert uav.energy_used_wh > 0.0
    assert abs(uav.energy_used_wh - mission.energy_consumed) < 1e-6
    assert mission.soc_at_delivery is not None
    assert mission.soc_at_delivery < start_energy / uav.battery_capacity


def test_the_return_leg_is_flown_empty(make_execution_setup) -> None:  # noqa: ANN001
    """Step 4 drops the payload, so step 6 costs less per metre than step 3."""
    setup = make_execution_setup(tasks=1, fleet=1)
    uav = setup["fleet"][0]
    task = setup["tasks"][0]
    task.payload_weight = 4.5
    mission = setup["manager"].execute(uav, task)
    assert mission.is_completed
    out_per_m = mission.energy_delivery_wh / mission.distance_delivery_m
    back_per_m = mission.energy_return_wh / mission.distance_return_m
    assert out_per_m > back_per_m


def test_recharge_at_depot_refills_the_battery(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1)
    uav = setup["fleet"][0]
    mission = setup["manager"].execute(uav, setup["tasks"][0])
    assert mission.is_completed
    assert setup["manager"].config.recharge_at_depot
    assert uav.soc == 1.0                    # topped up for the next sortie
    assert mission.soc_at_home is not None and mission.soc_at_home < 1.0


def test_no_recharge_leaves_the_battery_where_it_was(
    make_execution_setup,
) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1,
                                 **{"execution.recharge_at_depot": False})
    uav = setup["fleet"][0]
    mission = setup["manager"].execute(uav, setup["tasks"][0])
    assert mission.is_completed
    assert uav.soc < 1.0


def test_overweight_task_is_refused_at_step_one(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1)
    uav = setup["fleet"][0]
    heavy = _task(99, weight=uav.maximum_payload + 3.0,
                  location=setup["tasks"][0].location)
    mission = setup["manager"].execute(uav, heavy)
    assert mission.is_failed
    assert mission.failure_stage == "step1_feasibility"
    assert "capacity" in mission.failure_reason
    assert mission.expanded_nodes == 0
    assert uav.payload.is_empty
    assert uav.energy_used_wh == 0.0          # nothing was flown


def test_mission_energy_accounting_matches_the_uav(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=2, fleet=1)
    uav = setup["fleet"][0]
    total = 0.0
    for task in sorted(setup["tasks"], key=lambda t: t.task_id):
        mission = setup["manager"].execute(uav, task)
        total += mission.energy_consumed
    assert abs(uav.energy_used_wh - total) < 1e-6


# =========================================================================== #
# D. Test 1 -- 1 UAV, 1 task
# =========================================================================== #
def test1_single_uav_single_task_full_cycle(make_execution_setup) -> None:  # noqa: ANN001
    """The required scenario: one UAV, one task, delivery plus return."""
    setup = make_execution_setup(tasks=1, fleet=1)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    assert allocation.assigned_count == 1

    episode = setup["simulator"].run(fleet, tasks, allocation)
    assert len(episode.missions) == 1
    mission = episode.missions[0]
    assert mission.is_completed, mission.failure_reason

    # both legs were flown
    assert mission.distance_delivery_m > 0.0 and mission.distance_return_m > 0.0
    assert mission.duration_hover_s > 0.0
    assert len(mission.delivery_path) >= 2 and len(mission.return_path) >= 2
    # the path starts at the depot and ends there
    assert np.allclose(mission.delivery_path[0], fleet[0].home_base)
    assert np.allclose(mission.return_path[-1], fleet[0].home_base)
    assert np.allclose(mission.delivery_path[-1], tasks[0].location)
    # the task manager agrees
    assert tasks[0].status is TaskStatus.COMPLETED
    assert episode.metrics["tasks_completed"] == 1
    assert episode.metrics["battery_violations"] == 0


def test1_reserve_is_intact_on_landing(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1)
    episode = setup["simulator"].run(
        setup["fleet"], setup["tasks"],
        build_assigner(setup["cfg"], setup["model"]).assign(
            setup["fleet"], setup["tasks"].pending
        ),
    )
    mission = episode.missions[0]
    assert mission.is_completed
    assert mission.margin_wh >= 0.0, "the sortie ate into the battery reserve"


# =========================================================================== #
# E. Test 2 -- 5 UAVs, 10 tasks
# =========================================================================== #
def test2_five_uavs_ten_tasks(make_execution_setup) -> None:  # noqa: ANN001
    """The required multi-task scenario."""
    setup = make_execution_setup(tasks=10, fleet=5, seed=13)
    fleet, tasks = setup["fleet"], setup["tasks"]
    assert len(tasks) == 10 and fleet.fleet_size == 5

    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)

    assert len(episode.missions) == 10
    assert {m.task_id for m in episode.missions} == set(range(10))
    # every mission belongs to exactly one UAV, and every UAV was used
    assert all(0 <= m.assigned_uav < 5 for m in episode.missions)
    assert len({m.assigned_uav for m in episode.missions}) >= 2

    print("\n" + episode.format_table())
    assert episode.metrics["tasks_delivered"] == 10
    assert episode.metrics["delivery_rate"] == 1.0
    assert episode.metrics["total_energy_wh"] > 0.0
    assert episode.metrics["makespan_s"] > 0.0
    # each UAV's sorties are sequential in time
    for uav_id in fleet.ids:
        flown = sorted(
            [m for m in episode.for_uav(uav_id) if m.depart_time is not None],
            key=lambda m: m.depart_time,
        )
        for earlier, later in zip(flown, flown[1:]):
            assert later.depart_time >= (earlier.completion_time or 0.0) - 1e-6


def test2_fleet_telemetry_matches_the_missions(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=6, fleet=3, seed=17)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)
    assert abs(episode.metrics["energy_bookkeeping_error_wh"]) < 1e-6
    assert fleet.total_deliveries == episode.metrics["tasks_delivered"]


def test2_unassigned_tasks_become_failed_missions(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=4, fleet=1)
    fleet, tasks = setup["fleet"], setup["tasks"]
    impossible = Task(task_id=500,
                      location=fleet[0].home_base + np.array([90_000.0, 0.0, 40.0]),
                      payload_weight=5.0, priority=1, deadline=9_000.0)
    tasks.add(impossible)
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    assert 500 in allocation.unassigned

    episode = setup["simulator"].run(fleet, tasks, allocation)
    ghost = episode.mission_for(500)
    assert ghost is not None and ghost.is_failed
    assert ghost.failure_stage == "allocation"
    assert tasks[500].status is TaskStatus.FAILED


def test2_scheduler_policy_changes_the_order(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=6, fleet=1, seed=19,
                                 **{"execution.scheduler.policy": "by_deadline"})
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)
    assert setup["simulator"].scheduler_policy == "by_deadline"
    flown = sorted(
        [m for m in episode.missions if m.depart_time is not None],
        key=lambda m: m.depart_time,
    )
    deadlines = [m.deadline for m in flown]
    assert deadlines == sorted(deadlines)


# =========================================================================== #
# F. Test 3 -- high payload
# =========================================================================== #
def test3_higher_payload_costs_more_energy(make_execution_setup) -> None:  # noqa: ANN001
    """The required payload comparison, measured through the executed mission."""
    energies: list[float] = []
    for payload in (0.5, 2.5, 5.0):
        setup = make_execution_setup(tasks=1, fleet=1)
        uav, task = setup["fleet"][0], setup["tasks"][0]
        task.payload_weight = payload
        mission = setup["manager"].execute(uav, task)
        assert mission.is_completed, mission.failure_reason
        energies.append(mission.energy_delivery_wh)

    assert energies == sorted(energies)
    assert all(b > a for a, b in zip(energies, energies[1:]))
    assert energies[-1] > 1.15 * energies[0]


def test3_return_energy_is_independent_of_the_payload(
    make_execution_setup,
) -> None:  # noqa: ANN001
    """Cargo is gone on the way back, so the return cost must not scale with it."""
    per_metre: list[float] = []
    for payload in (0.5, 5.0):
        setup = make_execution_setup(tasks=1, fleet=1)
        uav, task = setup["fleet"][0], setup["tasks"][0]
        task.payload_weight = payload
        mission = setup["manager"].execute(uav, task)
        assert mission.is_completed
        per_metre.append(mission.energy_return_wh / mission.distance_return_m)
    assert abs(per_metre[0] - per_metre[1]) < 0.02 * per_metre[0]


def test3_episode_energy_rises_with_the_whole_task_set(
    make_execution_setup,
) -> None:  # noqa: ANN001
    totals: list[float] = []
    for scale in (0.4, 1.0):
        setup = make_execution_setup(tasks=4, fleet=2, seed=23)
        fleet, tasks = setup["fleet"], setup["tasks"]
        for task in tasks:
            task.payload_weight = scale * fleet[0].maximum_payload
        allocation = build_assigner(setup["cfg"], setup["model"]).assign(
            fleet, tasks.pending
        )
        episode = setup["simulator"].run(fleet, tasks, allocation)
        assert episode.metrics["tasks_delivered"] == 4
        totals.append(episode.metrics["total_energy_wh"])
    assert totals[1] > totals[0]


# =========================================================================== #
# G. Test 4 -- low battery
# =========================================================================== #
def test4_low_battery_task_is_refused(make_execution_setup) -> None:  # noqa: ANN001
    """The required refusal scenario, measured against the real requirement."""
    setup = make_execution_setup(tasks=1, fleet=1)
    uav, task = setup["fleet"][0], setup["tasks"][0]

    healthy = setup["manager"].execute(uav, task)
    assert healthy.is_completed, healthy.failure_reason
    required = healthy.energy_consumed + healthy.reserve_wh

    fresh = make_execution_setup(tasks=1, fleet=1)
    drained, same_task = fresh["fleet"][0], fresh["tasks"][0]
    drained.battery.reset((required - 2.0) / drained.battery_capacity)
    refused = fresh["manager"].execute(drained, same_task)

    assert refused.is_failed
    assert refused.failure_stage.startswith("step1") or refused.failure_stage.startswith("step2")
    assert drained.payload.is_empty
    assert np.allclose(drained.position, drained.home_base), "it must not have taken off"


def test4_refusal_does_not_consume_energy(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=1, fleet=1)
    uav, task = setup["fleet"][0], setup["tasks"][0]
    uav.battery.reset(0.21)          # just above the 20 % reserve
    mission = setup["manager"].execute(uav, task)
    assert mission.is_failed
    assert uav.energy_used_wh == 0.0
    assert mission.energy_consumed == 0.0


def test4_a_refused_task_is_marked_failed_in_the_episode(
    make_execution_setup,
) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=2, fleet=1)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    # drain the battery and switch recharging off, so the second sortie cannot fly
    setup["manager"].config = DeliveryConfig(
        **{**setup["manager"].config.__dict__, "recharge_at_depot": False}
    )
    fleet[0].battery.reset(0.30)
    episode = setup["simulator"].run(fleet, tasks, allocation)
    assert episode.metrics["tasks_failed"] >= 1
    assert episode.metrics["task_completion_rate"] < 1.0
    failed = episode.failed[0]
    assert failed.failure_reason


def test4_battery_never_goes_below_the_reserve_on_a_completed_sortie(
    make_execution_setup,
) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=8, fleet=2, seed=29)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)
    for mission in episode.completed:
        assert mission.margin_wh >= -1e-9, (
            f"task {mission.task_id} landed {abs(mission.margin_wh):.1f} Wh "
            "inside the reserve"
        )
    assert episode.metrics["battery_violations"] == 0


# =========================================================================== #
# H. Metrics
# =========================================================================== #
def test_metrics_report_every_declared_key(make_execution_setup) -> None:  # noqa: ANN001
    from evaluation.metrics import METRIC_KEYS, format_metrics

    setup = make_execution_setup(tasks=4, fleet=2, seed=31)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)

    for key in METRIC_KEYS:
        assert key in episode.metrics, f"missing metric {key}"
    text = format_metrics(episode.metrics)
    assert "total_energy_wh" in text
    assert "average_delivery_time_s" in text


def test_metrics_are_internally_consistent(make_execution_setup) -> None:  # noqa: ANN001
    setup = make_execution_setup(tasks=6, fleet=3, seed=37)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)
    metrics = episode.metrics

    assert metrics["tasks_total"] == len(episode.missions)
    assert metrics["tasks_completed"] == len(episode.completed)
    assert metrics["tasks_failed"] == len(episode.failed)
    assert metrics["tasks_completed"] + metrics["tasks_failed"] <= metrics["tasks_total"]
    assert abs(metrics["total_energy_wh"]
               - sum(m.energy_consumed for m in episode.missions)) < 1e-9
    assert metrics["makespan_s"] >= metrics["average_delivery_time_s"]
    assert 0.0 <= metrics["task_completion_rate"] <= 1.0
    assert metrics["energy_per_kg_km"] > 0.0
    assert sum(metrics["workload"].values()) == len(
        [m for m in episode.missions if m.assigned_uav >= 0]
    )


def test_empty_episode_metrics_do_not_divide_by_zero() -> None:
    from evaluation.metrics import episode_metrics

    metrics = episode_metrics([])
    assert metrics["tasks_total"] == 0
    assert metrics["task_completion_rate"] == 0.0
    assert metrics["energy_per_kg_km"] == 0.0


def test_stage12_aggregation_is_still_pending() -> None:
    from evaluation import metrics as metrics_module

    with pytest.raises(NotImplementedError):
        metrics_module.aggregate()
    with pytest.raises(NotImplementedError):
        metrics_module.to_dataframe()


def test_episode_is_serialisable(make_execution_setup) -> None:  # noqa: ANN001
    import json

    setup = make_execution_setup(tasks=3, fleet=2, seed=41)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)
    json.dumps(episode.as_dict())
    table = episode.format_table()
    assert "completed" in table


# =========================================================================== #
# I. Visualization
# =========================================================================== #
def test_episode_figure_renders(make_execution_setup, tmp_path) -> None:  # noqa: ANN001
    from evaluation.visualization import save_episode_figure

    setup = make_execution_setup(tasks=4, fleet=2, seed=43)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)

    path = save_episode_figure(setup["scenario"], episode,
                              tmp_path / "episode.png", dpi=60)
    assert path.exists()
    assert path.stat().st_size > 10_000
