"""
execution/simulator.py
----------------------
Multi-UAV delivery simulation: the Stage-5 closed loop.

Stage      : 5
Status     : IMPLEMENTED.

    Task set + fleet + environment + allocation
        -> Scheduler        (execution order per UAV)
        -> DeliveryManager  (one sortie at a time, seven steps each)
        -> EpisodeResult    (mission records + system-level metrics)

Each UAV works through its own queue with its own clock. In the Stage-3/5 trip
model a sortie always starts and ends at the depot and the battery is topped up
there, so the UAVs never contend for anything mid-flight and their timelines are
independent -- which is why this is a sequence of sorties per UAV rather than a
tick-by-tick global loop. A tick loop only becomes necessary when UAVs interact
(shared airspace reservations, depot queueing); the `sim_dt` config key is kept for
that, and the `TaskManager` is updated through its own API so the transition is
mechanical.

Nothing in this file plans or allocates. It orchestrates, records and measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from task_planning.task import Task, TaskStatus
from uav.energy_model import EnergyModel

from .delivery_manager import DeliveryManager
from .mission import Mission, MissionStatus
from .scheduler import Scheduler

__all__ = ["EpisodeResult", "Simulator"]


@dataclass
class EpisodeResult:
    """Everything one episode produced."""

    missions: list[Mission] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    fleet_summary: dict[str, Any] = field(default_factory=dict)
    task_summary: dict[str, Any] = field(default_factory=dict)
    scheduler_summary: dict[str, Any] = field(default_factory=dict)
    aborted: bool = False
    abort_reason: str = ""

    # ------------------------------------------------------------------ #
    @property
    def completed(self) -> list[Mission]:
        return [m for m in self.missions if m.is_completed]

    @property
    def failed(self) -> list[Mission]:
        return [m for m in self.missions if m.is_failed]

    @property
    def delivered(self) -> list[Mission]:
        """Parcels that reached the customer, including stranded aircraft."""
        return [m for m in self.missions if m.delivered]

    def for_uav(self, uav_id: int) -> list[Mission]:
        return [m for m in self.missions if m.assigned_uav == uav_id]

    def mission_for(self, task_id: int) -> Mission | None:
        for mission in self.missions:
            if mission.task_id == task_id:
                return mission
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "fleet": self.fleet_summary,
            "tasks": self.task_summary,
            "scheduler": self.scheduler_summary,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "missions": [m.as_dict() for m in self.missions],
        }

    def format_table(self) -> str:
        """Human-readable episode report, used by `main.py simulate`."""
        lines: list[str] = []
        metrics = self.metrics
        lines.append(
            f"missions {len(self.completed)} completed / {len(self.failed)} failed "
            f"of {len(self.missions)}   "
            f"energy {metrics.get('total_energy_wh', 0.0):.1f} Wh   "
            f"makespan {metrics.get('makespan_s', 0.0) / 60:.1f} min"
        )
        lines.append("")
        header = (f"  {'task':>5} {'uav':>4} {'kg':>5} {'status':>10} "
                  f"{'dist m':>8} {'energy':>8} {'depart':>8} {'arrive':>8} "
                  f"{'home':>8} {'due':>8}  ok")
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for mission in sorted(self.missions, key=lambda m: m.task_id):
            depart = "-" if mission.depart_time is None else f"{mission.depart_time:.0f}"
            arrive = "-" if mission.arrive_time is None else f"{mission.arrive_time:.0f}"
            home = (
                "-" if mission.completion_time is None
                else f"{mission.completion_time:.0f}"
            )
            due = "-" if mission.deadline == float("inf") else f"{mission.deadline:.0f}"
            flag = "y" if mission.is_completed and mission.met_deadline else (
                "LATE" if mission.is_completed else "FAIL"
            )
            lines.append(
                f"  {mission.task_id:>5} {mission.assigned_uav:>4} "
                f"{mission.payload_weight:>5.2f} {mission.status.value:>10} "
                f"{mission.distance_total_m:>8.0f} "
                f"{mission.energy_consumed:>8.1f} {depart:>8} {arrive:>8} "
                f"{home:>8} {due:>8}  {flag}"
            )
        for mission in self.failed:
            lines.append(
                f"    task {mission.task_id}: {mission.failure_stage} -- "
                f"{mission.failure_reason}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"EpisodeResult({len(self.completed)}/{len(self.missions)} completed, "
            f"{self.metrics.get('total_energy_wh', 0.0):.0f} Wh)"
        )


class Simulator:
    """Runs a whole episode: every UAV through its whole queue."""

    def __init__(
        self,
        environment: Any,
        energy_model: EnergyModel,
        delivery_manager: DeliveryManager,
        scheduler_policy: str = "allocation_order",
        max_episode_time: float = 14_400.0,
    ) -> None:
        self.environment = environment
        self.energy_model = energy_model
        self.manager = delivery_manager
        self.scheduler_policy = scheduler_policy
        self.max_episode_time = float(max_episode_time)

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        environment: Any,
        energy_model: EnergyModel | None = None,
        delivery_manager: DeliveryManager | None = None,
        variant: str = "astar",
    ) -> "Simulator":
        model = EnergyModel.from_config(cfg) if energy_model is None else energy_model
        manager = delivery_manager or DeliveryManager.from_config(
            cfg, environment, model, variant=variant
        )
        execution = dict(cfg.get("execution", {}) or {})
        return cls(
            environment=environment,
            energy_model=model,
            delivery_manager=manager,
            scheduler_policy=str(
                execution.get("scheduler", {}).get("policy", "allocation_order")
            ),
            max_episode_time=float(execution.get("max_episode_time", 14_400.0)),
        )

    # ------------------------------------------------------------------ #
    def run(
        self,
        fleet: Any,
        tasks: Any,
        allocation: Any,
        now: float = 0.0,
    ) -> EpisodeResult:
        """Execute the allocation. Mutates the fleet and the task manager."""
        from evaluation.metrics import episode_metrics

        task_map = self._task_map(tasks)
        scheduler = Scheduler.from_allocation(allocation, task_map,
                                              self.scheduler_policy)
        result = EpisodeResult()

        for uav_id in scheduler.uav_ids:
            if uav_id not in fleet:
                raise KeyError(f"allocation names UAV {uav_id}, which is not in the fleet")
            uav = fleet[uav_id]
            clock = max(now, uav.mission_time)

            while scheduler.has_pending(uav_id):
                task = scheduler.next_for(uav_id)
                if task is None:
                    break
                if clock > self.max_episode_time:
                    mission = Mission(task_id=int(task.task_id), assigned_uav=uav_id)
                    mission.advance(MissionStatus.ASSIGNED, clock)
                    mission.fail("episode time budget exhausted", "scheduler", clock)
                    result.missions.append(mission)
                    self._record(tasks, task, mission)
                    continue

                mission = self.manager.execute(uav, task, now=clock)
                result.missions.append(mission)
                self._record(tasks, task, mission)
                clock = max(uav.mission_time, mission.completion_time or clock)

                if mission.is_failed and self._is_fatal(mission):
                    result.aborted = True
                    result.abort_reason = (
                        f"UAV {uav_id} aborted at {mission.failure_stage}: "
                        f"{mission.failure_reason}"
                    )
                    break

        # tasks the allocator could not place at all
        for task_id in getattr(allocation, "unassigned", []):
            task = task_map.get(int(task_id))
            if task is None:
                continue
            mission = Mission(task_id=int(task_id), assigned_uav=-1)
            mission.payload_weight = float(task.payload_weight)
            mission.deadline = float(task.deadline)
            mission.fail(
                getattr(allocation, "rejections", {}).get(int(task_id), "unassigned"),
                "allocation", now,
            )
            result.missions.append(mission)
            if task.status is TaskStatus.PENDING:
                tasks.mark_failed(int(task_id), mission.failure_reason, now) if hasattr(
                    tasks, "mark_failed"
                ) else task.mark_failed(mission.failure_reason, now)

        result.metrics = episode_metrics(result.missions, fleet, task_map)
        result.fleet_summary = fleet.summary() if hasattr(fleet, "summary") else {}
        result.task_summary = tasks.summary() if hasattr(tasks, "summary") else {}
        result.scheduler_summary = scheduler.summary()
        return result

    # ------------------------------------------------------------------ #
    @staticmethod
    def _task_map(tasks: Any) -> dict[int, Task]:
        if hasattr(tasks, "tasks"):
            return {int(k): v for k, v in tasks.tasks.items()}
        if isinstance(tasks, Mapping):
            return {int(k): v for k, v in tasks.items()}
        return {int(t.task_id): t for t in tasks}

    @staticmethod
    def _record(tasks: Any, task: Task, mission: Mission) -> None:
        """Mirror the mission outcome onto the task, through the TaskManager if any."""
        manager = tasks if hasattr(tasks, "mark_completed") else None
        started = mission.depart_time is not None

        if task.status is TaskStatus.PENDING:
            if manager is not None:
                manager.mark_assigned(task.task_id, mission.assigned_uav,
                                      mission.depart_time or 0.0)
            else:
                task.mark_assigned(mission.assigned_uav, mission.depart_time or 0.0)
        if started and task.status is TaskStatus.ASSIGNED:
            if manager is not None:
                manager.mark_in_progress(task.task_id, mission.depart_time or 0.0)
            else:
                task.mark_in_progress(mission.depart_time or 0.0)

        if mission.delivered:
            when = mission.arrive_time or 0.0
            if manager is not None:
                manager.mark_completed(task.task_id, when)
            else:
                task.mark_completed(when)
        else:
            when = mission.completion_time or 0.0
            reason = mission.failure_reason or "not delivered"
            if manager is not None:
                manager.mark_failed(task.task_id, reason, when)
            else:
                task.mark_failed(reason, when)

    def _is_fatal(self, mission: Mission) -> bool:
        """Whether this failure should stop the whole episode."""
        policy = self.manager.config
        if mission.failure_stage.startswith("step5") and mission.stranded:
            return True
        if mission.failure_stage.startswith("step1") and (
            policy.on_battery_infeasible == "abort_episode"
        ):
            return True
        if mission.failure_stage.startswith("step2") and policy.on_no_path == "abort_episode":
            return True
        return False

    def __repr__(self) -> str:
        return f"Simulator({self.manager!r}, policy={self.scheduler_policy})"
