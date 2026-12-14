"""
execution/mission.py
--------------------
Execution record of one delivery: what was planned, what actually happened.

Stage      : 5
Status     : IMPLEMENTED.

A `Mission` is the join between a `Task` (what must be delivered) and a `UAVState`
(who is delivering it). It is the audit trail of one out-and-back sortie:

    PENDING -> ASSIGNED -> EXECUTING -> DELIVERED -> RETURNING -> COMPLETED
                                                              \\-> FAILED

`EXECUTING` is the loaded outbound flight, `DELIVERED` means the parcel is off the
aircraft, `RETURNING` is the empty flight home, `COMPLETED` means the UAV is back
on its pad. Every transition is timestamped, so the Stage-12 metrics can be
recomputed from the record without re-running the simulation.

The distinction between *planned* and *actual* quantities is kept deliberately.
In Stage 5 they coincide, because execution consumes exactly what the planner
predicted. They will stop coinciding as soon as replanning or disturbances enter,
and a record that cannot express the difference would hide that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = ["Mission", "MissionStatus"]


class MissionStatus(Enum):
    """Lifecycle of one delivery sortie."""

    PENDING = "pending"
    ASSIGNED = "assigned"
    EXECUTING = "executing"
    DELIVERED = "delivered"
    RETURNING = "returning"
    COMPLETED = "completed"
    FAILED = "failed"

    @property
    def code(self) -> int:
        return list(MissionStatus).index(self)

    @property
    def is_terminal(self) -> bool:
        return self in (MissionStatus.COMPLETED, MissionStatus.FAILED)

    @property
    def is_airborne(self) -> bool:
        return self in (MissionStatus.EXECUTING, MissionStatus.RETURNING)


#: Legal forward transitions. FAILED is reachable from any non-terminal state.
_ALLOWED: dict[MissionStatus, tuple[MissionStatus, ...]] = {
    MissionStatus.PENDING: (MissionStatus.ASSIGNED,),
    MissionStatus.ASSIGNED: (MissionStatus.EXECUTING,),
    MissionStatus.EXECUTING: (MissionStatus.DELIVERED,),
    MissionStatus.DELIVERED: (MissionStatus.RETURNING,),
    MissionStatus.RETURNING: (MissionStatus.COMPLETED,),
    MissionStatus.COMPLETED: (),
    MissionStatus.FAILED: (),
}


@dataclass
class Mission:
    """One delivery sortie: plan, execution and outcome."""

    task_id: int
    assigned_uav: int
    status: MissionStatus = MissionStatus.PENDING

    # geometry actually flown
    delivery_path: list[list[float]] = field(default_factory=list)
    return_path: list[list[float]] = field(default_factory=list)

    # energy, split so the payload asymmetry stays visible
    energy_consumed: float = 0.0
    energy_delivery_wh: float = 0.0
    energy_hover_wh: float = 0.0
    energy_return_wh: float = 0.0
    planned_energy_wh: float = 0.0

    # distance and time
    distance_delivery_m: float = 0.0
    distance_return_m: float = 0.0
    duration_delivery_s: float = 0.0
    duration_hover_s: float = 0.0
    duration_return_s: float = 0.0

    # timestamps
    release_time: float = 0.0
    depart_time: float | None = None
    arrive_time: float | None = None
    unload_time: float | None = None
    completion_time: float | None = None

    # task properties, copied so the record stands alone
    payload_weight: float = 0.0
    priority: int = 1
    deadline: float = float("inf")

    # battery
    soc_at_start: float | None = None
    soc_at_delivery: float | None = None
    soc_at_home: float | None = None
    reserve_wh: float = 0.0
    margin_wh: float = 0.0
    battery_violation: bool = False
    stranded: bool = False

    # planner telemetry
    expanded_nodes: int = 0
    planning_ms: float = 0.0
    replans: int = 0

    # time and energy spent holding at the drop point while a moving obstacle
    # cleared the return route. Already included in duration_hover_s /
    # energy_hover_wh / energy_consumed; broken out so the cost of waiting is
    # visible rather than buried in the unload hover.
    return_wait_s: float = 0.0
    return_wait_energy_wh: float = 0.0

    failure_reason: str = ""
    failure_stage: str = ""
    transitions: list[tuple[float, str]] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # transitions
    # ------------------------------------------------------------------ #
    def advance(self, status: MissionStatus, now: float) -> None:
        """Move to the next legal status, recording the timestamp."""
        if status not in _ALLOWED[self.status]:
            raise ValueError(
                f"mission {self.task_id}: illegal transition "
                f"{self.status.value} -> {status.value}"
            )
        self.status = status
        self.transitions.append((float(now), status.value))
        if status is MissionStatus.ASSIGNED:
            self.depart_time = self.depart_time
        elif status is MissionStatus.EXECUTING:
            self.depart_time = float(now)
        elif status is MissionStatus.DELIVERED:
            self.arrive_time = float(now)
        elif status is MissionStatus.RETURNING:
            self.unload_time = float(now)
        elif status is MissionStatus.COMPLETED:
            self.completion_time = float(now)

    def fail(self, reason: str, stage: str, now: float) -> None:
        """Terminate the mission unsuccessfully. Legal from any live state."""
        if self.status.is_terminal:
            raise ValueError(
                f"mission {self.task_id} is already {self.status.value}"
            )
        self.status = MissionStatus.FAILED
        self.failure_reason = str(reason)
        self.failure_stage = str(stage)
        self.completion_time = float(now)
        self.transitions.append((float(now), MissionStatus.FAILED.value))

    # ------------------------------------------------------------------ #
    # derived quantities
    # ------------------------------------------------------------------ #
    @property
    def is_completed(self) -> bool:
        return self.status is MissionStatus.COMPLETED

    @property
    def is_failed(self) -> bool:
        return self.status is MissionStatus.FAILED

    @property
    def delivered(self) -> bool:
        """Whether the parcel reached the customer, even if the UAV then failed."""
        return self.arrive_time is not None

    @property
    def distance_total_m(self) -> float:
        return self.distance_delivery_m + self.distance_return_m

    @property
    def duration_total_s(self) -> float:
        return (
            self.duration_delivery_s + self.duration_hover_s + self.duration_return_s
        )

    @property
    def delivery_time(self) -> float | None:
        """Seconds from the task being released to the parcel being delivered."""
        if self.arrive_time is None:
            return None
        return self.arrive_time - self.release_time

    @property
    def turnaround_time(self) -> float | None:
        """Seconds from departure to being home again."""
        if self.completion_time is None or self.depart_time is None:
            return None
        return self.completion_time - self.depart_time

    @property
    def met_deadline(self) -> bool:
        if self.arrive_time is None:
            return False
        return self.arrive_time <= self.deadline

    @property
    def path(self) -> list[list[float]]:
        """The whole sortie as one polyline."""
        if not self.return_path:
            return list(self.delivery_path)
        return [*self.delivery_path, *self.return_path[1:]]

    @property
    def energy_error_wh(self) -> float:
        """Actual minus planned energy -- zero while execution is deterministic."""
        return self.energy_consumed - self.planned_energy_wh

    # ------------------------------------------------------------------ #
    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "assigned_uav": self.assigned_uav,
            "status": self.status.value,
            "payload_weight_kg": round(self.payload_weight, 3),
            "priority": self.priority,
            "energy_consumed_wh": round(self.energy_consumed, 3),
            "energy_delivery_wh": round(self.energy_delivery_wh, 3),
            "energy_hover_wh": round(self.energy_hover_wh, 3),
            "energy_return_wh": round(self.energy_return_wh, 3),
            "planned_energy_wh": round(self.planned_energy_wh, 3),
            "distance_total_m": round(self.distance_total_m, 2),
            "duration_total_s": round(self.duration_total_s, 2),
            "depart_time_s": None if self.depart_time is None else round(self.depart_time, 2),
            "arrive_time_s": None if self.arrive_time is None else round(self.arrive_time, 2),
            "completion_time_s": (
                None if self.completion_time is None else round(self.completion_time, 2)
            ),
            "delivery_time_s": (
                None if self.delivery_time is None else round(self.delivery_time, 2)
            ),
            "deadline_s": None if self.deadline == float("inf") else round(self.deadline, 2),
            "met_deadline": self.met_deadline,
            "soc_at_delivery": (
                None if self.soc_at_delivery is None else round(self.soc_at_delivery, 4)
            ),
            "soc_at_home": None if self.soc_at_home is None else round(self.soc_at_home, 4),
            "margin_wh": round(self.margin_wh, 3),
            "battery_violation": self.battery_violation,
            "stranded": self.stranded,
            "waypoints": [len(self.delivery_path), len(self.return_path)],
            "expanded_nodes": self.expanded_nodes,
            "planning_ms": round(self.planning_ms, 2),
            "replans": self.replans,
            "return_wait_s": round(self.return_wait_s, 2),
            "return_wait_energy_wh": round(self.return_wait_energy_wh, 3),
            "failure_stage": self.failure_stage,
            "failure_reason": self.failure_reason,
            "transitions": [[round(t, 2), s] for t, s in self.transitions],
        }

    def __repr__(self) -> str:
        if self.is_failed:
            return (
                f"Mission(task={self.task_id} uav={self.assigned_uav}, FAILED at "
                f"{self.failure_stage}: {self.failure_reason})"
            )
        return (
            f"Mission(task={self.task_id} uav={self.assigned_uav}, "
            f"{self.status.value}, {self.energy_consumed:.1f} Wh, "
            f"{self.duration_total_s / 60:.1f} min)"
        )
