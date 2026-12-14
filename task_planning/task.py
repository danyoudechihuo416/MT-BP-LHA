"""
task_planning/task.py
---------------------
Delivery task definition  T_j = (location, payload_weight, priority, deadline).

Stage      : 3
Status     : IMPLEMENTED.

A `Task` is pure data plus its own lifecycle. It holds no policy: who flies it and
in what order is decided in `assignment.py`, and the bookkeeping of the whole task
set lives in `task_manager.py`. Keeping the three apart is what lets Stage 7 swap
the rule-based assigner for a Transformer without touching this file.

Lifecycle
---------
    PENDING -> ASSIGNED -> IN_PROGRESS -> COMPLETED
                                       \\-> FAILED

`ASSIGNED` means a UAV owns the task but has not departed; `IN_PROGRESS` means it
is airborne for it. The distinction matters for replanning: an ASSIGNED task can
still be handed to another UAV for free, an IN_PROGRESS one cannot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["TASK_TOKEN_FEATURES", "Task", "TaskStatus"]

FloatArray = NDArray[np.float64]

#: Feature order of `Task.to_token()`. Must match
#: `task_planning.allocator.task_feature_dim` in the config.
TASK_TOKEN_FEATURES: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "payload_weight",
    "priority",
    "release_time",
    "deadline",
    "status_code",
)


class TaskStatus(Enum):
    """Lifecycle state of a delivery task."""

    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

    @property
    def code(self) -> int:
        """Stable integer encoding for the Transformer token."""
        return list(TaskStatus).index(self)

    @property
    def is_open(self) -> bool:
        """Still needs work (not finished, not abandoned)."""
        return self in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS)

    @property
    def is_reassignable(self) -> bool:
        """May be moved to another UAV without aborting a flight."""
        return self in (TaskStatus.PENDING, TaskStatus.ASSIGNED)


@dataclass
class Task:
    """One parcel to deliver."""

    task_id: int
    location: FloatArray
    payload_weight: float
    priority: int = 1
    deadline: float = float("inf")
    release_time: float = 0.0
    status: TaskStatus = TaskStatus.PENDING
    assigned_uav: int | None = None
    # timestamps, filled by the TaskManager as the episode runs
    assigned_at: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    failure_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.location = np.asarray(self.location, dtype=np.float64).reshape(3)
        self.payload_weight = float(self.payload_weight)
        if self.payload_weight < 0.0:
            raise ValueError(
                f"task {self.task_id}: payload_weight must be >= 0, "
                f"got {self.payload_weight}"
            )
        if self.priority < 1:
            raise ValueError(f"task {self.task_id}: priority must be >= 1")
        if self.deadline < self.release_time:
            raise ValueError(
                f"task {self.task_id}: deadline {self.deadline} precedes "
                f"release_time {self.release_time}"
            )

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    @property
    def is_pending(self) -> bool:
        return self.status is TaskStatus.PENDING

    @property
    def is_open(self) -> bool:
        return self.status.is_open

    @property
    def is_completed(self) -> bool:
        return self.status is TaskStatus.COMPLETED

    @property
    def is_failed(self) -> bool:
        return self.status is TaskStatus.FAILED

    @property
    def time_window(self) -> float:
        """Seconds between release and deadline."""
        return self.deadline - self.release_time

    def is_released(self, now: float) -> bool:
        return now >= self.release_time

    def time_to_deadline(self, now: float) -> float:
        """Seconds left before the deadline (negative once it has passed)."""
        return self.deadline - float(now)

    def is_overdue(self, now: float) -> bool:
        return float(now) > self.deadline

    def met_deadline(self) -> bool:
        """Whether a completed task landed inside its window."""
        if self.completed_at is None:
            return False
        return self.completed_at <= self.deadline

    def distance_from(self, position: Sequence[float]) -> float:
        return float(np.linalg.norm(self.location - np.asarray(position, dtype=np.float64)))

    # ------------------------------------------------------------------ #
    # lifecycle transitions (called by the TaskManager, not directly)
    # ------------------------------------------------------------------ #
    def mark_assigned(self, uav_id: int, now: float = 0.0) -> None:
        if not self.status.is_reassignable:
            raise ValueError(
                f"task {self.task_id} is {self.status.value} and cannot be (re)assigned"
            )
        self.status = TaskStatus.ASSIGNED
        self.assigned_uav = int(uav_id)
        self.assigned_at = float(now)

    def mark_in_progress(self, now: float = 0.0) -> None:
        if self.status is not TaskStatus.ASSIGNED:
            raise ValueError(
                f"task {self.task_id} must be assigned before it can start "
                f"(currently {self.status.value})"
            )
        self.status = TaskStatus.IN_PROGRESS
        self.started_at = float(now)

    def mark_completed(self, now: float = 0.0) -> None:
        if self.status not in (TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS):
            raise ValueError(
                f"task {self.task_id} cannot complete from {self.status.value}"
            )
        self.status = TaskStatus.COMPLETED
        self.completed_at = float(now)

    def mark_failed(self, reason: str, now: float = 0.0) -> None:
        self.status = TaskStatus.FAILED
        self.failure_reason = str(reason)
        self.completed_at = float(now)

    def release(self) -> None:
        """Return the task to the pool (used when a UAV drops an assignment)."""
        if not self.status.is_reassignable:
            raise ValueError(
                f"task {self.task_id} is {self.status.value} and cannot be released"
            )
        self.status = TaskStatus.PENDING
        self.assigned_uav = None
        self.assigned_at = None

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_token(self) -> FloatArray:
        """Feature vector for the task-planning Transformer (Stage 7).

        Order is `TASK_TOKEN_FEATURES`; raw units, normalisation belongs to the
        dataset so the same task always yields the same token.
        """
        return np.array(
            [
                self.location[0],
                self.location[1],
                self.location[2],
                self.payload_weight,
                float(self.priority),
                self.release_time,
                min(self.deadline, 1e9),   # keep the token finite
                float(self.status.code),
            ],
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "location": [round(float(v), 2) for v in self.location],
            "payload_weight": round(self.payload_weight, 3),
            "priority": self.priority,
            "release_time": round(self.release_time, 2),
            "deadline": round(self.deadline, 2),
            "status": self.status.value,
            "assigned_uav": self.assigned_uav,
            "assigned_at": self.assigned_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "failure_reason": self.failure_reason,
        }

    def __repr__(self) -> str:
        return (
            f"Task(#{self.task_id}, {self.payload_weight:.2f} kg, p{self.priority}, "
            f"deadline={self.deadline:.0f}s, {self.status.value})"
        )
