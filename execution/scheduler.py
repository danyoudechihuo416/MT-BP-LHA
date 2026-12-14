"""
execution/scheduler.py
----------------------
Turns a Stage-3 allocation into an execution order.

Stage      : 5
Status     : IMPLEMENTED. Rule-based only -- no learning, by design.

The allocation says *who* flies *what*; the scheduler says *in what order* each UAV
works through its own list, and hands the next (UAV, task) pair to the
`DeliveryManager`. Keeping this separate from the allocation matters because
Stage 7 will replace the allocator without touching execution, and Stage 12 wants
to vary the two independently.

Three policies:

    allocation_order   respect the order the allocator produced   <- default
    by_deadline        earliest deadline first within each UAV
    by_priority        highest priority first, then earliest deadline

Each UAV has its own queue: in the Stage-3 trip model a sortie starts and ends at
the depot, so UAVs never compete for a resource mid-flight and their queues are
independent.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Iterator, Mapping, Sequence

from task_planning.task import Task

__all__ = ["POLICIES", "Scheduler"]

POLICIES = ("allocation_order", "by_deadline", "by_priority")


class Scheduler:
    """Per-UAV FIFO queues derived from an allocation."""

    def __init__(
        self,
        assignments: Mapping[int, Sequence[int]],
        tasks: Mapping[int, Task] | Sequence[Task],
        policy: str = "allocation_order",
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
        self.policy = policy
        self.tasks: dict[int, Task] = (
            {int(t.task_id): t for t in tasks}
            if not isinstance(tasks, Mapping)
            else {int(k): v for k, v in tasks.items()}
        )
        unknown = {
            task_id
            for ids in assignments.values()
            for task_id in ids
            if int(task_id) not in self.tasks
        }
        if unknown:
            raise KeyError(f"allocation references unknown tasks: {sorted(unknown)}")

        self.queues: dict[int, deque[int]] = {
            int(uav_id): deque(self._order([int(t) for t in ids]))
            for uav_id, ids in assignments.items()
        }
        self.dispatched: list[tuple[int, int]] = []

    @classmethod
    def from_allocation(
        cls,
        allocation: Any,
        tasks: Mapping[int, Task] | Sequence[Task],
        policy: str = "allocation_order",
    ) -> "Scheduler":
        """Build from a Stage-3 `Allocation` (or anything with `.assignments`)."""
        return cls(allocation.assignments, tasks, policy)

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        allocation: Any,
        tasks: Mapping[int, Task] | Sequence[Task],
    ) -> "Scheduler":
        policy = str(
            cfg.get("execution", {}).get("scheduler", {}).get("policy", "allocation_order")
        )
        return cls.from_allocation(allocation, tasks, policy)

    # ------------------------------------------------------------------ #
    def _order(self, task_ids: Sequence[int]) -> list[int]:
        if self.policy == "allocation_order":
            return list(task_ids)
        if self.policy == "by_deadline":
            return sorted(task_ids, key=lambda i: (self.tasks[i].deadline, i))
        return sorted(
            task_ids, key=lambda i: (-self.tasks[i].priority, self.tasks[i].deadline, i)
        )

    # ------------------------------------------------------------------ #
    @property
    def uav_ids(self) -> list[int]:
        return sorted(self.queues)

    @property
    def pending_count(self) -> int:
        return sum(len(q) for q in self.queues.values())

    def has_pending(self, uav_id: int | None = None) -> bool:
        if uav_id is None:
            return self.pending_count > 0
        return bool(self.queues.get(int(uav_id)))

    def peek(self, uav_id: int) -> Task | None:
        queue = self.queues.get(int(uav_id))
        if not queue:
            return None
        return self.tasks[queue[0]]

    def next_for(self, uav_id: int) -> Task | None:
        """Pop the next task for this UAV, or None when its queue is empty."""
        queue = self.queues.get(int(uav_id))
        if not queue:
            return None
        task_id = queue.popleft()
        self.dispatched.append((int(uav_id), task_id))
        return self.tasks[task_id]

    def requeue(self, uav_id: int, task: Task, front: bool = True) -> None:
        """Put a task back (used when a policy retries a failed sortie)."""
        queue = self.queues.setdefault(int(uav_id), deque())
        if front:
            queue.appendleft(int(task.task_id))
        else:
            queue.append(int(task.task_id))

    def plan_order(self) -> Iterator[tuple[int, Task]]:
        """Iterate (uav_id, task) in execution order without consuming the queues."""
        for uav_id in self.uav_ids:
            for task_id in self.queues[uav_id]:
                yield uav_id, self.tasks[task_id]

    def summary(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "uavs": len(self.queues),
            "pending": self.pending_count,
            "queues": {uid: list(q) for uid, q in self.queues.items()},
            "dispatched": [list(pair) for pair in self.dispatched],
        }

    def __repr__(self) -> str:
        return (
            f"Scheduler({self.policy}, {len(self.queues)} UAVs, "
            f"{self.pending_count} pending)"
        )
