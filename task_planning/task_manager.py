"""
task_planning/task_manager.py
-----------------------------
Generation and lifecycle bookkeeping of the whole task set.

Stage      : 3
Status     : IMPLEMENTED.

`TaskManager` owns the tasks and is the only place allowed to change their status,
so "who is pending / assigned / completed" has exactly one answer at any time.
It performs no assignment: it hands out the pending set and records what the
assigner (`assignment.py`) or the simulator (Stage 5) decides.

Task generation places delivery points that are actually reachable in the Stage-1
voxel city: outside buildings, at `delivery_altitude_agl` above the local terrain,
inside the flight envelope, and at least `min_separation` apart so that several
tasks do not collapse onto one voxel.

Deadlines
---------
A deadline needs a notion of "how long should this take", but at generation time
no UAV has been assigned yet, so there is no true flight time. The baseline used
here is the straight-line one-way time from the NEAREST depot at cruise speed,
inflated by `tasks.time_window.deadline_slack_factor`, then clamped into
`[deadline_min, deadline_max]`:

    deadline = release + clip(slack * dist_to_nearest_depot / cruise_speed,
                              deadline_min, deadline_max)

Detour around buildings is deliberately NOT modelled here. Doing so would need a
path planner (Stage 4) inside the task generator, and it would hide exactly the
effect the Stage-12 deadline-violation-rate metric is meant to expose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .task import Task, TaskStatus

__all__ = ["TaskGenerationConfig", "TaskManager"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TaskGenerationConfig:
    """Parameters of task generation (the `tasks:` section in YAML)."""

    count: int = 20
    mode: str = "random"
    cluster_count: int = 4
    min_separation: float = 60.0
    delivery_altitude_agl: float = 35.0
    forbid_inside_buildings: bool = True
    border_margin: float = 50.0
    weight_min: float = 0.5
    weight_max: float = 5.0
    weight_distribution: str = "uniform"
    priority_levels: int = 3
    priority_weights: tuple[float, ...] = (0.5, 0.3, 0.2)
    release_horizon: float = 0.0
    deadline_min: float = 900.0
    deadline_max: float = 3600.0
    deadline_slack_factor: float = 1.4

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError(f"count must be >= 0, got {self.count}")
        if self.mode not in ("random", "clustered"):
            raise ValueError(f"unsupported generation mode {self.mode!r}")
        if self.weight_distribution not in ("uniform", "lognormal"):
            raise ValueError(f"unknown weight_distribution {self.weight_distribution!r}")
        if self.weight_min <= 0.0 or self.weight_max < self.weight_min:
            raise ValueError("weight_min/max are inconsistent")
        if len(self.priority_weights) != self.priority_levels:
            raise ValueError(
                f"priority_weights has {len(self.priority_weights)} entries but "
                f"priority_levels is {self.priority_levels}"
            )
        if abs(sum(self.priority_weights) - 1.0) > 1e-6:
            raise ValueError("priority_weights must sum to 1")
        if self.deadline_min <= 0.0 or self.deadline_max < self.deadline_min:
            raise ValueError("deadline_min/max are inconsistent")
        if self.deadline_slack_factor < 1.0:
            raise ValueError("deadline_slack_factor must be >= 1")

    @classmethod
    def from_config(cls, tasks_cfg: Mapping[str, Any]) -> "TaskGenerationConfig":
        generation = dict(tasks_cfg.get("generation", {}) or {})
        weight = dict(tasks_cfg.get("weight", {}) or {})
        priority = dict(tasks_cfg.get("priority", {}) or {})
        window = dict(tasks_cfg.get("time_window", {}) or {})
        return cls(
            count=int(tasks_cfg.get("count", 20)),
            mode=str(generation.get("mode", "random")),
            cluster_count=int(generation.get("cluster_count", 4)),
            min_separation=float(generation.get("min_separation", 60.0)),
            delivery_altitude_agl=float(generation.get("delivery_altitude_agl", 35.0)),
            forbid_inside_buildings=bool(generation.get("forbid_inside_buildings", True)),
            border_margin=float(generation.get("border_margin", 50.0)),
            weight_min=float(weight.get("min", 0.5)),
            weight_max=float(weight.get("max", 5.0)),
            weight_distribution=str(weight.get("distribution", "uniform")),
            priority_levels=int(priority.get("levels", 3)),
            priority_weights=tuple(float(v) for v in priority.get("weights", (0.5, 0.3, 0.2))),
            release_horizon=float(window.get("release_horizon", 0.0)),
            deadline_min=float(window.get("deadline_min", 900.0)),
            deadline_max=float(window.get("deadline_max", 3600.0)),
            deadline_slack_factor=float(window.get("deadline_slack_factor", 1.4)),
        )


class TaskManager:
    """Holds the task set and is the single owner of task status."""

    def __init__(self, tasks: Sequence[Task] | None = None) -> None:
        self.tasks: dict[int, Task] = {}
        for task in tasks or ():
            self.add(task)

    # ------------------------------------------------------------------ #
    # generation
    # ------------------------------------------------------------------ #
    @classmethod
    def generate(
        cls,
        cfg: Mapping[str, Any],
        voxel_map: Any,
        depots: Sequence[Sequence[float]],
        rng: np.random.Generator | None = None,
        count: int | None = None,
    ) -> "TaskManager":
        """Generate a reachable task set inside a Stage-1 voxel city.

        `cfg` may be the whole config or just its `tasks:` section, in which case
        `cruise_speed` falls back to 15 m/s for the deadline baseline.
        """
        tasks_cfg = cfg["tasks"] if "tasks" in cfg else cfg
        config = TaskGenerationConfig.from_config(tasks_cfg)
        if count is not None:
            config = TaskGenerationConfig(**{**config.__dict__, "count": int(count)})

        cruise_speed = 15.0
        if "uav" in cfg:
            cruise_speed = float(cfg["uav"]["kinematics"]["cruise_speed"])
        airspace = dict(cfg.get("environment", {}).get("airspace", {}) or {}) if "environment" in cfg else {}
        max_altitude = float(airspace.get("max_altitude", float("inf")))

        generator = np.random.default_rng(0) if rng is None else rng
        depot_array = np.asarray(depots, dtype=np.float64).reshape(-1, 3)
        if depot_array.size == 0:
            raise ValueError("at least one depot is required to generate deadlines")

        spec = voxel_map.spec
        margin = config.border_margin
        centres = cls._cluster_centres(config, spec, generator)

        locations: list[FloatArray] = []
        attempts = 0
        max_attempts = max(2000, 400 * max(1, config.count))
        while len(locations) < config.count and attempts < max_attempts:
            attempts += 1
            if config.mode == "clustered":
                centre = centres[generator.integers(len(centres))]
                sigma = 0.10 * min(spec.size_x, spec.size_y)
                x = float(generator.normal(centre[0], sigma))
                y = float(generator.normal(centre[1], sigma))
            else:
                x = float(generator.uniform(spec.origin[0] + margin,
                                            spec.origin[0] + spec.size_x - margin))
                y = float(generator.uniform(spec.origin[1] + margin,
                                            spec.origin[1] + spec.size_y - margin))
            if not (spec.origin[0] + margin <= x <= spec.origin[0] + spec.size_x - margin):
                continue
            if not (spec.origin[1] + margin <= y <= spec.origin[1] + spec.size_y - margin):
                continue

            index_xy = voxel_map.world_to_index((x, y, spec.origin[2]))
            ground = voxel_map.terrain_height_at(index_xy)
            z = ground + config.delivery_altitude_agl
            if z > max_altitude:
                continue

            candidate = np.array([x, y, z], dtype=np.float64)
            index = voxel_map.world_to_index(candidate)
            if not voxel_map.in_bounds(index):
                continue
            if config.forbid_inside_buildings and voxel_map.is_occupied(index):
                continue
            if any(
                float(np.linalg.norm(candidate[:2] - other[:2])) < config.min_separation
                for other in locations
            ):
                continue
            locations.append(candidate)

        if len(locations) < config.count:
            raise RuntimeError(
                f"could only place {len(locations)} of {config.count} tasks after "
                f"{attempts} attempts; relax tasks.generation.min_separation "
                f"({config.min_separation} m) or lower the building fill ratio"
            )

        tasks: list[Task] = []
        for task_id, location in enumerate(locations):
            weight = cls._sample_weight(config, generator)
            priority = cls._sample_priority(config, generator)
            release = (
                float(generator.uniform(0.0, config.release_horizon))
                if config.release_horizon > 0.0
                else 0.0
            )
            distance = float(
                np.min(np.linalg.norm(depot_array - location[None, :], axis=1))
            )
            travel = distance / cruise_speed
            window = float(
                np.clip(config.deadline_slack_factor * travel,
                        config.deadline_min, config.deadline_max)
            )
            tasks.append(
                Task(
                    task_id=task_id,
                    location=location,
                    payload_weight=weight,
                    priority=priority,
                    deadline=release + window,
                    release_time=release,
                    metadata={
                        "nearest_depot_distance_m": round(distance, 2),
                        "straight_line_travel_s": round(travel, 2),
                    },
                )
            )
        return cls(tasks)

    @staticmethod
    def _cluster_centres(
        config: TaskGenerationConfig,
        spec: Any,
        rng: np.random.Generator,
    ) -> FloatArray:
        margin = config.border_margin
        count = max(1, config.cluster_count)
        xs = rng.uniform(spec.origin[0] + margin,
                         spec.origin[0] + spec.size_x - margin, size=count)
        ys = rng.uniform(spec.origin[1] + margin,
                         spec.origin[1] + spec.size_y - margin, size=count)
        return np.stack([xs, ys], axis=1)

    @staticmethod
    def _sample_weight(config: TaskGenerationConfig, rng: np.random.Generator) -> float:
        if config.weight_distribution == "uniform":
            return float(rng.uniform(config.weight_min, config.weight_max))
        sigma = 0.6
        sample = float(rng.lognormal(mean=0.0, sigma=sigma))
        normalised = min(sample / float(np.exp(sigma * 2.326)), 1.0)
        return config.weight_min + normalised * (config.weight_max - config.weight_min)

    @staticmethod
    def _sample_priority(config: TaskGenerationConfig, rng: np.random.Generator) -> int:
        levels = np.arange(1, config.priority_levels + 1)
        return int(rng.choice(levels, p=np.asarray(config.priority_weights)))

    # ------------------------------------------------------------------ #
    # container behaviour
    # ------------------------------------------------------------------ #
    def add(self, task: Task) -> None:
        if task.task_id in self.tasks:
            raise ValueError(f"task {task.task_id} already exists")
        self.tasks[task.task_id] = task

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self) -> Iterator[Task]:
        return iter(self.tasks.values())

    def __getitem__(self, task_id: int) -> Task:
        return self.tasks[task_id]

    def __contains__(self, task_id: object) -> bool:
        return task_id in self.tasks

    def get(self, task_id: int) -> Task:
        if task_id not in self.tasks:
            raise KeyError(f"unknown task {task_id}")
        return self.tasks[task_id]

    # ------------------------------------------------------------------ #
    # views by status
    # ------------------------------------------------------------------ #
    def by_status(self, status: TaskStatus) -> list[Task]:
        return [t for t in self.tasks.values() if t.status is status]

    @property
    def pending(self) -> list[Task]:
        return self.by_status(TaskStatus.PENDING)

    @property
    def assigned(self) -> list[Task]:
        return self.by_status(TaskStatus.ASSIGNED)

    @property
    def in_progress(self) -> list[Task]:
        return self.by_status(TaskStatus.IN_PROGRESS)

    @property
    def completed(self) -> list[Task]:
        return self.by_status(TaskStatus.COMPLETED)

    @property
    def failed(self) -> list[Task]:
        return self.by_status(TaskStatus.FAILED)

    @property
    def open_tasks(self) -> list[Task]:
        return [t for t in self.tasks.values() if t.is_open]

    def released(self, now: float) -> list[Task]:
        """Pending tasks whose release time has arrived."""
        return [t for t in self.pending if t.is_released(now)]

    def for_uav(self, uav_id: int) -> list[Task]:
        return [t for t in self.tasks.values() if t.assigned_uav == uav_id]

    def sorted_by_urgency(self, tasks: Sequence[Task] | None = None) -> list[Task]:
        """Highest priority first, then earliest deadline, then lowest id."""
        pool = list(self.pending if tasks is None else tasks)
        return sorted(pool, key=lambda t: (-t.priority, t.deadline, t.task_id))

    # ------------------------------------------------------------------ #
    # status transitions -- the only writer of Task.status
    # ------------------------------------------------------------------ #
    def mark_assigned(self, task_id: int, uav_id: int, now: float = 0.0) -> None:
        self.get(task_id).mark_assigned(uav_id, now)

    def mark_in_progress(self, task_id: int, now: float = 0.0) -> None:
        self.get(task_id).mark_in_progress(now)

    def mark_completed(self, task_id: int, now: float = 0.0) -> None:
        self.get(task_id).mark_completed(now)

    def mark_failed(self, task_id: int, reason: str, now: float = 0.0) -> None:
        self.get(task_id).mark_failed(reason, now)

    def release(self, task_id: int) -> None:
        self.get(task_id).release()

    def reset(self) -> None:
        """Return every task to PENDING (used between benchmark repetitions)."""
        for task in self.tasks.values():
            task.status = TaskStatus.PENDING
            task.assigned_uav = None
            task.assigned_at = None
            task.started_at = None
            task.completed_at = None
            task.failure_reason = None

    # ------------------------------------------------------------------ #
    # aggregate metrics
    # ------------------------------------------------------------------ #
    @property
    def total_weight(self) -> float:
        return float(sum(t.payload_weight for t in self.tasks.values()))

    @property
    def completion_rate(self) -> float:
        if not self.tasks:
            return 0.0
        return len(self.completed) / len(self.tasks)

    def deadline_violations(self) -> list[Task]:
        return [t for t in self.completed if not t.met_deadline()]

    def status_counts(self) -> dict[str, int]:
        return {status.value: len(self.by_status(status)) for status in TaskStatus}

    def to_tokens(self) -> FloatArray:
        """Stacked task tokens, shape (n_tasks, task_feature_dim)."""
        if not self.tasks:
            return np.zeros((0, 8), dtype=np.float64)
        ordered = [self.tasks[k] for k in sorted(self.tasks)]
        return np.stack([t.to_token() for t in ordered], axis=0)

    def summary(self) -> dict[str, Any]:
        weights = [t.payload_weight for t in self.tasks.values()]
        return {
            "count": len(self.tasks),
            "status_counts": self.status_counts(),
            "completion_rate": round(self.completion_rate, 4),
            "total_weight_kg": round(self.total_weight, 3),
            "weight_min_kg": round(min(weights), 3) if weights else 0.0,
            "weight_max_kg": round(max(weights), 3) if weights else 0.0,
            "priority_counts": {
                p: sum(1 for t in self.tasks.values() if t.priority == p)
                for p in sorted({t.priority for t in self.tasks.values()})
            },
        }

    def __repr__(self) -> str:
        counts = self.status_counts()
        return (
            f"TaskManager({len(self.tasks)} tasks: "
            f"{counts['pending']} pending, {counts['assigned']} assigned, "
            f"{counts['completed']} completed)"
        )
