"""
task_planning -- Layer 1: multi-UAV task allocation and ordering.

Stage 3 (implemented): the data model and the rule-based baseline. No learning.

    Task                delivery task T_j = (location, weight, priority, deadline)
    TaskManager         generation + the single owner of task status
    MultiUAVManager     fleet-level view over many UAVState objects
    assignment.py       the Stage-2 feasibility bridge and three rule strategies

Stage 7 will add `TransformerAllocator` against the same `BaseAssignment`
interface, so nothing downstream has to change.

Typical use::

    from task_planning import MultiUAVManager, TaskManager, build_assigner

    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(cfg, voxel_map, fleet.depots, rng)
    plan = build_assigner(cfg).assign(fleet, tasks.pending)
    print(plan.format_table())
"""

from __future__ import annotations

from .assignment import (
    Allocation,
    AssignmentConfig,
    BaseAssignment,
    FeasibilityCheck,
    GreedyNearestAssignment,
    GreedyPriorityAssignment,
    RoundRobinAssignment,
    TripPlan,
    build_assigner,
    check_task_feasibility,
    score_allocation,
)
from .dataset_generator import ENV_FEATURES, DatasetGenerator, GenerationConfig
from .dataset_statistics import DatasetReport, analyse_dataset, write_report
from .expert_solver import ExpertConfig, ExpertObjective, ExpertSolution, ExpertSolver
from .multi_uav_manager import MultiUAVManager
from .task import TASK_TOKEN_FEATURES, Task, TaskStatus
from .task_dataset import TaskPlanningDataset, collate_allocation_batch
from .task_manager import TaskGenerationConfig, TaskManager

__all__ = [
    "ENV_FEATURES",
    "TASK_TOKEN_FEATURES",
    "Allocation",
    "AssignmentConfig",
    "BaseAssignment",
    "DatasetGenerator",
    "DatasetReport",
    "ExpertConfig",
    "ExpertObjective",
    "ExpertSolution",
    "ExpertSolver",
    "FeasibilityCheck",
    "GenerationConfig",
    "GreedyNearestAssignment",
    "GreedyPriorityAssignment",
    "MultiUAVManager",
    "RoundRobinAssignment",
    "Task",
    "TaskGenerationConfig",
    "TaskManager",
    "TaskPlanningDataset",
    "TaskStatus",
    "TripPlan",
    "analyse_dataset",
    "build_assigner",
    "check_task_feasibility",
    "collate_allocation_batch",
    "score_allocation",
    "write_report",
]
