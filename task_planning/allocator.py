"""
task_planning/allocator.py
--------------------------
DEPRECATED -- superseded by `task_planning/assignment.py` in Stage 3.

This file was a Stage-0 placeholder for the allocation interface. Stage 3 fixed the
module layout as `task.py` / `task_manager.py` / `assignment.py` /
`multi_uav_manager.py`, so the interface and the rule baseline now live in
`assignment.py`. Nothing new should be added here.

It survives only as a thin re-export so that any earlier import keeps working; it
is safe to delete this file.
"""

from __future__ import annotations

from .assignment import (
    Allocation,
    BaseAssignment,
    FeasibilityCheck,
    GreedyNearestAssignment,
    build_assigner,
    check_task_feasibility,
    score_allocation,
)

#: Historic aliases from the Stage-0 sketch.
BaseAllocator = BaseAssignment
RuleBasedAllocator = GreedyNearestAssignment
build_allocator = build_assigner

__all__ = [
    "Allocation",
    "BaseAllocator",
    "BaseAssignment",
    "FeasibilityCheck",
    "RuleBasedAllocator",
    "build_allocator",
    "build_assigner",
    "check_task_feasibility",
    "score_allocation",
]
