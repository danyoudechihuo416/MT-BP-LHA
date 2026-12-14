"""
planner -- Layer 2: constraint-aware 3D path planning.

Stage 4 (implemented): the traditional baseline the learned heuristic must beat.

    SearchNode         (x, y, z, remaining_energy, payload_weight, mission_state)
    ConstraintChecker  collision / altitude / safety distance / battery /
                       payload / return-feasibility
    AStar3D            26-connected f(n) = g(n) + h(n), plus Dijkstra3D and
                       WeightedAStar3D
    PathPlanner        plan_path(environment, uav_state, task) -> MissionPlan

Stage 10 adds `BPLHAStar` in `learned_astar.py`, replacing h with h_theta and
changing nothing else.

Typical use::

    from planner import PathPlanner

    engine = PathPlanner.from_config(cfg, scenario.voxel_map,
                                     obstacles=scenario.obstacles)
    plan = engine.plan(uav, task)
    if plan:
        print(plan.distance_total_m, plan.energy_total_wh, plan.duration_total_s)
"""

from __future__ import annotations

from .astar3d import (
    AStar3D,
    CostWeights,
    Dijkstra3D,
    PlanResult,
    WeightedAStar3D,
    build_planner,
)
from .constraints import ConstraintChecker, ConstraintConfig, EdgeCost
from .node import SearchNode, path_indices, reconstruct_path
from .path_planner import MissionPlan, PathPlanner, plan_path

__all__ = [
    "AStar3D",
    "ConstraintChecker",
    "ConstraintConfig",
    "CostWeights",
    "Dijkstra3D",
    "EdgeCost",
    "MissionPlan",
    "PathPlanner",
    "PlanResult",
    "SearchNode",
    "WeightedAStar3D",
    "build_planner",
    "path_indices",
    "plan_path",
    "reconstruct_path",
]
