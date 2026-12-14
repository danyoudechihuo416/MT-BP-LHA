"""Stage 7.5: the one-shot sealed final-test evaluation.

Every method is scored on the same 300 pre-registered scenarios, through the same
`score_plan` -> `ExpertSolver.evaluate` path, with the same objective weights and
the same rebuilt UAV and Task objects. Nothing here selects, tunes or searches:
the design was frozen at `stage7-allocator-trained` and the seeds were sealed
before any of them existed.

Methods:
    A1-A5  the five production Transformer seeds
    B      the representative checkpoint (seed 17, rule fixed in Stage 7.4-B)
    C      greedy_nearest              -- the original rule baseline
    D      balanced_feasible_greedy    -- the strong non-learning baseline
    E      hybrid expert               -- the label, i.e. the imitation target
    F      representative + independent_argmax  -- decoder ablation only

Percentages are defined once and used consistently:
    improvement vs baseline = (J_baseline - J_model) / J_baseline * 100
    gap to expert           = (J_model - J_expert) / J_expert * 100
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "OBJECTIVE_TERMS",
    "fleet_bucket",
    "improvement_pct",
    "gap_to_expert_pct",
    "task_bucket",
    "weighted_contributions",
]

#: The objective's terms, in the order they are reported everywhere in Stage 7.
OBJECTIVE_TERMS: tuple[str, ...] = (
    "total_energy_wh", "completion_time_s", "deadline_violations",
    "workload_imbalance", "battery_risk", "unassigned",
)

#: Term -> the `task_planning.expert.objective` weight that scales it into J.
TERM_WEIGHT_KEY: Mapping[str, str] = {
    "total_energy_wh": "w_energy",
    "completion_time_s": "w_time",
    "workload_imbalance": "w_balance",
    "battery_risk": "w_risk",
    "deadline_violations": "w_deadline_penalty",
    "unassigned": "w_infeasible_penalty",
}


def improvement_pct(model_j: float, baseline_j: float) -> float:
    """How much cheaper the model is than a baseline, as a percentage of the baseline."""
    return (baseline_j - model_j) / baseline_j * 100.0


def gap_to_expert_pct(model_j: float, expert_j: float) -> float:
    """How much dearer the model is than the expert, as a percentage of the expert."""
    return (model_j - expert_j) / expert_j * 100.0


def weighted_contributions(terms: Mapping[str, float],
                           weights: Mapping[str, float]) -> dict[str, float]:
    """Each term's contribution to J in Wh-equivalent.

    Reporting only total J hides the mechanism: two methods can reach the same J
    by trading energy against lateness, and the paper has to say which.
    """
    return {term: float(weights[TERM_WEIGHT_KEY[term]]) * float(terms.get(term, 0.0))
            for term in OBJECTIVE_TERMS}


#: Fleet-size buckets, fixed BEFORE any method result was seen.
FLEET_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("3 UAV", 3, 3), ("4 UAV", 4, 4), ("5-6 UAV", 5, 6), ("7-8 UAV", 7, 8),
)
#: Task-count buckets, likewise fixed in advance and spanning the generator's 8-32.
TASK_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("8-15 tasks", 8, 15), ("16-23 tasks", 16, 23), ("24-32 tasks", 24, 32),
)


def fleet_bucket(n_uav: int) -> str:
    for name, lo, hi in FLEET_BUCKETS:
        if lo <= n_uav <= hi:
            return name
    return "other"


def task_bucket(n_task: int) -> str:
    for name, lo, hi in TASK_BUCKETS:
        if lo <= n_task <= hi:
            return name
    return "other"


def describe(values: Sequence[float], n_boot: int = 10_000,
             seed: int = 2026) -> dict[str, float]:
    """mean / std / median / min / max plus a bootstrap CI on the mean."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n": int(v.size),
    }


def rule_plan(bank: Any, cfg: Mapping[str, Any], seed: int,
              ) -> tuple[np.ndarray, np.ndarray]:
    """`greedy_nearest` on the rebuilt scenario, as a padded (assignment, order)."""
    from task_planning.assignment import build_assigner

    uavs, tasks, solver = bank.get(seed)
    uav_ids, task_ids = sorted(uavs), sorted(tasks)
    fleet = type("F", (), {"__iter__": lambda self: iter(uavs.values()),
                           "ids": uav_ids, "fleet_size": len(uavs),
                           "__getitem__": lambda self, k: uavs[k]})()
    plan = build_assigner(copy.deepcopy(cfg), solver.energy_model,
                          wind=solver.wind).assign(fleet, list(tasks.values()))
    assignment = np.zeros((16, 64), dtype=np.uint8)
    order = np.full(64, -1, dtype=np.int16)
    for uid, queue in plan.assignments.items():
        for rank, task_id in enumerate(queue):
            assignment[uav_ids.index(int(uid)), task_ids.index(int(task_id))] = 1
            order[task_ids.index(int(task_id))] = rank
    return assignment, order
