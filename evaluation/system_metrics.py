"""
evaluation/system_metrics.py
----------------------------
Denominator-explicit derived metrics for the end-to-end system experiments.

`evaluation/metrics.py::episode_metrics()` is NOT modified. Every historical
field keeps its meaning and its value, because published Stage 5, 6.6 and 11-C
numbers were computed with it. What this module adds is a layer of derived
quantities whose denominators are stated in their names, plus a machine-readable
record of what every paper-facing rate actually divides by.

The problem it exists to fix
----------------------------
`episode_metrics()` defines `total = len(missions)` -- the missions an arm
ATTEMPTED. So `delivery_rate` and `task_completion_rate` are conditional on
attempting, and an arm that attempts fewer tasks scores a flattering rate. In
Stage 11-C1R both arms assign all 2 400 tasks with 0 unassigned, yet the recorded
denominators are 2 373 and 2 308, which makes those two fields invalid for a
cross-allocator comparison.

Three distinct concepts, three distinct names, never merged:

* `task_completion_rate_assigned` = delivered / ASSIGNED -- the cross-allocator
  completion metric. Both arms assign every task, so the denominator is shared.
* `attempt_success_rate`          = delivered / ATTEMPTED -- how often a started
  mission finished. Diagnostic; not comparable across arms.
* `delivery_rate` (historical)    = delivered / ATTEMPTED -- identical to
  `attempt_success_rate` by construction, retained under its old name so old
  records stay readable. Do not use it in a paper without naming its denominator.

Never write "delivery rate" unqualified.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

__all__ = ["derive_completion_metrics", "METRIC_DEFINITIONS",
           "denominator_audit"]


def derive_completion_metrics(arm: Mapping[str, Any]) -> dict[str, float]:
    """Denominator-explicit completion figures for one episode-arm record.

    Reads only fields `episode_metrics()` and the experiment runner already
    recorded, and divides them with the denominator named. This is not a second
    scoring path: no mission is re-scored, no cost is recomputed.
    """
    delivered = float(arm.get("tasks_delivered", 0.0))
    attempted = float(arm.get("tasks_total", 0.0))
    assigned = float(arm.get("assigned_count", 0) or 0.0)
    unassigned = float(arm.get("unassigned_count", 0) or 0.0)
    out = {
        "tasks_assigned": assigned,
        "tasks_unassigned": unassigned,
        "tasks_attempted": attempted,
        "tasks_delivered": delivered,
        "task_completion_rate_assigned":
            (delivered / assigned) if assigned > 0 else math.nan,
        "attempt_success_rate":
            (delivered / attempted) if attempted > 0 else math.nan,
        "attempt_rate_of_assigned":
            (attempted / assigned) if assigned > 0 else math.nan,
    }
    if assigned > 0:
        # Energy per DELIVERED task is the historical field; per ASSIGNED task
        # answers "what did the whole workload cost", which is the question a
        # fleet operator asks. Both are reported, neither replaces the other.
        energy = float(arm.get("total_energy_wh", 0.0))
        out["energy_per_assigned_task_wh"] = energy / assigned
    return out


def denominator_audit(arm: Mapping[str, Any]) -> dict[str, bool]:
    """Flag the record-level conditions that make conditional rates unsafe."""
    attempted = float(arm.get("tasks_total", 0.0))
    assigned = float(arm.get("assigned_count", 0) or 0.0)
    return {
        "all_assigned_were_attempted": bool(abs(attempted - assigned) < 1e-9),
        "nothing_left_unassigned":
            bool(float(arm.get("unassigned_count", 0) or 0.0) == 0.0),
    }


#: Numerator / denominator / conditioning population for every paper-facing
#: quantity. `comparable_across_arms` is the field that matters: it is False
#: exactly when the denominator can differ between the two allocators.
METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "task_completion_rate_assigned": {
        "source": "derived (evaluation/system_metrics.py)",
        "numerator": "missions with delivered == True",
        "denominator": "tasks ASSIGNED by the allocator (allocation.assigned_count)",
        "population": "every assigned task, whether or not a mission was started",
        "comparable_across_arms": True,
        "note": ("the cross-allocator completion metric. Both arms assign all "
                 "tasks with 0 unassigned, so the denominator is identical."),
    },
    "attempt_success_rate": {
        "source": "derived (evaluation/system_metrics.py)",
        "numerator": "missions with delivered == True",
        "denominator": "missions ATTEMPTED (len(missions))",
        "population": "missions the scheduler actually started",
        "comparable_across_arms": False,
        "note": ("conditional on attempting. An arm that starts fewer missions "
                 "scores higher here for free."),
    },
    "delivery_rate": {
        "source": "historical (evaluation/metrics.py) -- UNCHANGED",
        "numerator": "missions with delivered == True",
        "denominator": "missions ATTEMPTED (total = len(missions))",
        "population": "missions the scheduler actually started",
        "comparable_across_arms": False,
        "note": ("identical to attempt_success_rate by construction. Retained "
                 "so historical records stay readable; never quote it without "
                 "naming the denominator."),
    },
    "task_completion_rate": {
        "source": "historical (evaluation/metrics.py) -- UNCHANGED",
        "numerator": "missions with is_completed == True",
        "denominator": "missions ATTEMPTED (total = len(missions))",
        "population": "missions the scheduler actually started",
        "comparable_across_arms": False,
        "note": "completed includes returned-home; still attempt-conditional.",
    },
    "deadline_violations": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "delivered missions with met_deadline == False",
        "denominator": "none -- it is a COUNT",
        "population": "DELIVERED missions only",
        "comparable_across_arms": True,
        "note": ("a count, so it is comparable, but it is conditioned on "
                 "delivery: a task never delivered cannot violate a deadline. "
                 "An arm that delivers more can score more violations while "
                 "being better."),
    },
    "deadline_violation_rate": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "delivered missions with met_deadline == False",
        "denominator": "DELIVERED missions",
        "population": "delivered missions only",
        "comparable_across_arms": False,
        "note": "denominator is each arm's own delivered count.",
    },
    "average_delivery_time_s": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "sum of delivery_time over delivered missions",
        "denominator": "DELIVERED missions",
        "population": "delivered missions with a recorded delivery_time",
        "comparable_across_arms": False,
        "note": ("a mean over each arm's own delivered set. Safe when both arms "
                 "deliver nearly everything, as in Stage 11-C1R; unsafe when "
                 "delivery counts differ materially, as in Stage 11-C1."),
    },
    "energy_per_task_wh": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "total energy over ALL missions, delivered or not",
        "denominator": "DELIVERED missions",
        "population": "mixed -- the numerator includes failed missions",
        "comparable_across_arms": False,
        "note": ("numerator and denominator range over different populations. "
                 "Failed missions add energy without adding a delivery, so an "
                 "arm that fails more is penalised twice. Comparable only when "
                 "both arms deliver nearly everything."),
    },
    "energy_per_assigned_task_wh": {
        "source": "derived (evaluation/system_metrics.py)",
        "numerator": "total energy over ALL missions",
        "denominator": "tasks ASSIGNED",
        "population": "the whole assigned workload",
        "comparable_across_arms": True,
        "note": "shared denominator; what the whole workload cost to serve.",
    },
    "total_energy_wh": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "sum of energy_consumed over all missions",
        "denominator": "none -- it is a TOTAL",
        "population": "all missions attempted",
        "comparable_across_arms": True,
        "note": "confounded with throughput whenever delivery counts differ.",
    },
    "makespan_s": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "max completion_time",
        "denominator": "none -- it is a MAXIMUM",
        "population": "missions with a completion_time",
        "comparable_across_arms": True,
        "note": ("an arm that abandons work early finishes earlier. Read with "
                 "the completion rate beside it."),
    },
    "workload_imbalance": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "population std of per-UAV mission counts",
        "denominator": "none -- it is a DISPERSION",
        "population": "every UAV in the fleet, zero-filled",
        "comparable_across_arms": True,
        "note": ("counts ASSIGNED missions, not delivered ones, so it measures "
                 "the allocation directly and is not throughput-conditional."),
    },
    "replans_total": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "sum of per-mission replan counts",
        "denominator": "none -- it is a COUNT",
        "population": "all missions attempted",
        "comparable_across_arms": True,
        "note": ("a rate would need dividing by attempted missions, which is "
                 "arm-dependent; the count is reported instead."),
    },
    "battery_violations": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "missions with battery_violation == True",
        "denominator": "none -- it is a COUNT",
        "population": "all missions attempted",
        "comparable_across_arms": True,
        "note": "a safety count; 0 is the only acceptable value.",
    },
    "stranded_uavs": {
        "source": "historical (evaluation/metrics.py)",
        "numerator": "missions with stranded == True",
        "denominator": "none -- it is a COUNT",
        "population": "all missions attempted",
        "comparable_across_arms": True,
        "note": "stranded is NOT a battery reserve violation (Stage 6.6).",
    },
    "path_validity_rate": {
        "source": "evaluation/path_validity.py",
        "numerator": "executed legs whose replay reports no violation",
        "denominator": "executed legs that RETURNED a path",
        "population": "successful legs only -- a failed leg has no path to judge",
        "comparable_across_arms": True,
        "note": ("NOT RECORDED in Stage 11-C1 or 11-C1R: neither runner "
                 "persisted leg geometry. Measured at planner level in Stage "
                 "11-A (100% over 1 800 records)."),
    },
}
