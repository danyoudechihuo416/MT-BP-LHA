"""
evaluation/metrics.py
---------------------
System-level metrics of one delivery episode.

Stage      : 5  (episode metrics, IMPLEMENTED)
             12 (cross-seed aggregation, significance tests -- NOT IMPLEMENTED)

`episode_metrics()` turns a list of `Mission` records into the numbers the project
is judged on. It reads only the records and the final fleet state, so it can be
re-run on a stored episode without re-simulating anything.

Two definitions worth stating explicitly, because papers differ:

  delivered vs completed   A parcel can reach the customer while the aircraft fails
                           to get home. `delivered` counts the parcel;
                           `completed` counts the whole sortie. Reporting only one
                           of them would either flatter or slander the planner.
  delivery time            Measured from the task's RELEASE time, not from take-off,
                           so a task that waited in a queue is charged for the wait.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["METRIC_KEYS", "episode_metrics"]

#: Order used when printing a report; also the contract the Stage-12 tables expect.
METRIC_KEYS: tuple[str, ...] = (
    "tasks_total",
    "tasks_completed",
    "tasks_delivered",
    "tasks_failed",
    "task_completion_rate",
    "delivery_rate",
    "total_energy_wh",
    "total_flight_time_s",
    "total_distance_m",
    "makespan_s",
    "average_delivery_time_s",
    "average_turnaround_time_s",
    "battery_violations",
    "battery_violation_rate",
    "stranded_uavs",
    "deadline_violations",
    "deadline_violation_rate",
    "energy_per_task_wh",
    "energy_per_kg_km",
    "mean_soc_at_home",
    "workload_imbalance",
    "expanded_nodes_total",
    "planning_ms_total",
    "replans_total",
)


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def episode_metrics(
    missions: Sequence[Any],
    fleet: Any = None,
    tasks: Mapping[int, Any] | None = None,
) -> dict[str, Any]:
    """Compute the system-level metrics of one episode.

    `fleet` and `tasks` are optional: everything essential comes from the mission
    records, and the extras only add fleet-state cross-checks.
    """
    total = len(missions)
    completed = [m for m in missions if m.is_completed]
    delivered = [m for m in missions if m.delivered]
    failed = [m for m in missions if m.is_failed]

    energy = float(sum(m.energy_consumed for m in missions))
    flight_time = float(sum(m.duration_total_s for m in missions))
    distance = float(sum(m.distance_total_m for m in missions))

    finish_times = [
        m.completion_time for m in missions if m.completion_time is not None
    ]
    makespan = max(finish_times) if finish_times else 0.0

    delivery_times = [
        m.delivery_time for m in delivered if m.delivery_time is not None
    ]
    turnarounds = [
        m.turnaround_time for m in completed if m.turnaround_time is not None
    ]

    battery_violations = sum(1 for m in missions if m.battery_violation)
    stranded = sum(1 for m in missions if m.stranded)
    late = sum(1 for m in delivered if not m.met_deadline)

    # kg-km actually carried: only the loaded leg carries cargo.
    kg_km = float(
        sum(m.payload_weight * m.distance_delivery_m / 1000.0 for m in delivered)
    )

    socs = [m.soc_at_home for m in completed if m.soc_at_home is not None]

    workload: dict[int, int] = {}
    for mission in missions:
        if mission.assigned_uav >= 0:
            workload[mission.assigned_uav] = workload.get(mission.assigned_uav, 0) + 1
    if fleet is not None and hasattr(fleet, "ids"):
        for uav_id in fleet.ids:
            workload.setdefault(int(uav_id), 0)
    counts = list(workload.values())
    imbalance = float(np.std(counts)) if len(counts) > 1 else 0.0

    metrics: dict[str, Any] = {
        "tasks_total": total,
        "tasks_completed": len(completed),
        "tasks_delivered": len(delivered),
        "tasks_failed": len(failed),
        "task_completion_rate": (len(completed) / total) if total else 0.0,
        "delivery_rate": (len(delivered) / total) if total else 0.0,
        "total_energy_wh": energy,
        "total_flight_time_s": flight_time,
        "total_distance_m": distance,
        "makespan_s": float(makespan),
        "average_delivery_time_s": _mean(delivery_times),
        "average_turnaround_time_s": _mean(turnarounds),
        "battery_violations": battery_violations,
        "battery_violation_rate": (battery_violations / total) if total else 0.0,
        "stranded_uavs": stranded,
        "deadline_violations": late,
        "deadline_violation_rate": (late / len(delivered)) if delivered else 0.0,
        "energy_per_task_wh": (energy / len(delivered)) if delivered else 0.0,
        "energy_per_kg_km": (energy / kg_km) if kg_km > 0.0 else 0.0,
        "mean_soc_at_home": _mean(socs),
        "workload_imbalance": imbalance,
        "expanded_nodes_total": int(sum(m.expanded_nodes for m in missions)),
        "planning_ms_total": float(sum(m.planning_ms for m in missions)),
        "replans_total": int(sum(m.replans for m in missions)),
    }

    if fleet is not None and hasattr(fleet, "total_energy_used"):
        # Cross-check: the fleet's own telemetry must agree with the records.
        metrics["fleet_energy_used_wh"] = float(fleet.total_energy_used)
        metrics["energy_bookkeeping_error_wh"] = float(fleet.total_energy_used) - energy
    if tasks:
        metrics["tasks_in_manager"] = len(tasks)
    metrics["workload"] = workload
    return metrics


def format_metrics(metrics: Mapping[str, Any]) -> str:
    """Render the metrics in `METRIC_KEYS` order for a console report."""
    lines: list[str] = []
    for key in METRIC_KEYS:
        if key not in metrics:
            continue
        value = metrics[key]
        if isinstance(value, float):
            lines.append(f"  {key:<28} {value:>14.3f}")
        else:
            lines.append(f"  {key:<28} {value:>14}")
    extra = ("fleet_energy_used_wh", "energy_bookkeeping_error_wh")
    for key in extra:
        if key in metrics:
            lines.append(f"  {key:<28} {metrics[key]:>14.3f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Stage 12 -- not implemented yet.
# --------------------------------------------------------------------------- #
def aggregate(*args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("Stage 12: mean +/- std across seeds and significance tests")


def to_dataframe(*args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("Stage 12: results table export (CSV / LaTeX)")
