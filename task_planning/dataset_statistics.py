"""
task_planning/dataset_statistics.py
-----------------------------------
Quality report for the Stage-6 allocation dataset -> `dataset_report.json`.

Stage      : 6
Status     : IMPLEMENTED.

Two jobs, kept apart on purpose:

  describe  distributions -- how many UAVs and tasks, payload spread, expert
            objective spread, feasibility rate, generation speed;
  validate  hard checks -- no NaN or Inf anywhere, no label that assigns a task
            twice or assigns a padded slot, no payload above the UAV capacity, no
            sortie that breaches the battery reserve.

The validation half exists because a silently broken label set is the most expensive
kind of bug in this project: Stage 7 would train happily on it and the failure would
only surface as "the Transformer is mysteriously worse than the rule baseline".
Anything that fails here is reported as a violation with the sample index attached,
and `report["passed"]` is the single gate Stage 7 should check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .task import TASK_TOKEN_FEATURES
from .task_dataset import TaskPlanningDataset, load_manifest

__all__ = ["DatasetReport", "analyse_dataset", "write_report"]

_PAYLOAD_COLUMN = TASK_TOKEN_FEATURES.index("payload_weight")


def _distribution(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    return {
        "count": int(values.size),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values)), 4),
        "p05": round(float(np.percentile(values, 5)), 4),
        "p50": round(float(np.percentile(values, 50)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
    }


def _histogram(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {str(int(u)): int(c) for u, c in zip(unique, counts)}


@dataclass
class DatasetReport:
    """The contents of `dataset_report.json`."""

    root: str
    splits: dict[str, Any] = field(default_factory=dict)
    number_of_samples: int = 0
    uav_number_distribution: dict[str, int] = field(default_factory=dict)
    task_number_distribution: dict[str, int] = field(default_factory=dict)
    payload_distribution: dict[str, float] = field(default_factory=dict)
    expert_objective_distribution: dict[str, float] = field(default_factory=dict)
    expert_improvement: dict[str, float] = field(default_factory=dict)
    feasibility_rate: float = 0.0
    generation_speed: dict[str, float] = field(default_factory=dict)
    objective_terms: dict[str, dict[str, float]] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    violations: list[dict[str, Any]] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.violations

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "passed": self.passed,
            "number_of_samples": self.number_of_samples,
            "splits": self.splits,
            "uav_number_distribution": self.uav_number_distribution,
            "task_number_distribution": self.task_number_distribution,
            "payload_distribution": self.payload_distribution,
            "expert_objective_distribution": self.expert_objective_distribution,
            "expert_improvement": self.expert_improvement,
            "feasibility_rate": round(self.feasibility_rate, 6),
            "generation_speed": self.generation_speed,
            "objective_terms": self.objective_terms,
            "checks": self.checks,
            "violations": self.violations,
            "manifest": self.manifest,
        }

    def format_text(self) -> str:
        lines = [
            f"dataset            : {self.root}",
            f"samples            : {self.number_of_samples}",
            f"splits             : "
            + ", ".join(f"{k}={v['samples']}" for k, v in self.splits.items()),
            f"feasibility rate   : {self.feasibility_rate:.1%}",
            f"UAV count          : {self.uav_number_distribution}",
            f"task count         : {self.task_number_distribution}",
            f"payload [kg]       : mean {self.payload_distribution.get('mean', 0):.2f}"
            f"  min {self.payload_distribution.get('min', 0):.2f}"
            f"  max {self.payload_distribution.get('max', 0):.2f}",
            f"expert objective J : mean {self.expert_objective_distribution.get('mean', 0):.1f}"
            f"  p05 {self.expert_objective_distribution.get('p05', 0):.1f}"
            f"  p95 {self.expert_objective_distribution.get('p95', 0):.1f}",
            f"local-search gain  : "
            f"mean {self.expert_improvement.get('mean_ratio', 0.0):.2%}"
            f"  improved on {self.expert_improvement.get('improved_fraction', 0.0):.1%}"
            f" of samples",
            f"generation speed   : "
            f"{self.generation_speed.get('mean_seconds_per_sample', 0.0):.3f} s/sample",
            f"checks             : "
            + ("ALL PASSED" if self.passed else f"{len(self.violations)} VIOLATIONS"),
        ]
        for violation in self.violations[:10]:
            lines.append(f"  ! {violation}")
        return "\n".join(lines)


def analyse_dataset(
    root: str | Path,
    splits: Sequence[str] = ("train", "val", "test"),
    payload_capacity: float | None = None,
) -> DatasetReport:
    """Describe and validate a generated dataset."""
    root = Path(root)
    report = DatasetReport(root=str(root))
    try:
        report.manifest = load_manifest(root)
    except FileNotFoundError:
        report.manifest = {}

    if payload_capacity is None:
        # Written by the generator. If it is absent the capacity check would silently
        # pass on everything, so say so in the report rather than pretending.
        recorded = float(report.manifest.get("payload_capacity", 0.0))
        payload_capacity = recorded if recorded > 0.0 else None

    datasets: dict[str, TaskPlanningDataset] = {}
    for split in splits:
        try:
            datasets[split] = TaskPlanningDataset(root, split=split, lazy=False)
        except FileNotFoundError:
            continue
    if not datasets:
        raise FileNotFoundError(f"no readable splits under {root}")

    n_uav: list[int] = []
    n_task: list[int] = []
    payloads: list[float] = []
    objectives: list[float] = []
    initials: list[float] = []
    seconds: list[float] = []
    feasible: list[bool] = []
    terms: dict[str, list[float]] = {}
    violations: list[dict[str, Any]] = []
    global_index = 0

    for split, dataset in datasets.items():
        report.splits[split] = dataset.summary()
        for local_index in range(len(dataset)):
            sample = dataset[local_index]
            n_uav.append(int(sample["n_uav"]))
            n_task.append(int(sample["n_task"]))
            objectives.append(float(sample["objective"]))
            initials.append(float(sample["initial_objective"]))
            feasible.append(bool(sample["feasible"]))
            seconds.append(float(sample.get("generation_seconds", 0.0)))
            for key, value in sample.get("terms", {}).items():
                terms.setdefault(key, []).append(float(value))

            violations.extend(
                _validate_sample(sample, split, global_index, payload_capacity)
            )
            rows = int(sample["n_task"])
            payloads.extend(
                float(v) for v in sample["task_tokens"][:rows, _PAYLOAD_COLUMN]
            )
            global_index += 1

    report.number_of_samples = global_index
    report.uav_number_distribution = _histogram(np.asarray(n_uav))
    report.task_number_distribution = _histogram(np.asarray(n_task))
    report.payload_distribution = _distribution(np.asarray(payloads))
    report.expert_objective_distribution = _distribution(np.asarray(objectives))
    report.feasibility_rate = float(np.mean(feasible)) if feasible else 0.0

    initial_array = np.asarray(initials)
    objective_array = np.asarray(objectives)
    gains = np.where(initial_array > 0.0,
                     (initial_array - objective_array) / initial_array, 0.0)
    report.expert_improvement = {
        "mean_initial_objective": round(float(initial_array.mean()), 4) if gains.size else 0.0,
        "mean_final_objective": round(float(objective_array.mean()), 4) if gains.size else 0.0,
        "mean_absolute_gain": round(float((initial_array - objective_array).mean()), 4)
        if gains.size else 0.0,
        "mean_ratio": round(float(gains.mean()), 6) if gains.size else 0.0,
        "max_ratio": round(float(gains.max()), 6) if gains.size else 0.0,
        "improved_fraction": round(float((gains > 1e-9).mean()), 6) if gains.size else 0.0,
        "regressed_fraction": round(float((gains < -1e-9).mean()), 6) if gains.size else 0.0,
    }
    second_array = np.asarray(seconds)
    report.generation_speed = {
        "mean_seconds_per_sample": round(float(second_array.mean()), 4)
        if second_array.size else 0.0,
        "max_seconds_per_sample": round(float(second_array.max()), 4)
        if second_array.size else 0.0,
        "total_cpu_seconds": round(float(second_array.sum()), 2),
    }
    report.objective_terms = {
        key: _distribution(np.asarray(values)) for key, values in sorted(terms.items())
    }

    report.checks = {
        "no_nan_or_inf": not any(v["kind"].startswith("nan") for v in violations),
        "labels_well_formed": not any(v["kind"].startswith("label") for v in violations),
        "payload_within_capacity": not any(
            v["kind"] == "payload_over_capacity" for v in violations
        ),
        "all_labels_feasible": not any(
            v["kind"] == "infeasible_label" for v in violations
        ),
        "payload_capacity_used": payload_capacity,
    }
    report.violations = violations
    return report


def _validate_sample(
    sample: Mapping[str, Any],
    split: str,
    index: int,
    payload_capacity: float | None,
) -> list[dict[str, Any]]:
    """Hard checks on one sample. Every failure names the sample."""
    problems: list[dict[str, Any]] = []
    n_uav, n_task = int(sample["n_uav"]), int(sample["n_task"])

    def flag(kind: str, detail: str) -> None:
        problems.append({"kind": kind, "split": split, "index": index, "detail": detail})

    # ---- NaN / Inf -------------------------------------------------------- #
    for key in ("uav_tokens", "task_tokens", "env", "objective", "initial_objective"):
        array = np.asarray(sample[key], dtype=np.float64)
        if not np.all(np.isfinite(array)):
            flag("nan_or_inf", f"{key} contains NaN or Inf")

    # ---- label shape ------------------------------------------------------ #
    assignment = np.asarray(sample["assignment"])
    if assignment.ndim != 2:
        flag("label_shape", f"assignment has {assignment.ndim} dims")
        return problems
    active = assignment[:n_uav, :n_task]
    if np.any(assignment[n_uav:, :]) or np.any(assignment[:, n_task:]):
        flag("label_padding", "assignment marks a padded UAV or task slot")
    per_task = active.sum(axis=0)
    if np.any(per_task > 1):
        flag("label_double_assignment",
             f"{int((per_task > 1).sum())} task(s) assigned to more than one UAV")
    if np.any(active < 0) or np.any(active > 1):
        flag("label_values", "assignment is not binary")

    # ---- order consistency ------------------------------------------------ #
    order = np.asarray(sample["task_order"])[:n_task]
    assigned = per_task > 0
    if np.any(order[assigned] < 0):
        flag("label_order", "an assigned task has no execution rank")
    if np.any(order[~assigned] >= 0):
        flag("label_order", "an unassigned task carries an execution rank")
    for row in range(n_uav):
        ranks = sorted(int(r) for r in order[active[row] > 0])
        if ranks and ranks != list(range(len(ranks))):
            flag("label_order",
                 f"UAV {row} ranks are not a permutation of 0..k-1: {ranks}")

    # ---- feasibility ------------------------------------------------------ #
    if not bool(sample["feasible"]):
        flag("infeasible_label", "expert solution is marked infeasible")

    # ---- payload capacity -------------------------------------------------- #
    if payload_capacity is not None and payload_capacity > 0.0:
        weights = np.asarray(sample["task_tokens"])[:n_task, _PAYLOAD_COLUMN]
        over = weights > payload_capacity + 1e-6
        if np.any(over):
            flag("payload_over_capacity",
                 f"{int(over.sum())} task(s) heavier than the {payload_capacity:.2f} kg "
                 "platform capacity")
    return problems


def write_report(report: DatasetReport, path: str | Path | None = None) -> Path:
    """Write `dataset_report.json` next to the dataset (or wherever asked)."""
    target = Path(path) if path is not None else Path(report.root) / "dataset_report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(report.as_dict(), handle, indent=2, ensure_ascii=False)
    return target
