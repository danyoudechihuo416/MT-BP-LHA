"""
evaluation/stage13a_incumbent_audit.py
--------------------------------------
Stage 13-A section 10: the independent exact audit.

`exact_incumbent_bounded_resource_astar` claims to return the same optimum the
unbounded finite-battery search returns. The deterministic tests pin the ways it
could be wrong by construction; this pins whether it IS wrong on a cohort it
never saw, against a solver that shares none of its pruning.

The reference is `evaluation/resource_exact_reference.py` -- exhaustive
label-setting over `(g, remaining_energy)`, no incumbent, no objective bound, no
A1 anchor. It can only disagree with the candidate if one of them is wrong.

Required, all four, with no tolerance for "mostly":

  * 0 cost disagreements
  * 0 invalid paths
  * 0 reserve violations
  * 0 false no-paths   (candidate reports none where the reference found one)

The split is FRESH -- [48000, 48030), disjoint from every block this project has
registered -- and small on purpose. This audit exists to detect a correctness
defect, not to measure a rate, and a rate is exactly what a bigger cohort would
tempt someone to quote.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage13a_incumbent"
BLOCK = (48_000, 48_030)

#: The operational cap, unchanged. The audit compares two EXACT methods under
#: the budget one of them would deploy with; it does not buy either of them room.
OPERATIONAL_CAP = 400_000

#: Agreement tolerance on the objective, the same figure Stage 12-D used for its
#: independent reference.
COST_AGREEMENT_TOL = 1e-6

#: The reference gets audit conditions -- no operational cap -- because it is the
#: yardstick, not a candidate. Its budget is not v2's budget and is never quoted
#: as one.
REFERENCE_MAX_SETTLED = 20_000_000
REFERENCE_TIMEOUT_S = 900.0

__all__ = ["MANIFEST", "BLOCK", "manifest_sha256", "run_audit"]

MANIFEST: dict[str, Any] = {
    "stage": "13-A section 10: independent exact audit",
    "candidate": "exact_incumbent_bounded_resource_astar",
    "question": ("does incumbent branch-and-bound ever change the ANSWER, on a "
                 "cohort it has not seen, against a solver sharing none of its "
                 "pruning"),
    "split": list(BLOCK),
    "split_status": "FRESH -- disjoint from every registered block",
    "operational_cap": OPERATIONAL_CAP,
    "operational_cap_raised": False,
    "reference": {
        "module": "evaluation/resource_exact_reference.py",
        "kind": ("exhaustive label-setting over (g, remaining_energy); no "
                 "incumbent, no objective bound, no A1 anchor"),
        "max_settled": REFERENCE_MAX_SETTLED,
        "timeout_s": REFERENCE_TIMEOUT_S,
        "why_uncapped": ("it is the yardstick, not a candidate. Its budget is "
                         "not the candidate's and is never quoted as one."),
    },
    "battery": {
        "protocol": "stage10b2.finite_battery.v1",
        "rule": "start = reserve + kappa * E_min, kappa by ordinal % 3",
        "why": ("every kappa >= 1 guarantees a feasible path exists, so a "
                "no-path answer from either side is a finding rather than a "
                "property of the budget"),
    },
    "required": ["0 cost disagreements", "0 invalid paths",
                 "0 reserve violations", "0 false no-paths"],
    "false_no_path": ("the candidate returns no path where the reference found "
                      "one. Distinguished from BOTH reporting none, which is a "
                      "scenario fact, and from a budget exhaustion, which is "
                      "not a claim that no route exists."),
    "unchanged": ["CostWeights", "battery semantics", "A1",
                  "Pareto resource frontier", "resource dominance",
                  "TransitionModel", "the 400 000 operational cap"],
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _config() -> dict[str, Any]:
    import yaml

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, OPERATIONAL_CAP)
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    return cfg


def _validate(checker, path) -> tuple[bool, str]:
    """Every consecutive pair must be a legal transition of the real edge set.

    Uses the planner's own `is_valid_transition`, so corner-cutting and the
    flyable mask are replayed rather than re-derived. An audit that only checked
    flyability once reported 60 usable edges where the search saw 36.
    """
    voxels = [tuple(int(v) for v in node) for node in path]
    if len(voxels) < 2:
        return False, "path has fewer than two nodes"
    for here, there in zip(voxels, voxels[1:]):
        if not checker.is_valid_transition(here, there, 0.0):
            return False, f"illegal transition {here} -> {there}"
    return True, ""


def audit_one(ordinal: int) -> dict[str, Any]:
    from evaluation.finite_battery_protocol import battery_budget
    from evaluation.resource_exact_reference import resource_exact_reference
    from planner.incumbent_bound import build_min_energy_incumbent
    from planner.resource_certificate import replay_energy
    from transformer.heuristic_data_generator import build_scenario, stage8_seed
    from uav.uav_state import MissionState

    cfg = _config()
    build = build_scenario(cfg, stage8_seed(ordinal))
    search = build.planner
    start_index = tuple(int(v) for v in build.start_index)
    goal_index = tuple(int(v) for v in build.goal_index)

    record: dict[str, Any] = {"ordinal": int(ordinal),
                              "seed": int(stage8_seed(ordinal))}

    budget = battery_budget(search, start_index, goal_index, build.mass, ordinal,
                            reserve_wh=build.reserve_wh,
                            capacity_wh=build.battery_capacity_wh)
    if budget is None:
        record.update({"scored": False,
                       "reason": "unreachable in the battery protocol"})
        return record
    if getattr(budget, "hardware_infeasible", False):
        record.update({"scored": False,
                       "reason": "reserve + kappa*E_min exceeds capacity"})
        return record

    start_energy = float(budget.start_energy_wh)
    reserve = float(budget.reserve_wh)
    record.update({"stratum": budget.stratum, "kappa": float(budget.kappa),
                   "start_energy_wh": start_energy, "reserve_wh": reserve,
                   "energy_min_wh": float(budget.energy_min_wh)})

    transition = search.transition_model(build.mass, True)
    incumbent, info = build_min_energy_incumbent(
        search, transition, start_index, goal_index,
        start_energy_wh=start_energy, reserve_energy_wh=reserve,
        dynamic_mode="ignore")
    record["incumbent"] = info.get("incumbent")
    record["incumbent_reason"] = info.get("reason", "")

    common = dict(payload_weight=build.payload_kg,
                  mission_state=MissionState.DELIVERY,
                  start_energy_wh=start_energy, reserve_energy_wh=reserve,
                  resource_dominance=True, snap=False, dynamic_mode="ignore")
    origin = build.scenario.voxel_map.index_to_world(start_index)
    target = build.scenario.voxel_map.index_to_world(goal_index)

    started = time.perf_counter()
    candidate = search.plan(origin, target, incumbent=incumbent, **common)
    record["candidate"] = {
        "success": bool(candidate.success),
        "cost": float(candidate.cost) if candidate.success else None,
        "energy_wh": float(candidate.energy_wh) if candidate.success else None,
        "expanded": int(candidate.expanded_nodes),
        "wall_s": time.perf_counter() - started,
        "failure_reason": str(candidate.failure_reason),
        "bound": dict(search._bound_stats),
    }

    started = time.perf_counter()
    baseline = search.plan(origin, target, **common)
    record["baseline"] = {
        "success": bool(baseline.success),
        "cost": float(baseline.cost) if baseline.success else None,
        "expanded": int(baseline.expanded_nodes),
        "wall_s": time.perf_counter() - started,
        "failure_reason": str(baseline.failure_reason),
    }

    started = time.perf_counter()
    reference = resource_exact_reference(
        search, start_index, goal_index, mass=build.mass,
        start_energy_wh=start_energy, reserve_energy_wh=reserve,
        dynamic_mode="ignore", max_settled=REFERENCE_MAX_SETTLED,
        timeout_s=REFERENCE_TIMEOUT_S)
    record["reference"] = {
        "success": bool(reference.success),
        "cost": float(reference.cost) if reference.success else None,
        "settled_labels": int(reference.settled_labels),
        "wall_s": time.perf_counter() - started,
        "failure_reason": str(reference.failure_reason),
    }

    # --- the four required findings ------------------------------------- #
    violations: list[str] = []

    if candidate.success and reference.success:
        delta = float(candidate.cost) - float(reference.cost)
        record["cost_difference"] = delta
        if abs(delta) > COST_AGREEMENT_TOL:
            violations.append(f"cost disagreement {delta:.12g}")

    if candidate.success:
        ok, why = _validate(search.constraints, candidate.path)
        record["path_valid"] = ok
        if not ok:
            violations.append(f"invalid path: {why}")

        replay = replay_energy(transition, search.constraints, candidate.path,
                               start_energy_wh=start_energy,
                               reserve_energy_wh=reserve)
        record["reserve_replay"] = replay.as_dict()
        if not replay.feasible:
            violations.append("reserve violation on the returned path")
    else:
        record["path_valid"] = None

    # A false no-path is the candidate reporting none where the reference found
    # one. Budget exhaustion is recorded separately: it is not a claim that no
    # route exists.
    exhausted = "budget exhausted" in str(candidate.failure_reason)
    record["candidate_budget_exhausted"] = bool(exhausted)
    if (not candidate.success) and reference.success and not exhausted:
        violations.append("false no-path: the reference found one")

    record["violations"] = violations
    record["scored"] = True
    return record


def run_audit() -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    path = RESULT_DIR / "audit.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for ordinal in range(*BLOCK):
            record = audit_one(ordinal)
            records.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            mark = "ok" if not record.get("violations") else "VIOLATION"
            print(f"  {ordinal} {mark}", flush=True)

    scored = [r for r in records if r.get("scored")]
    both = [r for r in scored
            if r["candidate"]["success"] and r["reference"]["success"]]
    with_incumbent = [r for r in scored if r.get("incumbent")]
    summary = {
        "stage": "13-A independent exact audit",
        "manifest_sha256": manifest_sha256(),
        "split": list(BLOCK),
        "n_records": len(records), "n_scored": len(scored),
        "n_compared": len(both),
        "n_with_incumbent": len(with_incumbent),
        "cost_disagreements": sum(
            1 for r in scored
            for v in r["violations"] if v.startswith("cost disagreement")),
        "invalid_paths": sum(
            1 for r in scored
            for v in r["violations"] if v.startswith("invalid path")),
        "reserve_violations": sum(
            1 for r in scored
            for v in r["violations"] if v.startswith("reserve violation")),
        "false_no_paths": sum(
            1 for r in scored
            for v in r["violations"] if v.startswith("false no-path")),
        "max_abs_cost_difference": max(
            (abs(r["cost_difference"]) for r in both
             if "cost_difference" in r), default=0.0),
        "total_violations": sum(len(r["violations"]) for r in scored),
    }
    summary["verdict"] = ("EXACT_AGREEMENT" if summary["total_violations"] == 0
                          else "VIOLATIONS_FOUND")
    (RESULT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("AUDIT OUTCOME:", summary["verdict"], flush=True)
    return summary
