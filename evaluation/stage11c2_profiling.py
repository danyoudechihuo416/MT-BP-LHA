"""
evaluation/stage11c2_profiling.py
---------------------------------
Stage 11-C2 battery-regime profiling. Design-only.

Answers exactly one question: **what allocator-independent finite-energy level
puts the frozen P1 planner into a meaningful operational regime?**

It does NOT compare allocators, and it cannot: no allocator is constructed
anywhere in this module. The probe plans a fixed set of depot-to-task and
task-to-depot legs in task-id order, so nothing about allocation quality can
reach the regime choice.

Reads `stage11c2_battery_profiling` [43000, 43030) only. The validation block
[43100, 43220) is not touched here.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage11c2_profiling"
WORKERS = 8

#: Legs probed per scenario. The whole task list would multiply runtime by the
#: task count for no extra information about planner operability -- the legs are
#: independent probes, not a mission.
LEGS_PER_SCENARIO = 4

__all__ = ["run_profiling", "aggregate"]


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[f"{record['ordinal']}|{record['fraction']}"] = record
    return out


def _scenario(ordinal: int, fraction: float):
    """Same construction as C1's, with the battery level under test.

    Strata are reused unchanged so the profiling cohort resembles the system
    cohort; only the initial energy differs, and it is uniform across the fleet.
    """
    import numpy as np
    import yaml

    from environment import CityGenerator
    from evaluation.stage11c2_manifest import CAPACITY_WH, start_energy_wh
    from task_planning.multi_uav_manager import MultiUAVManager
    from task_planning.task_manager import TaskManager
    from transformer.heuristic_data_generator import stage8_seed

    index = int(ordinal) - 43_000
    strata = {"fleet_size": (3, 5, 8)[index % 3],
              "task_count": (12, 28)[(index // 3) % 2],
              "fill_ratio": (0.35, 0.60)[(index // 6) % 2]}
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, 400_000)
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True
    cfg["execution"].setdefault("return_replan", {})["dynamic_mode"] = "swept_mask"
    cfg["uav"]["fleet_size"] = strata["fleet_size"]
    cfg["environment"]["map"]["size_x"] = 900.0
    cfg["environment"]["map"]["size_y"] = 900.0
    cfg["environment"]["buildings"]["fill_ratio"] = strata["fill_ratio"]

    seed = stage8_seed(ordinal)
    scenario = CityGenerator.from_config(cfg).generate(seed=seed)
    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(cfg, scenario.voxel_map, fleet.depots,
                                 rng=np.random.default_rng(seed + 1_000_003),
                                 count=strata["task_count"])
    return cfg, scenario, fleet, tasks, strata, start_energy_wh(fraction)


def _probe_one(payload: tuple[int, float]) -> dict[str, Any]:
    """One scenario at one battery level. No allocator is involved."""
    import numpy as np

    from planner.path_planner import PathPlanner
    from uav import EnergyModel
    from uav.uav_state import MissionState

    ordinal, fraction = payload
    cfg, scenario, fleet, tasks, strata, start_wh = _scenario(ordinal, fraction)
    voxel_map = scenario.voxel_map
    model = EnergyModel.from_config(cfg)
    planner = PathPlanner.from_config(cfg, voxel_map,
                                      obstacles=scenario.obstacles)
    checker = planner.search.constraints
    uav = next(iter(fleet))
    depot = np.asarray(uav.position, dtype=np.float64)
    reserve = float(uav.battery.reserve_energy)
    empty_mass = float(model.config.empty_mass)

    legs: list[dict[str, Any]] = []
    ordered = sorted(tasks.pending, key=lambda t: int(t.task_id))
    for task in ordered[:LEGS_PER_SCENARIO]:
        target = np.asarray(task.location, dtype=np.float64)
        for label, origin, goal, mass, carrying in (
                ("outbound", depot, target,
                 empty_mass + float(task.payload_weight), True),
                ("return", target, depot, empty_mass, False)):
            started = time.perf_counter()
            leg = planner.plan_leg(
                origin, goal, mass=mass, carrying=carrying,
                mission_state=(MissionState.DELIVERY if carrying
                               else MissionState.RETURN),
                payload_weight=float(task.payload_weight) if carrying else 0.0,
                start_energy_wh=start_wh, reserve_energy_wh=reserve)
            elapsed = time.perf_counter() - started
            frontier = getattr(planner.search, "last_frontier", None)
            stats = frontier.as_dict() if frontier is not None else {}
            valid = True
            if leg.success:
                path = [tuple(int(v) for v in p) for p in leg.path] \
                    if getattr(leg, "path", None) else []
                for voxel in path:
                    if not checker.is_flyable_fast(*voxel):
                        valid = False
                        break
            legs.append({
                "task_id": int(task.task_id), "leg": label,
                "success": bool(leg.success),
                "expanded": int(leg.expanded_nodes),
                "budget_exhausted": bool(
                    (not leg.success) and leg.expanded_nodes >= 400_000),
                "path_valid": bool(valid),
                "energy_wh": float(leg.energy_wh) if leg.success else 0.0,
                "reserve_margin_wh": (start_wh - float(leg.energy_wh) - reserve)
                                     if leg.success else None,
                "labels_admitted": int(stats.get("labels_admitted", 0)),
                "dominance_pruned": int(stats.get("labels_dominance_pruned", 0)),
                "states_multi_label": int(
                    stats.get("states_with_multiple_labels", 0)),
                "runtime_s": elapsed,
            })
    return {"ordinal": int(ordinal), "fraction": float(fraction),
            "start_energy_wh": start_wh, "reserve_wh": reserve,
            "usable_wh": start_wh - reserve, **strata, "legs": legs}


def _init() -> None:
    pass


def run_profiling() -> list[dict[str, Any]]:
    from evaluation.stage11c2_manifest import BATTERY_GRID, PROFILING_BLOCK

    path = RESULT_DIR / "leg_probe.jsonl"
    done = _load(path)
    todo = [(o, f) for f in BATTERY_GRID
            for o in range(*PROFILING_BLOCK)
            if f"{o}|{f}" not in done]
    print(f"profiling: {len(done)} complete, {len(todo)} to run "
          f"({len(BATTERY_GRID)} levels x 30 scenarios)", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as pool:
            futures = {pool.submit(_probe_one, p): p for p in todo}
            for index, future in enumerate(as_completed(futures), 1):
                _append(path, future.result())
                if index % 10 == 0 or index == len(todo):
                    print(f"  {index}/{len(todo)}", flush=True)
    return list(_load(path).values())


def aggregate(records: list[dict[str, Any]] | None = None) -> dict[float, dict]:
    """Per-level planner-operability statistics. No allocator quantity appears."""
    import numpy as np

    records = records if records is not None else list(
        _load(RESULT_DIR / "leg_probe.jsonl").values())
    out: dict[float, dict[str, Any]] = {}
    for fraction in sorted({r["fraction"] for r in records}):
        legs = [leg for r in records if r["fraction"] == fraction
                for leg in r["legs"]]
        if not legs:
            continue
        solved = [leg for leg in legs if leg["success"]]
        returned = [leg for leg in legs if leg["success"]]
        out[fraction] = {
            "n_legs": len(legs),
            "leg_success_rate": len(solved) / len(legs),
            "budget_exhausted_fraction":
                sum(leg["budget_exhausted"] for leg in legs) / len(legs),
            "path_validity_rate": (sum(leg["path_valid"] for leg in returned)
                                   / len(returned)) if returned else 1.0,
            "reserve_violations": sum(
                1 for leg in solved
                if leg["reserve_margin_wh"] is not None
                and leg["reserve_margin_wh"] < -1e-9),
            "median_leg_expansions": float(np.median(
                [leg["expanded"] for leg in legs])),
            "median_states_multi_label": float(np.median(
                [leg["states_multi_label"] for leg in legs])),
            "median_dominance_pruned": float(np.median(
                [leg["dominance_pruned"] for leg in legs])),
            "median_labels_admitted": float(np.median(
                [leg["labels_admitted"] for leg in legs])),
            "median_runtime_s": float(np.median(
                [leg["runtime_s"] for leg in legs])),
        }
    return out
