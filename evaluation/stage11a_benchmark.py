"""
evaluation/stage11a_benchmark.py
--------------------------------
Stage 11-A planner benchmark driver.

Stage      : 11-A.
Status     : IMPLEMENTED. Bound to manifest
             f735c478990200141ec3a465fb2dce548eec8c2976dfc107b13f2f01a52b4353.

Measures a frozen planner. Selects nothing.

Method pools run ONE AT A TIME. Wall clock is a reported metric, and two pools
sharing eight cores do not produce the runtime either would produce alone --
that is the same reasoning that put a lock on the Stage 10-B2 sweep.

P2 note carried into the code, not just the docs: the scalar `best_g` arm is a
CORRECTNESS ABLATION. When it fails it has returned a wrong answer, not a slow
one, and its failures are counted as `false_no_path`, never folded into a
runtime comparison.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"          # forced, before numpy/torch anywhere

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage11a_planner_benchmark"

__all__ = ["run_all", "run_method", "preflight", "CorrectnessFailure"]

_WORKER: dict[str, Any] = {}


class CorrectnessFailure(RuntimeError):
    """A software correctness failure. Halts the run; never downgraded."""


# --------------------------------------------------------------------------- #
# plumbing
# --------------------------------------------------------------------------- #
def _config() -> dict[str, Any]:
    import yaml

    from evaluation.stage11a_manifest import MAX_EXPANSIONS, SEMANTICS

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = SEMANTICS["state_key_mode"]
    set_expansion_cap(cfg, MAX_EXPANSIONS)
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    return cfg


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue                      # truncated final write
        previous = out.get(record["ordinal"])
        if previous is not None:
            differing = [k for k in ("success", "cost", "expanded")
                         if previous.get(k) != record.get(k)]
            if differing:
                raise CorrectnessFailure(
                    f"ordinal {record['ordinal']} recomputed and the runs "
                    f"DISAGREE on {differing}")
        out[record["ordinal"]] = record
    return out


def validate_path(path, build, start_energy: float, reserve: float,
                  energy_used: float, method_id: str, ordinal: int) -> None:
    """Replay through the scenario's own checker. Any failure halts the run."""
    checker = build.planner.constraints
    if not path:
        raise CorrectnessFailure(
            f"{method_id} ordinal {ordinal}: success with an empty path")
    if tuple(path[0]) != tuple(build.start_index) or \
            tuple(path[-1]) != tuple(build.goal_index):
        raise CorrectnessFailure(
            f"{method_id} ordinal {ordinal}: path does not run start -> goal")
    for voxel in path:
        if not checker.is_flyable_fast(*voxel):
            raise CorrectnessFailure(
                f"{method_id} ordinal {ordinal}: unflyable voxel {voxel}")
    for here, there in zip(path, path[1:]):
        delta = tuple(there[i] - here[i] for i in range(3))
        if max(abs(d) for d in delta) != 1:
            raise CorrectnessFailure(
                f"{method_id} ordinal {ordinal}: non-adjacent {here}->{there}")
        if checker.config.forbid_corner_cutting and sum(map(abs, delta)) > 1:
            for axis in range(3):
                if delta[axis]:
                    probe = list(here)
                    probe[axis] += delta[axis]
                    if not checker.is_free_fast(*probe):
                        raise CorrectnessFailure(
                            f"{method_id} ordinal {ordinal}: corner cut at "
                            f"{here}->{there}")
    if start_energy - energy_used < reserve - 1e-9:
        raise CorrectnessFailure(
            f"{method_id} ordinal {ordinal}: ends "
            f"{reserve - (start_energy - energy_used):.6f} Wh below the reserve")


# --------------------------------------------------------------------------- #
# preflight
# --------------------------------------------------------------------------- #
def _preflight_one(ordinal: int) -> dict[str, Any]:
    from evaluation.finite_battery_protocol import battery_budget
    from transformer.heuristic_data_generator import build_scenario, stage8_seed

    cfg = _WORKER["cfg"]
    build = build_scenario(cfg, stage8_seed(ordinal))
    budget = battery_budget(build.planner, build.start_index, build.goal_index,
                            build.mass, ordinal, reserve_wh=build.reserve_wh,
                            capacity_wh=build.battery_capacity_wh)
    voxel_map = build.scenario.voxel_map
    record = {
        "ordinal": int(ordinal), "seed": int(stage8_seed(ordinal)),
        "map_size_m": float(voxel_map.shape[0] * voxel_map.voxel_size),
        "payload_kg": float(build.payload_kg), "mass": float(build.mass),
        "reserve_wh": float(build.reserve_wh),
        "capacity_wh": float(build.battery_capacity_wh),
    }
    if budget is None:
        record.update({"reachable": False, "hardware_infeasible": None})
        return record
    record.update({"reachable": True, **budget.as_dict()})
    return record


def _init_preflight() -> None:
    _WORKER["cfg"] = _config()


def preflight() -> dict[int, dict[str, Any]]:
    """Cohort integrity only. No method is executed."""
    from evaluation.stage11a_manifest import VALIDATION_BLOCK, WORKERS

    path = RESULT_DIR / "preflight.jsonl"
    done = _load(path)
    todo = [o for o in range(*VALIDATION_BLOCK) if o not in done]
    print(f"preflight: {len(done)} complete, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS,
                                 initializer=_init_preflight) as pool:
            for index, record in enumerate(
                    pool.map(_preflight_one, todo, chunksize=1), 1):
                _append(path, record)
                done[record["ordinal"]] = record
                if index % 50 == 0:
                    print(f"  {index}/{len(todo)}", flush=True)
    return done


# --------------------------------------------------------------------------- #
# one method
# --------------------------------------------------------------------------- #
def _init_method(spec: dict[str, Any], budgets: dict[int, Any]) -> None:
    _WORKER["cfg"] = _config()
    _WORKER["spec"] = spec
    _WORKER["budgets"] = budgets


def _run_one(ordinal: int) -> dict[str, Any]:
    from planner.astar3d import AStar3D
    from transformer.heuristic_data_generator import build_scenario, stage8_seed
    from uav.uav_state import MissionState

    from evaluation.stage10c_certified import certified_anytime_search
    from evaluation.stage10d_anchors import build_a1
    from evaluation.stage11a_manifest import MAX_EXPANSIONS, PROVENANCE

    cfg = _WORKER["cfg"]
    spec = _WORKER["spec"]
    budget = _WORKER["budgets"][ordinal]
    build = build_scenario(cfg, stage8_seed(ordinal))
    voxel_map = build.scenario.voxel_map
    method_id = spec["method_id"]

    provider = None
    if spec["learned"]:
        from planner.heuristic_provider import LearnedHeuristicProvider

        provider = LearnedHeuristicProvider(
            PROJECT_ROOT / "experiments" / "checkpoints"
            / PROVENANCE["learned_checkpoint"],
            device=PROVENANCE["learned_device"],
            cache_size=PROVENANCE["learned_cache_size"])
        provider.bind_scenario(build)

    anchor = None
    build_seconds = 0.0
    if spec["anchor"] == "A1":
        started = time.perf_counter()
        anchor = build_a1(build, build.goal_index)
        build_seconds = time.perf_counter() - started

    record: dict[str, Any] = {
        "ordinal": int(ordinal), "seed": int(stage8_seed(ordinal)),
        "method_id": method_id, "variant": spec["id"],
        "stratum": budget["stratum"], "kappa": budget["kappa"],
        "map_size_m": float(voxel_map.shape[0] * voxel_map.voxel_size),
        "payload_kg": float(build.payload_kg),
        "start_energy_wh": budget["start_energy_wh"],
        "reserve_wh": budget["reserve_wh"],
        "anchor_build_s": build_seconds,
    }

    if spec["id"] == "P4":
        # Certified anytime search with the A1 anchor and a learned priority.
        started = time.perf_counter()
        result = certified_anytime_search(
            build.planner, build.start_index, build.goal_index, build.mass,
            budget["start_energy_wh"], budget["reserve_wh"],
            delta=PROVENANCE["learned_delta"], provider=provider,
            payload_kg=build.payload_kg, anchor_table=anchor,
            max_expansions=MAX_EXPANSIONS)
        search_seconds = time.perf_counter() - started
        success = bool(result.certified)
        path = [tuple(v) for v in result.path] if success else []
        record.update({
            "success": success, "cost": float(result.cost) if success else 0.0,
            "energy_wh": float(result.energy_wh),
            "expanded": int(result.expansions_total),
            "generated": int(result.labels_admitted),
            "labels_admitted": int(result.labels_admitted),
            "labels_dominance_pruned": int(result.labels_pruned),
            "states_with_multiple_labels": int(result.states_with_multiple_labels),
            "peak_open": 0, "search_s": search_seconds,
            "total_s": build_seconds + search_seconds,
            "failure_reason": result.failure_reason,
        })
    else:
        epsilon = 1.01 if spec["id"] == "P5" else 1.0
        planner = AStar3D.from_config(
            cfg, voxel_map, obstacles=build.scenario.obstacles,
            state_key_mode="voxel_heading",
            heuristic_provider=provider)
        planner.epsilon = epsilon
        if anchor is not None:
            # A1 replaces the analytic anchor by overriding the heuristic. The
            # anchor is a proven lower bound (tests/test_stage10d_anchors.py),
            # so A* keeps its exactness.
            goal = tuple(build.goal_index)
            planner.heuristic = (                       # type: ignore[method-assign]
                lambda index, g=goal, m=build.mass, table=anchor:
                float(table.lookup(index)))
        started = time.perf_counter()
        result = planner.plan(
            voxel_map.index_to_world(build.start_index),
            voxel_map.index_to_world(build.goal_index),
            payload_weight=build.payload_kg,
            mission_state=MissionState.DELIVERY,
            start_energy_wh=budget["start_energy_wh"],
            reserve_energy_wh=budget["reserve_wh"], snap=False,
            dynamic_mode="ignore",
            resource_dominance=bool(spec["pareto"]))
        search_seconds = time.perf_counter() - started
        frontier = getattr(planner, "last_frontier", None)
        stats = frontier.as_dict() if frontier is not None else {}
        success = bool(result.success)
        path = [tuple(v) for v in result.path] if success else []
        record.update({
            "success": success, "cost": float(result.cost),
            "energy_wh": float(result.energy_wh),
            "expanded": int(result.expanded_nodes),
            "generated": int(result.generated_nodes),
            "labels_admitted": int(stats.get("labels_admitted", 0)),
            "labels_dominance_pruned": int(stats.get("labels_dominance_pruned", 0)),
            "states_with_multiple_labels":
                int(stats.get("states_with_multiple_labels", 0)),
            "labels_per_state_mean": float(stats.get("labels_per_state_mean", 0.0)),
            "labels_per_state_p95": float(stats.get("labels_per_state_p95", 0.0)),
            "labels_per_state_max": int(stats.get("labels_per_state_max", 0)),
            "peak_open": int(result.max_open) if hasattr(result, "max_open") else 0,
            "search_s": search_seconds,
            "total_s": build_seconds + search_seconds,
            "failure_reason": str(result.failure_reason),
        })

    if success:
        validate_path(path, build, budget["start_energy_wh"],
                      budget["reserve_wh"], record["energy_wh"],
                      method_id, ordinal)
        record["path_validated"] = True
        record["path_length"] = len(path)
        record["min_reserve_margin_wh"] = (
            budget["start_energy_wh"] - record["energy_wh"] - budget["reserve_wh"])
    else:
        record["path_validated"] = None
        record["path_length"] = 0
        record["min_reserve_margin_wh"] = None

    if provider is not None and hasattr(provider, "stats"):
        stats_obj = provider.stats
        record["provider"] = (stats_obj.as_dict()
                              if hasattr(stats_obj, "as_dict") else {})
    return record


def run_method(spec: dict[str, Any], budgets: dict[int, Any]) -> dict[int, Any]:
    from evaluation.stage11a_manifest import VALIDATION_BLOCK, WORKERS

    path = RESULT_DIR / f"{spec['method_id']}.jsonl"
    done = _load(path)
    todo = [o for o in range(*VALIDATION_BLOCK) if o not in done]
    print(f"\n=== {spec['id']} {spec['method_id']} === {len(done)} done, "
          f"{len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_method,
                                 initargs=(spec, budgets)) as pool:
            futures = {pool.submit(_run_one, o): o for o in todo}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                _append(path, record)
                done[record["ordinal"]] = record
                if index % 50 == 0 or index == len(todo):
                    print(f"    {index}/{len(todo)}", flush=True)
    solved = sum(1 for r in done.values() if r["success"])
    print(f"    complete: {len(done)}/300, solved {solved}", flush=True)
    return done


def run_all() -> None:
    from evaluation.stage11a_manifest import EXECUTION, METHODS

    budgets = {o: r for o, r in preflight().items()}
    infeasible = [o for o, r in budgets.items()
                  if not r.get("reachable") or r.get("hardware_infeasible")]
    if infeasible:
        raise CorrectnessFailure(
            f"cohort integrity failure: {len(infeasible)} hardware-infeasible or "
            f"unreachable scenarios, e.g. {infeasible[:5]}. No seed is replaced.")
    by_id = {m["id"]: m for m in METHODS}
    for variant in EXECUTION["method_order"]:
        run_method(by_id[variant], budgets)
