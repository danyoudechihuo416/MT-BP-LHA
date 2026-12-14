"""
evaluation/stage10b_validation_run.py
-------------------------------------
Driver for the Stage 10-B2 fresh finite-battery validation.

Stage      : 10-B2 fresh validation.
Status     : IMPLEMENTED. Bound to the frozen manifest; changes nothing it pins.

Two phases live here, in the order the protocol requires:

  A. `preflight()`   -- battery budgets for all 200 scenarios, no candidate runs.
  B. `reference()`   -- the offline finite-battery exact `J*_battery`, hashed
                        before any method is allowed to start.

Both write incremental JSONL with `flush` + `fsync` and are resume-safe: a
truncated final line is ignored rather than repaired, and an already-complete
record is never recomputed. That is the same discipline the Stage 10-A crash
forced, and it exists so a long run can be interrupted without corrupting a
result or silently double-counting one.

BLAS threads are pinned to 1 BEFORE numpy is imported anywhere in a worker.
Setting them afterwards does nothing, which is how an earlier sweep reached
24-way oversubscription and an OpenBLAS OOM.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"          # forced, never setdefault

import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]

__all__ = ["preflight", "reference", "load_complete", "sha256_of"]

_WORKER: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# shared plumbing
# --------------------------------------------------------------------------- #
def _config() -> dict[str, Any]:
    """The frozen execution configuration, resolved once."""
    import yaml

    from evaluation.stage10b_validation_manifest import EXECUTION, MAX_EXPANSIONS

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = EXECUTION["state_key_mode"]
    set_expansion_cap(cfg, MAX_EXPANSIONS)
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = \
        EXECUTION["diversity_sweep"]
    return cfg


def load_complete(path: Path, key: str) -> dict[str, Any]:
    """Every complete record, by identity. A truncated last line is dropped.

    Never rewrites the file: a partial line stays on disk as evidence that the
    run was interrupted, and is simply not counted.
    """
    out: dict[str, Any] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue                      # truncated final write
            if key in record:
                out[record[key]] = record
    return out


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# A. cohort battery preflight
# --------------------------------------------------------------------------- #
def _preflight_init() -> None:
    _WORKER["cfg"] = _config()


def _preflight_one(ordinal: int) -> dict[str, Any]:
    from evaluation.finite_battery_protocol import battery_budget
    from transformer.heuristic_data_generator import build_scenario, stage8_seed

    cfg = _WORKER["cfg"]
    started = time.perf_counter()
    seed = stage8_seed(ordinal)
    build = build_scenario(cfg, seed)
    budget = battery_budget(build.planner, build.start_index, build.goal_index,
                            build.mass, ordinal, reserve_wh=build.reserve_wh,
                            capacity_wh=build.battery_capacity_wh)
    voxel_map = build.scenario.voxel_map
    record: dict[str, Any] = {
        "ordinal": int(ordinal), "seed": int(seed),
        "start_index": list(build.start_index),
        "goal_index": list(build.goal_index),
        "payload_kg": float(build.payload_kg), "mass": float(build.mass),
        "map_size_m": float(voxel_map.shape[0] * voxel_map.voxel_size),
        "reserve_wh": float(build.reserve_wh),
        "capacity_wh": float(build.battery_capacity_wh),
        "runtime_s": time.perf_counter() - started,
    }
    if budget is None:
        record.update({"reachable": False, "hardware_infeasible": None})
        return record
    record.update({"reachable": True, **budget.as_dict()})
    return record


def preflight(out_path: Path | None = None, workers: int | None = None
              ) -> dict[str, Any]:
    """Battery budgets for the whole cohort. No candidate is executed."""
    from evaluation.stage10b_validation_manifest import (EXECUTION,
                                                         VALIDATION_BLOCK)

    out_path = out_path or (PROJECT_ROOT / "experiments" / "logs"
                            / "stage10b_validation_preflight.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    workers = workers or EXECUTION["workers"]
    ordinals = list(range(*VALIDATION_BLOCK))
    done = load_complete(out_path, "ordinal")
    todo = [o for o in ordinals if o not in done]
    print(f"preflight: {len(ordinals)} scenarios, {len(done)} already complete, "
          f"{len(todo)} to run on {workers} workers")

    if todo:
        with ProcessPoolExecutor(max_workers=workers,
                                 initializer=_preflight_init) as pool:
            for record in pool.map(_preflight_one, todo, chunksize=1):
                _append(out_path, record)
                done[record["ordinal"]] = record
                if len(done) % 20 == 0:
                    print(f"  {len(done)}/{len(ordinals)}")
    return done


# --------------------------------------------------------------------------- #
# B. offline finite-battery exact reference
# --------------------------------------------------------------------------- #
def _reference_init(budgets: dict[int, dict[str, Any]]) -> None:
    _WORKER["cfg"] = _config()
    _WORKER["budgets"] = budgets


def _reference_one(ordinal: int) -> dict[str, Any]:
    from evaluation.resource_exact_reference import resource_exact_reference
    from transformer.heuristic_data_generator import build_scenario, stage8_seed

    cfg = _WORKER["cfg"]
    budget = _WORKER["budgets"][ordinal]
    build = build_scenario(cfg, stage8_seed(ordinal))
    started = time.perf_counter()
    result = resource_exact_reference(
        build.planner, build.start_index, build.goal_index, build.mass,
        budget["start_energy_wh"], budget["reserve_wh"])
    return {
        "ordinal": int(ordinal), "seed": int(stage8_seed(ordinal)),
        "stratum": budget["stratum"], "kappa": budget["kappa"],
        "start_energy_wh": budget["start_energy_wh"],
        "reserve_wh": budget["reserve_wh"],
        "j_star_battery": float(result.cost) if result.success else None,
        "path_length": len(result.path),
        "wall_s": time.perf_counter() - started,
        **result.as_dict(),
    }


def reference(budgets: dict[int, dict[str, Any]], out_path: Path | None = None,
              workers: int = 6) -> dict[str, Any]:
    """`J*_battery` for every scenario.

    `workers` is deliberately independent of the planner worker count: the
    reference's runtime never enters a ranking, so it may be tuned for memory
    without touching the measurement.
    """
    out_path = out_path or (PROJECT_ROOT / "experiments" / "logs"
                            / "stage10b_validation_reference.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_complete(out_path, "ordinal")
    todo = [o for o in sorted(budgets) if o not in done]
    print(f"reference: {len(budgets)} scenarios, {len(done)} complete, "
          f"{len(todo)} to run on {workers} workers")
    if todo:
        # `as_completed`, not `map`. `map` yields IN ORDER, so one 40-minute
        # scenario withholds every finished result behind it -- and an
        # interruption then loses work that was already computed. This is a
        # dispatch-order change only: the same scenarios, the same solver, the
        # same records, written as soon as each is durable. Ordering of the
        # JSONL is not an input to any statistic.
        from concurrent.futures import as_completed

        with ProcessPoolExecutor(max_workers=workers,
                                 initializer=_reference_init,
                                 initargs=(budgets,)) as pool:
            futures = {pool.submit(_reference_one, o): o for o in todo}
            for future in as_completed(futures):
                record = future.result()
                _append(out_path, record)
                done[record["ordinal"]] = record
                print(f"  [{len(done)}/{len(budgets)}] ordinal {record['ordinal']} "
                      f"J*={record['j_star_battery']} "
                      f"labels={record['settled_labels']} "
                      f"{record['wall_s']:.1f}s", flush=True)
    return done
