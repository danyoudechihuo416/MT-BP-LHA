"""
evaluation/stage15_dataset.py
-----------------------------
Stage 15: generation of the ONE authoritative scenario/label corpus.

M2, M2b and M3 later consume exactly the same scenario ids, UAV and task states,
teacher labels, city split and expert decisions. Only the *input
representation* differs, and it differs by a frozen definition applied to the
same stored state: every record carries both the RAW tokens (absolute `z`, what
M2 reads) and the REPAIRED tokens (`z_agl`, what M2b and M3 read), computed once
here. **The data is never regenerated per model.**

Frozen inputs, all pinned in the manifests and none chosen here:

* geometry schema v3 `1d639a81c11093a1` -- 13 features
* teacher protocol `ef6b4f98952ff605` -- `E_rev` offline, A1 never
* dataset manifest `a705a2cef6ab4226` -- blocks, counts, rejection reasons
* city split `6e35d8f6f6c4f366` -- Guangzhou validation, Beijing/Chengdu sealed

The last two were resealed by the pre-generation amendment, which retired the
`depot_enclosed_under_swept_mask` admission rule. A planner outcome is not a
scenario-construction failure.

**The teacher is injected, not patched in.** `expert_solver.py` and
`assignment.py` carry every published Stage 6 and Stage 7 number and are not
touched; `TeacherEnergyModel` wraps the energy model that
`check_task_feasibility` already calls, and replaces the energy of the two
geometry legs while passing the straight-line duration and distance straight
through. That is exactly the frozen protocol, and it means the battery decision
still runs through `Battery.check_feasible` in one place.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "stage15"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_dataset"

#: Straight from the frozen dataset manifest. Read, never re-decided.
TRAIN_BLOCKS: dict[str, tuple[int, int]] = {
    "shenzhen": (53_000, 53_660),
    "chongqing": (53_700, 54_360),
    "shanghai": (54_400, 55_060),
}
TRAIN_TARGET = 600
VALIDATION_CITY = "guangzhou"
VALIDATION_BLOCK = (55_100, 55_320)
VALIDATION_TARGET = 200

FEATURE_SCHEMA_SHA = "1d639a81c11093a1"
TEACHER_PROTOCOL_SHA = "ef6b4f98952ff605"
DATASET_MANIFEST_SHA = "a705a2cef6ab4226"

#: RETIRED at the pre-generation amendment. `depot_enclosed_under_swept_mask`
#: was withdrawn once its 11 firings were diagnosed: the depot is geometrically
#: connected to the whole flyable map, the frozen forward planner refuses the
#: legs, and `E_rev` agrees with it on 6 of 6 tested. That is a legitimate
#: operational no-path condition under the time-consistent swept mask, not
#: malformed scenario construction, so it is a LABEL and not a rejection.
#:
#: **A planner outcome is never an admission decision.** `no_path`, resource
#: infeasibility and swept-mask blockage all belong in the corpus.
ADMISSION_REASONS: tuple[str, ...] = ()
RETIRED_ADMISSION_REASONS = ("depot_enclosed_under_swept_mask",)
#: The only permitted refusals: failures of scenario CONSTRUCTION, which happen
#: before any teacher or allocator quantity exists.
CONSTRUCTION_REASONS = ("scenario_refused", "build_error")

__all__ = ["TRAIN_BLOCKS", "VALIDATION_BLOCK", "ADMISSION_REASONS",
           "TeacherEnergyModel", "scenario_record", "run_split"]


# --------------------------------------------------------------------------- #
# the injected teacher
# --------------------------------------------------------------------------- #
class TeacherEnergyModel:
    """`EnergyModel` with the two geometry-leg ENERGIES replaced by `E_rev`.

    Everything else is delegated, so duration, distance, hover energy and every
    other caller see the unmodified model. An unreachable leg returns `inf`
    rather than falling back to the straight line: a silent fallback would put a
    number the teacher cannot justify into a training label, and `inf` makes
    `Battery.check_feasible` refuse the task, which is precisely the frozen
    handling -- it lands in the expert's existing `unassigned` term.
    """

    def __init__(self, base: Any, cache: Any, empty_mass: float) -> None:
        self._base = base
        self._cache = cache
        self._empty_mass = float(empty_mass)
        self._memo: dict[tuple, Any] = {}
        self.calls = 0
        self.unreachable = 0
        self.unresolvable = 0
        self.energies: list[float] = []

    def __getattr__(self, name: str) -> Any:       # delegate the rest verbatim
        return getattr(self._base, name)

    def edge_energy(self, p_from: Sequence[float], p_to: Sequence[float],
                    mass: float, wind: Any = None) -> Any:
        import dataclasses

        from evaluation.stage15_teacher import teacher_leg_energy

        straight = self._base.edge_energy(p_from, p_to, mass, wind)
        key = (tuple(np.asarray(p_from, dtype=np.float64).tolist()),
               tuple(np.asarray(p_to, dtype=np.float64).tolist()),
               round(float(mass), 9))
        hit = self._memo.get(key)
        if hit is None:
            self.calls += 1
            carrying = float(mass) > self._empty_mass + 1e-9
            # `home=None` on purpose: the expert prices the return leg with its
            # OWN second call, so adding the return term here would count it
            # twice.
            record = teacher_leg_energy(
                self._cache, p_from, p_to, mass=float(mass), carrying=carrying,
                home=None, empty_mass=self._empty_mass)
            if record["status"] == "reachable":
                hit = float(record["energy_wh"])
                self.energies.append(hit)
            else:
                hit = math.inf
                if record["status"] == "unreachable_in_relaxation":
                    self.unreachable += 1
                else:
                    self.unresolvable += 1
            self._memo[key] = hit
        return dataclasses.replace(straight, energy_wh=hit)


# --------------------------------------------------------------------------- #
# one scenario
# --------------------------------------------------------------------------- #
@dataclass
class Refusal:
    ordinal: int
    city: str
    subarea: int
    reason: str
    detail: str = ""


def _digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def scenario_record(ordinal: int, city: str, subarea: int, split: str,
                    cached: Any) -> dict[str, Any] | Refusal:
    """One scenario: the tables, then the teacher, then the expert.

    Only a CONSTRUCTION failure can refuse a scenario now. An operationally
    blocked depot is recorded in `meta["operational"]` and kept.
    """
    from evaluation.stage14_real_city_allocator import ScenarioRefused, _scenario
    from evaluation.stage15_proxy_audit import _context
    from evaluation.stage15_teacher import ReverseEnergyCache
    from task_planning.coordinate_repair import (repair_task_tokens,
                                                 repair_uav_tokens)
    from task_planning.dataset_generator import environment_summary
    from task_planning.expert_solver import ExpertConfig, ExpertSolver
    from task_planning.geometry_features import batch_features_v3

    started = time.perf_counter()
    try:
        run, result, fleet, tasks, spec, small = _scenario(
            ordinal, city, subarea, 0, cached=cached)
    except ScenarioRefused as error:
        return Refusal(ordinal, city, subarea, "scenario_refused", str(error))

    planner, ctx = _context(run, result, fleet, tasks)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))
    cache = ReverseEnergyCache(planner)

    # ---- the outbound tables ---------------------------------------------- #
    # No admission test runs here any more. A depot that cannot leave under the
    # swept mask is an OPERATIONAL fact the corpus should contain, and the
    # expert already represents it correctly: audited over the 11 scenarios the
    # retired rule had refused, it assigned all 20 tasks in 11 of 11 using the
    # 3 reachable UAVs, with 0 illegal assignments and every objective term
    # finite.
    build_started = time.perf_counter()
    depot_reach: dict[tuple[int, int, int] | None, bool] = {
        cache.resolve(u.home_base): False for u in uavs}
    for task in ordered:
        goal = cache.resolve(task.location)
        if goal is None:
            continue
        mass = float(uavs[0].empty_mass) + float(task.payload_weight)
        table = cache.table(goal, mass)
        for depot in depot_reach:
            if depot is not None and math.isfinite(table.lookup(depot)):
                depot_reach[depot] = True
    outbound_seconds = time.perf_counter() - build_started

    # ---- the teacher, then the expert ------------------------------------ #
    teacher = TeacherEnergyModel(planner.energy_model, cache,
                                 float(uavs[0].empty_mass))
    voxel_map = result.voxel_map

    def wind_at(position):
        """The same accessor `dataset_generator` hands the Stage 6 expert."""
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    expert_config = ExpertConfig.from_config(run)
    solver = ExpertSolver(run, teacher, expert_config, wind=wind_at)
    solve_started = time.perf_counter()
    solution = solver.solve(fleet, list(ordered), seed=ordinal)
    solve_seconds = time.perf_counter() - solve_started

    uav_ids = fleet.ids
    task_ids = [int(t.task_id) for t in ordered]
    uav_index = {uid: i for i, uid in enumerate(uav_ids)}
    task_index = {tid: j for j, tid in enumerate(task_ids)}
    assignment = np.zeros((len(uav_ids), len(task_ids)), dtype=np.uint8)
    order = np.full(len(task_ids), -1, dtype=np.int16)
    for uid, queue in solution.assignments.items():
        for rank, task_id in enumerate(queue):
            assignment[uav_index[int(uid)], task_index[int(task_id)]] = 1
            order[task_index[int(task_id)]] = rank

    airspace = run["environment"]["airspace"]
    raw_uav = fleet.to_tokens().astype(np.float64)
    raw_task = tasks.to_tokens().astype(np.float64)
    # `to_tokens()` orders tasks its own way; the labels are indexed by the
    # SORTED task ids, so the token rows are reordered to match rather than
    # trusting the two to agree.
    token_ids = [int(t.task_id) for t in tasks]
    reorder = [token_ids.index(tid) for tid in task_ids]
    raw_task = raw_task[reorder]

    record = {
        "uav_tokens": raw_uav.astype(np.float32),
        "task_tokens": raw_task.astype(np.float32),
        "uav_tokens_agl": repair_uav_tokens(raw_uav, voxel_map).astype(np.float32),
        "task_tokens_agl": repair_task_tokens(raw_task, voxel_map).astype(np.float32),
        "env": environment_summary(result.scenario, float(airspace["min_agl"]),
                                   float(airspace["max_altitude"])).astype(np.float32),
        "phi": batch_features_v3(ctx, uavs, ordered).astype(np.float32),
        "assignment": assignment,
        "task_order": order,
    }
    energies = sorted(teacher.energies)
    meta = {
        "scenario_id": f"{city}-{ordinal}",
        "ordinal": int(ordinal), "city": city, "subarea": int(subarea),
        "split": split, "seed": int(ordinal),
        "n_uav": len(uav_ids), "n_task": len(task_ids),
        "uav_ids": [int(u) for u in uav_ids], "task_ids": task_ids,
        "objective": float(solution.objective),
        "initial_objective": float(solution.initial_objective),
        "terms": {k: float(v) for k, v in solution.terms.items()},
        "feasible": bool(solution.feasible),
        "iterations": int(solution.iterations),
        "accepted_moves": int(solution.accepted_moves),
        "assigned_count": int(assignment.sum()),
        "tasks_per_uav": [int(v) for v in assignment.sum(axis=1)],
        "teacher": {
            "distinct_legs": int(teacher.calls),
            "reachable": int(teacher.calls - teacher.unreachable
                             - teacher.unresolvable),
            "unreachable_in_relaxation": int(teacher.unreachable),
            "terminal_unresolvable": int(teacher.unresolvable),
            "budget_exhausted": 0,
            "energy_wh": {
                "n": len(energies),
                "min": (energies[0] if energies else None),
                "median": (energies[len(energies) // 2] if energies else None),
                "max": (energies[-1] if energies else None),
                "mean": (float(np.mean(energies)) if energies else None),
            },
        },
        "operational": {
            "depots_that_can_leave": int(sum(1 for v in depot_reach.values() if v)),
            "depots_total": int(len(depot_reach)),
            "depot_blocked_under_swept_mask": bool(
                not all(depot_reach.values())),
            "note": ("recorded as a LABEL, never a rejection -- the retired "
                     "admission rule used to refuse these scenarios"),
        },
        "tables_built": int(cache.builds),
        "table_build_seconds": float(cache.build_seconds),
        "outbound_admission_seconds": float(outbound_seconds),
        "expert_solve_seconds": float(solve_seconds),
        "total_seconds": time.perf_counter() - started,
        "scenario_sha256": _digest(record["uav_tokens"], record["task_tokens"],
                                   record["env"]),
        "label_sha256": _digest(record["assignment"], record["task_order"]),
    }
    return {"arrays": record, "meta": meta}


# --------------------------------------------------------------------------- #
# the driver
# --------------------------------------------------------------------------- #
def _group(args) -> dict[str, Any]:
    from evaluation.stage14_real_city_allocator import _build_city

    city, subarea, ordinals, split = args
    out: dict[str, Any] = {"city": city, "subarea": subarea,
                           "records": [], "refusals": []}
    try:
        cached = _build_city(city, subarea)
    except Exception as error:
        out["refusals"] = [
            Refusal(o, city, subarea, "build_error",
                    f"{type(error).__name__}: {error}").__dict__
            for o in ordinals]
        return out
    for ordinal in ordinals:
        try:
            result = scenario_record(ordinal, city, subarea, split, cached)
        except Exception as error:
            out["refusals"].append(
                Refusal(ordinal, city, subarea, "build_error",
                        f"{type(error).__name__}: {error}").__dict__)
            continue
        if isinstance(result, Refusal):
            out["refusals"].append(result.__dict__)
        else:
            out["records"].append(result)
    return out


def _subarea_of(block: tuple[int, int], ordinal: int, n_sub: int) -> int:
    """Which subarea an ordinal belongs to -- a property of the ordinal alone.

    Fixed by position within the block, so an ordinal's subarea never depends on
    how many earlier ordinals were refused. A top-up draw therefore lands on the
    same map it would have landed on in a single pass.
    """
    return (ordinal - block[0]) % n_sub


def _plan(city: str, block: tuple[int, int], ordinals: Sequence[int],
          split: str, n_sub: int,
          chunk: int = 25) -> list[tuple[str, int, list[int], str]]:
    """Group ordinals by subarea, in ascending order, in chunks.

    Chunking keeps the workers evenly fed: one group per (city, subarea) would
    leave most of the pool idle in the final wave.
    """
    per_sub: dict[int, list[int]] = {}
    for ordinal in sorted(ordinals):
        per_sub.setdefault(_subarea_of(block, ordinal, n_sub), []).append(ordinal)
    work: list[tuple[str, int, list[int], str]] = []
    for sub, ords in sorted(per_sub.items()):
        for start in range(0, len(ords), chunk):
            work.append((city, sub, ords[start:start + chunk], split))
    return work


def run_split(split: str, workers: int = 12) -> dict[str, Any]:
    """Generate one split. Writes shards, metadata and a refusal log."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from evaluation.stage14_real_city_allocator import SUBAREA_OFFSETS_M

    n_sub = len(SUBAREA_OFFSETS_M)
    if split == "train":
        cities = {c: (TRAIN_BLOCKS[c], TRAIN_TARGET) for c in TRAIN_BLOCKS}
    elif split == "validation":
        cities = {VALIDATION_CITY: (VALIDATION_BLOCK, VALIDATION_TARGET)}
    else:
        raise ValueError(f"unknown split {split!r}")

    out_dir = DATA_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    per_city: dict[str, dict[str, Any]] = {
        c: {"attempted": 0, "admitted": 0, "rejected": 0, "reasons": {},
            "records": [], "seconds": 0.0, "drawn": 0, "passes": 0}
        for c in cities}
    refusal_path = RESULT_DIR / f"{split}_refusals.jsonl"
    with refusal_path.open("w", encoding="utf-8") as refusals:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # Ascending draws, topping up ONLY what refusals cost. The whole
            # over-allocated block is never generated just to be discarded.
            while True:
                work: list[tuple[str, int, list[int], str]] = []
                for city, (block, target) in cities.items():
                    bucket = per_city[city]
                    need = target - bucket["admitted"]
                    if need <= 0:
                        continue
                    first = block[0] + bucket["drawn"]
                    draw = list(range(first, min(first + need, block[1])))
                    if not draw:
                        continue
                    bucket["drawn"] += len(draw)
                    bucket["passes"] += 1
                    work.extend(_plan(city, block, draw, split, n_sub))
                if not work:
                    break
                futures = {pool.submit(_group, item): item[:2] for item in work}
                done = 0
                for future in as_completed(futures):
                    group = future.result()
                    bucket = per_city[group["city"]]
                    for item in group["refusals"]:
                        bucket["attempted"] += 1
                        bucket["rejected"] += 1
                        bucket["reasons"][item["reason"]] = (
                            bucket["reasons"].get(item["reason"], 0) + 1)
                        refusals.write(json.dumps(item) + "\n")
                    for item in group["records"]:
                        bucket["attempted"] += 1
                        bucket["admitted"] += 1
                        bucket["seconds"] += item["meta"]["total_seconds"]
                        bucket["records"].append(item)
                    refusals.flush()
                    os.fsync(refusals.fileno())
                    done += 1
                    print(f"  group {futures[future]} done ({done}/{len(work)}) "
                          f"admitted={bucket['admitted']}", flush=True)

    # ---- take the first `target` in ascending ordinal order -------------- #
    summary: dict[str, Any] = {"split": split, "workers": workers,
                               "wall_seconds": time.perf_counter() - started,
                               "cities": {}}
    meta_path = RESULT_DIR / f"{split}_scenarios.jsonl"
    with meta_path.open("w", encoding="utf-8") as handle:
        for city, (block, target) in cities.items():
            bucket = per_city[city]
            chosen = sorted(bucket["records"],
                            key=lambda r: r["meta"]["ordinal"])[:target]
            if len(chosen) < target:
                summary.setdefault("short", []).append(
                    {"city": city, "wanted": target, "got": len(chosen)})
            arrays = {key: np.stack([r["arrays"][key] for r in chosen])
                      for key in chosen[0]["arrays"]} if chosen else {}
            arrays["ordinal"] = np.array(
                [r["meta"]["ordinal"] for r in chosen], dtype=np.int64)
            np.savez_compressed(DATA_DIR / split / f"{city}.npz", **arrays)
            for record in chosen:
                handle.write(json.dumps(record["meta"]) + "\n")
            summary["cities"][city] = {
                "block": list(block), "target": target,
                "attempted": bucket["attempted"],
                "admitted": bucket["admitted"],
                "rejected": bucket["rejected"],
                "rejection_reasons": bucket["reasons"],
                "kept": len(chosen),
                "surplus_discarded": max(0, bucket["admitted"] - len(chosen)),
                "ordinals_drawn": bucket["drawn"],
                "top_up_passes": bucket["passes"],
                "generation_seconds": bucket["seconds"],
            }
    summary["scenario_metadata"] = str(meta_path)
    summary["refusal_log"] = str(refusal_path)
    (RESULT_DIR / f"{split}_generation.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    return summary
