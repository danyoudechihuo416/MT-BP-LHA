"""
evaluation/stage11c1r_system.py
-------------------------------
Stage 11-C1R: defect-corrected replication of Stage 11-C1.

C1 is preserved and unchanged. It remains a valid PAIRED comparison -- both arms
ran the identical planner, defect included -- but its absolute runtime,
expansions, budget-exhaustion and delivery-capacity figures are not usable as
final-system evidence, because the A1 anchor was being built for the RAW world
target. A depot sits below `min_agl`, so its raw voxel index is unflyable, the
backward Dijkstra settled ONE state, the anchor returned `inf` everywhere, and
A* silently degraded to uniform-cost search on every return leg.

C1R re-runs the same question on a FRESH split with that one defect fixed. The
only intended scientific difference from C1 is the A1 goal-resolution fix: same
strata, same full-capacity battery, same checkpoint, same greedy baseline, same
P1 planner, same 400 000 cap, same DeliveryManager and the same
`episode_metrics()`.

Every leg records an anchor diagnostic, because "the anchor is healthy now" is a
claim that has to be checkable on all 240 episodes rather than sampled.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage11c1r_system_final"
BLOCK = (43_300, 43_420)
MANIFEST_SHA256 = ("ec08e756c1358815d13c61cd30180703aff1cdb2913939"
                   "40ddc263486c4d2257")
WORKERS = 8

#: 3 fleet x 2 load x 2 complexity x 10 seeds, assigned deterministically from
#: the ordinal. Every level is inside the Stage 7 training distribution
#: (fleet 3-8, tasks 8-32, fill 0.30-0.65), so the allocator never extrapolates.
FLEET_SIZES = (3, 5, 8)
TASK_COUNTS = (12, 28)
FILL_RATIOS = (0.35, 0.60)

__all__ = ["run_all", "preflight", "stratum_of", "summarise_legs",
           "CorrectnessFailure"]

_WORKER: dict[str, Any] = {}


class CorrectnessFailure(RuntimeError):
    """A software correctness failure. Halts the run; never downgraded."""


def stratum_of(ordinal: int) -> dict[str, Any]:
    index = int(ordinal) - BLOCK[0]
    return {"fleet_size": FLEET_SIZES[index // 40],
            "task_count": TASK_COUNTS[(index // 20) % 2],
            "fill_ratio": FILL_RATIOS[(index // 10) % 2],
            "replicate": index % 10}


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
            continue
        previous = out.get(record["ordinal"])
        if previous is not None:
            differing = [k for k in ("total_energy_wh", "makespan_s",
                                     "tasks_delivered")
                         if previous.get(k) != record.get(k)]
            if differing:
                raise CorrectnessFailure(
                    f"ordinal {record['ordinal']} recomputed and the runs "
                    f"DISAGREE on {differing}")
        out[record["ordinal"]] = record
    return out


# --------------------------------------------------------------------------- #
# scenario construction -- ONE build per ordinal, shared by both arms
# --------------------------------------------------------------------------- #
def _scenario(ordinal: int):
    """The scenario, fleet and tasks for one ordinal.

    Built once and handed to both arms, so wind, obstacles, battery, deadlines
    and every planner parameter are scientifically identical between them.
    Only the allocation may differ.
    """
    import numpy as np
    import yaml

    from environment import CityGenerator
    from task_planning.multi_uav_manager import MultiUAVManager
    from task_planning.task_manager import TaskManager
    from transformer.heuristic_data_generator import stage8_seed

    strata = stratum_of(ordinal)
    seed = stage8_seed(ordinal)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, 400_000)
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    # The Stage 11-C proved-scope execution profile.
    cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True
    # DeliveryConfig reads the return-leg mode from `execution.return_replan`,
    # not `execution.replan`. Setting the wrong key left the return leg on
    # `time_indexed` and the plan_leg guard caught it immediately -- which is
    # exactly the failure mode the guard exists to make impossible to miss.
    cfg["execution"].setdefault("return_replan", {})["dynamic_mode"] = "swept_mask"
    # strata
    cfg["uav"]["fleet_size"] = strata["fleet_size"]
    cfg["environment"]["map"]["size_x"] = 900.0
    cfg["environment"]["map"]["size_y"] = 900.0
    cfg["environment"]["buildings"]["fill_ratio"] = strata["fill_ratio"]

    scenario = CityGenerator.from_config(cfg).generate(seed=seed)
    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(cfg, scenario.voxel_map, fleet.depots,
                                 rng=np.random.default_rng(seed + 1_000_003),
                                 count=strata["task_count"])
    return cfg, scenario, fleet, tasks, strata


# --------------------------------------------------------------------------- #
# allocators
# --------------------------------------------------------------------------- #
def _transformer_allocation(cfg, scenario, fleet, tasks):
    """The sealed Stage 7 allocator, driven from a live scenario.

    Features are exactly what Stage 7 trained on -- `fleet.to_tokens()`,
    `tasks.to_tokens()` and `environment_summary()` -- padded to the same fixed
    shapes with the same masks. Reusing the frozen construction is what
    guarantees no feature drift between training and this deployment.
    """
    import numpy as np
    import torch

    from task_planning.dataset_generator import (GenerationConfig,
                                                 environment_summary)
    from task_planning.transformer_allocator import (DecodeConfig,
                                                     allocator_config_from_checkpoint,
                                                     decode_load_aware,
                                                     load_allocator_state,
                                                     ranks_from_scores)

    blob = _WORKER.get("allocator_blob")
    if blob is None:
        blob = torch.load(
            PROJECT_ROOT / "experiments" / "checkpoints"
            / "stage74a_lambda025_seed17_allocator_best.pt",
            map_location="cpu", weights_only=False)
        _WORKER["allocator_blob"] = blob
    model = _WORKER.get("allocator_model")
    if model is None:
        from task_planning.transformer_allocator import TransformerAllocator

        config = allocator_config_from_checkpoint(blob)
        model = TransformerAllocator(config)
        load_allocator_state(model, blob["model_state_dict"])
        model.eval()
        _WORKER["allocator_model"] = model

    generation = GenerationConfig.from_config(cfg)
    airspace = cfg["environment"]["airspace"]
    uav_tokens = fleet.to_tokens().astype(np.float32)
    task_tokens = tasks.to_tokens().astype(np.float32)
    env = environment_summary(scenario, float(airspace["min_agl"]),
                              float(airspace["max_altitude"])).astype(np.float32)
    n_uav, n_task = uav_tokens.shape[0], task_tokens.shape[0]
    max_uavs, max_tasks = generation.max_uavs, generation.max_tasks

    batch = {
        "uav_tokens": np.zeros((1, max_uavs, uav_tokens.shape[1]), np.float32),
        "uav_mask": np.zeros((1, max_uavs), bool),
        "task_tokens": np.zeros((1, max_tasks, task_tokens.shape[1]), np.float32),
        "task_mask": np.zeros((1, max_tasks), bool),
        "env": env[None, :],
    }
    batch["uav_tokens"][0, :n_uav] = uav_tokens
    batch["uav_mask"][0, :n_uav] = True
    batch["task_tokens"][0, :n_task] = task_tokens
    batch["task_mask"][0, :n_task] = True
    tensors = {k: torch.as_tensor(v) for k, v in batch.items()}

    started = time.perf_counter()
    with torch.no_grad():
        output = model(tensors)
    # Mirrors the frozen decode path exactly: assignment first, then queue order
    # from the separate head. Restating it here rather than re-deriving it is
    # what keeps deployment and Stage 7 the same decoder.
    decode = DecodeConfig.from_config(cfg)
    logits = output.pointer_logits.detach().cpu().numpy()[0]
    scores = output.order_scores.detach().cpu().numpy()[0]
    uav_mask = batch["uav_mask"][0]
    task_mask = batch["task_mask"][0]
    assignment = decode_load_aware(logits, uav_mask, task_mask,
                                   n_uav, n_task, decode)
    order = ranks_from_scores(assignment, scores, n_uav, n_task)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return assignment, order, n_uav, n_task, elapsed_ms


def _rule_allocation(cfg, scenario, fleet, tasks, strategy: str):
    """A shipped rule assigner, selected by `strategy` rather than a config edit."""
    from task_planning import build_assigner
    from uav import EnergyModel

    voxel_map = scenario.voxel_map
    model = EnergyModel.from_config(cfg)

    def wind_at(position):
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    started = time.perf_counter()
    allocation = build_assigner(cfg, model, wind=wind_at,
                                strategy=strategy).assign(fleet, tasks.pending)
    return allocation, (time.perf_counter() - started) * 1000.0


def _allocation_from_matrix(assignment, order, fleet, tasks, strategy: str):
    """Turn the model's padded (assignment, order) into a real `Allocation`.

    The matrix is indexed by POSITION in the sorted id lists, which is how the
    Stage 7 tokens were built. Mapping back through those same sorted lists is
    what keeps the model's chosen plan and the executed plan the same plan.
    """
    from task_planning.assignment import Allocation

    uav_ids = list(fleet.ids)
    task_ids = sorted(int(t.task_id) for t in tasks.pending)
    queues: dict = {}
    assigned = set()
    for column, task_id in enumerate(task_ids):
        rows = [r for r in range(len(uav_ids)) if assignment[r, column]]
        if not rows:
            continue
        rank = int(order[column]) if order is not None else column
        queues.setdefault(uav_ids[rows[0]], []).append((rank, task_id))
        assigned.add(task_id)
    return Allocation(
        assignments={uid: [t for _, t in sorted(items)]
                     for uid, items in queues.items()},
        unassigned=[t for t in task_ids if t not in assigned],
        strategy=strategy)


# --------------------------------------------------------------------------- #
# anchor diagnostics -- the reason this replication exists
# --------------------------------------------------------------------------- #
def summarise_legs(legs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-arm anchor and search health, split by leg type.

    The return leg is broken out on its own because that is where the C1 defect
    lived: the depot goal is the one that failed to resolve, so a fix that worked
    only on outbound legs would look healthy in an aggregate.
    """
    import numpy as np

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        expanded = np.array([leg["expanded"] for leg in subset], dtype=float)
        settled = np.array([leg["anchor_settled_states"] for leg in subset],
                           dtype=float)
        return {
            "n": len(subset),
            "median_expanded": float(np.median(expanded)),
            "p95_expanded": float(np.percentile(expanded, 95)),
            "max_expanded": float(expanded.max()),
            "budget_exhausted": int(sum(leg["budget_exhausted"] for leg in subset)),
            "budget_exhausted_rate": float(
                sum(leg["budget_exhausted"] for leg in subset) / len(subset)),
            "success_rate": float(sum(leg["success"] for leg in subset)
                                  / len(subset)),
            "min_anchor_settled_states": float(settled.min()),
            "median_anchor_settled_states": float(np.median(settled)),
            "snapped_rate": float(sum(leg["snapped"] for leg in subset)
                                  / len(subset)),
            "infinite_h_start": int(sum(1 for leg in subset
                                        if not math.isfinite(leg["h_a1_start"]))),
            "anchor_cache_hit_rate": float(
                sum(leg["anchor_cache_hit"] for leg in subset) / len(subset)),
            "anchor_builds": int(sum(1 for leg in subset
                                     if not leg["anchor_cache_hit"])),
            # Conditioned on an actual build: a cache hit costs nothing and
            # would otherwise drag the median to zero and hide the real price.
            "median_anchor_build_s": float(np.median(
                [leg["anchor_build_s"] for leg in subset
                 if not leg["anchor_cache_hit"]] or [0.0])),
            "total_anchor_build_s": float(sum(leg["anchor_build_s"]
                                              for leg in subset)),
            "median_search_s": float(np.median([leg["search_s"]
                                                for leg in subset])),
            "total_search_s": float(sum(leg["search_s"] for leg in subset)),
        }

    outbound = [leg for leg in legs if leg["carrying"]]
    returning = [leg for leg in legs if not leg["carrying"]]
    return {"all": block(legs), "outbound": block(outbound),
            "return": block(returning)}


def _anchor_watchdog(legs: list[dict[str, Any]], ordinal: int, arm: str) -> None:
    """The three hard stops the C1R protocol pre-registered."""
    for leg in legs:
        if not leg["anchor_goal_matches_resolved"]:
            raise CorrectnessFailure(
                f"ordinal {ordinal} arm {arm}: A1 anchor goal "
                f"{leg['anchor_goal']} != search-resolved goal "
                f"{leg['resolved_goal']} -- the anchor is not a bound on the "
                "goal the search actually uses")
        if (leg["anchored"] and leg["success"]
                and leg["anchor_settled_states"] <= 1):
            raise CorrectnessFailure(
                f"ordinal {ordinal} arm {arm}: degenerate A1 anchor "
                f"({leg['anchor_settled_states']} settled states) on a REACHABLE "
                f"{'delivery' if leg['carrying'] else 'return'} leg -- this is "
                "the exact C1 defect and it must not recur")
        if leg["anchored"] and not math.isfinite(leg["h_a1_start"]) \
                and leg["success"]:
            raise CorrectnessFailure(
                f"ordinal {ordinal} arm {arm}: A1(start) is infinite yet the "
                "search found a path -- the anchor over-estimates")


# --------------------------------------------------------------------------- #
# one paired scenario
# --------------------------------------------------------------------------- #
def _init_worker() -> None:
    _WORKER.clear()


def _run_pair(ordinal: int) -> dict:
    """Both arms on ONE shared scenario definition."""
    from evaluation.metrics import episode_metrics
    from execution import Simulator
    from planner.resource_labels import RESOURCE_SAFE_DYNAMIC_MODES
    from uav import EnergyModel

    cfg, scenario, fleet, tasks, strata = _scenario(ordinal)

    if not cfg["execution"].get("resource_dominance"):
        raise CorrectnessFailure(f"ordinal {ordinal}: resource_dominance is off")
    for mode in (cfg["planner"]["common"]["dynamic_collision_mode"],
                 cfg["execution"]["return_replan"]["dynamic_mode"]):
        if mode not in RESOURCE_SAFE_DYNAMIC_MODES:
            raise CorrectnessFailure(
                f"ordinal {ordinal}: formal leg mode {mode!r} is outside the "
                f"proved scope {RESOURCE_SAFE_DYNAMIC_MODES}")

    record = {"ordinal": int(ordinal), **strata,
              "n_uav": int(fleet.fleet_size), "n_task": int(len(tasks)),
              "arms": {}}
    for arm, kind in (("S1_transformer", "transformer"),
                      ("S2_greedy", "greedy_nearest")):
        # A fresh fleet and task manager per arm: the simulator mutates them, so
        # sharing objects would let the first arm bias the second.
        cfg_arm, scenario_arm, fleet_arm, tasks_arm, _ = _scenario(ordinal)
        if kind == "transformer":
            matrix, order, _, _, alloc_ms = _transformer_allocation(
                cfg_arm, scenario_arm, fleet_arm, tasks_arm)
            allocation = _allocation_from_matrix(matrix, order, fleet_arm,
                                                 tasks_arm, "transformer")
        else:
            allocation, alloc_ms = _rule_allocation(cfg_arm, scenario_arm,
                                                    fleet_arm, tasks_arm, kind)

        simulator = Simulator.from_config(cfg_arm, scenario_arm,
                                          EnergyModel.from_config(cfg_arm))
        if not simulator.manager.planner.resource_dominance:
            raise CorrectnessFailure(
                f"ordinal {ordinal} arm {arm}: the execution planner did not "
                "receive resource_dominance=True")
        if not simulator.manager.planner.use_a1_anchor:
            raise CorrectnessFailure(
                f"ordinal {ordinal} arm {arm}: the execution planner did not "
                "receive use_a1_anchor=True")
        legs: list[dict[str, Any]] = []
        simulator.manager.planner.leg_diagnostics = legs
        started = time.perf_counter()
        episode = simulator.run(fleet_arm, tasks_arm, allocation)
        total_ms = (time.perf_counter() - started) * 1000.0
        metrics = episode_metrics(episode.missions, fleet_arm,
                                  {int(t.task_id): t for t in tasks_arm})
        planner_ms = float(metrics.get("planning_ms_total", 0.0) or 0.0)
        entry = {k: (float(v) if isinstance(v, (int, float)) else v)
                 for k, v in metrics.items()}
        entry.update({
            "allocator_runtime_ms": alloc_ms,
            "planner_runtime_ms_total": planner_ms,
            "total_runtime_ms": total_ms,
            "execution_overhead_ms": max(total_ms - planner_ms - alloc_ms, 0.0),
            "assigned_count": int(allocation.assigned_count),
            "unassigned_count": int(len(allocation.unassigned)),
        })
        _anchor_watchdog(legs, ordinal, arm)
        entry["anchor"] = summarise_legs(legs)
        record["arms"][arm] = entry
        record.setdefault("legs", {})[arm] = legs
        _watchdog(entry, ordinal, arm)
    return record


def _watchdog(metrics: dict, ordinal: int, arm: str) -> None:
    """Software-correctness checks. A scenario-induced failure is NOT one."""
    if metrics.get("battery_violations", 0) > 0:
        raise CorrectnessFailure(
            f"ordinal {ordinal} arm {arm}: "
            f"{metrics['battery_violations']} battery reserve violations")
    if metrics.get("total_energy_wh", 0.0) < -1e-9:
        raise CorrectnessFailure(f"ordinal {ordinal} arm {arm}: negative energy")
    total = metrics.get("tasks_total", 0)
    delivered = metrics.get("tasks_delivered", 0)
    completed = metrics.get("tasks_completed", 0)
    failed = metrics.get("tasks_failed", 0)
    if delivered > total or completed > total:
        raise CorrectnessFailure(
            f"ordinal {ordinal} arm {arm}: task completed twice "
            f"(delivered {delivered}, completed {completed}, total {total})")
    if completed + failed > total:
        raise CorrectnessFailure(
            f"ordinal {ordinal} arm {arm}: bookkeeping disagreement "
            f"({completed} completed + {failed} failed > {total} total)")


# --------------------------------------------------------------------------- #
# drivers
# --------------------------------------------------------------------------- #
def _preflight_one(ordinal: int) -> dict:
    import math as _math

    cfg, scenario, fleet, tasks, strata = _scenario(ordinal)
    deadlines = [float(t.deadline) for t in tasks.pending
                 if getattr(t, "deadline", None) is not None]
    return {
        "ordinal": int(ordinal), **strata,
        "n_uav": int(fleet.fleet_size), "n_task": int(len(tasks)),
        "total_weight_kg": float(tasks.total_weight),
        "map_size_m": float(scenario.voxel_map.shape[0]
                            * scenario.voxel_map.voxel_size),
        "capacity_wh": float(min(u.battery.capacity_wh for u in fleet)),
        "start_soc": float(min(u.battery.soc for u in fleet)),
        "n_deadlines": len(deadlines),
        "deadlines_finite": all(_math.isfinite(d) for d in deadlines),
        "finite": bool(_math.isfinite(float(tasks.total_weight))),
    }


def preflight() -> dict:
    """Cohort integrity. Builds every scenario; runs no arm."""
    path = RESULT_DIR / "preflight.jsonl"
    done = _load(path)
    todo = [o for o in range(*BLOCK) if o not in done]
    print(f"preflight: {len(done)} complete, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS,
                                 initializer=_init_worker) as pool:
            futures = {pool.submit(_preflight_one, o): o for o in todo}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                _append(path, record)
                done[record["ordinal"]] = record
                if index % 20 == 0:
                    print(f"  {index}/{len(todo)}", flush=True)
    return done


def run_all() -> None:
    budgets = preflight()
    bad = [o for o, r in budgets.items()
           if not r["finite"] or r["n_task"] == 0 or r["n_uav"] == 0
           or not r["deadlines_finite"]]
    if bad:
        raise CorrectnessFailure(
            f"cohort integrity failure on {len(bad)} scenarios, e.g. {bad[:5]}. "
            "No seed is replaced.")
    path = RESULT_DIR / "paired_results.jsonl"
    done = _load(path)
    todo = [o for o in range(*BLOCK) if o not in done]
    print(f"\n=== paired arms === {len(done)} done, {len(todo)} to run",
          flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS,
                                 initializer=_init_worker) as pool:
            futures = {pool.submit(_run_pair, o): o for o in todo}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                legs = record.pop("legs", {})
                _append(path, record)
                for arm, rows in legs.items():
                    _append(RESULT_DIR / "leg_diagnostics.jsonl",
                            {"ordinal": record["ordinal"], "arm": arm,
                             "legs": rows})
                if index % 10 == 0 or index == len(todo):
                    print(f"    {index}/{len(todo)}", flush=True)
    print(f"    complete: {len(_load(path))}/120", flush=True)
