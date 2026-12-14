"""
evaluation/stage15_final_test.py
--------------------------------
Stage 15: the final unseen-city evaluation. Beijing and Chengdu, 30 scenarios
each, five allocator arms on identical scenarios under one frozen planner.

**The allocator is the only treatment difference.** Every arm gets the same map,
task set, fleet, batteries, payloads, deadlines, dynamic environment and seed,
and runs through the same `Simulator` with the same planner flags. Nothing about
the 400 000 cap, the battery semantics, A1, the resource certificate, the Pareto
search, energy-feasibility pruning or the dynamic-obstacle semantics is touched.

**No test-city statistic reaches a model.** M2, M2b and M3 carry the
normalisation buffers fitted on the three TRAINING cities inside their own
checkpoints; nothing here refits anything. M1 keeps its Stage 7 buffers.

The frozen support rule is copied into `FINAL_MANIFEST` verbatim from the
Stage 15 ablation manifest and is applied mechanically by `classify()`. It is
not reinterpreted after the outcomes are seen.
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

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_final_test"
CHECKPOINT_DIR = PROJECT_ROOT / "experiments" / "checkpoints"

#: Fresh and disjoint from every registered block in the project.
BLOCKS = {"beijing": (57_000, 57_030), "chengdu": (57_100, 57_130)}
SCENARIOS_PER_CITY = 30

TRAINING_FREEZE = "0259aea"
HYPERPARAMETER_FREEZE = "653371f"
DATASET_FREEZE = "610b4e7"
FEATURE_FREEZE = "e34469b"
NORMALISATION_SHA = ("001abf61464456a3797436e1ea3001129080402e2d27fa2bb5a"
                     "a1eb1747beb99")

#: The five arms. M2/M2b/M3 are the PREREGISTERED nearest-median seeds, never
#: the best-scoring ones.
ARMS: dict[str, dict[str, Any]] = {
    "M0": {"id": "GREEDY_NEAREST", "kind": "rule", "strategy": "greedy_nearest",
           "checkpoint": None, "tokens": None, "geometry": False},
    "M1": {"id": "ORIGINAL_STAGE7_TRANSFORMER", "kind": "stage7",
           "checkpoint": "stage74a_lambda025_seed17_allocator_best.pt",
           "tokens": "absolute", "geometry": False},
    "M2": {"id": "REAL_TRAINED_ORIGINAL_REPRESENTATION", "kind": "stage15",
           "checkpoint": "stage15_M2_seed43_best.pt", "seed": 43,
           "tokens": "absolute", "geometry": False},
    "M2b": {"id": "REAL_TRAINED_CITY_INVARIANT_REPRESENTATION",
            "kind": "stage15", "checkpoint": "stage15_M2b_seed43_best.pt",
            "seed": 43, "tokens": "agl", "geometry": False},
    "M3": {"id": "GEOMETRY_AWARE_TRANSFORMER", "kind": "stage15",
           "checkpoint": "stage15_M3_seed17_best.pt", "seed": 17,
           "tokens": "agl", "geometry": True},
}

PRIMARY_METRICS = {
    "workload_imbalance": {"direction": "lower"},
    "average_delivery_time_s": {"direction": "lower"},
}
SECONDARY_METRICS = (
    "task_completion_rate_assigned", "deadline_violations",
    "total_energy_wh", "energy_per_task_wh", "energy_per_assigned_task_wh",
    "attempt_success_rate", "allocator_runtime_ms",
)

__all__ = ["ARMS", "BLOCKS", "FINAL_MANIFEST", "manifest_sha256",
           "scenario_ordinals", "run_scenario", "classify"]


def scenario_ordinals() -> list[tuple[int, str, int]]:
    """`(ordinal, city, subarea)` -- fixed by position, never re-drawn."""
    from evaluation.stage14_real_city_allocator import SUBAREA_OFFSETS_M

    n_sub = len(SUBAREA_OFFSETS_M)
    out: list[tuple[int, str, int]] = []
    for city, (lo, hi) in BLOCKS.items():
        for k, ordinal in enumerate(range(lo, min(hi, lo + SCENARIOS_PER_CITY))):
            out.append((ordinal, city, k % n_sub))
    return out


def checkpoint_hashes() -> dict[str, str | None]:
    from evaluation.stage15_training import sha256_file

    out: dict[str, str | None] = {}
    for arm, spec in ARMS.items():
        if spec["checkpoint"] is None:
            out[arm] = None
            continue
        path = CHECKPOINT_DIR / spec["checkpoint"]
        out[arm] = sha256_file(path) if path.exists() else "MISSING"
    return out


FINAL_MANIFEST: dict[str, Any] = {
    "stage": "15 final unseen-city evaluation",
    "frozen_before": "any allocator outcome on Beijing or Chengdu",
    "freezes": {
        "training": TRAINING_FREEZE,
        "hyperparameters": HYPERPARAMETER_FREEZE,
        "dataset": DATASET_FREEZE,
        "features": FEATURE_FREEZE,
    },
    "normalisation_sha": NORMALISATION_SHA,
    "normalisation_rule": ("the buffers fitted on the three TRAINING cities, "
                           "carried inside each checkpoint. NOTHING is refitted "
                           "on Beijing or Chengdu."),
    "arms": ARMS,
    "blocks": {c: list(b) for c, b in BLOCKS.items()},
    "scenarios_per_city": SCENARIOS_PER_CITY,
    "total_scenarios": SCENARIOS_PER_CITY * len(BLOCKS),
    "pairing": ("all five arms receive the identical map, task set, fleet, "
                "batteries, payloads, deadlines, dynamic environment and seed; "
                "the allocator is the only treatment difference"),
    "planner": {
        "unchanged": ["400 000 expansion cap", "battery semantics", "A1 anchor",
                      "resource certificate", "Pareto resource search",
                      "energy-feasibility pruning",
                      "dynamic-obstacle semantics"],
        "flags": "resource_dominance, use_a1_anchor, full_leg_battery all on",
        "commit": "be3aacb, the Stage 14 experiment-specific common planner",
    },
    "primary_metrics": PRIMARY_METRICS,
    "primary_comparison": "M3_vs_M2b",
    "secondary_metrics": list(SECONDARY_METRICS),
    "barred_metrics": {
        "delivery_rate": "Stage 11-M: divides by missions ATTEMPTED",
        "lateness_s": "not emitted by evaluation/metrics.py; NOT recomputed",
    },
    "vocabulary": {
        "distinct": ["budget_exhausted", "no_path", "resource_infeasible",
                     "invalid_path"],
        "never": "budget_exhausted -> infeasible",
        "decision_b": ("scenarios containing operationally unreachable pairs "
                       "are KEPT; no scenario is dropped on any arm's outcome"),
    },
    "statistics": {
        "test": "Wilcoxon signed-rank on paired scenarios, two-sided",
        "alpha": 0.05,
        "effect": "Cliff's delta",
        "materiality": 0.147,
        "report": ["beijing separately", "chengdu separately", "pooled 60"],
        "implementation": "evaluation/stage14_statistics.py, unchanged",
    },
    "support_rule": {
        "GEOMETRY_AWARE_SUPPORTED": {
            "A": ("M3 improves BOTH pooled primary metrics relative to M2b in "
                  "the intended direction"),
            "B": ("the paired pooled comparison satisfies Wilcoxon p < 0.05 AND "
                  "|Cliff's delta| >= 0.147"),
            "C": ("neither Beijing nor Chengdu shows a statistically supported "
                  "reversal on either primary metric"),
            "D": "no new correctness failure is introduced",
        },
        "GEOMETRY_AWARE_PARTIAL_TRANSFER": "if effects are mixed by city",
        "GEOMETRY_AWARE_NOT_SUPPORTED": "otherwise",
        "frozen_at": "cf4d815, the pre-training freeze; NOT reinterpreted here",
    },
    "decomposition": {
        "M1_to_M2": "domain-training effect",
        "M2_to_M2b": "coordinate-representation effect",
        "M2b_to_M3": "geometry-aware incremental effect",
        "never": ("attributing the M1 -> M2 recovery to geometry awareness"),
    },
    "guangzhou_accepted_as_is": {"M2": 741.98, "M2b": 740.03, "M3": 739.92,
                                 "note": "M3 vs M2b essentially null; NOT used "
                                         "to redesign M3"},
}


def manifest_sha256() -> str:
    payload = dict(FINAL_MANIFEST, checkpoint_sha256=checkpoint_hashes())
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# the five allocators
# --------------------------------------------------------------------------- #
_WORKER: dict[str, Any] = {}


def _stage15_model(arm: str):
    """Load a Stage 15 checkpoint into its own family, once per worker.

    The normalisation buffers travel inside the checkpoint, so the model that
    scores Beijing is standardised exactly as it was trained -- on the three
    training cities and nothing else.
    """
    import torch
    import yaml

    from evaluation.stage15_training import build_model
    from task_planning.transformer_allocator import AllocatorConfig

    key = "model_" + arm
    if key in _WORKER:
        return _WORKER[key]
    spec = ARMS[arm]
    cfg = _WORKER.get("cfg")
    if cfg is None:
        cfg = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "default.yaml").read_text(
                encoding="utf-8"))
        _WORKER["cfg"] = cfg
    config = AllocatorConfig.from_config(cfg)
    family = arm if spec["kind"] == "stage15" else "M2"
    model = build_model(family, config, "cpu")
    saved = torch.load(CHECKPOINT_DIR / spec["checkpoint"], map_location="cpu",
                       weights_only=False)
    state = saved.get("model") or saved.get("model_state_dict")
    report = model.load_state_dict(state, strict=False)
    missing = [k for k in report.missing_keys
               if not (spec["kind"] == "stage7" and k.startswith("geometry"))]
    if missing or report.unexpected_keys:
        raise RuntimeError(
            f"{arm} checkpoint does not match its family: missing={missing} "
            f"unexpected={list(report.unexpected_keys)}")
    model.eval()
    _WORKER[key] = model
    return model


def _tokens_for(arm: str, fleet, tasks, voxel_map):
    """Raw tokens, with the frozen AGL repair applied for M2b and M3 only."""
    from task_planning.coordinate_repair import (repair_task_tokens,
                                                 repair_uav_tokens)

    uav = fleet.to_tokens().astype(np.float64)
    task = tasks.to_tokens().astype(np.float64)
    if ARMS[arm]["tokens"] == "agl":
        uav = repair_uav_tokens(uav, voxel_map)
        task = repair_task_tokens(task, voxel_map)
    return uav.astype(np.float32), task.astype(np.float32)


def _phi_for(run, result, fleet, tasks):
    """The frozen 13-D pairwise geometry vector, ordered to match the tokens."""
    from evaluation.stage15_proxy_audit import _context
    from task_planning.geometry_features import batch_features_v3

    planner, ctx = _context(run, result, fleet, tasks)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    return batch_features_v3(ctx, uavs, list(tasks)).astype(np.float32)


def _network_allocation(arm: str, run, result, fleet, tasks):
    """One forward pass and the frozen decoder. Returns (matrix, order, ms)."""
    import torch

    from task_planning.dataset_generator import environment_summary
    from task_planning.transformer_allocator import (DecodeConfig,
                                                     decode_load_aware,
                                                     ranks_from_scores)

    model = _stage15_model(arm)
    cfg = _WORKER["cfg"]
    airspace = run["environment"]["airspace"]
    uav_tokens, task_tokens = _tokens_for(arm, fleet, tasks, result.voxel_map)
    env = environment_summary(result.scenario, float(airspace["min_agl"]),
                              float(airspace["max_altitude"])).astype(np.float32)
    n_uav, n_task = uav_tokens.shape[0], task_tokens.shape[0]

    batch = {
        "uav_tokens": torch.from_numpy(uav_tokens[None]),
        "task_tokens": torch.from_numpy(task_tokens[None]),
        "env": torch.from_numpy(env[None]),
        "uav_mask": torch.ones(1, n_uav, dtype=torch.bool),
        "task_mask": torch.ones(1, n_task, dtype=torch.bool),
    }
    if ARMS[arm]["geometry"]:
        batch["phi"] = torch.from_numpy(_phi_for(run, result, fleet, tasks)[None])

    started = time.perf_counter()
    with torch.no_grad():
        output = model(batch)
    decode = DecodeConfig.from_config(cfg)
    logits = output.pointer_logits.detach().cpu().numpy()[0]
    scores = output.order_scores.detach().cpu().numpy()[0]
    assignment = decode_load_aware(logits, batch["uav_mask"].numpy()[0],
                                   batch["task_mask"].numpy()[0],
                                   n_uav, n_task, decode)
    order = ranks_from_scores(assignment, scores, n_uav, n_task)
    return assignment, order, (time.perf_counter() - started) * 1000.0


def run_scenario(ordinal: int, city: str, subarea: int, cached=None):
    """All five arms on one scenario, one planner, one environment."""
    from evaluation.metrics import episode_metrics
    from evaluation.stage11c1r_system import (_allocation_from_matrix,
                                              _rule_allocation)
    from evaluation.stage14_real_city_allocator import (_leg_outcomes,
                                                        _provenance, _scenario)
    from execution import Simulator
    from uav import EnergyModel

    run0, result0, fleet0, tasks0, spec0, small0 = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    record: dict[str, Any] = {
        "ordinal": int(ordinal), "city": city, "subarea": int(subarea),
        "provenance": _provenance(result0, spec0, small0, city, subarea),
        "n_uav": int(fleet0.fleet_size), "n_task": int(len(tasks0)),
        "arms": {},
    }

    for arm in ARMS:
        # A fresh fleet and task manager per arm -- the simulator mutates them.
        run, result, fleet, tasks, _s, _m = _scenario(
            ordinal, city, subarea, 0, cached=cached)
        if ARMS[arm]["kind"] == "rule":
            allocation, alloc_ms = _rule_allocation(
                run, result.scenario, fleet, tasks, ARMS[arm]["strategy"])
        else:
            matrix, order, alloc_ms = _network_allocation(
                arm, run, result, fleet, tasks)
            allocation = _allocation_from_matrix(matrix, order, fleet, tasks,
                                                 arm)

        simulator = Simulator.from_config(run, result.scenario,
                                          EnergyModel.from_config(run))
        # The planner is identical on every arm; assert rather than assume.
        assert simulator.manager.planner.resource_dominance
        assert simulator.manager.planner.use_a1_anchor
        assert simulator.manager.planner.full_leg_battery
        legs: list[dict[str, Any]] = []
        simulator.manager.planner.leg_diagnostics = legs
        started = time.perf_counter()
        episode = simulator.run(fleet, tasks, allocation)
        total_ms = (time.perf_counter() - started) * 1000.0
        metrics = episode_metrics(episode.missions, fleet,
                                  {int(t.task_id): t for t in tasks})

        assigned = int(allocation.assigned_count)
        delivered = int(metrics.get("tasks_delivered", 0) or 0)
        attempted = len(episode.missions)
        energy = float(metrics.get("total_energy_wh", 0.0) or 0.0)
        entry = {k: (float(v) if isinstance(v, (int, float)) else v)
                 for k, v in metrics.items()}
        entry.update({
            "assigned": assigned, "attempted": attempted,
            "delivered": delivered, "failed": attempted - delivered,
            "unassigned": int(len(allocation.unassigned)),
            "task_completion_rate_assigned": (delivered / assigned
                                              if assigned else 0.0),
            "attempt_success_rate": (delivered / attempted
                                     if attempted else 0.0),
            "energy_per_assigned_task_wh": (energy / assigned
                                            if assigned else 0.0),
            "allocator_runtime_ms": alloc_ms,
            "planner_runtime_ms_total": float(
                metrics.get("planning_ms_total", 0.0) or 0.0),
            "total_runtime_ms": total_ms,
            "planner_outcomes": _leg_outcomes(legs),
        })
        record["arms"][arm] = entry
    return record


def _group(args) -> list[dict[str, Any]]:
    from evaluation.stage14_real_city_allocator import _build_city

    city, subarea, ordinals = args
    try:
        cached = _build_city(city, subarea)
    except Exception as error:
        return [{"ordinal": o, "city": city, "subarea": subarea,
                 "error": f"{type(error).__name__}: {error}"} for o in ordinals]
    out = []
    for ordinal in ordinals:
        try:
            out.append(run_scenario(ordinal, city, subarea, cached))
        except Exception as error:
            out.append({"ordinal": ordinal, "city": city, "subarea": subarea,
                        "error": f"{type(error).__name__}: {error}"})
    return out


def run_final(workers: int = 6) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, int], list[int]] = {}
    for ordinal, city, subarea in scenario_ordinals():
        groups.setdefault((city, subarea), []).append(ordinal)
    work = [(city, sub, ords) for (city, sub), ords in sorted(groups.items())]

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    path = RESULT_DIR / "final_records.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_group, item): item[:2] for item in work}
            done = 0
            for future in as_completed(futures):
                for row in future.result():
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                os.fsync(handle.fileno())
                done += 1
                print("  group %s done (%d/%d), records %d"
                      % (futures[future], done, len(work), len(rows)),
                      flush=True)
    return {"records": len(rows), "wall_seconds": time.perf_counter() - started,
            "errors": [r for r in rows if "error" in r], "path": str(path)}


# --------------------------------------------------------------------------- #
# statistics and the frozen support rule
# --------------------------------------------------------------------------- #
ALPHA = 0.05
MATERIALITY = 0.147


def paired(records: list[dict[str, Any]], metric: str, a: str,
           b: str) -> dict[str, Any]:
    """Paired comparison of arm `a` against arm `b` on one metric.

    Sign convention follows Cliff's delta: POSITIVE means `a` is LARGER. For a
    lower-is-better metric, an improvement by `a` is therefore a NEGATIVE delta.
    """
    from evaluation.stage14_statistics import cliffs_delta, wilcoxon_signed_rank

    xs, ys = [], []
    for record in records:
        arms = record.get("arms")
        if not arms or a not in arms or b not in arms:
            continue
        x, y = arms[a].get(metric), arms[b].get(metric)
        if x is None or y is None:
            continue
        xs.append(float(x))
        ys.append(float(y))
    if not xs:
        return {"metric": metric, "a": a, "b": b, "n": 0,
                "available": False,
                "why": f"{metric!r} is not emitted by episode_metrics()"}

    wins = sum(1 for x, y in zip(xs, ys) if x < y)      # a smaller than b
    losses = sum(1 for x, y in zip(xs, ys) if x > y)
    ties = len(xs) - wins - losses
    lower_is_better = not PRIMARY_METRICS.get(metric, {}).get(
        "direction", "lower") == "higher"
    test = wilcoxon_signed_rank(xs, ys)
    delta = cliffs_delta(xs, ys)
    improves = ((float(np.mean(xs)) < float(np.mean(ys))) if lower_is_better
                else (float(np.mean(xs)) > float(np.mean(ys))))
    p = test.get("p_value")
    return {
        "metric": metric, "a": a, "b": b, "n": len(xs), "available": True,
        "lower_is_better": lower_is_better,
        "mean_a": float(np.mean(xs)), "mean_b": float(np.mean(ys)),
        "median_a": float(np.median(xs)), "median_b": float(np.median(ys)),
        "sd_a": float(np.std(xs)), "sd_b": float(np.std(ys)),
        "mean_delta": float(np.mean(xs) - np.mean(ys)),
        "median_paired_delta": float(np.median(np.array(xs) - np.array(ys))),
        "a_better": wins if lower_is_better else losses,
        "ties": ties,
        "a_worse": losses if lower_is_better else wins,
        "cliffs_delta": delta,
        "wilcoxon": test,
        "improves_in_intended_direction": bool(improves),
        "significant": bool(p is not None and p < ALPHA),
        "material": bool(abs(delta) >= MATERIALITY),
        "supported": bool(improves and p is not None and p < ALPHA
                          and abs(delta) >= MATERIALITY),
        "reversal_supported": bool((not improves) and p is not None
                                   and p < ALPHA
                                   and abs(delta) >= MATERIALITY),
    }


def classify(pooled: dict[str, Any], per_city: dict[str, dict[str, Any]],
             correctness_ok: bool) -> dict[str, Any]:
    """The frozen rule, applied mechanically. Nothing is reinterpreted here."""
    metrics = list(PRIMARY_METRICS)
    a_improves = all(pooled[m]["improves_in_intended_direction"]
                     for m in metrics)
    b_stats = all(pooled[m]["significant"] and pooled[m]["material"]
                  for m in metrics)
    reversals = [(city, m) for city, block in per_city.items()
                 for m in metrics if block[m]["reversal_supported"]]
    c_no_reversal = not reversals

    if a_improves and b_stats and c_no_reversal and correctness_ok:
        verdict = "GEOMETRY_AWARE_SUPPORTED"
    else:
        # "mixed by city" means one city supports the effect and the other
        # reverses it -- not merely that the pooled test failed to reach
        # significance, which is a null and not a mixture.
        supporting = {city for city, block in per_city.items()
                      for m in metrics if block[m]["supported"]}
        reversing = {city for city, _m in reversals}
        verdict = ("GEOMETRY_AWARE_PARTIAL_TRANSFER"
                   if supporting and reversing
                   else "GEOMETRY_AWARE_NOT_SUPPORTED")

    return {
        "verdict": verdict,
        "comparison": "M3 vs M2b",
        "A_both_pooled_primary_improve": a_improves,
        "B_pooled_significant_and_material": b_stats,
        "C_no_supported_reversal_in_either_city": c_no_reversal,
        "D_no_new_correctness_failure": bool(correctness_ok),
        "supported_reversals": reversals,
        "alpha": ALPHA, "materiality": MATERIALITY,
        "rule_frozen_at": "cf4d815",
        "note": ("Guangzhou informed nothing here; the rule was fixed before "
                 "any training run existed and is not reinterpreted."),
    }
