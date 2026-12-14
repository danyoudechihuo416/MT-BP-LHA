"""
evaluation/stage15_v3_audit.py
------------------------------
Stage 15 feature-schema v3: the observability re-audit (sections 6 and 9), the
non-degeneracy sweep, and the cheapness audit (section 7).

The decisive test is the **causal intervention**, exactly as in the amendment
that stopped generation: rebuild a scenario with and without its dynamic
obstacles, holding all static geometry and both endpoints fixed, and see whether
the representation moves. An AUC over blocked-vs-unblocked pairs is **not**
used, because depot identity confounds it -- in these scenarios the blocked
pairs are precisely the UAVs at the sealed depot.

Training cities only. Guangzhou, Beijing and Chengdu are untouched.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_v3"

TRAINING_CITIES = ("shenzhen", "chongqing", "shanghai")
#: Fresh, disjoint from every registered block, used only for the
#: non-degeneracy sweep. No labels are produced and no corpus is written.
DEVELOPMENT_BLOCK = (56_000, 56_018)

__all__ = ["v3_context", "intervention", "non_degeneracy", "cost_probe",
           "classify"]


def v3_context(run: Any, result: Any, fleet: Any, tasks: Any,
               obstacles: Any) -> tuple[Any, Any]:
    """A planner and a v3 GeometryContext over a chosen obstacle field.

    `obstacles` is a parameter precisely so the intervention can pass `[]`
    while every other input stays identical.
    """
    from planner.path_planner import PathPlanner
    from task_planning.geometry_features import GeometryContext

    planner = PathPlanner.from_config(run, result.voxel_map, obstacles=obstacles)
    planner.search.prepare_dynamic(0.0, "swept_mask")
    uav_cfg = run["uav"]
    deadlines = [float(min(t.deadline, 1e9)) for t in tasks] or [1.0]
    airspace = run["environment"]["airspace"]
    ctx = GeometryContext(
        voxel_map=result.voxel_map, checker=planner.search.constraints,
        energy_model=planner.energy_model,
        min_agl=float(airspace["min_agl"]),
        max_altitude=float(airspace["max_altitude"]),
        battery_capacity_wh=float(uav_cfg["battery"]["capacity_wh"]),
        reserve_wh=104.0,
        cruise_speed=float(uav_cfg["kinematics"]["cruise_speed"]),
        deadline_horizon_s=float(max(deadlines)),
        payload_capacity_kg=float(uav_cfg["payload"]["capacity"]),
        wind_reference_speed=float(
            run["environment"]["wind"].get("reference_speed", 20.0)),
        search=planner.search,
        transition=planner.search.transition_model(
            float(uav_cfg["airframe"]["empty_mass"]), False),
        t0=0.0)
    return planner, ctx


def _masked_count(planner: Any) -> int:
    blocked = planner.search.constraints.dynamic_bytes
    return 0 if blocked is None else sum(1 for b in blocked if b)


def intervention(ordinal: int, city: str, subarea: int,
                 cached: Any) -> dict[str, Any]:
    """The decisive test, on one scenario."""
    from evaluation.stage14_real_city_allocator import _scenario
    from task_planning.geometry_features import (DYNAMIC_FEATURE_NAMES_V3,
                                                 FEATURE_DIM_V2,
                                                 FEATURE_NAMES_V3,
                                                 batch_features_v3)

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))

    with_planner, with_ctx = v3_context(run, result, fleet, ordered,
                                        result.scenario.obstacles)
    without_planner, without_ctx = v3_context(run, result, fleet, ordered, [])
    phi_with = batch_features_v3(with_ctx, uavs, ordered)
    phi_without = batch_features_v3(without_ctx, uavs, ordered)

    deltas = {name: float(np.max(np.abs(phi_with[:, :, i]
                                        - phi_without[:, :, i])))
              for i, name in enumerate(FEATURE_NAMES_V3)}
    static_unchanged = all(deltas[n] == 0.0
                           for n in FEATURE_NAMES_V3[:FEATURE_DIM_V2])
    dynamic_moved = [n for n in DYNAMIC_FEATURE_NAMES_V3 if deltas[n] > 0.0]

    # the sealed-depot condition, as the new representation reports it
    egress = phi_with[:, :, FEATURE_NAMES_V3.index("dynamic_egress_block_fraction")]
    sealed_uavs = sorted({int(uavs[i].uav_id)
                          for i in range(len(uavs))
                          if float(np.min(egress[:, i])) >= 1.0 - 1e-12})
    return {
        "ordinal": ordinal, "city": city, "subarea": subarea,
        "swept_masked_with": _masked_count(with_planner),
        "swept_masked_without": _masked_count(without_planner),
        "intervention_changes_the_planner_view":
            _masked_count(with_planner) != _masked_count(without_planner),
        "static_features_unchanged": bool(static_unchanged),
        "dynamic_features_that_moved": dynamic_moved,
        "max_abs_delta": deltas,
        "uavs_reported_fully_sealed": sealed_uavs,
        "egress_fraction_by_uav": {
            int(uavs[i].uav_id): float(np.min(egress[:, i]))
            for i in range(len(uavs))},
    }


def non_degeneracy(ordinal: int, city: str, subarea: int,
                   cached: Any) -> dict[str, Any]:
    """Distribution of the three dynamic features on a fresh scenario."""
    from evaluation.stage14_real_city_allocator import _scenario
    from task_planning.geometry_features import (DYNAMIC_FEATURE_NAMES_V3,
                                                 FEATURE_NAMES_V3,
                                                 batch_features_v3)

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))
    planner, ctx = v3_context(run, result, fleet, ordered,
                              result.scenario.obstacles)
    phi = batch_features_v3(ctx, uavs, ordered)

    out: dict[str, Any] = {"ordinal": ordinal, "city": city,
                           "subarea": subarea,
                           "swept_masked_voxels": _masked_count(planner),
                           "features": {}}
    for name in DYNAMIC_FEATURE_NAMES_V3:
        values = phi[:, :, FEATURE_NAMES_V3.index(name)].ravel()
        out["features"][name] = {
            "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "std": float(values.std()),
            "distinct": int(len(np.unique(np.round(values, 12)))),
            "n": int(values.size),
        }
    return out


def cost_probe(ordinal: int, city: str, subarea: int,
               cached: Any) -> dict[str, Any]:
    """Section 7: what the three dynamic descriptors cost to build."""
    from evaluation.stage14_real_city_allocator import _scenario
    from task_planning.geometry_features import (batch_features_v2,
                                                 batch_features_v3)

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))

    planner, ctx = v3_context(run, result, fleet, ordered,
                              result.scenario.obstacles)
    started = time.perf_counter()
    batch_features_v2(ctx, uavs, ordered)
    v2_seconds = time.perf_counter() - started

    planner, ctx = v3_context(run, result, fleet, ordered,
                              result.scenario.obstacles)
    started = time.perf_counter()
    batch_features_v3(ctx, uavs, ordered)
    v3_seconds = time.perf_counter() - started

    pairs = len(uavs) * len(ordered)
    return {
        "ordinal": ordinal, "city": city, "pairs": pairs,
        "v2_seconds_all_pairs": v2_seconds,
        "v3_seconds_all_pairs": v3_seconds,
        "dynamic_seconds_all_pairs": max(0.0, v3_seconds - v2_seconds),
        "v3_ms_per_pair": 1000.0 * v3_seconds / pairs,
        "dynamic_ms_per_pair": 1000.0 * max(0.0, v3_seconds - v2_seconds) / pairs,
    }


# --------------------------------------------------------------------------- #
def classify(interventions: list[dict[str, Any]],
             degeneracy: list[dict[str, Any]]) -> dict[str, Any]:
    """`OBSERVABILITY_SUPPORTED` requires the causal test AND the sealed case.

    No AUC appears anywhere in this rule.
    """
    from task_planning.geometry_features import DYNAMIC_FEATURE_NAMES_V3

    good = [r for r in interventions if "error" not in r]
    moved = [r for r in good if r["intervention_changes_the_planner_view"]]
    every_case_moves = bool(moved) and all(
        r["dynamic_features_that_moved"] for r in moved)
    statics_held = all(r["static_features_unchanged"] for r in good)
    sealed_exposed = all(r["uavs_reported_fully_sealed"] for r in moved)

    degenerate: list[str] = []
    for name in DYNAMIC_FEATURE_NAMES_V3:
        spread = [d["features"][name] for d in degeneracy
                  if "error" not in d]
        if spread and all(s["std"] == 0.0 for s in spread):
            degenerate.append(name)

    supported = every_case_moves and statics_held and sealed_exposed
    return {
        "verdict": ("OBSERVABILITY_SUPPORTED" if supported
                    else "OBSERVABILITY_NOT_SUPPORTED"),
        "decided_by": "causal intervention; no AUC is used",
        "diagnosed_cases": len(good),
        "cases_where_the_planner_view_moved": len(moved),
        "cases_where_a_dynamic_feature_moved": sum(
            1 for r in moved if r["dynamic_features_that_moved"]),
        "static_features_unchanged_everywhere": statics_held,
        "sealed_depot_exposed_in_every_case": sealed_exposed,
        "mechanically_degenerate_features": degenerate,
        "non_degeneracy_scenarios": len([d for d in degeneracy
                                         if "error" not in d]),
    }
