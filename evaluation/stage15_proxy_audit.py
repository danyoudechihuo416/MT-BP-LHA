"""
evaluation/stage15_proxy_audit.py
---------------------------------
Stage 15 section 9: does the cheap geometry proxy agree with the frozen planner?

Training cities ONLY. Guangzhou is validation-only and Beijing/Chengdu are
sealed; no outcome from any of the three is read here.

The acceptance criteria below are frozen in this file BEFORE any aggregate
result is computed. They are ordinal and conservative, and every numeric
threshold is written down in advance so none can be chosen after seeing the
numbers.

If the proxy fails, the stage STOPS before training rather than training on
labels known to contradict real planner costs.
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
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_proxy_audit"

TRAINING_CITIES = ("shenzhen", "chongqing", "shanghai")
EXTENT_M = 600.0
BLOCK = (52_000, 52_090)          # fresh, disjoint from every registered block
SCENARIOS_PER_CITY = 30
UAVS_SAMPLED = 2
TASKS_SAMPLED = 6                 # -> 12 pairs/scenario, 360/city, 1080 total

RESERVE_WH = 104.0
OPERATIONAL_CAP = 400_000

#: ---- FROZEN ACCEPTANCE CRITERIA -- written before any aggregate result ---- #
CRITERIA: dict[str, Any] = {
    "frozen_before_results": True,
    "PROXY_SUPPORTED": {
        "energy_spearman_min_all_cities": 0.50,
        "time_spearman_min_all_cities": 0.50,
        "task_order_consistency_min_all_cities": 0.65,
        "no_material_reversal": "no city with energy or time Spearman < 0",
    },
    "PROXY_PARTIALLY_SUPPORTED": {
        "rule": ("direction correct everywhere -- every city has energy and "
                 "time Spearman > 0 and order consistency > 0.50 -- but at "
                 "least one city/proxy falls below the SUPPORTED bar"),
    },
    "PROXY_NOT_SUPPORTED": {
        "rule": ("energy or time Spearman <= 0 in two or more cities, OR task "
                 "order consistency <= 0.50 (chance) in two or more cities"),
    },
    "chance_level_order_consistency": 0.50,
    "rationale": ("ordinal and conservative. The proxy is a RANKING device for "
                  "allocation, so rank agreement is the quantity that matters; "
                  "absolute error is not tested and is not claimed."),
}

__all__ = ["MANIFEST", "CRITERIA", "manifest_sha256", "classify", "run_audit"]

MANIFEST: dict[str, Any] = {
    "stage": "15 section 9: geometry proxy validation",
    "purpose": ("decide whether the cheap 14-feature proxy is aligned enough "
                "with the frozen planner to support geometry-aware labels and "
                "features -- BEFORE any training"),
    "feature_schema_sha": "330b155dd5b2115f",
    "training_cities_only": list(TRAINING_CITIES),
    "not_inspected": ["guangzhou", "beijing", "chengdu"],
    "split": list(BLOCK),
    "split_status": ("FRESH -- disjoint from Stage 7 dataset, Stage 11, 12, 13 "
                     "and 14 blocks"),
    "extent_m": EXTENT_M,
    "scenarios_per_city": SCENARIOS_PER_CITY,
    "pairs_per_scenario": UAVS_SAMPLED * TASKS_SAMPLED,
    "planner": ("frozen common planner at be3aacb; cap 400 000 unraised; no "
                "full system episodes are run -- single legs only"),
    "vocabulary": {
        "outcomes_kept_distinct": ["solved", "budget_exhausted", "no_path"],
        "never": "budget_exhausted -> infeasible",
        "incomplete_pairs": ("excluded from continuous rank correlations, "
                             "RETAINED in the feasibility audit"),
    },
    "criteria": CRITERIA,
    "online_exclusions": ["A1", "E_rev"],
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    try:
        from scipy.stats import spearmanr

        rho = float(spearmanr(a, b).statistic)
        return None if np.isnan(rho) else rho
    except Exception:
        return None


def _kendall(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    try:
        from scipy.stats import kendalltau

        tau = float(kendalltau(a, b).statistic)
        return None if np.isnan(tau) else tau
    except Exception:
        return None


def order_consistency(groups: list[tuple[list[float], list[float]]]) -> dict:
    """Fraction of within-UAV task PAIRS the proxy orders as the planner does.

    This is the quantity that actually matters for allocation: not whether the
    proxy's magnitude is right, but whether it prefers the same task.
    """
    concordant = discordant = 0
    for proxy, truth in groups:
        n = len(proxy)
        for i in range(n):
            for j in range(i + 1, n):
                dp, dt = proxy[i] - proxy[j], truth[i] - truth[j]
                if dp == 0.0 or dt == 0.0:
                    continue
                if (dp > 0) == (dt > 0):
                    concordant += 1
                else:
                    discordant += 1
    total = concordant + discordant
    return {"concordant": concordant, "discordant": discordant,
            "comparable_pairs": total,
            "consistency": (concordant / total) if total else None}


def classify(per_city: dict[str, Any]) -> dict[str, Any]:
    """Apply the frozen criteria. No threshold is chosen here."""
    sup = CRITERIA["PROXY_SUPPORTED"]
    energy = {c: v["energy"]["spearman"] for c, v in per_city.items()}
    timing = {c: v["time"]["spearman"] for c, v in per_city.items()}
    order = {c: v["order_consistency"]["consistency"] for c, v in per_city.items()}

    def _ok(d, floor):
        return all(v is not None and v >= floor for v in d.values())

    def _positive(d):
        return all(v is not None and v > 0 for v in d.values())

    reversals = [c for c in per_city
                 if (energy[c] is not None and energy[c] < 0)
                 or (timing[c] is not None and timing[c] < 0)]
    weak_order = [c for c, v in order.items()
                  if v is not None and v <= CRITERIA["chance_level_order_consistency"]]
    non_positive = [c for c in per_city
                    if (energy[c] is not None and energy[c] <= 0)
                    or (timing[c] is not None and timing[c] <= 0)]

    if len(non_positive) >= 2 or len(weak_order) >= 2:
        verdict = "PROXY_NOT_SUPPORTED"
    elif (_ok(energy, sup["energy_spearman_min_all_cities"])
          and _ok(timing, sup["time_spearman_min_all_cities"])
          and _ok(order, sup["task_order_consistency_min_all_cities"])
          and not reversals):
        verdict = "PROXY_SUPPORTED"
    elif (_positive(energy) and _positive(timing)
          and all(v is not None and v > 0.50 for v in order.values())):
        verdict = "PROXY_PARTIALLY_SUPPORTED"
    else:
        verdict = "PROXY_NOT_SUPPORTED"

    return {"verdict": verdict, "energy_spearman": energy,
            "time_spearman": timing, "order_consistency": order,
            "cities_with_reversal": reversals,
            "cities_at_or_below_chance_order": weak_order,
            "criteria": CRITERIA}


# --------------------------------------------------------------------------- #
# the audit run
# --------------------------------------------------------------------------- #
def _context(run, result, fleet, tasks):
    from task_planning.geometry_features import GeometryContext
    from planner.path_planner import PathPlanner

    pp = PathPlanner.from_config(run, result.voxel_map,
                                 obstacles=result.scenario.obstacles)
    pp.search.prepare_dynamic(0.0, "swept_mask")
    uav_cfg = run["uav"]
    deadlines = [float(min(t.deadline, 1e9)) for t in tasks] or [1.0]
    ctx = GeometryContext(
        voxel_map=result.voxel_map, checker=pp.search.constraints,
        energy_model=pp.energy_model,
        min_agl=float(run["environment"]["airspace"]["min_agl"]),
        max_altitude=float(run["environment"]["airspace"]["max_altitude"]),
        battery_capacity_wh=float(uav_cfg["battery"]["capacity_wh"]),
        reserve_wh=RESERVE_WH,
        cruise_speed=float(uav_cfg["kinematics"]["cruise_speed"]),
        deadline_horizon_s=float(max(deadlines)),
        payload_capacity_kg=float(uav_cfg["payload"]["capacity"]),
        wind_reference_speed=float(
            run["environment"]["wind"].get("reference_speed", 20.0)),
        # v3 only, and purely additive: no v1 or v2 feature reads either, so
        # the section-9 audit reproduces bit-for-bit. The primitive SET is
        # mass-independent -- only distance, duration and energy vary with mass,
        # and the dynamic features use none of the three -- so the empty-mass
        # model is the canonical one to hand over.
        search=pp.search,
        transition=pp.search.transition_model(
            float(uav_cfg["airframe"]["empty_mass"]), False),
        t0=0.0)
    return pp, ctx


def _audit_scenario(ordinal: int, city: str, subarea: int, cached) -> list[dict]:
    """Sampled UAV-task pairs: proxy features and frozen-planner ground truth."""
    from evaluation.stage14_real_city_allocator import _scenario
    from task_planning.geometry_features import FEATURE_NAMES, pair_features
    from uav.uav_state import MissionState

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    pp, ctx = _context(run, result, fleet, tasks)

    uavs = [fleet.uavs[uid] for uid in fleet.ids][:UAVS_SAMPLED]
    chosen = sorted(tasks, key=lambda t: int(t.task_id))[:TASKS_SAMPLED]

    rows: list[dict] = []
    for uav in uavs:
        for task in chosen:
            phi = pair_features(ctx, uav, task)
            mass = float(uav.empty_mass) + float(task.payload_weight)
            started = time.perf_counter()
            leg = pp.plan_leg(
                uav.position, task.location, mass=mass, carrying=True,
                mission_state=MissionState.DELIVERY,
                payload_weight=float(task.payload_weight),
                start_energy_wh=float(uav.remaining_energy),
                reserve_energy_wh=RESERVE_WH, dynamic_mode="swept_mask")
            reason = str(leg.failure_reason)
            outcome = ("solved" if leg.success
                       else "budget_exhausted" if "budget exhausted" in reason
                       else "no_path")
            rows.append({
                "ordinal": ordinal, "city": city, "subarea": subarea,
                "uav_id": int(uav.uav_id), "task_id": int(task.task_id),
                "outcome": outcome,
                "planner_energy_wh": (float(leg.energy_wh) if leg.success
                                      else None),
                "planner_time_s": (float(leg.duration_s) if leg.success
                                   else None),
                "planner_cost_J": (float(leg.result.cost)
                                   if leg.success and leg.result else None),
                "planner_wall_s": time.perf_counter() - started,
                "proxy": {n: float(v) for n, v in zip(FEATURE_NAMES, phi)},
            })
    return rows


def _group(args) -> list[dict]:
    from evaluation.stage14_real_city_allocator import _build_city

    city, subarea, ordinals = args
    try:
        cached = _build_city(city, subarea)
    except Exception as error:
        return [{"city": city, "subarea": subarea, "ordinal": o,
                 "error": f"{type(error).__name__}: {error}"} for o in ordinals]
    out: list[dict] = []
    for ordinal in ordinals:
        try:
            out.extend(_audit_scenario(ordinal, city, subarea, cached))
        except Exception as error:
            out.append({"city": city, "subarea": subarea, "ordinal": ordinal,
                        "error": f"{type(error).__name__}: {error}"})
    return out


def run_audit(workers: int = 6) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from evaluation.stage14_real_city_allocator import SUBAREA_OFFSETS_M

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "pairs.jsonl"
    n_sub = len(SUBAREA_OFFSETS_M)
    work: list[tuple[str, int, list[int]]] = []
    ordinal = BLOCK[0]
    for city in TRAINING_CITIES:
        per_sub: dict[int, list[int]] = {}
        for k in range(SCENARIOS_PER_CITY):
            per_sub.setdefault(k % n_sub, []).append(ordinal)
            ordinal += 1
        work.extend((city, sub, ords) for sub, ords in sorted(per_sub.items()))

    rows: list[dict] = []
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
                print(f"  group {futures[future]} done ({done}/{len(work)})",
                      flush=True)
    return {"rows": rows, "path": str(path)}
