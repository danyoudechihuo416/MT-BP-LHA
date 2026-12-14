"""
evaluation/stage14_real_city_allocator.py
-----------------------------------------
Stage 14: real-city system-level allocator validation.

One question: does the Stage 11-C1R balance-timeliness-energy trade-off transfer
to real-geospatial urban environments when **both arms share one frozen
planner**?

Protocol: `docs/STAGE14_REAL_CITY_ALLOCATOR_PROTOCOL.md`, registered and
committed before this runs.

This is NOT planner promotion, NOT scale selection, NOT a planner benchmark, and
NOT a rescue of Stage 13-D -- which remains permanently `DO_NOT_PROMOTE` /
`FORMAL_THREE_CITY_EXPERIMENT_BLOCKED_AT_900M` at commit `0de8f1d`.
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

from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage14_real_city"

PLANNER_COMMIT = "be3aacb"
CHECKPOINT = "stage74a_lambda025_seed17_allocator_best.pt"

CITIES = ("shenzhen", "chongqing", "shanghai")
EXTENT_M = 600.0
OPERATIONAL_CAP = 400_000

#: FRESH diagonal subareas, disjoint from Stage 12-C's cardinal offsets.
#: Declared before any import; never reselected.
SUBAREA_OFFSETS_M = ((1500.0, 1500.0), (1500.0, -1500.0),
                     (-1500.0, 1500.0), (-1500.0, -1500.0),
                     (2500.0, 0.0), (0.0, 2500.0))
SEEDS_PER_SUBAREA = 5
PILOT_BLOCK = (50_000, 50_015)
FORMAL_BLOCK = (51_000, 51_090)

FLEET_SIZE = 6
TASK_COUNT = 20
DEPOT_COUNT = 2

__all__ = ["MANIFEST", "METRIC_DEFINITIONS", "manifest_sha256",
           "run_pilot", "run_formal", "scenario_ordinals"]


MANIFEST: dict[str, Any] = {
    "stage": "14: real-city system-level allocator validation",
    "question": ("does the Stage 11-C1R balance-timeliness-energy trade-off "
                 "transfer to real-geospatial urban environments when both "
                 "arms use exactly the same affordable path planner"),
    "is_not": ["planner promotion", "scale selection", "path-planner benchmark",
               "900 m replacement experiment",
               "retrospective rescue of Stage 13-D"],
    "stage13d_status_unchanged": {
        "decision": "DO_NOT_PROMOTE",
        "status": "FORMAL_THREE_CITY_EXPERIMENT_BLOCKED_AT_900M",
        "commit": "0de8f1d",
        "note": ("Stage 14 does not fix, supersede or soften it. The 900 m "
                 "result remains the formal scalability stress test."),
    },
    "extent_m": EXTENT_M,
    "extent_rationale": ("600 m has prior PLANNER-ONLY evidence of "
                         "computational affordability (Stage 12-B). Fixed "
                         "before any allocator outcome was seen."),
    "extent_is_not": ("the largest supported city extent; no 600/750/900 "
                      "comparison is performed and none may be inferred"),
    "cities": list(CITIES),
    "subarea_offsets_m": [list(o) for o in SUBAREA_OFFSETS_M],
    "subareas_are_fresh": ("diagonal offsets, disjoint from Stage 12-C's "
                           "cardinal (0,0)/(0,+-1500)/(+-1500,0); Stage 12-B "
                           "smoke scenarios are NOT reused as formal samples"),
    "environment": {
        "buildings": "OSM footprints via Overpass",
        "terrain": "FABDEM V1.2 bare earth, ~30 m native (never claim 10 m)",
        "heights": "GBA.LoD1 + GBA.ODbLPolygon, satellite-derived estimates",
        "crs": {"shenzhen": "EPSG:32650", "chongqing": "EPSG:32648",
                "shanghai": "EPSG:32651"},
        "wording": ("real-geospatial-data-driven urban environments -- NEVER "
                    "fully reconstructed digital twins"),
    },
    "planner": {
        "commit": PLANNER_COMMIT,
        "components": ["full-leg battery semantics", "A1 admissible relaxation",
                       "resource-activity certificate",
                       "Pareto finite-battery search",
                       "energy-feasibility pruning"],
        "operational_cap": OPERATIONAL_CAP,
        "operational_cap_raised": False,
        "role": "experiment-specific frozen COMMON planner, identical in both arms",
        "must_not_be_called": "stage13 promoted v2",
        "why_not_v1": ("historical v1 would reintroduce the terminal-stub "
                       "semantic mismatch Stage 13-C closed"),
    },
    "arms": {
        "A_transformer": {"checkpoint": CHECKPOINT,
                          "retraining": None, "fine_tuning": None,
                          "adaptation_on_stage14_outcomes": None},
        "B_greedy_nearest": {},
        "only_treatment_difference": "the allocator",
    },
    "design": "paired -- both arms receive the identical scenario",
    "sample": {"scenarios_per_city": len(SUBAREA_OFFSETS_M) * SEEDS_PER_SUBAREA,
               "paired_scenarios": 3 * len(SUBAREA_OFFSETS_M) * SEEDS_PER_SUBAREA,
               "episodes": 6 * len(SUBAREA_OFFSETS_M) * SEEDS_PER_SUBAREA},
    "splits": {"pilot_runtime_only": list(PILOT_BLOCK),
               "formal": list(FORMAL_BLOCK)},
    "pilot_rules": ["own split", "never enters formal statistics",
                    "never compares allocator outcomes",
                    "never changes metrics or hypotheses"],
    "interpretation": {
        "principal_c1r_pattern": ("better balance and timeliness, with possibly "
                                  "higher energy per delivered task"),
        "STRONG_TRANSFER": "the principal pattern holds in all three cities",
        "PARTIAL_TRANSFER": ("only some principal effects transfer, or effects "
                             "are city-dependent"),
        "NO_TRANSFER": "the principal pattern is not reproduced",
        "success_is_not": "the Transformer winning every metric",
        "no_post_hoc_thresholds": True,
    },
    "planner_failure_vocabulary": ["budget_exhausted", "no_path",
                                   "resource_infeasible", "invalid_path"],
    "budget_exhausted_is_not_infeasible": True,
    "no_adaptive_design": ("after formal reading begins: scale, sample count, "
                           "primary metrics, statistical tests, checkpoint, "
                           "planner, battery, deadlines, task distributions and "
                           "the city list are all fixed"),
    "fleet_size": FLEET_SIZE, "task_count": TASK_COUNT,
    "depot_count": DEPOT_COUNT,
    "terminal_placement": {
        "policy": "Stage 12-A TaskPlacementPolicy",
        "resolution": "AStar3D._resolve(point, snap=True) via resolve_terminal",
        "unresolvable": "REJECTED, never nudged",
        "task_selection_rule": (
            "generate a surplus of 2.0x, 1.5x or 1.0x the task count -- the "
            "first factor the map can physically hold at the configured minimum "
            "separation -- then keep the first `task_count` that RESOLVE, in "
            "ascending task_id order. The selection never looks at an outcome."),
        "if_insufficient": "the scenario is REFUSED and recorded as such",
        "depot_rule": ("a fixed fractional lattice walked in a seeded order, "
                       "each candidate validated by the planner's own resolver, "
                       "with a 150 m minimum separation between depots"),
    },
}

METRIC_DEFINITIONS: dict[str, Any] = {
    "primary": {
        "task_completion_rate_assigned": {
            "numerator": "delivered missions",
            "denominator": "ASSIGNED tasks",
            "population": "all assigned tasks",
            "comparable_across_arms": True,
            "note": "THE primary completion metric, and the only cross-allocator one",
        },
        "workload_imbalance": {
            "numerator": "spread of assigned missions per UAV",
            "denominator": "n/a",
            "comparable_across_arms": True,
            "note": "counts ASSIGNED missions, so it is not throughput-conditional",
        },
        "avg_delivery_time_s": {"denominator": "delivered missions",
                                "comparable_across_arms": True},
        "deadline_violations": {"denominator": "count", "comparable_across_arms": True},
        "lateness_s": {"denominator": "delivered missions",
                       "comparable_across_arms": True},
        "energy_per_task_wh": {
            "numerator": "total mission energy over ALL missions, INCLUDING FAILED ONES",
            "denominator": "number of DELIVERED tasks",
            "population": "MIXED -- numerator and denominator cover different sets",
            "comparable_across_arms": "only when both arms deliver nearly everything",
            "note": ("a failed mission is charged to the numerator without "
                     "crediting the denominator. Reported because C1R reported "
                     "it; ALWAYS read beside energy_per_assigned_task_wh"),
        },
        "total_energy_wh": {"numerator": "all missions", "denominator": "n/a",
                            "comparable_across_arms": "confounded with throughput"},
    },
    "shared_denominator_companion": {
        "energy_per_assigned_task_wh": {
            "numerator": "total mission energy over ALL missions",
            "denominator": "ASSIGNED tasks",
            "population": "shared",
            "comparable_across_arms": True,
        },
    },
    "secondary_diagnostic": {
        "attempt_success_rate": {
            "numerator": "delivered", "denominator": "ATTEMPTED missions",
            "comparable_across_arms": False,
            "note": ("NEVER a cross-allocator completion metric -- the "
                     "denominators differ between arms"),
        },
    },
    "planner_outcomes_kept_distinct": ["budget_exhausted", "no_path",
                                       "resource_infeasible", "invalid_path"],
    "never": "budget_exhausted -> infeasible",
}


def manifest_sha256() -> str:
    blob = json.dumps({"manifest": MANIFEST, "metrics": METRIC_DEFINITIONS},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def scenario_ordinals(formal: bool = True) -> list[tuple[int, str, int, int]]:
    """`(ordinal, city, subarea, seed_slot)` in a fixed, declared order."""
    block = FORMAL_BLOCK if formal else PILOT_BLOCK
    per_city = (len(SUBAREA_OFFSETS_M) * SEEDS_PER_SUBAREA if formal else 5)
    out: list[tuple[int, str, int, int]] = []
    ordinal = block[0]
    for city in CITIES:
        made = 0
        for subarea in range(len(SUBAREA_OFFSETS_M)):
            for slot in range(SEEDS_PER_SUBAREA):
                if made >= per_city:
                    break
                out.append((ordinal, city, subarea, slot))
                ordinal += 1
                made += 1
    return out


# --------------------------------------------------------------------------- #
# the environment
# --------------------------------------------------------------------------- #
def _subarea_record(city: str, subarea: int, cfg):
    """One 600 m subarea at a FRESH diagonal offset.

    Offsets are applied in the city's own UTM metres, exactly as Stage 12-C
    applies its cardinal ones, so the two stages address comparable ground.
    """
    from pyproj import Transformer

    from environment.real_city import city_record, utm_epsg

    base = city_record(city, cfg)
    epsg = utm_epsg(base.center_lat, base.center_lon)
    forward = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inverse = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    east, north = forward.transform(base.center_lon, base.center_lat)
    d_east, d_north = SUBAREA_OFFSETS_M[int(subarea)]
    lon, lat = inverse.transform(east + d_east, north + d_north)
    return type(base)(
        key=base.key,
        display_name=f"{base.display_name}-s14n{subarea}",
        center_lat=float(lat), center_lon=float(lon),
        extent_m=float(EXTENT_M),
        morphology_note=base.morphology_note)


def _build_city(city: str, subarea: int):
    """Import one fresh subarea through the established pipeline."""
    import yaml

    from evaluation.stage12b_gba_build import load_cache
    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, TerrainPolicy,
                                       build_frame, build_query,
                                       fetch_overpass, import_city,
                                       parse_overpass_json)
    from environment.real_city.fabdem import FabdemProvider

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    small = _subarea_record(city, subarea, cfg)
    spec = ImportSpec(city=small, voxel_size=10.0,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    cache = CityCache(PROJECT_ROOT / "data" / "real_city", city)
    cache.ensure()
    marker = cache.raw_osm / f"s14_{city}_{int(EXTENT_M)}_{subarea}.json"
    payload = marker.read_bytes() if marker.exists() else None
    if payload is None:
        payload = fetch_overpass(build_query(frame.wgs84_bbox()))
        marker.write_bytes(payload)
    gba, _ = load_cache(city, frame)
    features, _ = parse_overpass_json(payload, spec.height_policy,
                                      gba=gba or NullGbaHeights())
    result = import_city(spec, features,
                         FabdemProvider(cache.raw_dem / "fabdem"),
                         cfg=cfg["environment"])
    return cfg, spec, small, frame, result


def _planner_config(cfg, datum) -> dict[str, Any]:
    """The frozen common planner profile, identical in both arms."""
    run = json.loads(json.dumps(cfg))
    run["environment"]["airspace"]["min_agl"] = datum.min_agl
    run["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    run["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(run, OPERATIONAL_CAP)
    run["planner"]["common"]["timeout_s"] = 100_000.0
    run["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    run.setdefault("execution", {})["resource_dominance"] = True
    run["execution"]["use_a1_anchor"] = True
    run["execution"].setdefault("return_replan", {})["dynamic_mode"] = "swept_mask"
    run["uav"]["fleet_size"] = FLEET_SIZE
    return run


# --------------------------------------------------------------------------- #
# terminals, under the frozen placement policy
# --------------------------------------------------------------------------- #
def _place_depots(search, result, rng) -> list[list[float]] | None:
    """Deterministic depot candidates, each validated by the planner's own resolver.

    An unresolvable candidate is REJECTED, never nudged -- Stage 12-A's
    `TaskPlacementPolicy` rule 2, which exists because Stage 11-C1R showed
    quietly moving a terminal changes the experiment.
    """
    from environment.real_city.validation import resolve_terminal

    voxel_map = result.voxel_map
    spec = voxel_map.spec
    datum = result.datum
    accepted: list[list[float]] = []
    # A deterministic lattice, walked in a fixed order; the rng only breaks ties
    # in which lattice cell is tried first, so placement stays reproducible.
    fractions = [0.25, 0.75, 0.5, 0.35, 0.65]
    candidates = [(fx, fy) for fx in fractions for fy in fractions]
    rng.shuffle(candidates)
    for fx, fy in candidates:
        if len(accepted) >= DEPOT_COUNT:
            break
        x = float(spec.origin[0] + fx * spec.size_x)
        y = float(spec.origin[1] + fy * spec.size_y)
        ground = float(voxel_map.terrain_height_at(
            voxel_map.world_to_index((x, y, datum.min_agl + spec.origin[2]))[:2]))
        point = (x, y, ground)
        if resolve_terminal(search, point, dynamic_mode="swept_mask") is None:
            continue
        if any(abs(x - a[0]) < 150.0 and abs(y - a[1]) < 150.0 for a in accepted):
            continue
        accepted.append([x, y, ground])
    return accepted if len(accepted) == DEPOT_COUNT else None


def _place_tasks(search, cfg, result, depots, rng, count: int):
    """Generate a surplus, then keep the first `count` that RESOLVE.

    Rejection rather than nudging, again. Generating a surplus keeps the count
    fixed without moving any location.
    """
    from environment.real_city.validation import resolve_terminal
    from task_planning.task_manager import TaskManager

    # A modest surplus, then keep the first `count` that RESOLVE, in task_id
    # order. The surplus exists so one unresolvable location does not discard a
    # whole scenario; the SELECTION rule is fixed (lowest ids first), so nothing
    # is chosen by looking at outcomes. A 600 m map at 60 m minimum separation
    # cannot hold an arbitrarily large pool, so the ladder descends to the exact
    # count rather than raising.
    surplus = None
    for factor in (2.0, 1.5, 1.0):
        try:
            surplus = TaskManager.generate(cfg, result.voxel_map, depots,
                                           rng=rng, count=int(count * factor))
            break
        except RuntimeError:
            continue
    if surplus is None:
        return None
    kept = []
    for task in sorted(surplus, key=lambda t: int(t.task_id)):
        if len(kept) >= count:
            break
        if resolve_terminal(search, task.location,
                            dynamic_mode="swept_mask") is None:
            continue
        kept.append(task)
    if len(kept) < count:
        return None
    manager = TaskManager()
    for index, task in enumerate(kept):
        task.task_id = index
        manager.add(task)
    return manager


# --------------------------------------------------------------------------- #
# one scenario, built identically for both arms
# --------------------------------------------------------------------------- #
class ScenarioRefused(RuntimeError):
    """The scenario could not be constructed under the frozen placement policy.

    Recorded, never tuned away: a refusal is a property of the city data, and
    nudging a terminal to rescue it would change the experiment (Stage 12-A
    `TaskPlacementPolicy` rule 2).
    """


def _scenario(ordinal: int, city: str, subarea: int, slot: int, cached=None):
    """Everything one arm needs. Deterministic in `(ordinal)` alone."""
    from planner.path_planner import PathPlanner
    from task_planning.multi_uav_manager import MultiUAVManager

    cfg, spec, small, frame, result = (cached if cached is not None
                                       else _build_city(city, subarea))
    run = _planner_config(cfg, result.datum)
    rng = np.random.default_rng(900_000_000 + 7919 * ordinal)

    probe = PathPlanner.from_config(run, result.voxel_map,
                                    obstacles=result.scenario.obstacles)
    depots = _place_depots(probe.search, result, rng)
    if depots is None:
        raise ScenarioRefused(
            f"ordinal {ordinal}: fewer than {DEPOT_COUNT} depot candidates "
            "resolved under the frozen placement policy")
    run["uav"]["depots"]["count"] = DEPOT_COUNT
    run["uav"]["depots"]["positions"] = depots

    fleet = MultiUAVManager.from_config(run)
    tasks = _place_tasks(probe.search, run, result, fleet.depots, rng,
                         TASK_COUNT)
    if tasks is None:
        raise ScenarioRefused(
            f"ordinal {ordinal}: fewer than {TASK_COUNT} task locations "
            "resolved under the frozen placement policy")
    return run, result, fleet, tasks, spec, small


def _provenance(result, spec, small, city: str, subarea: int) -> dict[str, Any]:
    """Section 17: what environment this scenario actually was."""
    voxel_map = result.voxel_map
    quality = getattr(result, "quality", None)
    sources = getattr(result, "height_sources", None)
    return {
        "city": city, "subarea": subarea,
        "center_lat": small.center_lat, "center_lon": small.center_lon,
        "crs": spec.epsg,
        "terrain_source": "FABDEM V1.2 bare earth (~30 m native)",
        "building_source": "OSM footprints via Overpass",
        "height_sources": (dict(sources) if isinstance(sources, dict) else None),
        "map_shape": list(voxel_map.shape[:3]),
        "voxel_size_m": float(voxel_map.spec.voxel_size),
        "extent_m": EXTENT_M,
        "min_agl": float(result.datum.min_agl),
        "max_altitude": float(result.datum.max_altitude),
        "occupied_fraction": (float(quality.get("occupied_fraction"))
                              if isinstance(quality, dict)
                              and quality.get("occupied_fraction") is not None
                              else None),
        "flyable_fraction": (float(quality.get("flyable_fraction"))
                             if isinstance(quality, dict)
                             and quality.get("flyable_fraction") is not None
                             else None),
        "wording": "real-geospatial-data-driven urban environment",
    }


def _leg_outcomes(legs: list[dict[str, Any]]) -> dict[str, int]:
    """Planner outcomes kept DISTINCT. `budget_exhausted` is never `infeasible`."""
    out = {"budget_exhausted": 0, "no_path": 0, "resource_infeasible": 0,
           "invalid_path": 0, "legs": len(legs)}
    for leg in legs:
        if leg.get("success"):
            continue
        if leg.get("budget_exhausted"):
            out["budget_exhausted"] += 1
        else:
            out["no_path"] += 1
    return out


def _run_pair(ordinal: int, city: str, subarea: int, slot: int,
              cached=None) -> dict[str, Any]:
    """Both arms, one scenario, one planner."""
    from evaluation.metrics import episode_metrics
    from evaluation.stage11c1r_system import (_allocation_from_matrix,
                                              _rule_allocation,
                                              _transformer_allocation)
    from execution import Simulator
    from uav import EnergyModel

    record: dict[str, Any] = {"ordinal": ordinal, "city": city,
                              "subarea": subarea, "slot": slot, "arms": {}}
    run, result, fleet0, tasks0, spec, small = _scenario(
        ordinal, city, subarea, slot, cached=cached)
    record["provenance"] = _provenance(result, spec, small, city, subarea)
    record["n_uav"] = int(fleet0.fleet_size)
    record["n_task"] = int(len(tasks0))

    for arm, kind in (("A_transformer", "transformer"),
                      ("B_greedy", "greedy_nearest")):
        # A fresh fleet and task manager per arm: the simulator mutates them.
        run_arm, result_arm, fleet, tasks, _, _ = _scenario(
            ordinal, city, subarea, slot, cached=cached)
        if kind == "transformer":
            matrix, order, _, _, alloc_ms = _transformer_allocation(
                run_arm, result_arm.scenario, fleet, tasks)
            allocation = _allocation_from_matrix(matrix, order, fleet, tasks,
                                                 "transformer")
        else:
            allocation, alloc_ms = _rule_allocation(
                run_arm, result_arm.scenario, fleet, tasks, kind)

        simulator = Simulator.from_config(run_arm, result_arm.scenario,
                                          EnergyModel.from_config(run_arm))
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
            "assigned": assigned,
            "attempted": attempted,
            "delivered": delivered,
            "failed": attempted - delivered,
            "unassigned": int(len(allocation.unassigned)),
            # PRIMARY completion metric -- shared denominator.
            "task_completion_rate_assigned": (delivered / assigned
                                              if assigned else 0.0),
            # Diagnostic ONLY. Denominators differ between arms.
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


# --------------------------------------------------------------------------- #
# runners
# --------------------------------------------------------------------------- #
def _run_block(formal: bool, limit: int | None = None) -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    name = "formal" if formal else "pilot"
    path = RESULT_DIR / f"{name}.jsonl"
    todo = scenario_ordinals(formal=formal)
    if limit is not None:
        todo = todo[:limit]
    cache: dict[tuple[str, int], Any] = {}
    records: list[dict[str, Any]] = []
    with path.open("w", encoding="utf-8") as handle:
        for ordinal, city, subarea, slot in todo:
            key = (city, subarea)
            if key not in cache:
                cache.clear()          # one map in memory at a time
                cache[key] = _build_city(city, subarea)
            started = time.perf_counter()
            try:
                record = _run_pair(ordinal, city, subarea, slot,
                                   cached=cache[key])
                record["wall_s"] = time.perf_counter() - started
            except ScenarioRefused as error:
                record = {"ordinal": ordinal, "city": city, "subarea": subarea,
                          "slot": slot, "refused": str(error),
                          "wall_s": time.perf_counter() - started}
            except Exception as error:                   # documented, not tuned
                record = {"ordinal": ordinal, "city": city, "subarea": subarea,
                          "slot": slot,
                          "error": f"{type(error).__name__}: {error}",
                          "wall_s": time.perf_counter() - started}
            records.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            mark = ("refused" if record.get("refused")
                    else "ERROR" if record.get("error") else "ok")
            print(f"  {ordinal} {city}/{subarea}.{slot} {mark} "
                  f"{record['wall_s']:.1f}s", flush=True)
    return {"records": records, "path": str(path)}


def run_pilot(limit: int = 3) -> dict[str, Any]:
    """RUNTIME ONLY. Never enters formal statistics, never compares arms."""
    return _run_block(formal=False, limit=limit)


def run_formal() -> dict[str, Any]:
    return _run_block(formal=True)


# --------------------------------------------------------------------------- #
# parallel formal runner
# --------------------------------------------------------------------------- #
def _run_group(args) -> list[dict[str, Any]]:
    """All scenarios sharing ONE map, in one worker.

    Grouped by (city, subarea) so a map is imported once per group rather than
    once per scenario. Scenario construction and both arms stay exactly as the
    serial path builds them.
    """
    city, subarea, entries = args
    out: list[dict[str, Any]] = []
    try:
        cached = _build_city(city, subarea)
    except Exception as error:                        # documented, not tuned
        return [{"ordinal": o, "city": city, "subarea": subarea, "slot": s,
                 "error": f"import failed: {type(error).__name__}: {error}"}
                for o, s in entries]
    for ordinal, slot in entries:
        started = time.perf_counter()
        try:
            record = _run_pair(ordinal, city, subarea, slot, cached=cached)
            record["wall_s"] = time.perf_counter() - started
        except ScenarioRefused as error:
            record = {"ordinal": ordinal, "city": city, "subarea": subarea,
                      "slot": slot, "refused": str(error),
                      "wall_s": time.perf_counter() - started}
        except Exception as error:
            record = {"ordinal": ordinal, "city": city, "subarea": subarea,
                      "slot": slot,
                      "error": f"{type(error).__name__}: {error}",
                      "wall_s": time.perf_counter() - started}
        out.append(record)
    return out


def run_formal_parallel(workers: int = 6) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "formal.jsonl"
    groups: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for ordinal, city, subarea, slot in scenario_ordinals(formal=True):
        groups.setdefault((city, subarea), []).append((ordinal, slot))
    work = [(city, subarea, entries)
            for (city, subarea), entries in sorted(groups.items())]

    records: list[dict[str, Any]] = []
    done = 0
    with path.open("w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_group, item): item[:2] for item in work}
            for future in as_completed(futures):
                city, subarea = futures[future]
                for record in future.result():
                    records.append(record)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                done += 1
                print(f"  group {city}/{subarea} done "
                      f"({done}/{len(work)})", flush=True)
    return {"records": records, "path": str(path)}
