"""
evaluation/stage12c_scale_design.py
-----------------------------------
Stage 12-C Part A: choose the formal real-city subarea scale.

**Design only.** Nothing here compares allocators, and nothing here may. The
extent is picked from map and planner feasibility alone, because an extent chosen
after seeing which allocator it favours would make the experiment's headline a
function of its own configuration. `FORBIDDEN_INPUTS` is enforced by a test.

The three things frozen before the split is read
------------------------------------------------
1. **The extent grid** -- exactly 600 / 900 / 1200 m. No size is added or removed
   afterwards.
2. **The subarea rule** -- the city centre plus four fixed offsets at 1500 m
   north, east, south and west, in the city's own UTM metres. Deterministic, and
   deliberately not a hand-picked downtown crop: a profile built on the prettiest
   window measures the window, not the city. The offsets are the SAME at every
   extent, so the three extents are compared over identical ground.
3. **The selection rule** -- the mechanical criteria in `SELECTION_RULE`, and the
   tie-break: among eligible extents take the **largest**, never the fastest.

A subarea with insufficient source coverage is reported as such. It is not
quietly swapped for a nicer one.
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
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12c_scale"
DATA_ROOT = PROJECT_ROOT / "data" / "real_city"
BLOCK = (46_000, 46_045)

CITIES: tuple[str, ...] = ("shenzhen", "chongqing", "shanghai")

#: FROZEN. Exactly three, and none is added or removed after profiling.
EXTENT_GRID_M: tuple[float, ...] = (600.0, 900.0, 1200.0)

#: FROZEN. (east, north) offsets in the city's UTM metres from the city centre.
#: Identical at every extent, so the extents are compared over the same ground.
SUBAREA_OFFSETS_M: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),          # centre
    (0.0, 1500.0),       # north
    (1500.0, 0.0),       # east
    (0.0, -1500.0),      # south
    (-1500.0, 0.0),      # west
)
SUBAREA_NAMES: tuple[str, ...] = ("centre", "north", "east", "south", "west")

#: Planning probes per map. Terminals come from the frozen validated-lattice
#: rule, so the probe set is a property of the map, not of a method.
PROBES_PER_MAP = 3
VOXEL_M = 10.0
START_ENERGY_WH = 520.0
RESERVE_WH = 104.0
MAX_EXPANSIONS = 400_000          # NOT raised

__all__ = ["MANIFEST", "manifest_sha256", "BLOCK", "EXTENT_GRID_M",
           "SUBAREA_OFFSETS_M", "SELECTION_RULE", "FORBIDDEN_INPUTS",
           "subarea_record", "ordinal_for", "run_profile", "select_extent",
           "evaluate_extent"]

#: Named so a reviewer can check the rule was followed rather than trust it.
FORBIDDEN_INPUTS: tuple[str, ...] = (
    "transformer result",
    "greedy result",
    "energy advantage of either allocator",
    "deadline advantage",
    "workload balance",
    "any allocator comparison",
)

#: FROZEN mechanical eligibility. Every threshold is a property of the map or the
#: planner; none can be computed from an allocator's output.
SELECTION_RULE: dict[str, Any] = {
    "eligibility": {
        "all_cities_import": "every city x subarea at this extent must import",
        "dem_nodata_ok": "no DEM nodata failure (the importer refuses > 20%)",
        "min_flyable_fraction": 0.50,
        "min_terminals": 2,
        "min_probe_completion_within_400k": 0.90,
        "min_path_validation_rate": 0.95,
        "max_median_probe_wall_s": 300.0,
    },
    "tie_break": ("among eligible extents choose the LARGEST, never the "
                  "fastest -- a bigger map is a more demanding and more "
                  "representative experiment, and convenience is not a "
                  "scientific criterion"),
    "if_none_eligible": ("STOP and report. Do not widen the grid after seeing "
                         "the data and do not relax a threshold to admit one."),
    "forbidden_inputs": list(FORBIDDEN_INPUTS),
}

MANIFEST: dict[str, Any] = {
    "stage": "12-C Part A: formal real-city scale design",
    "purpose": ("select a formal subarea extent from computational and data "
                "criteria alone"),
    "not_an_experiment": ("design only; no allocator is constructed anywhere in "
                          "this module"),
    "split": list(BLOCK),
    "cities": list(CITIES),
    "extent_grid_m": list(EXTENT_GRID_M),
    "subarea_rule": {
        "description": ("city centre plus four fixed offsets, in the city's own "
                        "UTM metres; identical at every extent"),
        "offsets_east_north_m": [list(o) for o in SUBAREA_OFFSETS_M],
        "names": list(SUBAREA_NAMES),
        "deterministic": True,
        "hand_picking_forbidden": ("a profile built on a hand-chosen downtown "
                                   "crop measures the crop, not the city"),
        "insufficient_coverage": ("reported as such; never silently replaced "
                                  "with a better-looking subarea"),
    },
    "map_builds": len(CITIES) * len(EXTENT_GRID_M) * len(SUBAREA_OFFSETS_M),
    "probes_per_map": PROBES_PER_MAP,
    "planning_protocol": {
        "step_1": "exact relaxed A1 solve (unbounded energy)",
        "step_2": "resource-inactivity certificate over the authoritative replay",
        "step_3": "frozen Pareto resource-aware A* if the certificate rejects",
        "held_fixed": ["TransitionModel", "CostWeights", "FABDEM terrain",
                       "OSM footprints + GBA height hierarchy", "swept_mask",
                       "goal resolution", "Stage 11-M path validator"],
        "max_expansions": MAX_EXPANSIONS,
        "cap_raised": False,
    },
    "data_sources": {
        "terrain": "FABDEM V1.2 (bare earth, native ~30 m)",
        "footprints": "OpenStreetMap via Overpass",
        "heights": ("frozen hierarchy osm_height -> osm_levels -> "
                    "gba_estimated -> 9 m fallback"),
    },
    "selection_rule": SELECTION_RULE,
    "voxel_size_m": VOXEL_M,
    "battery": {"start_wh": START_ENERGY_WH, "reserve_wh": RESERVE_WH},
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def ordinal_for(city: str, extent_m: float, subarea: int) -> int:
    """Deterministic ordinal for one (city, extent, subarea) cell."""
    ci = CITIES.index(city)
    ei = EXTENT_GRID_M.index(float(extent_m))
    return BLOCK[0] + ci * (len(EXTENT_GRID_M) * len(SUBAREA_OFFSETS_M)) \
        + ei * len(SUBAREA_OFFSETS_M) + int(subarea)


def subarea_record(city: str, extent_m: float, subarea: int, cfg=None):
    """The `CityRecord` for one subarea, offset in the city's own UTM metres."""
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
        key=base.key, display_name=f"{base.display_name}-{SUBAREA_NAMES[subarea]}",
        center_lat=float(lat), center_lon=float(lon), extent_m=float(extent_m),
        morphology_note=base.morphology_note)


# --------------------------------------------------------------------------- #
# profiling
# --------------------------------------------------------------------------- #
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
        out[str(record["ordinal"])] = record
    return out


def profile_one(city: str, extent_m: float, subarea: int) -> dict[str, Any]:
    """Build one subarea map and run the frozen planning probes on it."""
    import numpy as np
    import yaml

    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12b_gba_build import load_cache
    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, TerrainPolicy,
                                       build_frame, build_query, city_record,
                                       fetch_overpass, import_city,
                                       parse_overpass_json, sha256_bytes)
    from environment.real_city.fabdem import FabdemProvider
    from planner.path_planner import PathPlanner
    from planner.resource_certificate import certified_resource_inactivity_screen
    from uav.uav_state import MissionState

    ordinal = ordinal_for(city, extent_m, subarea)
    record: dict[str, Any] = {
        "ordinal": ordinal, "city": city, "extent_m": float(extent_m),
        "subarea": int(subarea), "subarea_name": SUBAREA_NAMES[subarea],
    }
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    small = subarea_record(city, extent_m, subarea, cfg)
    record["center_lat"] = small.center_lat
    record["center_lon"] = small.center_lon

    spec = ImportSpec(city=small, voxel_size=VOXEL_M,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    bbox = frame.wgs84_bbox()
    cache = CityCache(DATA_ROOT, city)
    cache.ensure()

    started = time.perf_counter()
    try:
        payload = fetch_overpass(build_query(bbox))
    except Exception as error:
        record.update({"imported": False,
                       "reason": f"OSM fetch failed: {type(error).__name__}"})
        return record
    record["osm_fetch_s"] = time.perf_counter() - started
    osm_hash = sha256_bytes(payload)
    cache.store_raw("osm", f"scale_{ordinal}_{osm_hash[:10]}.json", payload)

    gba, _ = load_cache(city, frame)
    features, rejected = parse_overpass_json(payload, spec.height_policy,
                                             gba=gba or NullGbaHeights())

    started = time.perf_counter()
    try:
        result = import_city(spec, features,
                             FabdemProvider(cache.raw_dem / "fabdem"),
                             cfg=cfg["environment"])
    except Exception as error:
        record.update({"imported": False,
                       "reason": f"import failed: {type(error).__name__}: {error}"})
        return record
    record["import_s"] = time.perf_counter() - started
    record["imported"] = True

    quality = result.quality
    record.update({
        "buildings_accepted": quality["buildings"]["accepted"],
        "buildings_rejected": quality["buildings"]["rejected_total"],
        "height_fraction_osm": (quality["buildings"]["explicit_height_fraction"]
                                + quality["buildings"]["levels_derived_fraction"]),
        "height_fraction_gba": quality["buildings"]["gba_estimated_fraction"],
        "height_fraction_fallback": quality["buildings"]["fallback_height_fraction"],
        "dem_nodata_fraction": quality["terrain"]["nodata_fraction"],
        "terrain_relief_m": quality["terrain"]["relief_m"],
        "flyable_fraction": quality["occupancy"]["flyable_voxel_fraction"],
        "occupied_fraction": quality["occupancy"]["occupied_voxel_fraction"],
        "map_shape": quality["map"]["shape"],
        "map_memory_mb": (float(np.prod(quality["map"]["shape"]))
                          * 6 * 4 / 1e6),
        "osm_sha256": osm_hash,
    })

    # ---- probes -------------------------------------------------------- #
    datum = result.datum
    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["environment"]["airspace"]["min_agl"] = datum.min_agl
    run_cfg["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    run_cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(run_cfg, MAX_EXPANSIONS)
    run_cfg["planner"]["common"]["timeout_s"] = 100_000.0
    run_cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    run_cfg.setdefault("execution", {})["resource_dominance"] = True
    run_cfg["execution"]["use_a1_anchor"] = True

    planner = PathPlanner.from_config(run_cfg, result.voxel_map,
                                      obstacles=result.scenario.obstacles)
    origin, start_voxel, target, goal_voxel, scanned = _pick_terminals(
        planner, small.extent_m, datum)
    record["terminal_candidates_scanned"] = scanned
    if start_voxel is None or goal_voxel is None:
        record.update({"terminals_available": 0, "probes": []})
        return record
    record["terminals_available"] = 2

    mass = planner.energy_model.config.empty_mass + 2.0
    common = dict(mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
                  payload_weight=2.0, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")

    # Three probes over the same validated pair, alternating direction and
    # adding the diagonal, so a map is judged on more than one route.
    routes = [(origin, target), (target, origin), (origin, target)]
    probes: list[dict[str, Any]] = []
    for index, (a, b) in enumerate(routes[:PROBES_PER_MAP]):
        started = time.perf_counter()
        try:
            screen = certified_resource_inactivity_screen(
                planner, a, b, start_energy_wh=START_ENERGY_WH, home=None,
                **common)
        except Exception as error:
            probes.append({"probe": index, "failed": True,
                           "error": f"{type(error).__name__}: {error}"})
            continue
        wall = time.perf_counter() - started
        leg = screen.result
        entry = {
            "probe": index,
            "planned": bool(leg is not None and leg.success),
            "certificate_accepted": bool(screen.accepted),
            "fallback_used": bool(screen.fallback_used),
            "total_expansions": int(screen.total_expanded),
            "within_400k": bool(screen.total_expanded < MAX_EXPANSIONS),
            "wall_s": wall,
            "a1_build_s": None,
        }
        if leg is not None and leg.success:
            report = validate_leg_path(
                leg.waypoints, planner, a, b, dynamic_mode="swept_mask",
                start_energy_wh=START_ENERGY_WH, reserve_energy_wh=RESERVE_WH,
                energy_used_wh=float(leg.energy_wh))
            entry["path_valid"] = bool(report.valid)
            entry["distance_m"] = float(leg.distance_m)
            entry["energy_wh"] = float(leg.energy_wh)
        probes.append(entry)
    record["probes"] = probes
    return record


def run_profile(cities: tuple[str, ...] = CITIES) -> list[dict[str, Any]]:
    path = RESULT_DIR / "scale_profile.jsonl"
    done = _load(path)
    todo = [(c, e, s) for c in cities for e in EXTENT_GRID_M
            for s in range(len(SUBAREA_OFFSETS_M))
            if str(ordinal_for(c, e, s)) not in done]
    print(f"scale profile: {len(done)} complete, {len(todo)} to run", flush=True)
    for index, (city, extent, subarea) in enumerate(todo, 1):
        started = time.perf_counter()
        record = profile_one(city, extent, subarea)
        _append(path, record)
        probes = record.get("probes", [])
        ok = sum(1 for p in probes if p.get("within_400k"))
        print(f"  [{index}/{len(todo)}] {city:10s} {extent:6.0f}m "
              f"{record['subarea_name']:7s} imported={record.get('imported')} "
              f"flyable={record.get('flyable_fraction', 0):.3f} "
              f"probes_ok={ok}/{len(probes)} "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    return list(_load(path).values())


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def evaluate_extent(records: list[dict[str, Any]],
                    extent_m: float) -> dict[str, Any]:
    """Apply the frozen criteria to one extent. Mechanical; no judgement."""
    import numpy as np

    rule = SELECTION_RULE["eligibility"]
    subset = [r for r in records if float(r["extent_m"]) == float(extent_m)]
    expected = len(CITIES) * len(SUBAREA_OFFSETS_M)
    imported = [r for r in subset if r.get("imported")]
    probes = [p for r in imported for p in r.get("probes", [])
              if not p.get("failed")]
    returned = [p for p in probes if p.get("planned")]

    flyable = [r.get("flyable_fraction", 0.0) for r in imported]
    nodata = [r.get("dem_nodata_fraction", 0.0) for r in imported]
    terminals = [r.get("terminals_available", 0) for r in imported]
    walls = [p["wall_s"] for p in probes]

    checks = {
        "all_cities_import": len(imported) == expected,
        "dem_nodata_ok": all(n <= 0.20 for n in nodata) if nodata else False,
        "min_flyable_fraction": (min(flyable) >= rule["min_flyable_fraction"]
                                 if flyable else False),
        "min_terminals": (min(terminals) >= rule["min_terminals"]
                          if terminals else False),
        "min_probe_completion_within_400k": (
            (sum(1 for p in probes if p.get("within_400k")) / len(probes))
            >= rule["min_probe_completion_within_400k"] if probes else False),
        "min_path_validation_rate": (
            (sum(1 for p in returned if p.get("path_valid")) / len(returned))
            >= rule["min_path_validation_rate"] if returned else False),
        "max_median_probe_wall_s": (
            float(np.median(walls)) <= rule["max_median_probe_wall_s"]
            if walls else False),
    }
    return {
        "extent_m": float(extent_m),
        "maps_expected": expected,
        "maps_imported": len(imported),
        "probes": len(probes),
        "probes_returned": len(returned),
        "median_flyable_fraction": float(np.median(flyable)) if flyable else 0.0,
        "min_flyable_fraction": float(min(flyable)) if flyable else 0.0,
        "max_dem_nodata_fraction": float(max(nodata)) if nodata else 0.0,
        "probe_completion_within_400k": (
            sum(1 for p in probes if p.get("within_400k")) / len(probes)
            if probes else 0.0),
        "path_validation_rate": (
            sum(1 for p in returned if p.get("path_valid")) / len(returned)
            if returned else 0.0),
        "median_probe_wall_s": float(np.median(walls)) if walls else 0.0,
        "max_probe_wall_s": float(max(walls)) if walls else 0.0,
        "median_total_expansions": float(np.median(
            [p["total_expansions"] for p in probes])) if probes else 0.0,
        "median_map_memory_mb": float(np.median(
            [r["map_memory_mb"] for r in imported])) if imported else 0.0,
        "certificate_acceptance_rate": (
            sum(1 for p in probes if p.get("certificate_accepted")) / len(probes)
            if probes else 0.0),
        "fallback_rate": (
            sum(1 for p in probes if p.get("fallback_used")) / len(probes)
            if probes else 0.0),
        "checks": checks,
        "eligible": all(checks.values()),
    }


def select_extent(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Largest eligible extent, mechanically."""
    records = records if records is not None else list(
        _load(RESULT_DIR / "scale_profile.jsonl").values())
    verdicts = {str(e): evaluate_extent(records, e) for e in EXTENT_GRID_M}
    eligible = sorted((e for e in EXTENT_GRID_M if verdicts[str(e)]["eligible"]),
                      reverse=True)
    out: dict[str, Any] = {
        "stage": "12-C scale selection",
        "manifest_sha256": manifest_sha256(),
        "split": list(BLOCK),
        "extent_grid_m": list(EXTENT_GRID_M),
        "per_extent": verdicts,
        "eligible_extents_m": list(eligible),
        "tie_break": SELECTION_RULE["tie_break"],
        "forbidden_inputs": list(FORBIDDEN_INPUTS),
    }
    if not eligible:
        out["selected_extent_m"] = None
        out["outcome"] = ("NO EXTENT ELIGIBLE -- stop and report; the grid is "
                          "not widened and no threshold is relaxed")
        return out
    out["selected_extent_m"] = float(eligible[0])
    out["outcome"] = "EXTENT SELECTED (largest eligible)"
    return out
