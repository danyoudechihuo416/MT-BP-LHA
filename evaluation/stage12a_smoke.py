"""
evaluation/stage12a_smoke.py
----------------------------
Stage 12-A external-data smoke test: does the real-city interface work?

An INTERFACE test, not an experiment. For each city it takes a small sub-area --
not the 4 km formal extent -- fetches real OSM buildings and a real DEM, builds
the voxel map, resolves two terminals, plans one route with the frozen P1
planner, and validates the resulting path with the Stage 11-M validator.

Explicitly out of scope, per the stage's own rules:

* it consumes NO formal split and registers none;
* its results may fix parser, CRS, missing-data and voxelisation BUGS, and may
  NOT tune planner weights, A1, the battery, the allocator, map resolution, or
  any algorithm parameter;
* nothing here feeds a paper table beyond "the interface works".

Requires network access. Nothing in the offline test matrix imports it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "real_city"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12a_smoke"

#: Deliberately small: enough to exercise every stage, far too small to be an
#: experiment. The formal extent is 4 000 m.
SMOKE_EXTENT_M = 600.0
SMOKE_VOXEL_M = 10.0
DEM_ZOOM = 12

__all__ = ["smoke_city", "run_all"]


def _pick_terminals(planner, extent: float, datum, lattice: int = 7):
    """Choose the farthest-apart pair of ground points that actually resolve.

    Real task and depot placement must resolve through the planner's own
    terminal semantics and must reject what does not resolve. The probe follows
    the same rule rather than trusting a geometric guess.
    """
    from environment.real_city import resolve_terminal

    margin = extent * 0.10
    span = extent - 2.0 * margin
    candidates = []
    for i in range(lattice):
        for j in range(lattice):
            point = np.array([margin + span * i / (lattice - 1),
                              margin + span * j / (lattice - 1),
                              datum.origin_z], dtype=np.float64)
            voxel = resolve_terminal(planner.search, point,
                                     dynamic_mode="swept_mask")
            if voxel is not None:
                candidates.append((point, voxel))

    scanned = lattice * lattice
    if len(candidates) < 2:
        return None, None, None, None, scanned

    best = None
    for a in range(len(candidates)):
        for b in range(a + 1, len(candidates)):
            pa, pb = candidates[a][0], candidates[b][0]
            distance = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
            if best is None or distance > best[0]:
                best = (distance, candidates[a], candidates[b])
    _, (origin, start_voxel), (target, goal_voxel) = best
    return origin, start_voxel, target, goal_voxel, scanned


def _plan_probe(result, cfg) -> dict[str, Any]:
    """Resolve two terminals and plan one route with the frozen P1 planner."""
    from evaluation.path_validity import validate_leg_path
    from environment.real_city import resolve_terminal
    from planner.path_planner import PathPlanner
    from uav.uav_state import MissionState

    voxel_map = result.voxel_map
    datum = result.datum
    cfg = json.loads(json.dumps(cfg))               # deep copy, no aliasing
    cfg["environment"]["airspace"]["min_agl"] = datum.min_agl
    cfg["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, 400_000)
    # The frozen experiment profile's timeout. The 30 s default is a Stage-4
    # interactive convenience, and leaving it in place made Shanghai report a
    # timeout that looked like a planner failure.
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True

    planner = PathPlanner.from_config(cfg, voxel_map,
                                      obstacles=result.scenario.obstacles)
    extent = result.spec.city.extent_m

    # Terminals are CHOSEN by validation, not assumed. Fixed corners looked fine
    # until Chongqing, where the south-west corner had no flyable column at all
    # and the probe reported an unresolvable terminal as if the import had
    # failed. This is the Stage 12-A section-16 rule applied to the probe: a
    # candidate is only a terminal once `AStar3D._resolve` accepts it, and an
    # unresolvable candidate is skipped rather than nudged.
    origin, start_voxel, target, goal_voxel, scanned = _pick_terminals(
        planner, extent, datum)
    probe: dict[str, Any] = {
        "terminal_selection": "validated candidates on a coarse lattice",
        "candidates_scanned": scanned,
        "start_world": None if origin is None else [float(v) for v in origin],
        "target_world": None if target is None else [float(v) for v in target],
        "start_resolved": list(start_voxel) if start_voxel else None,
        "goal_resolved": list(goal_voxel) if goal_voxel else None,
    }
    if start_voxel is None or goal_voxel is None:
        probe["planned"] = False
        probe["reason"] = ("no pair of candidate ground points resolved to "
                           "flyable voxels")
        return probe

    started = time.perf_counter()
    leg = planner.plan_leg(
        origin, target, mass=planner.energy_model.config.empty_mass + 2.0,
        carrying=True, mission_state=MissionState.DELIVERY, payload_weight=2.0,
        start_energy_wh=520.0, reserve_energy_wh=104.0,
        dynamic_mode="swept_mask")
    probe.update({
        "planned": bool(leg.success),
        "runtime_s": time.perf_counter() - started,
        "expanded_nodes": int(leg.expanded_nodes),
        "distance_m": float(leg.distance_m) if leg.success else None,
        "energy_wh": float(leg.energy_wh) if leg.success else None,
        "failure_reason": leg.failure_reason if not leg.success else "",
    })
    if not leg.success:
        # Distinguish "no route exists / import is broken" from "the finite
        # battery frontier outgrew the budget". Diagnostic only -- it changes no
        # parameter and feeds no table.
        started = time.perf_counter()
        unbounded = planner.plan_leg(
            origin, target, mass=planner.energy_model.config.empty_mass + 2.0,
            carrying=True, mission_state=MissionState.DELIVERY,
            payload_weight=2.0, start_energy_wh=None, reserve_energy_wh=104.0,
            dynamic_mode="swept_mask")
        probe["unbounded_energy_diagnostic"] = {
            "note": ("resource dominance disabled by an unbounded battery; "
                     "diagnostic only, never an operating point"),
            "planned": bool(unbounded.success),
            "expanded_nodes": int(unbounded.expanded_nodes),
            "runtime_s": time.perf_counter() - started,
        }
    if leg.success:
        report = validate_leg_path(
            leg.waypoints, planner, origin, target, dynamic_mode="swept_mask",
            start_energy_wh=520.0, reserve_energy_wh=104.0,
            energy_used_wh=float(leg.energy_wh))
        probe["path_validity"] = report.as_dict()
    return probe


def smoke_city(city: str, cfg: dict[str, Any] | None = None,
               extent_m: float = SMOKE_EXTENT_M) -> dict[str, Any]:
    """Fetch, import, plan and validate one small sub-area of one city."""
    import yaml

    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       ProvenanceRecord, RasterDEM,
                                       TerrainPolicy, build_frame, build_query,
                                       cache_identity, city_record,
                                       fetch_overpass, import_city,
                                       parse_overpass_json, sha256_bytes)
    from environment.real_city.tiles import TileSource, fetch_dem_mosaic

    cfg = cfg or yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))

    record = city_record(city, cfg)
    small = type(record)(key=record.key, display_name=record.display_name,
                         center_lat=record.center_lat,
                         center_lon=record.center_lon, extent_m=float(extent_m),
                         morphology_note=record.morphology_note)
    spec = ImportSpec(city=small, voxel_size=SMOKE_VOXEL_M,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    bbox = frame.wgs84_bbox()
    cache = CityCache(DATA_ROOT, city)
    cache.ensure()

    out: dict[str, Any] = {"city": city, "extent_m": extent_m,
                           "projected_crs": f"EPSG:{spec.epsg}",
                           "bbox_south_west_north_east": list(bbox)}

    # ---- OSM ---------------------------------------------------------- #
    query = build_query(bbox)
    started = time.perf_counter()
    payload = fetch_overpass(query)
    out["osm_fetch_s"] = time.perf_counter() - started
    osm_hash = sha256_bytes(payload)
    cache.store_raw("osm", f"smoke_{osm_hash[:12]}.json", payload)
    cache.record_provenance(ProvenanceRecord(
        kind="osm", provider="Overpass API (overpass-api.de)", sha256=osm_hash,
        detail={"bbox_south_west_north_east": list(bbox),
                "query": query, "query_sha256": sha256_bytes(query.encode()),
                "parser_version": spec.importer_version,
                "scope": "stage12a smoke sub-area, not a formal experiment"}))

    features, rejected = parse_overpass_json(payload, spec.height_policy)
    out["osm"] = {"raw_bytes": len(payload), "sha256": osm_hash,
                  "features_parsed": len(features),
                  "rejected": rejected}

    # ---- DEM ---------------------------------------------------------- #
    started = time.perf_counter()
    mosaic, tiles = fetch_dem_mosaic(bbox, cache.raw_dem / f"dem_mosaic_{city}.tif",
                                     zoom=DEM_ZOOM)
    out["dem_fetch_s"] = time.perf_counter() - started
    source = TileSource()
    cache.record_provenance(ProvenanceRecord(
        kind="dem", provider=source.provider,
        sha256=sha256_bytes("".join(t["sha256"] for t in tiles).encode()),
        detail={"product": source.product, "tiles": tiles,
                "tile_count": len(tiles), "zoom": DEM_ZOOM,
                "source_crs": source.crs, "nominal_resolution_m": "~19 at z12",
                "vertical_unit": source.vertical_unit,
                "mosaic_sha256": sha256_bytes(mosaic.read_bytes()),
                "licence": source.licence}))
    out["dem"] = {"tiles": len(tiles), "zoom": DEM_ZOOM,
                  "tile_ids": [t["tile_id"] for t in tiles]}

    # ---- import ------------------------------------------------------- #
    started = time.perf_counter()
    result = import_city(spec, features, RasterDEM(mosaic), cfg=cfg["environment"])
    out["import_s"] = time.perf_counter() - started
    out["cache_identity"] = cache_identity(spec, cache.source_hashes())
    out["quality"] = result.quality

    # ---- plan + validate ---------------------------------------------- #
    out["probe"] = _plan_probe(result, cfg)
    return out


def run_all(cities: tuple[str, ...] = ("shenzhen", "chongqing", "shanghai")
            ) -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": "12-A",
        "kind": "external-data interface smoke test",
        "not_an_experiment": ("small sub-areas; consumes no formal split; may "
                              "not be used to tune any algorithm parameter"),
        "extent_m": SMOKE_EXTENT_M,
        "cities": {},
    }
    for city in cities:
        print(f"=== {city} ===", flush=True)
        try:
            report["cities"][city] = smoke_city(city)
            probe = report["cities"][city]["probe"]
            print(f"  planned={probe.get('planned')} "
                  f"expanded={probe.get('expanded_nodes')} "
                  f"valid={probe.get('path_validity', {}).get('valid')}",
                  flush=True)
        except Exception as error:
            report["cities"][city] = {"city": city, "failed": True,
                                      "error": f"{type(error).__name__}: {error}"}
            print(f"  FAILED {type(error).__name__}: {error}", flush=True)
    path = RESULT_DIR / "stage12a_smoke_report.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return report
