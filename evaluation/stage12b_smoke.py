"""
evaluation/stage12b_smoke.py
----------------------------
Stage 12-B hardened smoke: FABDEM terrain + the certified resource-inactivity
screen, on the same non-formal 600 m sub-areas Stage 12-A used.

Same protocol, same extent, same 400 000 cap, no formal split consumed. What
changed is the terrain source (bare-earth FABDEM instead of the surface-model
tiles), the height hierarchy (a GBA slot ahead of the fallback), and the planner
wrapper (the screen, with the frozen Pareto search as its fallback).

It answers three questions and nothing else:

* did replacing the DSM remove the building-height contamination?
* does the certificate accept on real city geometry, and how often?
* does Shanghai -- which exhausted 400 000 expansions at Stage 12-A -- now
  complete, and by which route?

Diagnostic only. Nothing here may tune a planner parameter.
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
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12b_smoke"

SMOKE_EXTENT_M = 600.0
SMOKE_VOXEL_M = 10.0

__all__ = ["smoke_city", "run_all", "terrain_contamination"]


def terrain_contamination(result) -> dict[str, Any]:
    """Mean terrain elevation under building footprints vs over open ground.

    The Stage 12-A diagnostic, repeated verbatim. A surface model shows a clear
    positive delta because the 'terrain' already contains the buildings; a
    bare-earth model should show a much smaller one. It is NOT required to be
    zero -- buildings genuinely cluster on locally higher, flatter ground.
    """
    elevation = np.asarray(result.scenario.terrain.height, dtype=np.float64)
    built = np.asarray(result.raster.building_heights) > 0
    open_ground = ~built
    if built.sum() < 10 or open_ground.sum() < 10:
        return {"comparable": False,
                "reason": "too few built or open columns to compare"}
    under = float(elevation[built].mean())
    over = float(elevation[open_ground].mean())
    return {
        "comparable": True,
        "mean_elevation_under_buildings_m": under,
        "mean_elevation_open_ground_m": over,
        "delta_m": under - over,
        "built_columns": int(built.sum()),
        "open_columns": int(open_ground.sum()),
        "interpretation": (
            "a large positive delta is the signature of a surface model whose "
            "'terrain' already contains the buildings"),
    }


def _screen_probe(result, cfg) -> dict[str, Any]:
    """Plan one route through the certified screen, then validate the path."""
    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from planner.path_planner import PathPlanner
    from planner.resource_certificate import (certified_resource_inactivity_screen,
                                              certify_relaxed_path)
    from uav.uav_state import MissionState

    datum = result.datum
    cfg = json.loads(json.dumps(cfg))
    cfg["environment"]["airspace"]["min_agl"] = datum.min_agl
    cfg["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, 400_000)              # NOT raised
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True

    planner = PathPlanner.from_config(cfg, result.voxel_map,
                                      obstacles=result.scenario.obstacles)
    extent = result.spec.city.extent_m
    origin, start_voxel, target, goal_voxel, scanned = _pick_terminals(
        planner, extent, datum)
    probe: dict[str, Any] = {"candidates_scanned": scanned,
                             "start_resolved": list(start_voxel) if start_voxel else None,
                             "goal_resolved": list(goal_voxel) if goal_voxel else None}
    if start_voxel is None or goal_voxel is None:
        probe["planned"] = False
        probe["reason"] = "no pair of candidate ground points resolved"
        return probe

    mass = planner.energy_model.config.empty_mass + 2.0
    common = dict(mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
                  payload_weight=2.0, reserve_energy_wh=104.0,
                  dynamic_mode="swept_mask")

    started = time.perf_counter()
    screen = certified_resource_inactivity_screen(
        planner, origin, target, start_energy_wh=520.0, home=None, **common)
    wall = time.perf_counter() - started

    replay = screen.replay.as_dict() if screen.replay is not None else None
    probe.update({
        "screen": screen.as_dict(),
        "screen_wall_s": wall,
        "unbounded_a1_expansions": screen.relaxed_expanded,
        "unbounded_a1_runtime_s": screen.relaxed_runtime_s,
        "relaxed_path_finite_battery_feasible": (
            None if screen.replay is None else bool(screen.replay.feasible)),
        "certificate_accepted": bool(screen.accepted),
        "pareto_fallback_needed": bool(screen.fallback_used),
        "total_expansions": screen.total_expanded,
        "planned": bool(screen.result is not None and screen.result.success),
        "replay": replay,
    })

    leg = screen.result
    if leg is not None and leg.success:
        probe["distance_m"] = float(leg.distance_m)
        probe["energy_wh"] = float(leg.energy_wh)
        report = validate_leg_path(
            leg.waypoints, planner, origin, target, dynamic_mode="swept_mask",
            start_energy_wh=520.0, reserve_energy_wh=104.0,
            energy_used_wh=float(leg.energy_wh))
        probe["path_validity"] = report.as_dict()
    return probe


def smoke_city(city: str, cfg: dict[str, Any] | None = None,
               extent_m: float = SMOKE_EXTENT_M) -> dict[str, Any]:
    """One city: OSM footprints + FABDEM terrain + the certified screen."""
    import yaml

    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, ProvenanceRecord,
                                       TerrainPolicy, build_frame, build_query,
                                       cache_identity, city_record,
                                       fetch_overpass, import_city,
                                       parse_overpass_json, sha256_bytes)
    from environment.real_city.fabdem import FabdemProvider, FabdemSource
    from environment.real_city.gba import GbaSource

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

    # ---- OSM footprints (unchanged; still the primary geometry) -------- #
    query = build_query(bbox)
    payload = fetch_overpass(query)
    osm_hash = sha256_bytes(payload)
    cache.store_raw("osm", f"smoke12b_{osm_hash[:12]}.json", payload)
    cache.record_provenance(ProvenanceRecord(
        kind="osm", provider="Overpass API (overpass-api.de)", sha256=osm_hash,
        detail={"bbox_south_west_north_east": list(bbox), "query": query,
                "query_sha256": sha256_bytes(query.encode()),
                "parser_version": spec.importer_version,
                "scope": "stage12b hardened smoke sub-area"}))

    # GBA enrichment, from the cache built by `stage12b_gba_build`. If the cache
    # is absent the hierarchy degrades to OSM + fallback rather than failing --
    # and that degradation is reported, never hidden, because it is exactly the
    # difference between a measured height and a policy constant.
    from evaluation.stage12b_gba_build import load_cache

    gba, gba_cache = load_cache(city, frame)
    if gba is None:
        gba = NullGbaHeights()
    features, rejected = parse_overpass_json(payload, spec.height_policy, gba=gba)
    out["osm"] = {"raw_bytes": len(payload), "sha256": osm_hash,
                  "features_parsed": len(features), "rejected": rejected}
    out["gba"] = {
        **GbaSource().as_dict(),
        "attached": gba_cache is not None,
        "product": ("GBA.LoD1 heights joined through GBA.ODbLPolygon geometry; "
                    "GBA.Height (the raster) is gated and is not used"),
        "cell": (gba_cache or {}).get("cell"),
        "matching_rule": (gba_cache or {}).get("matching_rule"),
        "matching_rule_version": (gba_cache or {}).get("matching_rule_version"),
        "min_overlap_fraction": (gba_cache or {}).get("min_overlap_fraction"),
        "cache_stats": (gba_cache or {}).get("stats"),
        "match_stats": gba.stats(),
    }
    # Per-building match provenance, for reproducibility of the join.
    out["gba_matches"] = [f.as_metadata() for f in features
                          if f.height_source == "gba_estimated"]

    # ---- FABDEM terrain (the hardened source) -------------------------- #
    started = time.perf_counter()
    provider = FabdemProvider(cache.raw_dem / "fabdem")
    result = import_city(spec, features, provider, cfg=cfg["environment"])
    out["import_s"] = time.perf_counter() - started

    source = FabdemSource()
    cache.record_provenance(ProvenanceRecord(
        kind="dem", provider=source.provider,
        sha256=sha256_bytes("".join(t["sha256"] for t in provider.tiles).encode()),
        detail={**source.as_dict(),
                "tiles": provider.tiles,
                "tile_count": len(provider.tiles),
                "supersedes": ("AWS elevation-tiles-prod -- DSM / "
                               "SURFACE-ELEVATION SMOKE SOURCE, NOT FOR FORMAL "
                               "CITY RESULTS")}))
    out["dem"] = {"provider": provider.name,
                  "tiles": [t["member"] for t in provider.tiles],
                  "sha256": [t["sha256"] for t in provider.tiles],
                  "native_resolution_m": source.native_resolution_m}
    out["cache_identity"] = cache_identity(spec, cache.source_hashes())
    out["quality"] = result.quality
    out["terrain_contamination"] = terrain_contamination(result)
    out["probe"] = _screen_probe(result, cfg)
    return out


def run_all(cities: tuple[str, ...] = ("shenzhen", "chongqing", "shanghai")
            ) -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": "12-B",
        "kind": "hardened external-data smoke (FABDEM + certified screen)",
        "not_an_experiment": ("600 m sub-areas; no formal split consumed; may "
                              "not tune any algorithm parameter"),
        "max_expansions": 400_000,
        "cities": {},
    }
    for city in cities:
        print(f"=== {city} ===", flush=True)
        try:
            entry = smoke_city(city)
            report["cities"][city] = entry
            probe, contam = entry["probe"], entry["terrain_contamination"]
            print(f"  planned={probe.get('planned')} "
                  f"certified={probe.get('certificate_accepted')} "
                  f"fallback={probe.get('pareto_fallback_needed')} "
                  f"exp={probe.get('total_expansions')} "
                  f"valid={probe.get('path_validity', {}).get('valid')} "
                  f"contamination={contam.get('delta_m')}", flush=True)
        except Exception as error:
            report["cities"][city] = {"city": city, "failed": True,
                                      "error": f"{type(error).__name__}: {error}"}
            print(f"  FAILED {type(error).__name__}: {error}", flush=True)
    path = RESULT_DIR / "stage12b_smoke_report.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return report
