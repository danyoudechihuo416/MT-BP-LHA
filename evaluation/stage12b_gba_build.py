"""
evaluation/stage12b_gba_build.py
--------------------------------
Build the GBA height-enrichment cache for the three smoke cities.

Fetching is separated from importing so the ~750 MB per city is paid once and the
smoke can be re-run offline. For each city this writes

    data/real_city/<city>/raw/gba/<cell>.json

holding the GBA polygons inside the smoke bbox (as WKT, in EPSG:3857) and the
LoD1 heights for those exact keys, plus the statistics needed to judge coverage.

Raw OSM and raw GBA stay in separate files; neither is overwritten.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "real_city"
SMOKE_EXTENT_M = 600.0

__all__ = ["build_city", "build_all", "load_cache"]


def _bbox_3857(frame, epsg: int) -> tuple[float, float, float, float]:
    """The map extent in EPSG:3857, where the GBA polygons live."""
    from pyproj import Transformer

    to_3857 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:3857",
                                   always_xy=True).transform
    min_e, min_n, max_e, max_n = frame.projected_bounds
    xs, ys = to_3857([min_e, max_e, min_e, max_e],
                     [min_n, min_n, max_n, max_n])
    return (min(xs), min(ys), max(xs), max(ys))


def build_city(city: str, extent_m: float = SMOKE_EXTENT_M) -> dict[str, Any]:
    """Fetch and cache the GBA polygons + heights covering one city's extent."""
    import yaml
    from shapely import wkt

    from environment.real_city import (HeightPolicy, ImportSpec, TerrainPolicy,
                                       build_frame, cell_for, city_record,
                                       sha256_bytes)
    from environment.real_city.gba_fetch import (MATCHING_RULE,
                                                 MATCHING_RULE_VERSION,
                                                 MIN_OVERLAP_FRACTION,
                                                 fetch_heights, fetch_polygons)

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    record = city_record(city, cfg)
    small = type(record)(key=record.key, display_name=record.display_name,
                         center_lat=record.center_lat,
                         center_lon=record.center_lon, extent_m=float(extent_m),
                         morphology_note=record.morphology_note)
    spec = ImportSpec(city=small, voxel_size=10.0,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    cell = cell_for(small.center_lat, small.center_lon)

    started = time.perf_counter()
    polygons, poly_stats = fetch_polygons(cell, _bbox_3857(frame, spec.epsg))
    polygon_s = time.perf_counter() - started

    started = time.perf_counter()
    heights, height_stats = fetch_heights(cell, polygons.keys())
    height_s = time.perf_counter() - started

    payload = {
        "city": city,
        "extent_m": extent_m,
        "cell": cell.as_dict(),
        "matching_rule": MATCHING_RULE,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "min_overlap_fraction": MIN_OVERLAP_FRACTION,
        "polygons_wkt_3857": {k: v.wkt for k, v in polygons.items()},
        "heights_m": heights,
        "polygon_meta": poly_stats.get("meta", {}),
        "stats": {
            "polygons_in_extent": len(polygons),
            "polygon_sources": poly_stats.get("sources", {}),
            "polygon_lines_scanned": poly_stats.get("lines", 0),
            "polygon_features_parsed": poly_stats.get("parsed", 0),
            "polygon_fetch_s": polygon_s,
            "heights_found": len(heights),
            "heights_nodata": height_stats.get("nodata", 0),
            "lod1_bytes_scanned": height_stats.get("bytes", 0),
            "height_fetch_s": height_s,
        },
    }
    # The extent is in the filename so a wider Stage 12-C fetch does not
    # overwrite the narrower Stage 12-B one; `load_cache` picks the widest.
    target = (DATA_ROOT / city / "raw" / "gba"
              / f"{cell.name}_{int(round(extent_m))}m.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, indent=1).encode("utf-8")
    target.write_bytes(blob)
    payload["cache_path"] = str(target.relative_to(PROJECT_ROOT))
    payload["cache_sha256"] = sha256_bytes(blob)
    return payload


def load_cache(city: str, frame) -> Any:
    """Rebuild a `GbaPolygonHeights` from the cached fetch, or None."""
    from shapely import wkt

    from environment.real_city.gba_fetch import GbaPolygonHeights

    folder = DATA_ROOT / city / "raw" / "gba"
    files = sorted(folder.glob("*.json")) if folder.exists() else []
    if not files:
        return None, None
    # Pick the WIDEST cache -- Stage 12-C profiles subareas 1500 m off centre,
    # and a cache built for the 600 m smoke window would silently supply no
    # candidates out there, which looks exactly like "GBA has nothing here".
    payloads = []
    for path in files:
        try:
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    if not payloads:
        return None, None
    payload = max(payloads, key=lambda d: len(d.get("polygons_wkt_3857", {})))
    polygons = {k: wkt.loads(v)
                for k, v in payload["polygons_wkt_3857"].items()}
    heights = {k: float(v) for k, v in payload["heights_m"].items()}
    return GbaPolygonHeights(polygons=polygons, heights=heights,
                             frame=frame), payload


def build_all(cities: tuple[str, ...] = ("shenzhen", "chongqing", "shanghai"),
              extent_m: float = SMOKE_EXTENT_M) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for city in cities:
        print(f"=== {city} ({extent_m:.0f} m) ===", flush=True)
        try:
            payload = build_city(city, extent_m=extent_m)
            stats = payload["stats"]
            out[city] = {k: v for k, v in payload.items()
                         if k not in ("polygons_wkt_3857", "heights_m",
                                      "polygon_meta")}
            print(f"  polygons {stats['polygons_in_extent']} "
                  f"{stats['polygon_sources']} in {stats['polygon_fetch_s']:.0f}s"
                  f" | heights {stats['heights_found']} "
                  f"(nodata {stats['heights_nodata']}) in "
                  f"{stats['height_fetch_s']:.0f}s", flush=True)
        except Exception as error:
            out[city] = {"failed": True,
                         "error": f"{type(error).__name__}: {error}"}
            print(f"  FAILED {type(error).__name__}: {error}", flush=True)
    path = (PROJECT_ROOT / "experiments" / "results" / "stage12b_smoke"
            / "gba_build.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return out
