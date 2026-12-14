"""
tests/real_city_fixtures.py
---------------------------
Tiny hand-built fixtures for the Stage 12-A real-city importer.

Everything here is synthesised in-process: a small Overpass-shaped JSON document
and a small GeoTIFF written to a temporary path. **No test in this project may
require Overpass or a remote DEM server**, so the offline matrix drives the real
pipeline through these rather than through stubs of it.

The geometry is expressed in degrees around a city centre, then converted through
the same `CityFrame` the importer uses, so a fixture building really does land
where the test says it does.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = ["overpass_document", "square_way", "multipolygon_relation",
           "write_geotiff", "metres_to_degrees"]


def metres_to_degrees(lat: float, east_m: float, north_m: float
                      ) -> tuple[float, float]:
    """Small offsets in metres -> degrees of (lon, lat) near `lat`.

    A local flat-earth approximation, which is fine for fixtures a few hundred
    metres across and is never used by the importer itself -- that goes through
    pyproj.
    """
    dlat = north_m / 111_320.0
    dlon = east_m / (111_320.0 * math.cos(math.radians(lat)))
    return dlon, dlat


def _ring(center_lon: float, center_lat: float, half_m: float,
          offset_e: float = 0.0, offset_n: float = 0.0
          ) -> list[dict[str, float]]:
    corners = [(-half_m, -half_m), (half_m, -half_m), (half_m, half_m),
               (-half_m, half_m), (-half_m, -half_m)]
    out = []
    for east, north in corners:
        dlon, dlat = metres_to_degrees(center_lat, east + offset_e,
                                       north + offset_n)
        out.append({"lon": center_lon + dlon, "lat": center_lat + dlat})
    return out


def square_way(way_id: int, center_lon: float, center_lat: float,
               half_m: float = 30.0, tags: dict[str, str] | None = None,
               offset_e: float = 0.0, offset_n: float = 0.0) -> dict[str, Any]:
    """One square `building` way, Overpass `out geom` shape."""
    return {
        "type": "way", "id": int(way_id),
        "tags": {"building": "yes", **(tags or {})},
        "geometry": _ring(center_lon, center_lat, half_m, offset_e, offset_n),
    }


def multipolygon_relation(relation_id: int, center_lon: float, center_lat: float,
                          outer_half_m: float = 60.0, inner_half_m: float = 20.0,
                          tags: dict[str, str] | None = None,
                          offset_e: float = 0.0, offset_n: float = 0.0
                          ) -> dict[str, Any]:
    """A building relation with one outer ring and one hole."""
    return {
        "type": "relation", "id": int(relation_id),
        "tags": {"building": "yes", "type": "multipolygon", **(tags or {})},
        "members": [
            {"type": "way", "ref": 900_001, "role": "outer",
             "geometry": _ring(center_lon, center_lat, outer_half_m,
                               offset_e, offset_n)},
            {"type": "way", "ref": 900_002, "role": "inner",
             "geometry": _ring(center_lon, center_lat, inner_half_m,
                               offset_e, offset_n)},
        ],
    }


def overpass_document(elements: Sequence[dict[str, Any]]) -> bytes:
    """Wrap elements in an Overpass-shaped response, as raw bytes."""
    return json.dumps({
        "version": 0.6, "generator": "fixture",
        "osm3s": {"timestamp_osm_base": "2026-01-01T00:00:00Z"},
        "elements": list(elements),
    }).encode("utf-8")


def write_geotiff(path: Path, elevation: np.ndarray, *, epsg: int,
                  west: float, south: float, pixel_m: float,
                  nodata: float | None = None) -> Path:
    """Write a tiny north-up GeoTIFF in a projected CRS.

    `elevation` is indexed (row, col) with row 0 at the NORTH edge, which is the
    raster convention the importer flips back to the planner's y-up grid.
    """
    import rasterio
    from rasterio.transform import from_origin

    rows, cols = elevation.shape
    north = south + rows * pixel_m
    transform = from_origin(west, north, pixel_m, pixel_m)
    profile = {
        "driver": "GTiff", "height": rows, "width": cols, "count": 1,
        "dtype": "float32", "crs": f"EPSG:{epsg}", "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = float(nodata)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(elevation.astype(np.float32), 1)
    return path
