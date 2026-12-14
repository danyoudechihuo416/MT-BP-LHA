"""
environment/real_city/tiles.py
------------------------------
A concrete DEM source: the public AWS "elevation-tiles-prod" GeoTIFF pyramid.

Chosen because it needs no API key and no account, which keeps the smoke test
reproducible by anyone reading the paper. The tiles are a published blend of
SRTM, NED and other national datasets, served in EPSG:3857 with elevations in
metres and `-32768` as nodata.

This module only ACQUIRES and mosaics tiles. The reprojection onto the planner
grid, the nodata policy and the unit assertion all stay in `RasterDEM`, so there
is exactly one raster path regardless of where the raster came from.

Nothing here is imported by the offline test matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

__all__ = ["TileSource", "tiles_for_bbox", "fetch_dem_mosaic"]

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/geotiff/{z}/{x}/{y}.tif"
USER_AGENT = ("MT-BP-LHA-research/0.1 "
              "(academic multi-UAV path-planning study)")


@dataclass(frozen=True)
class TileSource:
    """Provenance of the tile pyramid, recorded with every fetch."""

    provider: str = "AWS Open Data: elevation-tiles-prod"
    product: str = "Terrain Tiles (SRTM/NED blend), GeoTIFF pyramid"
    url_template: str = TILE_URL
    crs: str = "EPSG:3857"
    vertical_unit: str = "metre"
    nodata: float = -32768.0
    licence: str = "public domain / source-specific; see AWS Open Data registry"


def _deg_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Slippy-map tile containing a lat/lon at `zoom`."""
    n = 2 ** int(zoom)
    x = int((lon + 180.0) / 360.0 * n)
    rad = math.radians(max(min(lat, 85.05112878), -85.05112878))
    y = int((1.0 - math.asinh(math.tan(rad)) / math.pi) / 2.0 * n)
    return max(0, min(x, n - 1)), max(0, min(y, n - 1))


def tiles_for_bbox(bbox: Iterable[float], zoom: int = 12
                   ) -> list[tuple[int, int, int]]:
    """Every (z, x, y) tile covering `bbox` = (south, west, north, east)."""
    south, west, north, east = (float(v) for v in bbox)
    x0, y0 = _deg_to_tile(north, west, zoom)      # north-west corner
    x1, y1 = _deg_to_tile(south, east, zoom)      # south-east corner
    return [(int(zoom), x, y)
            for x in range(min(x0, x1), max(x0, x1) + 1)
            for y in range(min(y0, y1), max(y0, y1) + 1)]


def fetch_dem_mosaic(bbox: Iterable[float], destination: Path,
                     zoom: int = 12, timeout_s: float = 120.0,
                     session=None) -> tuple[Path, list[dict]]:
    """Download the tiles covering `bbox` and merge them into one GeoTIFF.

    Returns the mosaic path and one provenance entry per tile, each carrying the
    tile id and the SHA256 of the bytes actually received -- a filename alone
    would not identify which pyramid build produced them.
    """
    import rasterio
    import requests
    from rasterio.merge import merge

    from .cache import sha256_bytes

    session = session or requests.Session()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = destination.parent
    records: list[dict] = []
    paths: list[Path] = []

    for z, x, y in tiles_for_bbox(bbox, zoom):
        url = TILE_URL.format(z=z, x=x, y=y)
        response = session.get(url, timeout=timeout_s,
                               headers={"User-Agent": USER_AGENT})
        if response.status_code != 200:
            raise RuntimeError(
                f"DEM tile {z}/{x}/{y} returned HTTP {response.status_code}")
        payload = response.content
        tile_path = raw_dir / f"tile_{z}_{x}_{y}.tif"
        tile_path.write_bytes(payload)
        paths.append(tile_path)
        records.append({
            "tile_id": f"{z}/{x}/{y}", "url": url,
            "sha256": sha256_bytes(payload), "bytes": len(payload),
        })

    if not paths:
        raise RuntimeError(f"no DEM tiles cover bbox {tuple(bbox)}")

    datasets = [rasterio.open(p) for p in paths]
    try:
        mosaic, transform = merge(datasets)
        profile = datasets[0].profile
        profile.update(height=mosaic.shape[1], width=mosaic.shape[2],
                       transform=transform, count=1, driver="GTiff")
        with rasterio.open(destination, "w", **profile) as out:
            out.write(mosaic[0], 1)
    finally:
        for dataset in datasets:
            dataset.close()
    return destination, records
