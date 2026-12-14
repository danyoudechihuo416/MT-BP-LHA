"""
environment/real_city/config.py
-------------------------------
City records, frozen policies and cache identity for the real-city importer.

One code path serves all three cities: everything that differs between Shenzhen,
Chongqing and Shanghai is DATA in `CityRecord`, never a branch. There is no
`ShenzhenImporter`.

The two policies frozen here are the ones that would otherwise drift silently.

Building height priority (frozen, in this order)
------------------------------------------------
1. `osm_height`    - an explicit OSM `height` tag, parsed in metres;
2. `osm_levels`    - OSM `building:levels` x `floor_height_m`;
3. `gba_estimated` - a GlobalBuildingAtlas satellite-derived estimate;
4. `fallback`      - a deterministic configured `fallback_height_m`.

Level 3 arrived at Stage 12-B and the order was fixed before any city was
compared. GBA heights are ESTIMATES, never ground truth (see `gba.py`).

Nothing is randomised at import time. The fallback is a single configured
constant, it is applied identically to every feature that reaches it, and the
count of features resolved by each rule is reported so a reader can see how much
of a city rests on the fallback.

Vertical datum (frozen)
-----------------------
The planner's z is ABSOLUTE elevation sharing one datum with `terrain_height`:
`altitude(iz) = origin_z + (iz + 0.5) * voxel_size` and
`agl = altitude - terrain_height[x, y]`. `min_agl` is relative, `max_altitude` is
absolute.

That last asymmetry is the whole reason `origin_z` is chosen per city. With the
synthetic default (`origin_z = 0`, `max_altitude = 150`) a Chongqing import whose
terrain sits 200-400 m above sea level would produce an EMPTY flyable band -- not
a crash, just a map nothing can fly in. So the importer sets

    origin_z     = floor(min DEM elevation over the extent)   [the local datum]
    max_altitude = origin_z + ceiling_agl_m

which keeps every existing semantic untouched and merely places the grid's floor
at the city's own lowest ground. `size_z` then spans the usable band.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = ["CityRecord", "HeightPolicy", "TerrainPolicy", "ImportSpec",
           "CITY_RECORDS", "city_record", "utm_epsg", "cache_identity",
           "HEIGHT_SOURCES"]

#: Every way a building height can be resolved, IN PRIORITY ORDER. Frozen at
#: Stage 12-B before any comparative city result was inspected. Reported as
#: fractions so "how much of this city is an estimate" is always visible.
HEIGHT_SOURCES = ("osm_height", "osm_levels", "gba_estimated", "fallback")


@dataclass(frozen=True)
class CityRecord:
    """Everything that differs between the three cities. Data, not code."""

    key: str
    display_name: str
    center_lat: float
    center_lon: float
    extent_m: float
    #: Descriptive only. Stage 12-A must not encode these as assumptions -- the
    #: imported data decides the actual density, height distribution and relief.
    morphology_note: str

    def __post_init__(self) -> None:
        if not -90.0 <= self.center_lat <= 90.0:
            raise ValueError(f"{self.key}: latitude {self.center_lat} out of range")
        if not -180.0 <= self.center_lon <= 180.0:
            raise ValueError(f"{self.key}: longitude {self.center_lon} out of range")
        if self.extent_m <= 0.0:
            raise ValueError(f"{self.key}: extent must be positive")


def utm_epsg(lat: float, lon: float) -> int:
    """EPSG code of the WGS84/UTM zone containing this point.

    Each city gets its OWN zone rather than one shared projected CRS: UTM is
    conformal and its scale error stays under roughly 1 m/km near the central
    meridian, but the three cities span 15 degrees of longitude, so forcing them
    into one zone would push Shanghai and Chongqing far off-meridian and distort
    the metric geometry the planner treats as exact.
    """
    zone = int(math.floor((float(lon) + 180.0) / 6.0)) + 1
    zone = min(max(zone, 1), 60)
    return (32600 if float(lat) >= 0.0 else 32700) + zone


#: The target cities. Centres and extents mirror `configs/default.yaml
#: § real_city`, which registered the first three before any importer existed.
#: Stage 15 adds three more as DATA, never as a branch -- the importer is one
#: shared path and `CityGenerator` is untouched (the Stage 12-A rule).
#:
#: Adding a centre coordinate and a CRS is not importing a city: it reads no
#: OSM, no DEM and no allocator outcome. Beijing and Chengdu stay SEALED under
#: `experiments/manifests/stage15_city_split.json`, whose own rule permits a CRS
#: check and forbids everything else.
CITY_RECORDS: dict[str, CityRecord] = {
    "shenzhen": CityRecord(
        key="shenzhen", display_name="Shenzhen", center_lat=22.5431,
        center_lon=114.0579, extent_m=4000.0,
        morphology_note="dense coastal high-rise (descriptive only)"),
    "chongqing": CityRecord(
        key="chongqing", display_name="Chongqing", center_lat=29.5630,
        center_lon=106.5516, extent_m=4000.0,
        morphology_note="strong terrain relief (descriptive only)"),
    "shanghai": CityRecord(
        key="shanghai", display_name="Shanghai", center_lat=31.2304,
        center_lon=121.4737, extent_m=4000.0,
        morphology_note="large dense relatively flat metropolis (descriptive only)"),
    # ---- Stage 15 roles. Coordinates as frozen in stage15_city_split.json. ---
    "guangzhou": CityRecord(
        key="guangzhou", display_name="Guangzhou", center_lat=23.1291,
        center_lon=113.2644, extent_m=4000.0,
        morphology_note="Stage 15 VALIDATION city (descriptive only)"),
    "beijing": CityRecord(
        key="beijing", display_name="Beijing", center_lat=39.9042,
        center_lon=116.4074, extent_m=4000.0,
        morphology_note="Stage 15 SEALED TEST city (descriptive only)"),
    "chengdu": CityRecord(
        key="chengdu", display_name="Chengdu", center_lat=30.5728,
        center_lon=104.0668, extent_m=4000.0,
        morphology_note="Stage 15 SEALED TEST city (descriptive only)"),
}


def city_record(key: str, cfg: Mapping[str, Any] | None = None) -> CityRecord:
    """Look a city up, letting config override the built-in centre and extent."""
    name = str(key).strip().lower()
    if name not in CITY_RECORDS:
        raise KeyError(
            f"unknown city {key!r}; known cities are {sorted(CITY_RECORDS)}")
    base = CITY_RECORDS[name]
    cities = ((cfg or {}).get("real_city", {}) or {}).get("cities", {}) or {}
    override = cities.get(name)
    if not override:
        return base
    return CityRecord(
        key=base.key,
        display_name=str(override.get("display_name", base.display_name)),
        center_lat=float(override.get("center_lat", base.center_lat)),
        center_lon=float(override.get("center_lon", base.center_lon)),
        extent_m=float(override.get("extent_m", base.extent_m)),
        morphology_note=str(override.get("note", base.morphology_note)),
    )


@dataclass(frozen=True)
class HeightPolicy:
    """The frozen building-height resolution rule. See the module docstring."""

    floor_height_m: float = 3.0
    fallback_height_m: float = 9.0
    min_height_m: float = 2.0
    max_height_m: float = 700.0

    def __post_init__(self) -> None:
        for name in ("floor_height_m", "fallback_height_m", "min_height_m"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.max_height_m <= self.min_height_m:
            raise ValueError("max_height_m must exceed min_height_m")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None = None) -> "HeightPolicy":
        osm = ((cfg or {}).get("real_city", {}) or {}).get("osm", {}) or {}
        return cls(
            floor_height_m=float(osm.get("default_floor_height", 3.0)),
            fallback_height_m=float(osm.get("fallback_height", 9.0)),
            min_height_m=float(osm.get("min_height", 2.0)),
            max_height_m=float(osm.get("max_height", 700.0)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "priority": list(HEIGHT_SOURCES),
            "floor_height_m": self.floor_height_m,
            "fallback_height_m": self.fallback_height_m,
            "clamp_m": [self.min_height_m, self.max_height_m],
            "randomised": False,
        }


@dataclass(frozen=True)
class TerrainPolicy:
    """What to do about DEM gaps. Never 'silently substitute zero'."""

    #: `nearest` fills a nodata cell from the closest valid cell in the clipped
    #: window. `fail` refuses the import. There is deliberately no `zero`: a sea
    #: -level plateau punched into Chongqing would look like a valid map.
    missing_data: str = "nearest"
    #: Refuse the import when more than this fraction of the window is nodata --
    #: at that point "interpolated" stops being an honest description.
    max_nodata_fraction: float = 0.20
    vertical_unit: str = "metre"

    def __post_init__(self) -> None:
        if self.missing_data not in ("nearest", "fail"):
            raise ValueError(
                f"missing_data must be 'nearest' or 'fail', got "
                f"{self.missing_data!r}; 'zero' is deliberately not an option")
        if not 0.0 <= self.max_nodata_fraction <= 1.0:
            raise ValueError("max_nodata_fraction must be in [0, 1]")
        if self.vertical_unit != "metre":
            raise ValueError(
                f"vertical_unit {self.vertical_unit!r} is not supported; the "
                "planner works in metres throughout")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None = None) -> "TerrainPolicy":
        dem = ((cfg or {}).get("real_city", {}) or {}).get("dem", {}) or {}
        return cls(
            missing_data=str(dem.get("missing_data", "nearest")),
            max_nodata_fraction=float(dem.get("max_nodata_fraction", 0.20)),
            vertical_unit=str(dem.get("vertical_unit", "metre")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {"missing_data": self.missing_data,
                "max_nodata_fraction": self.max_nodata_fraction,
                "vertical_unit": self.vertical_unit}


@dataclass
class ImportSpec:
    """One fully-resolved import request: city, geometry, policies."""

    city: CityRecord
    voxel_size: float = 10.0
    #: Usable airspace measured from the local datum, NOT from sea level.
    ceiling_agl_m: float = 200.0
    min_agl_m: float = 30.0
    building_clearance_m: float = 10.0
    height_policy: HeightPolicy = field(default_factory=HeightPolicy)
    terrain_policy: TerrainPolicy = field(default_factory=TerrainPolicy)
    importer_version: str = "stage12a.1"

    def __post_init__(self) -> None:
        if self.voxel_size <= 0.0:
            raise ValueError("voxel_size must be positive")
        cells = self.city.extent_m / self.voxel_size
        if abs(cells - round(cells)) > 1e-9:
            raise ValueError(
                f"extent {self.city.extent_m} is not a whole number of "
                f"{self.voxel_size} m voxels")
        if self.ceiling_agl_m <= self.min_agl_m:
            raise ValueError("ceiling_agl_m must exceed min_agl_m")

    @property
    def epsg(self) -> int:
        return utm_epsg(self.city.center_lat, self.city.center_lon)

    @property
    def cells(self) -> int:
        return int(round(self.city.extent_m / self.voxel_size))

    def as_dict(self) -> dict[str, Any]:
        return {
            "city": self.city.key,
            "center_lat": self.city.center_lat,
            "center_lon": self.city.center_lon,
            "extent_m": self.city.extent_m,
            "voxel_size": self.voxel_size,
            "cells": self.cells,
            "ceiling_agl_m": self.ceiling_agl_m,
            "min_agl_m": self.min_agl_m,
            "building_clearance_m": self.building_clearance_m,
            "source_crs": "EPSG:4326",
            "projected_crs": f"EPSG:{self.epsg}",
            "height_policy": self.height_policy.as_dict(),
            "terrain_policy": self.terrain_policy.as_dict(),
            "importer_version": self.importer_version,
        }


def cache_identity(spec: ImportSpec, source_hashes: Mapping[str, str]) -> str:
    """Identity of a PROCESSED artefact, for invalidation.

    Deliberately covers extent, CRS, voxel size, both policies and the raw source
    hashes, so a processed map cannot survive a change to any input that would
    alter it. Anything omitted here becomes a stale-cache bug that reads as a
    data anomaly months later.
    """
    payload = {"spec": spec.as_dict(),
               "sources": {k: source_hashes[k] for k in sorted(source_hashes)}}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
