"""
environment/real_city/pipeline.py
---------------------------------
The one shared import path for all three cities.

Shenzhen, Chongqing and Shanghai differ only by `CityRecord` data -- centre,
extent, and therefore UTM zone. There is no per-city branch anywhere in this
module, and the morphology notes in `config.CITY_RECORDS` are descriptive: the
imported data decides the actual density, height distribution and relief, and the
quality report states what was actually found rather than what was expected.

The importer adapts external data TO the existing environment and planner
semantics. It does not change them. Where real data does not fit, the mismatch is
reported rather than papered over -- see `VerticalDatum` below, which is the one
place a real city genuinely does not fit the synthetic defaults.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .config import ImportSpec
from .crs import build_frame
from .dem import DEMProvider, DEMSample, sample_to_terrain
from .rasterize import rasterize_buildings, stamp_roofs

__all__ = ["VerticalDatum", "CityImport", "import_city", "resolve_datum",
           "datum_shifted_obstacle_config"]


@dataclass(frozen=True)
class VerticalDatum:
    """How a real city's elevations are placed into the planner's absolute z.

    The planner's z is ABSOLUTE and shares one datum with `terrain_height`:

        altitude(iz) = origin_z + (iz + 0.5) * voxel_size
        agl          = altitude - terrain_height[x, y]
        flyable      = free AND agl >= min_agl AND altitude <= max_altitude

    `min_agl` is relative to the ground; `max_altitude` is absolute. That
    asymmetry is fine on synthetic maps, whose terrain sits near zero, and it
    breaks on a real city: Chongqing's ground is a few hundred metres above sea
    level, so the synthetic default `max_altitude = 150` would leave the flyable
    band EMPTY -- a map that builds successfully and that nothing can fly in.

    The fix is a datum choice, not a semantic change. `origin_z` is placed at the
    city's own lowest ground, and `max_altitude` is derived from it:

        origin_z     = floor(min DEM elevation) - voxel_size
        max_altitude = origin_z + ceiling_agl_m

    Every existing formula is untouched; the grid floor simply sits under the
    city instead of under sea level.
    """

    origin_z: float
    size_z: float
    max_altitude: float
    min_agl: float
    min_terrain_m: float
    max_terrain_m: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "convention": "z is ABSOLUTE elevation, shared datum with terrain",
            "altitude_of_layer": "origin_z + (iz + 0.5) * voxel_size",
            "agl": "altitude - terrain_height[x, y]",
            "origin_z": self.origin_z,
            "size_z": self.size_z,
            "max_altitude_absolute": self.max_altitude,
            "min_agl_relative": self.min_agl,
            "terrain_min_m": self.min_terrain_m,
            "terrain_max_m": self.max_terrain_m,
            "why_origin_z_is_not_zero": (
                "max_altitude is absolute while min_agl is relative; anchoring "
                "the grid floor to the city's lowest ground keeps the flyable "
                "band non-empty on high terrain without changing any planner "
                "formula"),
        }


def resolve_datum(sample: DEMSample, spec: ImportSpec) -> VerticalDatum:
    """Place the grid floor under the city and derive the absolute ceiling."""
    floor = math.floor(sample.min) - spec.voxel_size
    # The band must clear the highest ground plus the minimum AGL, or high
    # columns would have no legal voxel at all.
    needed = (sample.max + spec.ceiling_agl_m) - floor
    size_z = math.ceil(needed / spec.voxel_size) * spec.voxel_size
    return VerticalDatum(
        origin_z=float(floor), size_z=float(size_z),
        max_altitude=float(floor + size_z), min_agl=float(spec.min_agl_m),
        min_terrain_m=sample.min, max_terrain_m=sample.max)


def datum_shifted_obstacle_config(obstacle_cfg: dict[str, Any],
                                  datum: VerticalDatum) -> dict[str, Any]:
    """Re-express the dynamic-obstacle altitude band in the city's local datum.

    `DynamicObstacleManager.from_config` reads `altitude_min` / `altitude_max` as
    ABSOLUTE altitudes and clamps them against the grid:

        bounds_min_z = max(origin_z, altitude_min)
        bounds_max_z = min(origin_z + size_z, altitude_max)

    The configured defaults (40 m and 130 m) were written for synthetic maps
    whose ground sits near zero, so they are effectively heights above ground.
    On Chongqing, where `origin_z` is a few hundred metres, the clamp inverts --
    `low > high` -- and `rng.uniform` raises `high - low < 0`. Found by the Stage
    12-A smoke test, and it is the same class of mismatch as `max_altitude`:
    an absolute number authored as if it were relative.

    The fix belongs here, not in `dynamic_obstacle.py`. The importer's job is to
    adapt external data to existing semantics, so the band is shifted by the same
    datum every other vertical quantity uses, and `from_config` keeps its meaning
    exactly.
    """
    shifted = dict(obstacle_cfg or {})
    if not shifted.get("enabled", False):
        return shifted
    low = float(shifted.get("altitude_min", 40.0)) + datum.origin_z
    high = float(shifted.get("altitude_max", 130.0)) + datum.origin_z
    ceiling = datum.origin_z + datum.size_z
    low = max(low, datum.origin_z)
    high = min(high, ceiling)
    if high <= low:
        raise ValueError(
            f"the dynamic-obstacle band [{low}, {high}] is empty after shifting "
            f"into this city's datum (origin_z={datum.origin_z}, "
            f"ceiling={ceiling}); widen the band or the airspace rather than "
            "silently dropping the obstacles")
    shifted["altitude_min"] = low
    shifted["altitude_max"] = high
    return shifted


@dataclass
class CityImport:
    """A fully imported city: the scenario plus everything needed to judge it."""

    scenario: Any
    frame: Any
    datum: VerticalDatum
    spec: ImportSpec
    dem: DEMSample
    raster: Any
    quality: dict[str, Any]

    @property
    def voxel_map(self):
        return self.scenario.voxel_map


def import_city(spec: ImportSpec, features: Sequence[Any],
                dem_provider: DEMProvider, cfg: dict[str, Any] | None = None,
                seed: int = 0) -> CityImport:
    """Build a `CityScenario` for one city from OSM features and a DEM.

    `features` are already-parsed `BuildingFeature`s and `dem_provider` is any
    `DEMProvider`, so this function never touches the network and the whole
    offline test matrix drives the real pipeline rather than a stub of it.
    """
    from environment.city_generator import CityScenario
    from environment.dynamic_obstacle import DynamicObstacleManager
    from environment.risk_field import RiskField
    from environment.voxel_map import VoxelGridSpec, VoxelMap
    from environment.wind_field import WindField

    cfg = cfg or {}
    frame = build_frame(spec.city, spec.epsg)
    cells = spec.cells

    # 1. terrain first: the datum depends on it, and so does every building base.
    sample = dem_provider.sample(frame, cells, spec.voxel_size,
                                 spec.terrain_policy)
    datum = resolve_datum(sample, spec)

    grid = VoxelGridSpec(
        size_x=spec.city.extent_m, size_y=spec.city.extent_m,
        size_z=datum.size_z, voxel_size=spec.voxel_size,
        origin=(0.0, 0.0, datum.origin_z))
    terrain = sample_to_terrain(sample, grid)

    voxel_map = VoxelMap(grid)
    terrain.stamp_into(voxel_map)

    # 2. buildings, inflated exactly once (see rasterize.py).
    raster = rasterize_buildings(features, frame, grid, terrain,
                                 clearance_m=spec.building_clearance_m)
    stamp_roofs(voxel_map, raster.roof_altitude)

    # 3. the existing wind and risk fields, driven by the real height map.
    rng = np.random.default_rng(int(seed))
    wind_field = WindField.from_config(cfg.get("wind", {}), rng)
    wind_field.stamp_into(voxel_map, raster.building_heights, rng)
    risk_field = RiskField.from_config(cfg.get("risk", {}))
    risk_field.stamp_into(voxel_map, raster.building_heights)

    obstacles = DynamicObstacleManager.from_config(
        datum_shifted_obstacle_config(cfg.get("dynamic_obstacles", {}), datum),
        grid, np.random.default_rng(int(seed) + 1))

    scenario = CityScenario(
        voxel_map=voxel_map, terrain=terrain, buildings=raster.buildings,
        wind_field=wind_field, risk_field=risk_field, obstacles=obstacles,
        building_heights=raster.building_heights, seed=int(seed),
        config_summary={
            "terrain_mode": "dem",
            "building_mode": "osm",
            "building_clearance": spec.building_clearance_m,
            "city": spec.city.key,
            "importer_version": spec.importer_version,
        })

    from .validation import quality_report

    quality = quality_report(spec, frame, datum, sample, raster, scenario)
    return CityImport(scenario=scenario, frame=frame, datum=datum, spec=spec,
                      dem=sample, raster=raster, quality=quality)
