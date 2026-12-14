"""
environment/real_city/rasterize.py
----------------------------------
OSM footprints -> the project's existing voxel occupancy model.

Two things here are easy to get wrong and both would be invisible afterwards.

Inflation, applied exactly once
-------------------------------
The synthetic pipeline inflates buildings in exactly one place --
`BuildingGenerator.stamp_into` grows each box by `airspace.building_clearance`
laterally and vertically -- and `ConstraintChecker` LATER dilates the finished
occupancy grid by `safety_clearance`. Those are two different, deliberate stages.

This module reproduces the FIRST and never the second, and it does not pre-grow
the polygons before rasterising them either. Pre-inflating the geometry and then
letting the existing stage inflate again would silently double the safety
envelope: a 10 m clearance becomes 20 m, whole streets stop being flyable, and
the map still looks entirely plausible. `test_no_double_inflation` pins it.

The vertical datum
------------------
A building's occupied interval is `terrain_elevation_at_its_footprint +
height`, not `0 + height`. On Chongqing's relief that distinction is tens of
metres of building, and assuming a flat base would put roofs underground on high
ground and floating slabs on low ground.

`stamp_into` in the synthetic path fills a column from the grid floor up to the
roof (`occupied[..., :iz1] = True`), which composes with `Terrain.stamp_into`
already having filled everything below the surface. This module matches that
behaviour rather than inventing a new one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = ["RasterResult", "rasterize_buildings"]


@dataclass
class RasterResult:
    """The occupancy contribution of the OSM layer, and what it cost."""

    #: (nx, ny) roof altitude in the LOCAL ABSOLUTE datum, -inf where no building.
    roof_altitude: np.ndarray
    #: (nx, ny) building height above its own terrain, 0 where no building.
    building_heights: np.ndarray
    #: The `Building` records for reporting and Stage-7 allocator features.
    buildings: list[Any]
    accepted: int
    rejected: dict[str, int]
    height_sources: dict[str, int]
    clipped_out: int


def _polygon(feature):
    """Shapely polygon for one feature, in planner world metres."""
    from shapely.geometry import Polygon

    return Polygon(feature.exterior, feature.interiors)


def _project_feature(feature, frame):
    """Transform a feature's rings from WGS84 into planner world metres."""
    lon = np.array([p[0] for p in feature.exterior], dtype=np.float64)
    lat = np.array([p[1] for p in feature.exterior], dtype=np.float64)
    x, y = frame.to_world(lon, lat)
    exterior = list(zip(np.asarray(x).tolist(), np.asarray(y).tolist()))
    interiors = []
    for ring in feature.interiors:
        rlon = np.array([p[0] for p in ring], dtype=np.float64)
        rlat = np.array([p[1] for p in ring], dtype=np.float64)
        rx, ry = frame.to_world(rlon, rlat)
        interiors.append(list(zip(np.asarray(rx).tolist(),
                                  np.asarray(ry).tolist())))
    return exterior, interiors


def rasterize_buildings(features: Sequence[Any], frame, spec, terrain,
                        clearance_m: float = 0.0,
                        min_footprint_cells: float = 0.0) -> RasterResult:
    """Rasterise OSM footprints onto the voxel grid's columns.

    Returns per-column roof altitudes rather than writing occupancy directly, so
    the caller composes terrain and buildings in one place and the "inflate
    exactly once" rule stays checkable.
    """
    from shapely.geometry import Polygon, box
    from shapely.prepared import prep

    from environment.building import Building

    nx, ny = spec.nx, spec.ny
    voxel = float(spec.voxel_size)
    ox, oy = float(spec.origin[0]), float(spec.origin[1])
    extent = box(ox, oy, ox + nx * voxel, oy + ny * voxel)

    roof = np.full((nx, ny), -np.inf, dtype=np.float64)
    heights = np.zeros((nx, ny), dtype=np.float32)
    buildings: list[Any] = []
    rejected = {"invalid_geometry": 0, "empty_after_clip": 0, "below_min_area": 0}
    from .config import HEIGHT_SOURCES

    sources = {name: 0 for name in HEIGHT_SOURCES}
    clipped_out = 0
    accepted = 0

    # Lateral inflation is applied HERE and only here, mirroring
    # BuildingGenerator.stamp_into. ConstraintChecker's safety_clearance dilation
    # is a separate, later stage and is deliberately not duplicated.
    lateral = float(clearance_m)

    for feature in features:
        exterior, interiors = _project_feature(feature, frame)
        try:
            polygon = Polygon(exterior, interiors)
        except Exception:
            rejected["invalid_geometry"] += 1
            continue
        if not polygon.is_valid:
            polygon = polygon.buffer(0.0)            # standard self-touch repair
        if polygon.is_empty or polygon.area <= 0.0:
            rejected["invalid_geometry"] += 1
            continue

        solid = polygon.buffer(lateral) if lateral > 0.0 else polygon
        clipped = solid.intersection(extent)
        if clipped.is_empty:
            clipped_out += 1
            continue
        if clipped.area < min_footprint_cells * voxel * voxel:
            rejected["below_min_area"] += 1
            continue

        # Ground elevation under the footprint: the building sits on the terrain,
        # so its base follows the ground rather than the grid floor.
        min_x, min_y, max_x, max_y = clipped.bounds
        ix0 = max(int(np.floor((min_x - ox) / voxel)), 0)
        ix1 = min(int(np.ceil((max_x - ox) / voxel)), nx)
        iy0 = max(int(np.floor((min_y - oy) / voxel)), 0)
        iy1 = min(int(np.ceil((max_y - oy) / voxel)), ny)
        if ix0 >= ix1 or iy0 >= iy1:
            clipped_out += 1
            continue

        ground = float(terrain.height_at((min_x + max_x) / 2.0,
                                         (min_y + max_y) / 2.0))
        # Vertical clearance too, matching `Building.inflated`, which raises the
        # roof by the same margin it grows the sides by.
        top = ground + float(feature.height_m) + lateral

        tester = prep(clipped)
        centres_x = ox + (np.arange(ix0, ix1) + 0.5) * voxel
        centres_y = oy + (np.arange(iy0, iy1) + 0.5) * voxel
        from shapely.geometry import Point

        covered = 0
        for i, cx in zip(range(ix0, ix1), centres_x):
            for j, cy in zip(range(iy0, iy1), centres_y):
                if not tester.intersects(Point(cx, cy)):
                    continue
                covered += 1
                if top > roof[i, j]:
                    roof[i, j] = top
                if feature.height_m > heights[i, j]:
                    heights[i, j] = np.float32(feature.height_m)

        if covered == 0:
            # A footprint smaller than one voxel falls between the centres. That
            # is a resolution limit, not a parse failure, and it is counted so
            # the quality report can show how much of a city is sub-voxel.
            rejected["below_min_area"] += 1
            continue

        accepted += 1
        sources[feature.height_source] = sources.get(feature.height_source, 0) + 1
        buildings.append(Building(
            building_id=accepted,
            x_min=float(min_x), y_min=float(min_y),
            x_max=float(max_x), y_max=float(max_y),
            height=float(feature.height_m),
            ground_height=ground))

    return RasterResult(roof_altitude=roof, building_heights=heights,
                        buildings=buildings, accepted=accepted,
                        rejected=rejected, height_sources=sources,
                        clipped_out=clipped_out)


def stamp_roofs(voxel_map, roof_altitude: np.ndarray) -> int:
    """Occupy every voxel from the grid floor up to each column's roof.

    Matches `BuildingGenerator.stamp_into`, which fills `[:iz1]` rather than the
    interval above the terrain -- the two compose because `Terrain.stamp_into`
    has already filled everything below the surface.
    """
    altitudes = voxel_map.altitude_grid()
    finite = np.isfinite(roof_altitude)
    if not finite.any():
        return 0
    # searchsorted per column, vectorised: how many z layers sit at or below the
    # roof altitude of that column.
    tops = np.searchsorted(altitudes, roof_altitude[finite], side="right")
    xs, ys = np.nonzero(finite)
    changed = 0
    for x, y, iz1 in zip(xs.tolist(), ys.tolist(), np.asarray(tops).tolist()):
        if iz1 <= 0:
            continue
        column = voxel_map.occupied[x, y, :iz1]
        changed += int((~column).sum())
        column[:] = True
    return changed
