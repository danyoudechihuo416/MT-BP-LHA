"""
environment/real_city/validation.py
-----------------------------------
The real-city data-quality report, and the task/depot placement INTERFACE.

The report answers "what did we actually import", not "did it match
expectations". It records what fraction of building heights rest on the frozen
fallback, how much of the DEM window was interpolated, and what the resulting
flyable fraction is -- the numbers a reader of the paper's real-city section
needs in order to judge how much of a city is measured and how much is policy.

`TaskPlacementPolicy` is deliberately an interface with no generator behind it.
Stage 12-A does not create delivery tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = ["quality_report", "TaskPlacementPolicy", "resolve_terminal"]


def quality_report(spec, frame, datum, dem, raster, scenario) -> dict[str, Any]:
    """Everything measured about one imported city."""
    voxel_map = scenario.voxel_map
    grid = voxel_map.spec
    occupied = float(voxel_map.occupied.mean())
    flyable = voxel_map.flyable_mask(datum.min_agl, datum.max_altitude)

    total_features = raster.accepted + sum(raster.rejected.values()) + raster.clipped_out
    sources = raster.height_sources
    resolved = max(sum(sources.values()), 1)

    heights = [b.height for b in scenario.buildings]
    return {
        "city": spec.city.key,
        "display_name": spec.city.display_name,
        "morphology_note_is_descriptive_only": spec.city.morphology_note,
        "requested_area": {
            "extent_m": spec.city.extent_m,
            "area_km2": (spec.city.extent_m / 1000.0) ** 2,
            "center_lat": spec.city.center_lat,
            "center_lon": spec.city.center_lon,
        },
        "crs": frame.as_dict(),
        "vertical": datum.as_dict(),
        "map": {
            "shape": list(voxel_map.shape),
            "voxel_size": grid.voxel_size,
            "origin": list(grid.origin),
            "size_z": grid.size_z,
        },
        "buildings": {
            "source_features": int(total_features),
            "accepted": int(raster.accepted),
            "rejected": {k: int(v) for k, v in raster.rejected.items()},
            "rejected_total": int(sum(raster.rejected.values())),
            "clipped_out_of_extent": int(raster.clipped_out),
            "height_source_counts": {k: int(v) for k, v in sources.items()},
            "explicit_height_fraction": sources.get("osm_height", 0) / resolved,
            "levels_derived_fraction": sources.get("osm_levels", 0) / resolved,
            "gba_estimated_fraction": sources.get("gba_estimated", 0) / resolved,
            "fallback_height_fraction": sources.get("fallback", 0) / resolved,
            "height_min_m": float(min(heights)) if heights else 0.0,
            "height_median_m": float(np.median(heights)) if heights else 0.0,
            "height_max_m": float(max(heights)) if heights else 0.0,
        },
        "terrain": dem.summary(),
        "occupancy": {
            "occupied_voxel_fraction": occupied,
            "flyable_voxel_fraction": float(flyable.mean()),
            "flyable_voxels": int(flyable.sum()),
            "columns_with_a_building": int((raster.building_heights > 0).sum()),
        },
        "policies": {
            "height": spec.height_policy.as_dict(),
            "terrain": spec.terrain_policy.as_dict(),
            "building_clearance_m": spec.building_clearance_m,
            "inflation_note": (
                "building_clearance is applied once during rasterisation, "
                "mirroring BuildingGenerator.stamp_into; ConstraintChecker's "
                "safety_clearance dilation is a separate later stage and is not "
                "duplicated here"),
        },
    }


@dataclass(frozen=True)
class TaskPlacementPolicy:
    """INTERFACE ONLY -- Stage 12-A does not generate real-city tasks.

    Recorded now so the rules are fixed before any city data can influence them:

    1. every depot and task location must RESOLVE, through
       `AStar3D._resolve(point, snap=True, t=t0)`, to a flyable voxel -- the
       authoritative terminal-resolution semantics, the same call
       `PathPlanner.plan_leg` and `evaluation/path_validity.py` use;
    2. a location whose resolution fails is REJECTED, not nudged: Stage 11-C1R
       showed unresolvable goals are a real scenario condition, and quietly
       moving one changes the experiment;
    3. no location may sit inside a building's occupied volume;
    4. OSM building centroids are NOT task locations by themselves -- a centroid
       lands inside the building it came from. A centroid may seed a candidate,
       but the candidate is only accepted once it passes (1) and (3);
    5. the allocator's input schema is unchanged: whatever is produced must feed
       `fleet.to_tokens()` / `tasks.to_tokens()` exactly as the synthetic path
       does, or the sealed Stage-7 checkpoint is being fed features it never saw.
    """

    require_resolvable: bool = True
    reject_unresolvable: bool = True
    forbid_inside_buildings: bool = True
    allow_centroid_seeds: bool = True
    preserve_allocator_schema: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": "INTERFACE ONLY -- no real-city tasks generated in 12-A",
            "resolution": "AStar3D._resolve(point, snap=True, t=t0)",
            "rules": [
                "every terminal must resolve to a flyable voxel",
                "unresolvable locations are rejected, never nudged",
                "no location inside a building's occupied volume",
                "OSM centroids may seed candidates but never bypass validation",
                "allocator input schema unchanged",
            ],
        }


def resolve_terminal(search, point, t0: float = 0.0,
                     dynamic_mode: str | None = None):
    """Resolve a candidate terminal exactly as the search will.

    Thin on purpose: it exists so real-city placement can never drift from the
    planner's own resolution. It installs the dynamic view first, because
    resolving under a stale view is what produced the Stage 11-C1R defect.
    """
    search.prepare_dynamic(t0, dynamic_mode)
    resolved = search._resolve(point, snap=True, t=t0)
    return None if resolved is None else tuple(int(v) for v in resolved)
