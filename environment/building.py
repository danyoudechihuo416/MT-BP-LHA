"""
environment/building.py
-----------------------
Building model and the random city-block generator.

Stage      : 1
Status     : IMPLEMENTED (synthetic). Stage 11 will add `from_osm_footprint()`.

A `Building` is an axis-aligned rectangular footprint plus a height above the
local ground, which is the level of detail a voxel grid can represent anyway.
`BuildingGenerator` lays buildings out on a street grid so that the result looks
like a city rather than random boxes: blocks separated by streets, a configurable
fill ratio per block (this is the building-density knob), lognormal heights, and
an optional downtown zone whose heights are scaled up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .terrain import Terrain
    from .voxel_map import VoxelGridSpec, VoxelMap

__all__ = ["Building", "BuildingGenerator", "BuildingGeneratorConfig"]

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class Building:
    """One axis-aligned building: footprint `[x_min, y_min, x_max, y_max]` + height."""

    building_id: int
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    height: float
    ground_height: float = 0.0

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError(f"building {self.building_id} has an empty footprint")
        if self.height <= 0.0:
            raise ValueError(f"building {self.building_id} must have positive height")

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max))

    @property
    def footprint(self) -> tuple[float, float, float, float]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    @property
    def footprint_area(self) -> float:
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)

    @property
    def volume(self) -> float:
        return self.footprint_area * self.height

    @property
    def top_altitude(self) -> float:
        """Absolute altitude of the roof (ground elevation + building height)."""
        return self.ground_height + self.height

    def contains_xy(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def contains_point(self, point: Sequence[float]) -> bool:
        return (
            self.contains_xy(float(point[0]), float(point[1]))
            and self.ground_height <= float(point[2]) <= self.top_altitude
        )

    def inflated(self, margin: float) -> "Building":
        """A copy grown by `margin` on every side (used for safety clearance)."""
        return Building(
            building_id=self.building_id,
            x_min=self.x_min - margin,
            y_min=self.y_min - margin,
            x_max=self.x_max + margin,
            y_max=self.y_max + margin,
            height=self.height + margin,
            ground_height=self.ground_height,
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "id": self.building_id,
            "x_min": round(self.x_min, 2),
            "y_min": round(self.y_min, 2),
            "x_max": round(self.x_max, 2),
            "y_max": round(self.y_max, 2),
            "height": round(self.height, 2),
            "ground_height": round(self.ground_height, 2),
        }


@dataclass(frozen=True)
class BuildingGeneratorConfig:
    """Parameters of the random city (`environment.buildings` in YAML)."""

    block_size: float = 200.0
    street_width: float = 30.0
    fill_ratio: float = 0.62
    footprint_min: float = 20.0
    footprint_max: float = 90.0
    height_min: float = 15.0
    height_max: float = 140.0
    height_distribution: str = "lognormal"
    tall_zone_enabled: bool = True
    tall_zone_center_ratio: tuple[float, float] = (0.5, 0.5)
    tall_zone_radius: float = 350.0
    tall_zone_height_scale: float = 1.6

    def __post_init__(self) -> None:
        if not 0.0 <= self.fill_ratio <= 1.0:
            raise ValueError(f"fill_ratio must lie in [0, 1], got {self.fill_ratio}")
        if self.footprint_min <= 0.0 or self.footprint_max < self.footprint_min:
            raise ValueError("footprint_min/max are inconsistent")
        if self.height_min <= 0.0 or self.height_max < self.height_min:
            raise ValueError("height_min/max are inconsistent")
        if self.block_size <= self.street_width:
            raise ValueError("block_size must exceed street_width")
        if self.height_distribution not in ("uniform", "lognormal"):
            raise ValueError(
                f"unknown height_distribution {self.height_distribution!r}"
            )

    @classmethod
    def from_config(cls, buildings_cfg: Mapping[str, Any]) -> "BuildingGeneratorConfig":
        tall = dict(buildings_cfg.get("tall_zone", {}) or {})
        ratio = tuple(float(v) for v in tall.get("center_ratio", (0.5, 0.5)))
        return cls(
            block_size=float(buildings_cfg.get("block_size", 200.0)),
            street_width=float(buildings_cfg.get("street_width", 30.0)),
            fill_ratio=float(buildings_cfg.get("fill_ratio", 0.62)),
            footprint_min=float(buildings_cfg.get("footprint_min", 20.0)),
            footprint_max=float(buildings_cfg.get("footprint_max", 90.0)),
            height_min=float(buildings_cfg.get("height_min", 15.0)),
            height_max=float(buildings_cfg.get("height_max", 140.0)),
            height_distribution=str(buildings_cfg.get("height_distribution", "lognormal")),
            tall_zone_enabled=bool(tall.get("enabled", False)),
            tall_zone_center_ratio=(ratio[0], ratio[1]),
            tall_zone_radius=float(tall.get("radius", 350.0)),
            tall_zone_height_scale=float(tall.get("height_scale", 1.6)),
        )


class BuildingGenerator:
    """Lays out a random but street-structured set of buildings on the map."""

    def __init__(self, config: BuildingGeneratorConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ #
    # generation
    # ------------------------------------------------------------------ #
    def generate(
        self,
        spec: "VoxelGridSpec",
        terrain: "Terrain",
        rng: np.random.Generator,
    ) -> list[Building]:
        """Generate the building set for one city instance."""
        cfg = self.config
        buildings: list[Building] = []
        next_id = 0

        x0_origin, y0_origin = spec.origin[0], spec.origin[1]
        blocks_x = max(1, int(spec.size_x // cfg.block_size))
        blocks_y = max(1, int(spec.size_y // cfg.block_size))
        half_street = 0.5 * cfg.street_width

        downtown = self._downtown_center(spec)

        for bx in range(blocks_x):
            for by in range(blocks_y):
                block_x0 = x0_origin + bx * cfg.block_size + half_street
                block_y0 = y0_origin + by * cfg.block_size + half_street
                usable = cfg.block_size - cfg.street_width
                if usable <= cfg.footprint_min:
                    continue
                target_area = cfg.fill_ratio * usable * usable
                placed_area = 0.0
                # Bounded attempts: dense blocks need many tries, but never loop forever.
                for _ in range(60):
                    if placed_area >= target_area:
                        break
                    width = float(rng.uniform(cfg.footprint_min,
                                              min(cfg.footprint_max, usable)))
                    depth = float(rng.uniform(cfg.footprint_min,
                                              min(cfg.footprint_max, usable)))
                    x_min = float(rng.uniform(block_x0, block_x0 + usable - width))
                    y_min = float(rng.uniform(block_y0, block_y0 + usable - depth))
                    candidate = (x_min, y_min, x_min + width, y_min + depth)
                    if self._overlaps(candidate, buildings):
                        continue
                    height = self._sample_height(candidate, downtown, rng)
                    center_x = 0.5 * (candidate[0] + candidate[2])
                    center_y = 0.5 * (candidate[1] + candidate[3])
                    buildings.append(
                        Building(
                            building_id=next_id,
                            x_min=candidate[0],
                            y_min=candidate[1],
                            x_max=candidate[2],
                            y_max=candidate[3],
                            height=height,
                            ground_height=terrain.height_at(center_x, center_y),
                        )
                    )
                    next_id += 1
                    placed_area += width * depth
        return buildings

    def _downtown_center(self, spec: "VoxelGridSpec") -> tuple[float, float]:
        ratio = self.config.tall_zone_center_ratio
        return (
            spec.origin[0] + ratio[0] * spec.size_x,
            spec.origin[1] + ratio[1] * spec.size_y,
        )

    def _sample_height(
        self,
        footprint: tuple[float, float, float, float],
        downtown: tuple[float, float],
        rng: np.random.Generator,
    ) -> float:
        cfg = self.config
        if cfg.height_distribution == "uniform":
            height = float(rng.uniform(cfg.height_min, cfg.height_max))
        else:
            # Lognormal shape mapped onto [height_min, height_max]: many mid-rise
            # buildings, a thin tail of tall ones, which matches real cities.
            # The scale is the distribution's 99th percentile, so roughly 1 % of
            # buildings reach `height_max` instead of the range going unused.
            sigma = 0.6
            sample = float(rng.lognormal(mean=0.0, sigma=sigma))
            normalised = min(sample / float(np.exp(sigma * 2.326)), 1.0)
            height = cfg.height_min + normalised * (cfg.height_max - cfg.height_min)

        if cfg.tall_zone_enabled:
            center_x = 0.5 * (footprint[0] + footprint[2])
            center_y = 0.5 * (footprint[1] + footprint[3])
            distance = float(
                np.hypot(center_x - downtown[0], center_y - downtown[1])
            )
            if distance < cfg.tall_zone_radius:
                falloff = 1.0 - distance / cfg.tall_zone_radius
                scale = 1.0 + (cfg.tall_zone_height_scale - 1.0) * falloff
                height *= scale
        return float(min(height, cfg.height_max * cfg.tall_zone_height_scale))

    @staticmethod
    def _overlaps(
        candidate: tuple[float, float, float, float],
        buildings: Sequence[Building],
        gap: float = 5.0,
    ) -> bool:
        cx0, cy0, cx1, cy1 = candidate
        for other in buildings:
            if (
                cx0 - gap < other.x_max
                and cx1 + gap > other.x_min
                and cy0 - gap < other.y_max
                and cy1 + gap > other.y_min
            ):
                return True
        return False

    # ------------------------------------------------------------------ #
    # rasterisation
    # ------------------------------------------------------------------ #
    @staticmethod
    def stamp_into(
        voxel_map: "VoxelMap",
        buildings: Sequence[Building],
        clearance: float = 0.0,
    ) -> None:
        """Mark every voxel inside a building (grown by `clearance`) as occupied."""
        if not buildings:
            return
        spec = voxel_map.spec
        altitudes = voxel_map.altitude_grid()
        for building in buildings:
            solid = building.inflated(clearance) if clearance > 0.0 else building
            ix0 = int(np.floor((solid.x_min - spec.origin[0]) / spec.voxel_size))
            ix1 = int(np.ceil((solid.x_max - spec.origin[0]) / spec.voxel_size))
            iy0 = int(np.floor((solid.y_min - spec.origin[1]) / spec.voxel_size))
            iy1 = int(np.ceil((solid.y_max - spec.origin[1]) / spec.voxel_size))
            ix0, ix1 = max(ix0, 0), min(ix1, spec.nx)
            iy0, iy1 = max(iy0, 0), min(iy1, spec.ny)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            top = solid.top_altitude
            iz1 = int(np.searchsorted(altitudes, top, side="right"))
            if iz1 <= 0:
                continue
            voxel_map.occupied[ix0:ix1, iy0:iy1, :iz1] = True

    @staticmethod
    def height_map(
        spec: "VoxelGridSpec",
        buildings: Sequence[Building],
    ) -> FloatArray:
        """Per-column building height (0 where there is no building) for plots."""
        heights = np.zeros((spec.nx, spec.ny), dtype=np.float32)
        for building in buildings:
            ix0 = max(int(np.floor((building.x_min - spec.origin[0]) / spec.voxel_size)), 0)
            ix1 = min(int(np.ceil((building.x_max - spec.origin[0]) / spec.voxel_size)), spec.nx)
            iy0 = max(int(np.floor((building.y_min - spec.origin[1]) / spec.voxel_size)), 0)
            iy1 = min(int(np.ceil((building.y_max - spec.origin[1]) / spec.voxel_size)), spec.ny)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            np.maximum(
                heights[ix0:ix1, iy0:iy1],
                np.float32(building.height),
                out=heights[ix0:ix1, iy0:iy1],
            )
        return heights

    @staticmethod
    def summary(buildings: Sequence[Building]) -> dict[str, float | int]:
        if not buildings:
            return {"count": 0}
        all_heights = np.array([b.height for b in buildings], dtype=np.float32)
        return {
            "count": len(buildings),
            "height_min": round(float(all_heights.min()), 2),
            "height_max": round(float(all_heights.max()), 2),
            "height_mean": round(float(all_heights.mean()), 2),
            "footprint_area_total": round(
                float(sum(b.footprint_area for b in buildings)), 1
            ),
        }
