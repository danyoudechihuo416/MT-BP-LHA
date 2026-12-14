"""
environment/city_generator.py
-----------------------------
Random city generator: the single entry point that assembles a complete 3D
low-altitude environment from the configuration.

Stage      : 1
Status     : IMPLEMENTED.

    config + seed
        -> Terrain          (2D height field)
        -> [Building]       (street-grid layout, density and height knobs)
        -> RiskField        (ground-risk cost)
        -> WindField        (profile + gusts + wakes)
        -> DynamicObstacleManager
        -> VoxelMap M(x, y, z) with all six channels populated

The result is bundled in a `CityScenario` so that later stages receive the vector
objects (buildings, terrain, wind) alongside the rasterised grid: the planner
works on the grid, but the delivery simulator and the plots want the objects.

Reproducibility: every random draw comes from `numpy.random.default_rng(seed)`,
and each sub-generator gets its own independent child stream, so changing the
number of obstacles cannot shift the buildings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from numpy.typing import NDArray

from .building import Building, BuildingGenerator, BuildingGeneratorConfig
from .dynamic_obstacle import DynamicObstacleManager
from .risk_field import RiskField
from .terrain import Terrain, TerrainConfig
from .voxel_map import VoxelGridSpec, VoxelMap
from .wind_field import WindField

__all__ = ["CityGenerator", "CityScenario"]

FloatArray = NDArray[np.float32]


@dataclass
class CityScenario:
    """A fully built environment instance: raster grid + the objects behind it."""

    voxel_map: VoxelMap
    terrain: Terrain
    buildings: list[Building]
    wind_field: WindField
    risk_field: RiskField
    obstacles: DynamicObstacleManager
    building_heights: FloatArray
    seed: int
    config_summary: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @property
    def spec(self) -> VoxelGridSpec:
        return self.voxel_map.spec

    def flyable_ratio(self, min_agl: float, max_altitude: float) -> float:
        """Fraction of the grid a UAV is actually allowed to occupy."""
        return float(self.voxel_map.flyable_mask(min_agl, max_altitude).mean())

    def metadata(self) -> dict[str, Any]:
        """Everything needed to interpret `voxel.npy`, written to `metadata.yaml`."""
        data = self.voxel_map.metadata()
        data["seed"] = int(self.seed)
        data["buildings"] = BuildingGenerator.summary(self.buildings)
        data["terrain_field"] = self.terrain.summary()
        data["wind_field"] = self.wind_field.summary()
        data["risk_field"] = self.risk_field.summary()
        data["dynamic_obstacles"] = {
            "count": len(self.obstacles),
            "detail": [o.as_dict() for o in self.obstacles],
        }
        data["config"] = self.config_summary
        return data

    def save(self, directory: str | Path, save_npz: bool = False) -> dict[str, Path]:
        """Write `voxel.npy` + `metadata.yaml` into `directory`."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        written["voxel"] = self.voxel_map.save(target / "voxel.npy")
        if save_npz:
            written["voxel_npz"] = self.voxel_map.save(target / "voxel.npz")

        metadata_path = target / "metadata.yaml"
        with metadata_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                self.metadata(),
                handle,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )
        written["metadata"] = metadata_path
        return written

    def __repr__(self) -> str:
        return (
            f"CityScenario(seed={self.seed}, {self.voxel_map!r}, "
            f"{len(self.buildings)} buildings, {len(self.obstacles)} obstacles)"
        )


class CityGenerator:
    """Builds a `CityScenario` from the `environment:` section of the config."""

    def __init__(self, environment_cfg: Mapping[str, Any]) -> None:
        self.cfg = environment_cfg
        self.spec = VoxelGridSpec.from_config(environment_cfg["map"])
        self.terrain_config = TerrainConfig.from_config(environment_cfg.get("terrain", {}))
        self.building_config = BuildingGeneratorConfig.from_config(
            environment_cfg.get("buildings", {})
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "CityGenerator":
        """Accepts either the whole config or just its `environment` section."""
        environment_cfg = cfg["environment"] if "environment" in cfg else cfg
        return cls(environment_cfg)

    # ------------------------------------------------------------------ #
    def generate(self, seed: int = 0) -> CityScenario:
        """Generate one complete environment instance."""
        # Independent child streams: adding obstacles must not move buildings.
        children = np.random.SeedSequence(int(seed)).spawn(4)
        terrain_rng, building_rng, wind_rng, obstacle_rng = (
            np.random.default_rng(child) for child in children
        )

        terrain_mode = str(self.cfg.get("terrain", {}).get("mode", "synthetic"))
        if terrain_mode == "synthetic":
            terrain = Terrain.random(self.spec, self.terrain_config, terrain_rng)
        elif terrain_mode == "flat":
            terrain = Terrain.flat(self.spec, self.terrain_config.base_height)
        else:
            raise NotImplementedError(
                f"terrain mode {terrain_mode!r} arrives in Stage 11 (DEM import); "
                "use 'synthetic' or 'flat' for now"
            )

        building_mode = str(self.cfg.get("buildings", {}).get("mode", "random_city"))
        if building_mode != "random_city":
            raise NotImplementedError(
                f"building mode {building_mode!r} arrives in Stage 11 (OSM import); "
                "use 'random_city' for now"
            )
        generator = BuildingGenerator(self.building_config)
        buildings = generator.generate(self.spec, terrain, building_rng)
        building_heights = BuildingGenerator.height_map(self.spec, buildings)

        voxel_map = VoxelMap(self.spec)
        terrain.stamp_into(voxel_map)
        clearance = float(self.cfg.get("airspace", {}).get("building_clearance", 0.0))
        BuildingGenerator.stamp_into(voxel_map, buildings, clearance=clearance)

        wind_field = WindField.from_config(self.cfg.get("wind", {}), wind_rng)
        wind_field.stamp_into(voxel_map, building_heights, wind_rng)

        risk_field = RiskField.from_config(self.cfg.get("risk", {}))
        risk_field.stamp_into(voxel_map, building_heights)

        obstacles = DynamicObstacleManager.from_config(
            self.cfg.get("dynamic_obstacles", {}), self.spec, obstacle_rng
        )

        return CityScenario(
            voxel_map=voxel_map,
            terrain=terrain,
            buildings=buildings,
            wind_field=wind_field,
            risk_field=risk_field,
            obstacles=obstacles,
            building_heights=building_heights,
            seed=int(seed),
            config_summary={
                "terrain_mode": terrain_mode,
                "building_mode": building_mode,
                "building_clearance": clearance,
                "fill_ratio": self.building_config.fill_ratio,
                "block_size": self.building_config.block_size,
                "height_range": [
                    self.building_config.height_min,
                    self.building_config.height_max,
                ],
                "max_relief": self.terrain_config.max_relief,
                "min_agl": float(self.cfg.get("airspace", {}).get("min_agl", 0.0)),
                "max_altitude": float(
                    self.cfg.get("airspace", {}).get("max_altitude", self.spec.size_z)
                ),
            },
        )

    def __repr__(self) -> str:
        return f"CityGenerator({self.spec.nx}x{self.spec.ny}x{self.spec.nz})"
