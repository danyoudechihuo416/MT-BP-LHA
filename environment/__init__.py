"""
environment -- 3D urban low-altitude environment (Stage 1).

Voxel map, terrain, buildings, risk, wind field and dynamic obstacles, plus the
random city generator that assembles them into a `CityScenario`.

Typical use::

    from environment import CityGenerator

    scenario = CityGenerator.from_config(cfg).generate(seed=2026)
    scenario.save("outputs/environment")

Only numpy (and PyYAML for metadata) is required here: the environment layer is
deliberately free of torch and scipy so Stage 1 stays cheap to import and test.
"""

from __future__ import annotations

from .building import Building, BuildingGenerator, BuildingGeneratorConfig
from .city_generator import CityGenerator, CityScenario
from .dynamic_obstacle import (
    AABB,
    DynamicObstacle,
    DynamicObstacleManager,
    LinearObstacle,
)
from .risk_field import RiskConfig, RiskField
from .terrain import Terrain, TerrainConfig
from .voxel_map import CHANNEL_NAMES, VoxelGridSpec, VoxelMap
from .wind_field import WindConfig, WindField

__all__ = [
    "AABB",
    "CHANNEL_NAMES",
    "Building",
    "BuildingGenerator",
    "BuildingGeneratorConfig",
    "CityGenerator",
    "CityScenario",
    "DynamicObstacle",
    "DynamicObstacleManager",
    "LinearObstacle",
    "RiskConfig",
    "RiskField",
    "Terrain",
    "TerrainConfig",
    "VoxelGridSpec",
    "VoxelMap",
    "WindConfig",
    "WindField",
]
