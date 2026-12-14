"""Pytest bootstrap: make the project root importable and expose shared fixtures."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config() -> dict[str, Any]:
    """The real configs/default.yaml, parsed."""
    import yaml

    path = PROJECT_ROOT / "configs" / "default.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Stage 1 fixtures
#
# Tests run on a 400 x 400 x 120 m city at 10 m resolution (40 x 40 x 12 =
# 19 200 voxels) instead of the production 2 km map, so the whole suite stays
# under a couple of seconds while exercising exactly the same code paths.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def small_env_config(config: dict[str, Any]) -> dict[str, Any]:
    """A scaled-down copy of the real config, small enough for fast tests."""
    cfg = copy.deepcopy(config)
    environment = cfg["environment"]
    environment["map"].update({"size_x": 400.0, "size_y": 400.0, "size_z": 120.0,
                               "voxel_size": 10.0})
    environment["buildings"].update({"block_size": 100.0, "street_width": 20.0,
                                     "fill_ratio": 0.55, "footprint_min": 15.0,
                                     "footprint_max": 35.0, "height_min": 15.0,
                                     "height_max": 90.0})
    environment["buildings"]["tall_zone"].update({"enabled": True, "radius": 120.0})
    environment["terrain"].update({"max_relief": 25.0})
    environment["dynamic_obstacles"].update({"count": 4, "altitude_min": 40.0,
                                             "altitude_max": 110.0})
    return cfg


@pytest.fixture(scope="session")
def small_spec(small_env_config: dict[str, Any]):
    from environment.voxel_map import VoxelGridSpec

    return VoxelGridSpec.from_config(small_env_config["environment"]["map"])


@pytest.fixture(scope="session")
def small_city(small_env_config: dict[str, Any]):
    """One fully generated small city, shared by every read-only test."""
    from environment.city_generator import CityGenerator

    return CityGenerator.from_config(small_env_config).generate(seed=2026)


# --------------------------------------------------------------------------- #
# Stage 2 fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def energy_model(config: dict[str, Any]):
    """The energy model built from the real config (stateless, safe to share)."""
    from uav.energy_model import EnergyModel

    return EnergyModel.from_config(config)


# --------------------------------------------------------------------------- #
# Stage 3 fixtures
#
# The small city is only 400 m across, so the depots have to move inside it.
# Fleet and task objects are MUTABLE, so they are handed out through a factory
# rather than as a shared fixture -- one test's assignment must never leak into
# the next one's starting state.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def stage3_config(small_env_config: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(small_env_config)
    cfg["uav"]["fleet_size"] = 5
    cfg["uav"]["depots"]["count"] = 2
    cfg["uav"]["depots"]["positions"] = [[80.0, 80.0, 0.0], [320.0, 320.0, 0.0]]
    cfg["tasks"]["count"] = 10
    cfg["tasks"]["generation"].update({"min_separation": 40.0, "border_margin": 40.0})
    return cfg


@pytest.fixture(scope="session")
def stage3_city(stage3_config: dict[str, Any]):
    from environment.city_generator import CityGenerator

    return CityGenerator.from_config(stage3_config).generate(seed=31)


@pytest.fixture(scope="session")
def make_execution_setup(stage3_config: dict[str, Any], stage3_city):
    """Factory returning a FRESH end-to-end Stage-5 setup per call.

    Shares the generated city and the constraint grids (both read-only) but rebuilds
    every mutable object, so one test's episode cannot leak into the next.
    """
    import numpy as np

    from execution.delivery_manager import DeliveryConfig, DeliveryManager
    from execution.simulator import Simulator
    from planner.constraints import ConstraintChecker
    from planner.path_planner import PathPlanner
    from task_planning import MultiUAVManager, TaskManager
    from uav.energy_model import EnergyModel

    def factory(tasks: int = 3, fleet: int = 2, seed: int = 11,
                variant: str = "astar", **config_overrides: Any):
        cfg = copy.deepcopy(stage3_config)
        cfg["uav"]["fleet_size"] = int(fleet)
        for dotted, value in config_overrides.items():
            node: Any = cfg
            parts = dotted.split(".")
            for key in parts[:-1]:
                node = node[key]
            node[parts[-1]] = value

        model = EnergyModel.from_config(cfg)
        checker = ConstraintChecker.from_config(
            cfg, stage3_city.voxel_map, model, stage3_city.obstacles
        )
        fleet_manager = MultiUAVManager.from_config(cfg)
        task_manager = TaskManager.generate(
            cfg, stage3_city.voxel_map, fleet_manager.depots,
            rng=np.random.default_rng(seed), count=int(tasks),
        )
        planner = PathPlanner.from_config(
            cfg, stage3_city.voxel_map, model, checker,
            stage3_city.obstacles, variant=variant,
        )
        manager = DeliveryManager(stage3_city, model, planner,
                                  DeliveryConfig.from_config(cfg))
        simulator = Simulator.from_config(cfg, stage3_city, model, manager)
        return {
            "cfg": cfg,
            "scenario": stage3_city,
            "model": model,
            "fleet": fleet_manager,
            "tasks": task_manager,
            "planner": planner,
            "manager": manager,
            "simulator": simulator,
        }

    return factory


@pytest.fixture(scope="session")
def make_scenario(stage3_config: dict[str, Any], stage3_city):
    """Factory returning a FRESH (cfg, fleet, task_manager) triple per call."""
    import numpy as np

    from task_planning import MultiUAVManager, TaskManager

    def factory(tasks: int = 10, fleet: int = 5, seed: int = 7):
        cfg = copy.deepcopy(stage3_config)
        cfg["uav"]["fleet_size"] = int(fleet)
        fleet_manager = MultiUAVManager.from_config(cfg)
        task_manager = TaskManager.generate(
            cfg,
            stage3_city.voxel_map,
            fleet_manager.depots,
            rng=np.random.default_rng(seed),
            count=int(tasks),
        )
        return cfg, fleet_manager, task_manager

    return factory
