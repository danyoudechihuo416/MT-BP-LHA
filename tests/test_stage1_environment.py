"""
Stage 1 unit tests -- 3D urban low-altitude environment.

Covers each class independently and then the assembled city:

  A. VoxelGridSpec / VoxelMap  -- geometry, index round-trips, neighbours,
                                  channel stack, save/load round-trips
  B. Terrain                   -- height field range, interpolation, stamping
  C. Building / BuildingGenerator -- footprint maths, overlap-free layout,
                                  density and height knobs, rasterisation
  D. WindField                 -- profile monotonicity, direction convention,
                                  wake deficit, grid shape
  E. RiskField                 -- range, density response, altitude decay
  F. DynamicObstacle           -- interface contract, purity in t, reflection
  G. CityGenerator             -- determinism, all channels populated, save
  H. visualization             -- the figure actually renders head-less

Deliberately NOT covered here: anything about tasks, allocation or path search.
Those arrive in Stages 3 and 4 with their own suites.

Run with:  pytest -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from environment.building import Building, BuildingGenerator, BuildingGeneratorConfig
from environment.city_generator import CityGenerator
from environment.dynamic_obstacle import (
    AABB,
    DynamicObstacle,
    DynamicObstacleManager,
    LinearObstacle,
)
from environment.noise import fbm_2d, gaussian_blur_2d, unit_vector_from_bearing
from environment.risk_field import RiskField
from environment.terrain import Terrain, TerrainConfig
from environment.voxel_map import CHANNEL_NAMES, VoxelGridSpec, VoxelMap
from environment.wind_field import WindConfig, WindField

TOLERANCE = 1e-4


# =========================================================================== #
# A. VoxelGridSpec / VoxelMap
# =========================================================================== #
def test_spec_shape_matches_extent(small_spec: VoxelGridSpec) -> None:
    assert small_spec.shape == (40, 40, 12)
    assert small_spec.voxel_count == 40 * 40 * 12


def test_spec_rejects_non_multiple_extent() -> None:
    with pytest.raises(ValueError):
        VoxelGridSpec(size_x=95.0, size_y=100.0, size_z=100.0, voxel_size=10.0)


def test_spec_rejects_non_positive_voxel_size() -> None:
    with pytest.raises(ValueError):
        VoxelGridSpec(size_x=100.0, size_y=100.0, size_z=100.0, voxel_size=0.0)


def test_index_world_round_trip(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    for index in [(0, 0, 0), (5, 7, 3), (39, 39, 11)]:
        world = voxel_map.index_to_world(index)
        assert voxel_map.world_to_index(world) == index


def test_voxel_centre_is_offset_by_half_a_voxel(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    centre = voxel_map.index_to_world((0, 0, 0))
    expected = small_spec.voxel_size * 0.5
    assert abs(float(centre[0]) - expected) < TOLERANCE


def test_out_of_bounds_counts_as_occupied(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    assert voxel_map.is_occupied((-1, 0, 0)) is True
    assert voxel_map.is_occupied((0, 0, 0)) is False
    assert not voxel_map.in_bounds((40, 0, 0))


@pytest.mark.parametrize(
    ("connectivity", "expected"),
    [(6, 6), (18, 18), (26, 26)],
)
def test_interior_neighbour_count(small_spec: VoxelGridSpec, connectivity: int,
                                  expected: int) -> None:
    voxel_map = VoxelMap(small_spec)
    assert len(list(voxel_map.neighbors((10, 10, 5), connectivity))) == expected


def test_corner_has_seven_neighbours(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    assert len(list(voxel_map.neighbors((0, 0, 0), 26))) == 7


def test_rejects_unknown_connectivity(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    with pytest.raises(ValueError):
        list(voxel_map.neighbors((1, 1, 1), 27))


def test_channel_stack_shape_and_order(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    voxel_map.occupied[1, 2, 3] = True
    voxel_map.risk[1, 2, 3] = 0.5
    voxel_map.wind[1, 2, 3] = (1.0, -2.0, 0.25)
    voxel_map.terrain_height[1, 2] = 7.0

    stack = voxel_map.to_array()
    assert stack.shape == (6, 40, 40, 12)
    assert CHANNEL_NAMES == ("occupied", "terrain_height", "risk",
                             "wind_x", "wind_y", "wind_z")
    assert stack[0, 1, 2, 3] == 1.0
    assert stack[1, 1, 2, 0] == 7.0        # terrain is constant per column
    assert stack[2, 1, 2, 3] == 0.5
    assert stack[3, 1, 2, 3] == 1.0
    assert stack[4, 1, 2, 3] == -2.0
    assert abs(stack[5, 1, 2, 3] - 0.25) < TOLERANCE


def test_array_round_trip_is_lossless(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    rng = np.random.default_rng(0)
    voxel_map.occupied = rng.random(small_spec.shape) > 0.7
    voxel_map.risk = rng.random(small_spec.shape).astype(np.float32)
    voxel_map.wind = rng.normal(size=(*small_spec.shape, 3)).astype(np.float32)
    voxel_map.terrain_height = rng.random((40, 40)).astype(np.float32) * 30.0

    restored = VoxelMap.from_array(voxel_map.to_array(), small_spec)
    assert np.array_equal(restored.occupied, voxel_map.occupied)
    assert np.allclose(restored.risk, voxel_map.risk)
    assert np.allclose(restored.wind, voxel_map.wind)
    assert np.allclose(restored.terrain_height, voxel_map.terrain_height)


def test_from_array_rejects_wrong_shape(small_spec: VoxelGridSpec) -> None:
    with pytest.raises(ValueError):
        VoxelMap.from_array(np.zeros((6, 2, 2, 2), dtype=np.float32), small_spec)


def test_npz_round_trip_restores_geometry(small_spec: VoxelGridSpec, tmp_path: Path) -> None:
    voxel_map = VoxelMap(small_spec)
    voxel_map.occupied[3, 4, 5] = True
    voxel_map.terrain_height[3, 4] = 12.5
    path = voxel_map.save(tmp_path / "map.npz")
    restored = VoxelMap.load(path)
    assert restored.spec == small_spec
    assert restored.occupied[3, 4, 5]
    assert abs(float(restored.terrain_height[3, 4]) - 12.5) < TOLERANCE


def test_npy_load_requires_a_spec(small_spec: VoxelGridSpec, tmp_path: Path) -> None:
    path = VoxelMap(small_spec).save(tmp_path / "map.npy")
    with pytest.raises(ValueError):
        VoxelMap.load(path)
    assert VoxelMap.load(path, small_spec).shape == small_spec.shape


def test_save_rejects_unknown_extension(small_spec: VoxelGridSpec, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        VoxelMap(small_spec).save(tmp_path / "map.hdf5")


def test_agl_grid_matches_altitude_minus_terrain(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    voxel_map.terrain_height[:] = 20.0
    agl = voxel_map.agl_grid()
    altitudes = voxel_map.altitude_grid()
    assert abs(float(agl[0, 0, 0]) - (float(altitudes[0]) - 20.0)) < TOLERANCE
    assert abs(voxel_map.height_agl((0, 0, 4)) - float(agl[0, 0, 4])) < TOLERANCE


def test_flyable_mask_respects_min_agl_and_ceiling(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    voxel_map.terrain_height[:] = 0.0
    mask = voxel_map.flyable_mask(min_agl=30.0, max_altitude=80.0)
    altitudes = voxel_map.altitude_grid()
    for iz, altitude in enumerate(altitudes):
        expected = 30.0 <= float(altitude) <= 80.0
        assert bool(mask[0, 0, iz]) is expected


def test_ground_index_is_first_free_layer(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    voxel_map.terrain_height[:] = 25.0
    ground = voxel_map.ground_index(0, 0)
    assert voxel_map.height_agl((0, 0, ground)) >= 0.0
    assert voxel_map.height_agl((0, 0, ground - 1)) < 0.0


# =========================================================================== #
# B. Terrain
# =========================================================================== #
def test_random_terrain_respects_relief_bounds(small_spec: VoxelGridSpec) -> None:
    config = TerrainConfig(base_height=5.0, max_relief=40.0, roughness=0.5,
                           smoothing_sigma=1.0)
    terrain = Terrain.random(small_spec, config, np.random.default_rng(1))
    assert terrain.shape == (40, 40)
    assert terrain.min_height >= 5.0 - TOLERANCE
    assert terrain.max_height <= 45.0 + TOLERANCE
    assert terrain.relief > 0.0


def test_flat_terrain_has_no_relief(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.flat(small_spec, height=11.0)
    assert terrain.relief == 0.0
    assert abs(terrain.height_at(123.0, 45.0) - 11.0) < TOLERANCE


def test_terrain_config_validates_roughness() -> None:
    with pytest.raises(ValueError):
        TerrainConfig(roughness=1.5)


def test_terrain_interpolation_matches_cell_centres(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.random(small_spec, TerrainConfig(), np.random.default_rng(2))
    # At a voxel centre, bilinear interpolation must return that cell's value.
    centre_x = small_spec.voxel_size * (7 + 0.5)
    centre_y = small_spec.voxel_size * (11 + 0.5)
    assert abs(terrain.height_at(centre_x, centre_y)
               - terrain.height_at_index(7, 11)) < 1e-3


def test_terrain_queries_clamp_outside_the_map(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.random(small_spec, TerrainConfig(), np.random.default_rng(3))
    assert terrain.height_at(-500.0, -500.0) == terrain.height_at_index(0, 0)
    assert terrain.height_at(1e6, 1e6) == terrain.height_at_index(39, 39)


def test_terrain_stamp_occupies_subsurface_only(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    terrain = Terrain.flat(small_spec, height=25.0)
    terrain.stamp_into(voxel_map)
    altitudes = voxel_map.altitude_grid()
    for iz, altitude in enumerate(altitudes):
        assert bool(voxel_map.occupied[0, 0, iz]) is bool(float(altitude) < 25.0)
    assert abs(float(voxel_map.terrain_height[0, 0]) - 25.0) < TOLERANCE


def test_terrain_stamp_rejects_shape_mismatch(small_spec: VoxelGridSpec) -> None:
    other = VoxelGridSpec(size_x=100.0, size_y=100.0, size_z=100.0, voxel_size=10.0)
    with pytest.raises(ValueError):
        Terrain.flat(other).stamp_into(VoxelMap(small_spec))


# =========================================================================== #
# C. Building and BuildingGenerator
# =========================================================================== #
def test_building_geometry() -> None:
    building = Building(building_id=0, x_min=0.0, y_min=0.0, x_max=20.0,
                        y_max=10.0, height=30.0, ground_height=5.0)
    assert building.footprint_area == 200.0
    assert building.volume == 6000.0
    assert building.top_altitude == 35.0
    assert building.center == (10.0, 5.0)
    assert building.contains_xy(1.0, 1.0)
    assert not building.contains_xy(21.0, 1.0)
    assert building.contains_point((5.0, 5.0, 20.0))
    assert not building.contains_point((5.0, 5.0, 40.0))


def test_building_rejects_degenerate_footprint() -> None:
    with pytest.raises(ValueError):
        Building(building_id=0, x_min=5.0, y_min=0.0, x_max=5.0, y_max=1.0, height=1.0)


def test_building_rejects_non_positive_height() -> None:
    with pytest.raises(ValueError):
        Building(building_id=0, x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0, height=0.0)


def test_inflated_building_grows_on_every_side() -> None:
    building = Building(building_id=0, x_min=10.0, y_min=10.0, x_max=20.0,
                        y_max=20.0, height=30.0)
    grown = building.inflated(5.0)
    assert grown.x_min == 5.0 and grown.x_max == 25.0
    assert grown.y_min == 5.0 and grown.y_max == 25.0
    assert grown.height == 35.0


def test_generated_buildings_do_not_overlap(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.flat(small_spec)
    generator = BuildingGenerator(
        BuildingGeneratorConfig(block_size=100.0, street_width=20.0, fill_ratio=0.6,
                                footprint_min=15.0, footprint_max=35.0,
                                tall_zone_enabled=False)
    )
    buildings = generator.generate(small_spec, terrain, np.random.default_rng(4))
    assert len(buildings) > 0
    for i, a in enumerate(buildings):
        for b in buildings[i + 1:]:
            separated = (
                a.x_max <= b.x_min or b.x_max <= a.x_min
                or a.y_max <= b.y_min or b.y_max <= a.y_min
            )
            assert separated, f"buildings {a.building_id} and {b.building_id} overlap"


def test_higher_fill_ratio_gives_denser_city(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.flat(small_spec)

    def total_area(fill: float) -> float:
        config = BuildingGeneratorConfig(block_size=100.0, street_width=20.0,
                                         fill_ratio=fill, footprint_min=15.0,
                                         footprint_max=30.0, tall_zone_enabled=False)
        buildings = BuildingGenerator(config).generate(
            small_spec, terrain, np.random.default_rng(5)
        )
        return float(sum(b.footprint_area for b in buildings))

    assert total_area(0.15) < total_area(0.75)


def test_height_range_is_respected(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.flat(small_spec)
    config = BuildingGeneratorConfig(block_size=100.0, street_width=20.0,
                                     fill_ratio=0.5, footprint_min=15.0,
                                     footprint_max=30.0, height_min=20.0,
                                     height_max=60.0, height_distribution="uniform",
                                     tall_zone_enabled=False)
    buildings = BuildingGenerator(config).generate(
        small_spec, terrain, np.random.default_rng(6)
    )
    assert buildings
    for building in buildings:
        assert 20.0 - TOLERANCE <= building.height <= 60.0 + TOLERANCE


def test_tall_zone_raises_downtown_heights(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.flat(small_spec)
    base_kwargs = dict(block_size=100.0, street_width=20.0, fill_ratio=0.6,
                       footprint_min=15.0, footprint_max=30.0,
                       height_min=20.0, height_max=60.0,
                       height_distribution="uniform")
    plain = BuildingGenerator(
        BuildingGeneratorConfig(**base_kwargs, tall_zone_enabled=False)
    ).generate(small_spec, terrain, np.random.default_rng(7))
    downtown = BuildingGenerator(
        BuildingGeneratorConfig(**base_kwargs, tall_zone_enabled=True,
                                tall_zone_radius=150.0, tall_zone_height_scale=2.0)
    ).generate(small_spec, terrain, np.random.default_rng(7))
    assert max(b.height for b in downtown) > max(b.height for b in plain)


def test_buildings_sit_on_the_terrain(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.random(small_spec, TerrainConfig(max_relief=30.0),
                             np.random.default_rng(8))
    buildings = BuildingGenerator(
        BuildingGeneratorConfig(block_size=100.0, street_width=20.0, fill_ratio=0.5,
                                footprint_min=15.0, footprint_max=30.0)
    ).generate(small_spec, terrain, np.random.default_rng(9))
    for building in buildings:
        expected = terrain.height_at(*building.center)
        assert abs(building.ground_height - expected) < 1e-3


def test_stamp_marks_building_volume_occupied(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    building = Building(building_id=0, x_min=100.0, y_min=100.0, x_max=140.0,
                        y_max=140.0, height=50.0, ground_height=0.0)
    BuildingGenerator.stamp_into(voxel_map, [building])
    inside = voxel_map.world_to_index((120.0, 120.0, 25.0))
    above = voxel_map.world_to_index((120.0, 120.0, 95.0))
    beside = voxel_map.world_to_index((10.0, 10.0, 25.0))
    assert voxel_map.is_occupied(inside)
    assert not voxel_map.is_occupied(above)
    assert not voxel_map.is_occupied(beside)


def test_clearance_inflates_the_occupied_volume(small_spec: VoxelGridSpec) -> None:
    building = Building(building_id=0, x_min=100.0, y_min=100.0, x_max=140.0,
                        y_max=140.0, height=50.0)
    tight = VoxelMap(small_spec)
    BuildingGenerator.stamp_into(tight, [building], clearance=0.0)
    loose = VoxelMap(small_spec)
    BuildingGenerator.stamp_into(loose, [building], clearance=20.0)
    assert int(loose.occupied.sum()) > int(tight.occupied.sum())


def test_height_map_matches_the_tallest_building_per_column(
    small_spec: VoxelGridSpec,
) -> None:
    buildings = [
        Building(building_id=0, x_min=0.0, y_min=0.0, x_max=40.0, y_max=40.0, height=20.0),
        Building(building_id=1, x_min=20.0, y_min=20.0, x_max=60.0, y_max=60.0, height=50.0),
    ]
    heights = BuildingGenerator.height_map(small_spec, buildings)
    assert abs(float(heights[3, 3]) - 50.0) < TOLERANCE   # overlap region
    assert abs(float(heights[0, 0]) - 20.0) < TOLERANCE
    assert float(heights[30, 30]) == 0.0


def test_building_summary_of_empty_city() -> None:
    assert BuildingGenerator.summary([]) == {"count": 0}


# =========================================================================== #
# D. WindField
# =========================================================================== #
def test_bearing_convention() -> None:
    north = unit_vector_from_bearing(0.0)
    east = unit_vector_from_bearing(90.0)
    assert abs(float(north[1]) - 1.0) < TOLERANCE and abs(float(north[0])) < TOLERANCE
    assert abs(float(east[0]) - 1.0) < TOLERANCE and abs(float(east[1])) < TOLERANCE


def test_power_law_profile_increases_with_height() -> None:
    field = WindField(WindConfig(profile="power_law", reference_speed=6.0,
                                 reference_height=50.0, power_law_exponent=0.16,
                                 gust_enabled=False, wake_enabled=False))
    speeds = [float(np.atleast_1d(field.profile_speed(np.float32(h)))[0])
              for h in (10.0, 50.0, 100.0, 150.0)]
    assert speeds == sorted(speeds)
    assert abs(speeds[1] - 6.0) < 1e-3          # equals reference at ref height


def test_log_profile_increases_with_height() -> None:
    field = WindField(WindConfig(profile="log", reference_speed=6.0,
                                 reference_height=50.0))
    speeds = [float(np.atleast_1d(field.profile_speed(np.float32(h)))[0])
              for h in (5.0, 25.0, 100.0)]
    assert speeds == sorted(speeds)


def test_uniform_profile_is_constant() -> None:
    field = WindField(WindConfig(profile="uniform", reference_speed=4.0))
    for height in (5.0, 50.0, 150.0):
        speed = float(np.atleast_1d(field.profile_speed(np.float32(height)))[0])
        assert abs(speed - 4.0) < TOLERANCE


def test_disabled_wind_is_exactly_zero(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    field = WindField(WindConfig(enabled=False))
    grid = field.sample_grid(voxel_map, None, np.random.default_rng(10))
    assert grid.shape == (*small_spec.shape, 3)
    assert not np.any(grid)


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError):
        WindConfig(profile="turbulent_soup")


def test_mean_wind_points_along_the_bearing() -> None:
    field = WindField(WindConfig(profile="uniform", reference_speed=5.0), direction_deg=90.0)
    wind = field.mean_wind_at(50.0)
    assert abs(float(wind[0]) - 5.0) < TOLERANCE
    assert abs(float(wind[1])) < TOLERANCE


def test_wind_at_uses_terrain_for_agl(small_spec: VoxelGridSpec) -> None:
    terrain = Terrain.flat(small_spec, height=40.0)
    field = WindField(WindConfig(profile="power_law", reference_speed=6.0,
                                 reference_height=50.0))
    # A point 40 m above a 40 m plateau is 0 m AGL -> calmer than 90 m altitude.
    low = np.linalg.norm(field.wind_at((100.0, 100.0, 41.0), terrain))
    high = np.linalg.norm(field.wind_at((100.0, 100.0, 90.0), terrain))
    assert low < high


def test_grid_shape_and_finiteness(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    Terrain.flat(small_spec).stamp_into(voxel_map)
    field = WindField(WindConfig(gust_enabled=True, gust_std=1.5, wake_enabled=False))
    grid = field.sample_grid(voxel_map, None, np.random.default_rng(11))
    assert grid.shape == (*small_spec.shape, 3)
    assert np.all(np.isfinite(grid))
    assert grid.dtype == np.float32


def test_building_wake_reduces_downwind_speed(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    Terrain.flat(small_spec).stamp_into(voxel_map)
    heights = np.zeros((small_spec.nx, small_spec.ny), dtype=np.float32)
    heights[18:22, 18:22] = 80.0

    config = dict(profile="uniform", reference_speed=6.0, gust_enabled=False,
                  vertical_scale=0.0, direction_deg=90.0)
    sheltered = WindField(
        WindConfig(**config, wake_enabled=True, wake_speed_deficit=0.5)
    ).sample_grid(voxel_map, heights, np.random.default_rng(12))
    free = WindField(
        WindConfig(**config, wake_enabled=False)
    ).sample_grid(voxel_map, heights, np.random.default_rng(12))

    # bearing 90 deg travels towards +x, so the wake sits at larger ix.
    downwind = np.linalg.norm(sheltered[26, 20, 2]), np.linalg.norm(free[26, 20, 2])
    assert downwind[0] < downwind[1]


def test_stamp_writes_wind_into_the_map(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    Terrain.flat(small_spec).stamp_into(voxel_map)
    WindField(WindConfig(profile="uniform", reference_speed=3.0, gust_enabled=False,
                         wake_enabled=False)).stamp_into(voxel_map)
    assert float(voxel_map.wind_speed().mean()) > 0.0


def test_wind_config_from_yaml_section() -> None:
    section = {
        "enabled": True,
        "profile": "power_law",
        "reference_speed": 7.0,
        "reference_height": 60.0,
        "direction_deg": 30.0,
        "vertical_scale": 0.2,
        "gust": {"enabled": True, "std": 2.0, "correlation_length": 80.0},
        "building_wake": {"enabled": True, "speed_deficit": 0.4,
                          "downwind_length_factor": 2.0, "turbulence_boost": 1.5},
    }
    config = WindConfig.from_config(section)
    assert config.reference_speed == 7.0
    assert config.gust_std == 2.0
    assert config.wake_speed_deficit == 0.4


# =========================================================================== #
# E. RiskField
# =========================================================================== #
def test_risk_is_bounded_and_finite(small_city) -> None:  # noqa: ANN001
    risk = small_city.voxel_map.risk
    assert risk.shape == small_city.spec.shape
    assert np.all(np.isfinite(risk))
    assert float(risk.min()) >= 0.0
    assert float(risk.max()) <= 1.0


def test_risk_is_higher_over_dense_areas(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    Terrain.flat(small_spec).stamp_into(voxel_map)
    heights = np.zeros((small_spec.nx, small_spec.ny), dtype=np.float32)
    heights[10:30, 10:30] = 60.0
    risk = RiskField.from_config({"enabled": True}).sample_grid(voxel_map, heights)
    layer = small_spec.nz - 1
    assert float(risk[20, 20, layer]) > float(risk[1, 1, layer])


def test_risk_decays_with_altitude(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    Terrain.flat(small_spec).stamp_into(voxel_map)
    heights = np.full((small_spec.nx, small_spec.ny), 30.0, dtype=np.float32)
    risk = RiskField.from_config({"enabled": True}).sample_grid(voxel_map, heights)
    column = risk[20, 20, :]
    assert float(column[0]) >= float(column[-1])


def test_disabled_risk_is_zero(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    heights = np.full((small_spec.nx, small_spec.ny), 30.0, dtype=np.float32)
    risk = RiskField.from_config({"enabled": False}).sample_grid(voxel_map, heights)
    assert not np.any(risk)


def test_risk_of_an_empty_city_is_zero(small_spec: VoxelGridSpec) -> None:
    voxel_map = VoxelMap(small_spec)
    heights = np.zeros((small_spec.nx, small_spec.ny), dtype=np.float32)
    risk = RiskField.from_config({"enabled": True}).sample_grid(voxel_map, heights)
    assert not np.any(risk)


# =========================================================================== #
# F. DynamicObstacle interface
# =========================================================================== #
def test_manager_is_empty_when_disabled(small_spec: VoxelGridSpec) -> None:
    manager = DynamicObstacleManager.from_config(
        {"enabled": False, "count": 5}, small_spec, np.random.default_rng(13)
    )
    assert len(manager) == 0


def test_manager_samples_the_requested_count(small_spec: VoxelGridSpec) -> None:
    manager = DynamicObstacleManager.from_config(
        {"enabled": True, "count": 6, "radius_min": 10.0, "radius_max": 20.0,
         "speed_min": 2.0, "speed_max": 8.0, "altitude_min": 30.0,
         "altitude_max": 100.0},
        small_spec,
        np.random.default_rng(14),
    )
    assert len(manager) == 6
    assert all(isinstance(o, DynamicObstacle) for o in manager)
    assert all(o.radius >= 10.0 for o in manager)


def test_unimplemented_motion_is_rejected(small_spec: VoxelGridSpec) -> None:
    with pytest.raises(ValueError):
        DynamicObstacleManager.from_config(
            {"enabled": True, "count": 1, "motion": "swarm_flocking"},
            small_spec,
            np.random.default_rng(15),
        )


def test_position_is_a_pure_function_of_time() -> None:
    obstacle = LinearObstacle(0, (10.0, 10.0, 50.0), (5.0, 0.0, 0.0), 10.0,
                              (0.0, 0.0, 0.0), (400.0, 400.0, 120.0))
    first = obstacle.position_at(37.0).copy()
    obstacle.position_at(1000.0)              # querying the future must not mutate
    assert np.allclose(obstacle.position_at(37.0), first)


def test_obstacle_stays_inside_its_bounds() -> None:
    obstacle = LinearObstacle(0, (10.0, 10.0, 50.0), (13.0, -7.0, 1.5), 5.0,
                              (0.0, 0.0, 30.0), (400.0, 400.0, 120.0))
    for t in np.linspace(0.0, 500.0, 200):
        position = obstacle.position_at(float(t))
        assert -TOLERANCE <= float(position[0]) <= 400.0 + TOLERANCE
        assert -TOLERANCE <= float(position[1]) <= 400.0 + TOLERANCE
        assert 30.0 - TOLERANCE <= float(position[2]) <= 120.0 + TOLERANCE


def test_occupies_matches_the_radius() -> None:
    obstacle = LinearObstacle(0, (100.0, 100.0, 50.0), (0.0, 0.0, 0.0), 15.0,
                              (0.0, 0.0, 0.0), (400.0, 400.0, 120.0))
    assert obstacle.occupies((100.0, 100.0, 50.0), 0.0)
    assert obstacle.occupies((110.0, 100.0, 50.0), 0.0)
    assert not obstacle.occupies((130.0, 100.0, 50.0), 0.0)


def test_static_obstacle_never_moves(small_spec: VoxelGridSpec) -> None:
    manager = DynamicObstacleManager.from_config(
        {"enabled": True, "count": 2, "motion": "static", "altitude_min": 40.0,
         "altitude_max": 100.0},
        small_spec,
        np.random.default_rng(16),
    )
    for obstacle in manager:
        assert np.allclose(obstacle.position_at(0.0), obstacle.position_at(900.0))


def test_swept_bounds_contain_the_whole_interval() -> None:
    obstacle = LinearObstacle(0, (50.0, 50.0, 60.0), (4.0, 3.0, 0.0), 8.0,
                              (0.0, 0.0, 0.0), (400.0, 400.0, 120.0))
    box = obstacle.swept_bounds(0.0, 20.0, samples=32)
    for t in np.linspace(0.0, 20.0, 40):
        assert box.contains(obstacle.position_at(float(t)))


def test_aabb_index_range_is_clipped(small_spec: VoxelGridSpec) -> None:
    box = AABB((-1000.0, -1000.0, -1000.0), (1e6, 1e6, 1e6))
    low, high = box.index_range(small_spec)
    assert low == (0, 0, 0)
    assert high == small_spec.shape


def test_manager_clock_advances_without_moving_anything(small_spec: VoxelGridSpec) -> None:
    manager = DynamicObstacleManager.from_config(
        {"enabled": True, "count": 3, "altitude_min": 40.0, "altitude_max": 100.0},
        small_spec,
        np.random.default_rng(17),
    )
    positions = [o.position_at(0.0).copy() for o in manager]
    manager.step(10.0)
    assert manager.time == 10.0
    assert all(np.allclose(o.position_at(0.0), p) for o, p in zip(manager, positions))
    manager.reset()
    assert manager.time == 0.0
    with pytest.raises(ValueError):
        manager.step(-1.0)


def test_manager_occupancy_uses_the_clock(small_spec: VoxelGridSpec) -> None:
    obstacle = LinearObstacle(0, (100.0, 100.0, 60.0), (0.0, 0.0, 0.0), 25.0,
                              (0.0, 0.0, 30.0), (400.0, 400.0, 120.0))
    manager = DynamicObstacleManager(obstacles=[obstacle])
    assert manager.occupied((100.0, 100.0, 60.0))
    assert not manager.occupied((300.0, 300.0, 60.0))
    mask = manager.occupancy_mask(VoxelMap(small_spec), t=0.0)
    assert int(mask.sum()) > 0


# =========================================================================== #
# G. CityGenerator
# =========================================================================== #
def test_scenario_populates_every_channel(small_city) -> None:  # noqa: ANN001
    voxel_map = small_city.voxel_map
    assert voxel_map.occupied.any()
    assert float(voxel_map.terrain_height.max()) > 0.0
    assert float(voxel_map.risk.max()) > 0.0
    assert float(voxel_map.wind_speed().max()) > 0.0
    assert len(small_city.buildings) > 0
    assert small_city.building_heights.shape == voxel_map.shape[:2]


def test_generation_is_deterministic(small_env_config) -> None:  # noqa: ANN001
    generator = CityGenerator.from_config(small_env_config)
    first = generator.generate(seed=99)
    second = generator.generate(seed=99)
    assert np.array_equal(first.voxel_map.occupied, second.voxel_map.occupied)
    assert np.allclose(first.voxel_map.wind, second.voxel_map.wind)
    assert np.allclose(first.voxel_map.risk, second.voxel_map.risk)
    assert [b.as_dict() for b in first.buildings] == [b.as_dict() for b in second.buildings]


def test_different_seeds_give_different_cities(small_env_config) -> None:  # noqa: ANN001
    generator = CityGenerator.from_config(small_env_config)
    first = generator.generate(seed=1)
    second = generator.generate(seed=2)
    assert not np.array_equal(first.voxel_map.occupied, second.voxel_map.occupied)


def test_obstacle_count_does_not_disturb_the_buildings(small_env_config) -> None:  # noqa: ANN001
    import copy

    few = copy.deepcopy(small_env_config)
    many = copy.deepcopy(small_env_config)
    few["environment"]["dynamic_obstacles"]["count"] = 1
    many["environment"]["dynamic_obstacles"]["count"] = 9
    a = CityGenerator.from_config(few).generate(seed=7)
    b = CityGenerator.from_config(many).generate(seed=7)
    assert [x.as_dict() for x in a.buildings] == [x.as_dict() for x in b.buildings]
    assert len(a.obstacles) == 1 and len(b.obstacles) == 9


def test_terrain_relief_knob_has_an_effect(small_env_config) -> None:  # noqa: ANN001
    import copy

    flatish = copy.deepcopy(small_env_config)
    hilly = copy.deepcopy(small_env_config)
    flatish["environment"]["terrain"]["max_relief"] = 2.0
    hilly["environment"]["terrain"]["max_relief"] = 60.0
    a = CityGenerator.from_config(flatish).generate(seed=3)
    b = CityGenerator.from_config(hilly).generate(seed=3)
    assert a.terrain.relief < b.terrain.relief


def test_flyable_ratio_is_a_fraction(small_city) -> None:  # noqa: ANN001
    ratio = small_city.flyable_ratio(min_agl=30.0, max_altitude=100.0)
    assert 0.0 < ratio < 1.0


def test_unimplemented_terrain_mode_is_rejected(small_env_config) -> None:  # noqa: ANN001
    import copy

    cfg = copy.deepcopy(small_env_config)
    cfg["environment"]["terrain"]["mode"] = "dem"
    with pytest.raises(NotImplementedError):
        CityGenerator.from_config(cfg).generate(seed=0)


def test_unimplemented_building_mode_is_rejected(small_env_config) -> None:  # noqa: ANN001
    import copy

    cfg = copy.deepcopy(small_env_config)
    cfg["environment"]["buildings"]["mode"] = "osm"
    with pytest.raises(NotImplementedError):
        CityGenerator.from_config(cfg).generate(seed=0)


def test_metadata_is_complete(small_city) -> None:  # noqa: ANN001
    metadata = small_city.metadata()
    for key in ("grid", "channels", "occupancy", "terrain", "risk", "wind",
                "seed", "buildings", "terrain_field", "wind_field",
                "risk_field", "dynamic_obstacles", "config"):
        assert key in metadata, f"metadata is missing {key}"
    assert metadata["channels"] == list(CHANNEL_NAMES)


def test_save_writes_voxel_and_metadata(small_city, tmp_path: Path) -> None:  # noqa: ANN001
    import yaml

    written = small_city.save(tmp_path / "environment")
    assert written["voxel"].name == "voxel.npy"
    assert written["metadata"].name == "metadata.yaml"

    array = np.load(written["voxel"])
    assert array.shape == (6, *small_city.spec.shape)

    with written["metadata"].open("r", encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    assert metadata["grid"]["shape"] == list(small_city.spec.shape)

    restored = VoxelMap.from_array(array, small_city.spec)
    assert np.array_equal(restored.occupied, small_city.voxel_map.occupied)


# =========================================================================== #
# H. Visualization
# =========================================================================== #
def test_city_figure_renders_headless(small_city, tmp_path: Path) -> None:  # noqa: ANN001
    from evaluation.visualization import save_city_figure

    path = save_city_figure(small_city, tmp_path / "visualization.png", dpi=60)
    assert path.exists()
    assert path.stat().st_size > 10_000     # a real plot, not an empty canvas


def test_cli_mode_generate_writes_all_three_artefacts(
    project_root: Path, tmp_path: Path
) -> None:
    """`python main.py --mode generate` must produce the three declared outputs."""
    import subprocess
    import sys

    import yaml

    out_dir = tmp_path / "environment"
    result = subprocess.run(
        [
            sys.executable, "main.py", "--mode", "generate",
            "--out", str(out_dir),
            "--seed", "5",
            "--set", "environment.map.size_x=300.0",
            "--set", "environment.map.size_y=300.0",
            "--set", "environment.map.size_z=100.0",
            "--set", "environment.buildings.block_size=100.0",
            "--set", "environment.buildings.street_width=20.0",
            "--set", "environment.buildings.footprint_max=30.0",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    voxel_path = out_dir / "voxel.npy"
    metadata_path = out_dir / "metadata.yaml"
    figure_path = out_dir / "visualization.png"
    assert voxel_path.exists() and metadata_path.exists() and figure_path.exists()

    array = np.load(voxel_path)
    assert array.shape == (6, 30, 30, 10)
    assert np.all(np.isfinite(array))

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    assert metadata["seed"] == 5
    assert metadata["grid"]["shape"] == [30, 30, 10]
    assert metadata["channels"] == list(CHANNEL_NAMES)


def test_cli_mode_conflicting_with_subcommand_is_rejected(project_root: Path) -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "main.py", "--mode", "generate", "check"],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "conflicts" in result.stderr


def test_stage12_plots_are_still_pending() -> None:
    from evaluation import visualization

    with pytest.raises(NotImplementedError):
        visualization.plot_battery_profile()
    with pytest.raises(NotImplementedError):
        visualization.plot_allocation_gantt()


# =========================================================================== #
# I. noise helpers
# =========================================================================== #
def test_fbm_is_normalised_and_deterministic() -> None:
    a = fbm_2d((32, 32), np.random.default_rng(21), octaves=4, roughness=0.5)
    b = fbm_2d((32, 32), np.random.default_rng(21), octaves=4, roughness=0.5)
    assert np.allclose(a, b)
    assert abs(float(a.min())) < TOLERANCE
    assert abs(float(a.max()) - 1.0) < TOLERANCE


def test_fbm_rejects_bad_roughness() -> None:
    with pytest.raises(ValueError):
        fbm_2d((8, 8), np.random.default_rng(0), roughness=0.0)


def test_blur_preserves_the_mean_and_reduces_variance() -> None:
    field = np.random.default_rng(22).random((48, 48)).astype(np.float32)
    blurred = gaussian_blur_2d(field, sigma=2.0)
    assert abs(float(blurred.mean()) - float(field.mean())) < 5e-3
    assert float(blurred.var()) < float(field.var())


def test_zero_sigma_blur_is_a_no_op() -> None:
    field = np.random.default_rng(23).random((16, 16)).astype(np.float32)
    assert np.allclose(gaussian_blur_2d(field, 0.0), field)
