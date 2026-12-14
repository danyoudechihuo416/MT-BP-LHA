"""
tests/test_stage12a_real_city.py
--------------------------------
Stage 12-A: the offline test matrix for the real-city importer.

**No test here touches the network.** Overpass responses are hand-built JSON and
DEMs are tiny GeoTIFFs written to `tmp_path`, so the whole matrix drives the real
pipeline rather than a stub of it.

The tests that matter most are the ones guarding silent, plausible-looking
corruption:

* `test_no_double_inflation` -- inflating OSM geometry here AND letting
  `ConstraintChecker` dilate again would double a 10 m safety envelope into 20 m.
  The map would still build, still look like a city, and quietly stop being the
  one the config describes.
* `test_a_building_on_a_slope_sits_on_its_own_ground` -- assuming every building
  starts at z = 0 puts roofs underground on high terrain. On Chongqing's relief
  that is tens of metres.
* `test_nodata_is_never_filled_with_zero` -- a zero-filled DEM hole reads as a
  sea-level plateau: a false map that looks entirely valid.
* `test_high_terrain_would_have_an_empty_flyable_band_at_the_synthetic_default`
  -- the mismatch the vertical datum exists to fix, asserted rather than assumed.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from environment.real_city import (CityCache, FlatDEM, HeightPolicy, ImportSpec,
                                   ProvenanceRecord, RasterDEM, TerrainPolicy,
                                   build_frame, build_query, cache_identity,
                                   city_record, import_city, parse_height_tag,
                                   parse_overpass_json, resolve_terminal,
                                   utm_epsg)
from tests.real_city_fixtures import (metres_to_degrees, multipolygon_relation,
                                      overpass_document, square_way,
                                      write_geotiff)

CITY = "shenzhen"


def _spec(extent_m: float = 400.0, voxel: float = 10.0, **kwargs) -> ImportSpec:
    record = city_record(CITY)
    record = type(record)(key=record.key, display_name=record.display_name,
                          center_lat=record.center_lat,
                          center_lon=record.center_lon, extent_m=extent_m,
                          morphology_note=record.morphology_note)
    return ImportSpec(city=record, voxel_size=voxel, **kwargs)


def _features(document: bytes, policy: HeightPolicy | None = None):
    return parse_overpass_json(document, policy or HeightPolicy())


# --------------------------------------------------------------------------- #
# A. OSM parsing
# --------------------------------------------------------------------------- #
class TestOSMParsing:
    def test_a_simple_polygon_is_accepted(self):
        record = city_record(CITY)
        document = overpass_document(
            [square_way(1, record.center_lon, record.center_lat)])
        features, rejected = _features(document)
        assert len(features) == 1
        assert features[0].osm_id == "way/1"
        assert sum(rejected.values()) == 0

    def test_a_multipolygon_keeps_its_hole(self):
        record = city_record(CITY)
        document = overpass_document(
            [multipolygon_relation(7, record.center_lon, record.center_lat)])
        features, _ = _features(document)
        assert len(features) == 1
        assert features[0].osm_id == "relation/7"
        assert len(features[0].interiors) == 1

    def test_an_explicit_height_wins(self):
        record = city_record(CITY)
        document = overpass_document([square_way(
            2, record.center_lon, record.center_lat,
            tags={"height": "42.5", "building:levels": "3"})])
        features, _ = _features(document)
        assert features[0].height_m == pytest.approx(42.5)
        assert features[0].height_source == "osm_height"

    def test_levels_are_used_when_no_height_tag_exists(self):
        record = city_record(CITY)
        document = overpass_document([square_way(
            3, record.center_lon, record.center_lat,
            tags={"building:levels": "5"})])
        features, _ = _features(document, HeightPolicy(floor_height_m=3.0))
        assert features[0].height_m == pytest.approx(15.0)
        assert features[0].height_source == "osm_levels"

    def test_a_missing_height_falls_back_deterministically(self):
        record = city_record(CITY)
        document = overpass_document(
            [square_way(4, record.center_lon, record.center_lat)])
        policy = HeightPolicy(fallback_height_m=9.0)
        first, _ = _features(document, policy)
        second, _ = _features(document, policy)
        assert first[0].height_source == "fallback"
        assert first[0].height_m == pytest.approx(9.0)
        assert first[0].height_m == second[0].height_m, "fallback must not vary"

    @pytest.mark.parametrize("raw,expected", [
        ("12", 12.0), ("12.5 m", 12.5), ("30m", 30.0),
        ("40 ft", 40.0 * 0.3048), ("100'", 100.0 * 0.3048),
        ("about 30", None), ("", None), ("tall", None), (None, None),
    ])
    def test_height_tag_parsing(self, raw, expected):
        got = parse_height_tag(raw)
        if expected is None:
            assert got is None, "an unparseable tag must fall through, not guess"
        else:
            assert got == pytest.approx(expected, rel=1e-6)

    def test_a_malformed_feature_is_rejected_not_repaired(self):
        record = city_record(CITY)
        broken = square_way(5, record.center_lon, record.center_lat)
        broken["geometry"] = broken["geometry"][:2]      # a two-point "polygon"
        features, rejected = _features(overpass_document([broken]))
        assert features == []
        assert rejected["too_few_vertices"] == 1

    def test_the_overpass_query_names_the_bbox_and_asks_for_geometry(self):
        query = build_query((22.5, 114.0, 22.6, 114.1))
        assert "out geom" in query
        assert "22.5,114.0,22.6,114.1" in query
        assert 'way["building"]' in query
        with pytest.raises(ValueError):
            build_query((22.6, 114.0, 22.5, 114.1))     # south above north


# --------------------------------------------------------------------------- #
# B. CRS
# --------------------------------------------------------------------------- #
class TestCRS:
    @pytest.mark.parametrize("city,epsg", [
        ("shenzhen", 32650), ("chongqing", 32648), ("shanghai", 32651)])
    def test_each_city_gets_its_own_utm_zone(self, city, epsg):
        record = city_record(city)
        assert utm_epsg(record.center_lat, record.center_lon) == epsg

    def test_the_three_cities_do_not_share_one_zone(self):
        zones = {utm_epsg(city_record(c).center_lat, city_record(c).center_lon)
                 for c in ("shenzhen", "chongqing", "shanghai")}
        assert len(zones) == 3, (
            "sharing a projected CRS across 15 degrees of longitude would push "
            "two cities far off the central meridian")

    def test_round_trip_returns_the_original_coordinates(self):
        record = city_record(CITY)
        frame = build_frame(record, utm_epsg(record.center_lat,
                                             record.center_lon))
        lon, lat = record.center_lon, record.center_lat
        x, y = frame.to_world(lon, lat)
        back_lon, back_lat = frame.to_wgs84(x, y)
        assert float(back_lon) == pytest.approx(lon, abs=1e-9)
        assert float(back_lat) == pytest.approx(lat, abs=1e-9)

    def test_the_centre_lands_in_the_middle_of_the_extent(self):
        record = city_record(CITY)
        frame = build_frame(record, utm_epsg(record.center_lat,
                                             record.center_lon))
        x, y = frame.to_world(record.center_lon, record.center_lat)
        assert float(x) == pytest.approx(record.extent_m / 2.0, abs=1e-6)
        assert float(y) == pytest.approx(record.extent_m / 2.0, abs=1e-6)

    def test_a_known_metre_offset_measures_as_that_many_metres(self):
        """The whole point of projecting: distances must be metres."""
        record = city_record(CITY)
        frame = build_frame(record, utm_epsg(record.center_lat,
                                             record.center_lon))
        dlon, dlat = metres_to_degrees(record.center_lat, 300.0, 0.0)
        x0, y0 = frame.to_world(record.center_lon, record.center_lat)
        x1, y1 = frame.to_world(record.center_lon + dlon, record.center_lat)
        distance = math.hypot(float(x1) - float(x0), float(y1) - float(y0))
        assert distance == pytest.approx(300.0, rel=0.01)

    def test_the_bbox_uses_all_four_corners(self):
        record = city_record(CITY)
        frame = build_frame(record, utm_epsg(record.center_lat,
                                             record.center_lon))
        south, west, north, east = frame.wgs84_bbox()
        assert south < record.center_lat < north
        assert west < record.center_lon < east


# --------------------------------------------------------------------------- #
# C. DEM
# --------------------------------------------------------------------------- #
class TestDEM:
    def _frame(self, extent_m=400.0):
        spec = _spec(extent_m=extent_m)
        return spec, build_frame(spec.city, spec.epsg)

    def test_flat_terrain_is_constant(self):
        spec, frame = self._frame()
        sample = FlatDEM(12.0).sample(frame, spec.cells, spec.voxel_size,
                                      spec.terrain_policy)
        assert sample.elevation.shape == (spec.cells, spec.cells)
        assert np.allclose(sample.elevation, 12.0)
        assert sample.nodata_fraction == 0.0

    def test_a_sloped_raster_keeps_its_gradient_and_orientation(self, tmp_path):
        spec, frame = self._frame()
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        # Row 0 is NORTH, so a south-to-north rise decreases with row index.
        ramp = np.linspace(100.0, 0.0, rows, dtype=np.float32)[:, None]
        elevation = np.repeat(ramp, cols, axis=1)
        path = write_geotiff(tmp_path / "slope.tif", elevation, epsg=spec.epsg,
                             west=min_e, south=min_n, pixel_m=pixel)

        sample = RasterDEM(path).sample(frame, spec.cells, spec.voxel_size,
                                        spec.terrain_policy)
        assert sample.relief == pytest.approx(100.0, rel=0.1)
        # y increases northward in planner coordinates, so elevation must too.
        column = sample.elevation[spec.cells // 2, :]
        assert column[-1] > column[0], "the DEM's north-south axis is flipped"

    def test_nodata_is_never_filled_with_zero(self, tmp_path):
        spec, frame = self._frame()
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        elevation = np.full((rows, cols), 250.0, dtype=np.float32)
        elevation[10:14, 10:14] = -9999.0
        path = write_geotiff(tmp_path / "gap.tif", elevation, epsg=spec.epsg,
                             west=min_e, south=min_n, pixel_m=pixel,
                             nodata=-9999.0)

        sample = RasterDEM(path).sample(frame, spec.cells, spec.voxel_size,
                                        spec.terrain_policy)
        assert sample.nodata_fraction > 0.0
        assert sample.filled_cells > 0
        assert sample.elevation.min() > 100.0, (
            "a zero-filled hole would read as a sea-level plateau")
        assert np.allclose(sample.elevation, 250.0, atol=1e-3)

    def test_too_much_nodata_is_refused(self, tmp_path):
        spec, frame = self._frame()
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        elevation = np.full((rows, cols), -9999.0, dtype=np.float32)
        elevation[:5, :5] = 30.0
        path = write_geotiff(tmp_path / "mostly_gap.tif", elevation,
                             epsg=spec.epsg, west=min_e, south=min_n,
                             pixel_m=pixel, nodata=-9999.0)
        with pytest.raises(ValueError, match="nodata"):
            RasterDEM(path).sample(frame, spec.cells, spec.voxel_size,
                                   spec.terrain_policy)

    def test_the_fail_policy_refuses_any_gap(self, tmp_path):
        spec, frame = self._frame()
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        elevation = np.full((rows, cols), 30.0, dtype=np.float32)
        elevation[0, 0] = -9999.0
        path = write_geotiff(tmp_path / "tiny_gap.tif", elevation,
                             epsg=spec.epsg, west=min_e, south=min_n,
                             pixel_m=pixel, nodata=-9999.0)
        policy = TerrainPolicy(missing_data="fail")
        with pytest.raises(ValueError):
            RasterDEM(path).sample(frame, spec.cells, spec.voxel_size, policy)

    def test_zero_is_not_an_allowed_missing_data_policy(self):
        with pytest.raises(ValueError, match="deliberately not an option"):
            TerrainPolicy(missing_data="zero")

    def test_the_raster_is_clipped_to_the_city_extent(self, tmp_path):
        spec, frame = self._frame()
        min_e, min_n, max_e, max_n = frame.projected_bounds
        # A raster four times the extent: only the requested window is sampled.
        pixel = 20.0
        span = int((max_e - min_e) * 4 / pixel)
        elevation = np.full((span, span), 55.0, dtype=np.float32)
        path = write_geotiff(tmp_path / "big.tif", elevation, epsg=spec.epsg,
                             west=min_e - (max_e - min_e) * 1.5,
                             south=min_n - (max_n - min_n) * 1.5,
                             pixel_m=pixel)
        sample = RasterDEM(path).sample(frame, spec.cells, spec.voxel_size,
                                        spec.terrain_policy)
        assert sample.elevation.shape == (spec.cells, spec.cells)
        assert np.allclose(sample.elevation, 55.0)


# --------------------------------------------------------------------------- #
# D. voxelisation
# --------------------------------------------------------------------------- #
class TestVoxelisation:
    def _import(self, spec, elements, dem, seed=0):
        features, _ = parse_overpass_json(overpass_document(elements),
                                          spec.height_policy)
        return import_city(spec, features, dem)

    def test_a_building_on_flat_terrain_occupies_up_to_its_roof(self):
        spec = _spec()
        record = spec.city
        result = self._import(
            spec,
            [square_way(1, record.center_lon, record.center_lat, half_m=40.0,
                        tags={"height": "50"})],
            FlatDEM(0.0))
        voxel_map = result.voxel_map
        centre = voxel_map.world_to_index(
            np.array([spec.city.extent_m / 2.0, spec.city.extent_m / 2.0,
                      result.datum.origin_z + 1.0]))
        altitudes = voxel_map.altitude_grid()
        column = voxel_map.occupied[centre[0], centre[1], :]
        top = altitudes[column][-1]
        # 50 m of building + 10 m clearance, on 0 m ground.
        assert 55.0 <= float(top) <= 65.0
        assert not column[-1], "the building must not fill the whole airspace"

    def test_a_building_on_a_slope_sits_on_its_own_ground(self, tmp_path):
        """Assuming z=0 would bury roofs on high ground. Chongqing's case."""
        spec = _spec(extent_m=400.0)
        frame = build_frame(spec.city, spec.epsg)
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        ramp = np.linspace(200.0, 0.0, rows, dtype=np.float32)[:, None]
        path = write_geotiff(tmp_path / "ramp.tif",
                             np.repeat(ramp, cols, axis=1), epsg=spec.epsg,
                             west=min_e, south=min_n, pixel_m=pixel)

        record = spec.city
        # Two identical buildings, one near the low edge and one near the high.
        low_dlon, low_dlat = metres_to_degrees(record.center_lat, 0.0, -150.0)
        high_dlon, high_dlat = metres_to_degrees(record.center_lat, 0.0, 150.0)
        result = self._import(
            spec,
            [square_way(1, record.center_lon + low_dlon,
                        record.center_lat + low_dlat, half_m=30.0,
                        tags={"height": "20"}),
             square_way(2, record.center_lon + high_dlon,
                        record.center_lat + high_dlat, half_m=30.0,
                        tags={"height": "20"})],
            RasterDEM(path))

        grounds = sorted(b.ground_height for b in result.scenario.buildings)
        assert len(grounds) == 2
        assert grounds[1] - grounds[0] > 50.0, (
            "the two buildings must sit on visibly different ground")
        for building in result.scenario.buildings:
            assert building.height == pytest.approx(20.0)
            assert building.top_altitude == pytest.approx(
                building.ground_height + 20.0)

    def test_no_double_inflation(self):
        """Clearance is applied once here and once by ConstraintChecker LATER.

        Pre-growing the polygon and letting the existing stage grow it again
        would turn a 10 m envelope into 20 m: the map still builds, still looks
        like a city, and is no longer the one the config describes.
        """
        record = city_record(CITY)
        elements = [square_way(1, record.center_lon, record.center_lat,
                               half_m=30.0, tags={"height": "40"})]

        bare = self._import(_spec(building_clearance_m=0.0), elements,
                            FlatDEM(0.0))
        grown = self._import(_spec(building_clearance_m=10.0), elements,
                             FlatDEM(0.0))

        footprint_bare = int((bare.raster.building_heights > 0).sum())
        footprint_grown = int((grown.raster.building_heights > 0).sum())
        assert footprint_grown > footprint_bare

        # 60 m square at 10 m voxels is ~6x6; +10 m clearance a side makes ~8x8.
        # A second, accidental inflation would give ~10x10 = 100.
        assert footprint_grown <= 81, (
            f"{footprint_grown} covered columns implies the clearance was "
            "applied more than once")

        roofs = grown.raster.roof_altitude[np.isfinite(grown.raster.roof_altitude)]
        assert float(roofs.max()) == pytest.approx(50.0, abs=1e-6), (
            "vertical clearance applied twice would give 60 m")

    def test_a_footprint_outside_the_extent_is_clipped_not_wrapped(self):
        spec = _spec(extent_m=400.0)
        record = spec.city
        far_lon, far_lat = metres_to_degrees(record.center_lat, 5000.0, 0.0)
        result = self._import(
            spec,
            [square_way(1, record.center_lon + far_lon,
                        record.center_lat + far_lat, half_m=30.0,
                        tags={"height": "30"})],
            FlatDEM(0.0))
        assert result.raster.accepted == 0
        assert result.raster.clipped_out == 1
        assert not np.isfinite(result.raster.roof_altitude).any()

    def test_the_hole_in_a_multipolygon_is_not_occupied(self):
        spec = _spec(extent_m=400.0)
        record = spec.city
        result = self._import(
            spec,
            [multipolygon_relation(7, record.center_lon, record.center_lat,
                                   outer_half_m=80.0, inner_half_m=40.0,
                                   tags={"height": "40"})],
            FlatDEM(0.0))
        centre = result.voxel_map.world_to_index(
            np.array([spec.city.extent_m / 2.0, spec.city.extent_m / 2.0,
                      result.datum.origin_z + 25.0]))
        assert not bool(result.voxel_map.occupied[centre[0], centre[1],
                                                  centre[2]]), (
            "the courtyard must stay open")

    def test_min_agl_is_measured_from_the_imported_terrain(self, tmp_path):
        spec = _spec(extent_m=400.0, min_agl_m=30.0)
        frame = build_frame(spec.city, spec.epsg)
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        ramp = np.linspace(150.0, 50.0, rows, dtype=np.float32)[:, None]
        path = write_geotiff(tmp_path / "agl.tif",
                             np.repeat(ramp, cols, axis=1), epsg=spec.epsg,
                             west=min_e, south=min_n, pixel_m=pixel)
        result = self._import(spec, [], RasterDEM(path))

        agl = result.voxel_map.agl_grid()
        terrain = result.scenario.terrain.height
        altitudes = result.voxel_map.altitude_grid()
        expected = altitudes[None, None, :] - terrain[:, :, None]
        assert np.allclose(agl, expected, atol=1e-3), (
            "AGL must be altitude minus terrain, per the project's convention")


# --------------------------------------------------------------------------- #
# E. the vertical datum -- the one real mismatch
# --------------------------------------------------------------------------- #
class TestVerticalDatum:
    def test_high_terrain_would_have_an_empty_flyable_band_at_the_synthetic_default(self):
        """The mismatch the datum exists to fix, asserted rather than assumed.

        `max_altitude` is ABSOLUTE and defaults to 150 m. Chongqing's ground sits
        a few hundred metres up, so with the synthetic default nothing at all is
        flyable -- and the map builds without complaint.
        """
        spec = _spec(extent_m=400.0)
        features, _ = parse_overpass_json(overpass_document([]),
                                          spec.height_policy)
        result = import_city(spec, features, FlatDEM(300.0))

        synthetic_default = result.voxel_map.flyable_mask(30.0, 150.0)
        assert synthetic_default.sum() == 0, (
            "if this ever becomes non-empty the datum rationale needs rewriting")

        with_datum = result.voxel_map.flyable_mask(result.datum.min_agl,
                                                   result.datum.max_altitude)
        assert with_datum.sum() > 0
        assert result.datum.origin_z <= 300.0

    def test_the_datum_clears_the_highest_ground_plus_min_agl(self, tmp_path):
        spec = _spec(extent_m=400.0, min_agl_m=30.0, ceiling_agl_m=200.0)
        frame = build_frame(spec.city, spec.epsg)
        min_e, min_n, max_e, max_n = frame.projected_bounds
        rows = cols = 40
        pixel = (max_e - min_e) / cols
        ramp = np.linspace(400.0, 100.0, rows, dtype=np.float32)[:, None]
        path = write_geotiff(tmp_path / "relief.tif",
                             np.repeat(ramp, cols, axis=1), epsg=spec.epsg,
                             west=min_e, south=min_n, pixel_m=pixel)
        features, _ = parse_overpass_json(overpass_document([]),
                                          spec.height_policy)
        result = import_city(spec, features, RasterDEM(path))

        assert result.datum.max_altitude >= result.datum.max_terrain_m + 30.0
        flyable = result.voxel_map.flyable_mask(result.datum.min_agl,
                                                result.datum.max_altitude)
        # Even the highest column must have somewhere legal to be.
        per_column = flyable.reshape(flyable.shape[0] * flyable.shape[1], -1)
        assert per_column.sum(axis=1).min() > 0, (
            "a column with no legal voxel means the ceiling is below its ground")


# --------------------------------------------------------------------------- #
# F. cache, provenance and identity
# --------------------------------------------------------------------------- #
class TestCacheAndProvenance:
    def test_raw_and_processed_are_separate_directories(self, tmp_path):
        cache = CityCache(tmp_path, CITY)
        cache.ensure()
        assert cache.raw_osm.exists() and cache.raw_dem.exists()
        assert cache.processed.exists()
        assert cache.processed not in cache.raw_osm.parents

    def test_a_raw_download_is_never_silently_overwritten(self, tmp_path):
        cache = CityCache(tmp_path, CITY)
        cache.store_raw("osm", "q.json", b'{"elements": []}')
        cache.store_raw("osm", "q.json", b'{"elements": []}')       # identical: fine
        with pytest.raises(FileExistsError):
            cache.store_raw("osm", "q.json", b'{"elements": [1]}')

    def test_provenance_records_more_than_a_filename(self, tmp_path):
        cache = CityCache(tmp_path, CITY)
        cache.record_provenance(ProvenanceRecord(
            kind="osm", provider="overpass", sha256="a" * 64,
            detail={"bbox": [22.5, 114.0, 22.6, 114.1], "query_sha256": "b" * 64}))
        document = json.loads(cache.provenance_path.read_text(encoding="utf-8"))
        source = document["sources"][0]
        for field in ("kind", "provider", "sha256", "retrieved_utc", "bbox"):
            assert field in source

    def test_cache_identity_changes_with_every_input_that_matters(self):
        base = _spec()
        hashes = {"osm": "a" * 64, "dem": "b" * 64}
        identity = cache_identity(base, hashes)

        assert cache_identity(base, hashes) == identity          # stable
        assert cache_identity(_spec(voxel=20.0), hashes) != identity
        assert cache_identity(_spec(extent_m=800.0), hashes) != identity
        assert cache_identity(_spec(building_clearance_m=5.0), hashes) != identity
        assert cache_identity(
            _spec(height_policy=HeightPolicy(fallback_height_m=12.0)),
            hashes) != identity
        assert cache_identity(
            _spec(terrain_policy=TerrainPolicy(max_nodata_fraction=0.5)),
            hashes) != identity
        assert cache_identity(base, {"osm": "c" * 64, "dem": "b" * 64}) != identity


# --------------------------------------------------------------------------- #
# G. quality report and the task interface
# --------------------------------------------------------------------------- #
class TestQualityReport:
    def test_the_report_states_what_was_found_not_what_was_expected(self):
        spec = _spec(extent_m=400.0)
        record = spec.city
        elements = [
            square_way(1, record.center_lon, record.center_lat, half_m=30.0,
                       tags={"height": "40"}),
            square_way(2, record.center_lon, record.center_lat, half_m=30.0,
                       offset_e=120.0, tags={"building:levels": "4"}),
            square_way(3, record.center_lon, record.center_lat, half_m=30.0,
                       offset_e=-120.0),
        ]
        features, _ = parse_overpass_json(overpass_document(elements),
                                          spec.height_policy)
        report = import_city(spec, features, FlatDEM(5.0)).quality

        buildings = report["buildings"]
        assert buildings["accepted"] == 3
        assert buildings["height_source_counts"] == {
            "osm_height": 1, "osm_levels": 1, "gba_estimated": 0, "fallback": 1}
        for key in ("explicit_height_fraction", "levels_derived_fraction",
                    "fallback_height_fraction"):
            assert buildings[key] == pytest.approx(1 / 3)
        for section in ("crs", "vertical", "terrain", "occupancy", "policies"):
            assert section in report
        assert report["occupancy"]["flyable_voxel_fraction"] > 0.0
        assert "EPSG:32650" == report["crs"]["projected_crs"]

    def test_task_placement_is_interface_only(self):
        from environment.real_city import TaskPlacementPolicy

        policy = TaskPlacementPolicy()
        assert "INTERFACE ONLY" in policy.as_dict()["status"]
        assert policy.reject_unresolvable is True
        assert policy.forbid_inside_buildings is True

    def test_terminal_resolution_uses_the_planners_own_rule(self):
        spec = _spec(extent_m=400.0)
        features, _ = parse_overpass_json(overpass_document([]),
                                          spec.height_policy)
        result = import_city(spec, features, FlatDEM(0.0))

        from planner.path_planner import PathPlanner
        import yaml

        cfg = yaml.safe_load(
            (__import__("pathlib").Path("configs/default.yaml"))
            .read_text(encoding="utf-8"))
        cfg["environment"]["airspace"]["min_agl"] = result.datum.min_agl
        cfg["environment"]["airspace"]["max_altitude"] = result.datum.max_altitude
        planner = PathPlanner.from_config(cfg, result.voxel_map)

        ground = np.array([spec.city.extent_m / 2.0, spec.city.extent_m / 2.0,
                           result.datum.origin_z], dtype=np.float64)
        resolved = resolve_terminal(planner.search, ground, dynamic_mode="ignore")
        assert resolved is not None
        assert planner.search.constraints.is_flyable_fast(*resolved)


# --------------------------------------------------------------------------- #
# H. the importer must not have changed planner semantics
# --------------------------------------------------------------------------- #
class TestNoPlannerChange:
    def test_the_synthetic_terrain_and_building_modes_still_refuse_dem_and_osm(self):
        """Stage 12-A adds a NEW path; it does not repurpose CityGenerator.

        `CityGenerator` still implements `synthetic`/`flat` and `random_city`
        only, so every existing scenario builds exactly as before.
        """
        import inspect

        from environment.city_generator import CityGenerator

        source = inspect.getsource(CityGenerator.generate)
        assert 'terrain_mode == "synthetic"' in source
        assert 'building_mode != "random_city"' in source

    def test_the_importer_produces_the_existing_scenario_type(self):
        from environment.city_generator import CityScenario

        spec = _spec(extent_m=400.0)
        features, _ = parse_overpass_json(overpass_document([]),
                                          spec.height_policy)
        result = import_city(spec, features, FlatDEM(0.0))
        assert isinstance(result.scenario, CityScenario)
        assert result.scenario.config_summary["terrain_mode"] == "dem"
        assert result.scenario.config_summary["building_mode"] == "osm"


# --------------------------------------------------------------------------- #
# I. regressions for the two bugs the external smoke test found
# --------------------------------------------------------------------------- #
class TestSmokeRegressions:
    """Both of these were found by the Stage 12-A smoke run, not by review."""

    def test_the_dynamic_obstacle_band_is_shifted_into_the_local_datum(self):
        """Chongqing raised `high - low < 0` before this.

        `DynamicObstacleManager.from_config` reads altitude_min/max as ABSOLUTE
        and clamps them against the grid. The configured 40-130 m band was
        written for near-sea-level synthetic maps, so on ground 200 m up the
        clamp inverts and numpy refuses the draw.
        """
        from environment.real_city import (VerticalDatum,
                                           datum_shifted_obstacle_config)

        datum = VerticalDatum(origin_z=199.0, size_z=270.0, max_altitude=469.0,
                              min_agl=30.0, min_terrain_m=209.0,
                              max_terrain_m=264.0)
        shifted = datum_shifted_obstacle_config(
            {"enabled": True, "altitude_min": 40.0, "altitude_max": 130.0}, datum)
        assert shifted["altitude_min"] == pytest.approx(239.0)
        assert shifted["altitude_max"] == pytest.approx(329.0)
        assert shifted["altitude_min"] < shifted["altitude_max"]

    def test_a_disabled_obstacle_config_is_left_alone(self):
        from environment.real_city import (VerticalDatum,
                                           datum_shifted_obstacle_config)

        datum = VerticalDatum(origin_z=199.0, size_z=270.0, max_altitude=469.0,
                              min_agl=30.0, min_terrain_m=209.0,
                              max_terrain_m=264.0)
        assert datum_shifted_obstacle_config({"enabled": False}, datum) == {
            "enabled": False}

    def test_an_empty_obstacle_band_is_refused_not_silently_dropped(self):
        from environment.real_city import (VerticalDatum,
                                           datum_shifted_obstacle_config)

        datum = VerticalDatum(origin_z=0.0, size_z=20.0, max_altitude=20.0,
                              min_agl=5.0, min_terrain_m=0.0, max_terrain_m=1.0)
        with pytest.raises(ValueError, match="empty after shifting"):
            datum_shifted_obstacle_config(
                {"enabled": True, "altitude_min": 40.0, "altitude_max": 130.0},
                datum)

    def test_an_unresolvable_candidate_terminal_is_skipped_not_nudged(self):
        """Chongqing's south-west corner had no flyable column at all.

        The probe originally assumed fixed corners and reported the import as
        failed. Section 16's rule is that a candidate becomes a terminal only
        once the planner's own resolution accepts it -- and note `_resolve`
        CLAMPS an out-of-bounds point into the grid and then snaps, so
        "unresolvable" means no flyable voxel is reachable by snapping, not
        "outside the map".
        """
        spec = _spec(extent_m=400.0)
        features, _ = parse_overpass_json(overpass_document([]),
                                          spec.height_policy)
        result = import_city(spec, features, FlatDEM(0.0))

        import pathlib as _pathlib

        import yaml

        from planner.path_planner import PathPlanner

        cfg = yaml.safe_load(
            _pathlib.Path("configs/default.yaml").read_text(encoding="utf-8"))
        cfg["environment"]["airspace"]["min_agl"] = result.datum.min_agl
        cfg["environment"]["airspace"]["max_altitude"] = result.datum.max_altitude
        planner = PathPlanner.from_config(cfg, result.voxel_map)
        centre = np.array([200.0, 200.0, result.datum.origin_z])
        assert resolve_terminal(planner.search, centre,
                                dynamic_mode="ignore") is not None

        # Close the airspace completely: now nothing can resolve anywhere.
        checker = planner.search.constraints
        checker.altitude_ok_grid[:] = False
        checker.flyable = (~checker.inflated) & checker.altitude_ok_grid
        checker.flyable_bytes = np.ascontiguousarray(checker.flyable).tobytes()

        assert resolve_terminal(planner.search, centre,
                                dynamic_mode="ignore") is None, (
            "an unresolvable candidate must come back as None so the caller can "
            "skip it, rather than being snapped to something illegal")
