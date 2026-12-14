"""
environment/real_city
---------------------
Real-city data interface: OSM building footprints + DEM terrain -> the project's
existing voxel environment.

Stage      : 12-A.
Status     : INTERFACE IMPLEMENTED. No formal three-city experiment has been run.

One shared pipeline serves Shenzhen, Chongqing and Shanghai; the cities are data
in `config.CITY_RECORDS`, not code paths. The importer adapts external data TO
the existing environment and planner semantics and changes neither -- where real
data genuinely does not fit, the mismatch is reported (see
`pipeline.VerticalDatum`, the one place a real city breaks the synthetic
defaults).

Dependencies are `requests`, `pyproj`, `rasterio`, `shapely`, `numpy`, `scipy` --
all already present. `osmnx` and `geopandas` are deliberately NOT used.

Nothing here requires the network: fetching is separated from parsing, and the
whole offline test matrix drives the real pipeline through fixtures.
"""

from __future__ import annotations

from .config import (CITY_RECORDS, HEIGHT_SOURCES, CityRecord, HeightPolicy,
                     ImportSpec, TerrainPolicy, cache_identity, city_record,
                     utm_epsg)
from .cache import CityCache, ProvenanceRecord, sha256_bytes, sha256_file
from .crs import CityFrame, build_frame
from .fabdem import FabdemProvider, FabdemSource
from .gba import (GBA_MATCH_STATISTIC, GbaHeightSource, GbaSource,
                  Lod1GbaHeights, NullGbaHeights, RasterGbaHeights)
from .gba_fetch import (MATCHING_RULE, MATCHING_RULE_VERSION,
                        MIN_OVERLAP_FRACTION, GbaCell,
                        GbaPolygonHeights, cell_for, fetch_heights,
                        fetch_polygons)
from .dem import DEMProvider, DEMSample, FlatDEM, RasterDEM, sample_to_terrain
from .osm_buildings import (BuildingFeature, OverpassError, build_query,
                            fetch_overpass, parse_height_tag,
                            parse_overpass_json, resolve_height)
from .pipeline import (CityImport, VerticalDatum,
                       datum_shifted_obstacle_config, import_city,
                       resolve_datum)
from .rasterize import RasterResult, rasterize_buildings, stamp_roofs
from .validation import TaskPlacementPolicy, quality_report, resolve_terminal

__all__ = [
    "CITY_RECORDS", "HEIGHT_SOURCES", "CityRecord", "HeightPolicy",
    "ImportSpec", "TerrainPolicy", "cache_identity", "city_record", "utm_epsg",
    "CityCache", "ProvenanceRecord", "sha256_bytes", "sha256_file",
    "CityFrame", "build_frame",
    "FabdemProvider", "FabdemSource",
    "GBA_MATCH_STATISTIC", "GbaHeightSource", "GbaSource",
    "Lod1GbaHeights", "NullGbaHeights", "RasterGbaHeights",
    "MATCHING_RULE", "MATCHING_RULE_VERSION", "MIN_OVERLAP_FRACTION",
    "GbaCell", "GbaPolygonHeights", "cell_for", "fetch_heights",
    "fetch_polygons",
    "DEMProvider", "DEMSample", "FlatDEM", "RasterDEM", "sample_to_terrain",
    "BuildingFeature", "OverpassError", "build_query", "fetch_overpass",
    "parse_height_tag", "parse_overpass_json", "resolve_height",
    "CityImport", "VerticalDatum", "import_city", "resolve_datum",
    "datum_shifted_obstacle_config",
    "RasterResult", "rasterize_buildings", "stamp_roofs",
    "TaskPlacementPolicy", "quality_report", "resolve_terminal",
]
