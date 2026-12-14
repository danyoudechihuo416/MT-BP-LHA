"""
environment/real_city/crs.py
----------------------------
Coordinate reference systems for the real-city importer.

Three frames, and the planner only ever sees the third:

    WGS84 geographic (EPSG:4326, degrees)
        -> projected metric CRS (per-city UTM zone, metres)
        -> planner world coordinates (metres, origin at the map's SW corner)

**No planner geometry is ever done in latitude/longitude.** Degrees are not a
metric: a degree of longitude is about 103 km at Shenzhen and about 95 km at
Shanghai, so a cost model that treats coordinates as metres would silently
mis-price every edge. Everything the planner touches is metres in the third
frame.

Each city gets its own UTM zone (see `config.utm_epsg`). Sharing one projected
CRS across cities 15 degrees of longitude apart would push two of the three far
off their central meridian, where UTM's conformality no longer keeps distance
error near the ~1 m/km it is chosen for.

The local frame is a pure translation of the projected frame -- no rotation, no
scaling -- so a metre in world coordinates is a metre in UTM, and
`world = projected - local_origin`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["CityFrame", "build_frame"]


@dataclass(frozen=True)
class CityFrame:
    """The three-frame transform for one city, with its origin pinned."""

    epsg: int
    #: Projected easting/northing of planner world coordinate (0, 0) -- the
    #: south-west corner of the map extent.
    local_origin_e: float
    local_origin_n: float
    extent_m: float
    center_lat: float
    center_lon: float

    # ------------------------------------------------------------------ #
    # transforms
    # ------------------------------------------------------------------ #
    def _transformer(self, inverse: bool = False):
        from pyproj import Transformer

        src, dst = "EPSG:4326", f"EPSG:{self.epsg}"
        if inverse:
            src, dst = dst, src
        # always_xy keeps the argument order (lon, lat) / (east, north) rather
        # than pyproj's authority-defined (lat, lon), which is a classic source
        # of silently transposed coordinates.
        return Transformer.from_crs(src, dst, always_xy=True)

    def to_world(self, lon: Any, lat: Any) -> tuple[Any, Any]:
        """WGS84 (lon, lat) degrees -> planner world (x, y) metres."""
        east, north = self._transformer().transform(lon, lat)
        return (np.asarray(east) - self.local_origin_e,
                np.asarray(north) - self.local_origin_n)

    def to_wgs84(self, x: Any, y: Any) -> tuple[Any, Any]:
        """Planner world (x, y) metres -> WGS84 (lon, lat) degrees."""
        east = np.asarray(x, dtype=np.float64) + self.local_origin_e
        north = np.asarray(y, dtype=np.float64) + self.local_origin_n
        return self._transformer(inverse=True).transform(east, north)

    def to_projected(self, x: Any, y: Any) -> tuple[Any, Any]:
        """Planner world metres -> projected easting/northing."""
        return (np.asarray(x, dtype=np.float64) + self.local_origin_e,
                np.asarray(y, dtype=np.float64) + self.local_origin_n)

    # ------------------------------------------------------------------ #
    # extents
    # ------------------------------------------------------------------ #
    @property
    def projected_bounds(self) -> tuple[float, float, float, float]:
        """(min_e, min_n, max_e, max_n) of the map extent, in the projected CRS."""
        return (self.local_origin_e, self.local_origin_n,
                self.local_origin_e + self.extent_m,
                self.local_origin_n + self.extent_m)

    def wgs84_bbox(self) -> tuple[float, float, float, float]:
        """(south, west, north, east) in degrees -- Overpass's bbox order.

        Computed from all four projected corners rather than two, because the
        projected square is not a lat/lon rectangle: its edges bow, and taking
        only the SW and NE corners would clip data along the other two sides.
        """
        min_e, min_n, max_e, max_n = self.projected_bounds
        corners_e = [min_e, max_e, min_e, max_e]
        corners_n = [min_n, min_n, max_n, max_n]
        lons, lats = self._transformer(inverse=True).transform(corners_e, corners_n)
        return (float(min(lats)), float(min(lons)),
                float(max(lats)), float(max(lons)))

    def as_dict(self) -> dict[str, Any]:
        south, west, north, east = self.wgs84_bbox()
        return {
            "source_crs": "EPSG:4326",
            "projected_crs": f"EPSG:{self.epsg}",
            "transformation_direction": (
                "WGS84 (lon, lat) -> projected (E, N) -> world (x, y) = "
                "projected - local_origin"),
            "local_origin_projected": [self.local_origin_e, self.local_origin_n],
            "local_origin_meaning": "planner world (0, 0); south-west map corner",
            "extent_m": self.extent_m,
            "projected_bounds": list(self.projected_bounds),
            "wgs84_bbox_south_west_north_east": [south, west, north, east],
            "units": "metre",
        }


def build_frame(city, epsg: int) -> CityFrame:
    """Centre the extent on the city and pin the local origin to its SW corner."""
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    east, north = transformer.transform(city.center_lon, city.center_lat)
    half = float(city.extent_m) / 2.0
    return CityFrame(
        epsg=int(epsg),
        local_origin_e=float(east) - half,
        local_origin_n=float(north) - half,
        extent_m=float(city.extent_m),
        center_lat=float(city.center_lat),
        center_lon=float(city.center_lon),
    )
