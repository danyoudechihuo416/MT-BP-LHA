"""
environment/real_city/gba.py
----------------------------
GlobalBuildingAtlas (GBA) as a **height** source for OSM footprints.

OSM footprints stay the primary geometry. GBA is consulted only where OSM has
neither a `height` tag nor `building:levels`, which is where Stage 12-A measured
59-93% of buildings falling through to the deterministic fallback.

The frozen hierarchy — fixed here, before any comparative city result was
inspected, and not to be reordered afterwards:

    1. osm_height      an explicit OSM `height` tag
    2. osm_levels      OSM `building:levels` x 3.0 m
    3. gba_estimated   GlobalBuildingAtlas estimate
    4. fallback        the deterministic configured constant

Wording
-------
GBA heights are **satellite-derived, globally estimated** building heights from a
remote-sensing product. They are not ground truth, not surveyed, and not
cadastral, and no report produced from this module may describe them that way.
`HEIGHT_SOURCE_WORDING` carries the phrasing so it travels with the numbers.

The matching rule is frozen too
-------------------------------
`GBA_MATCH_STATISTIC` is fixed at module level and is the SAME for every city.
Choosing max for one city and median for another — after seeing which flattered
the result — would make the height distribution a free parameter.

* raster source (GBA.Height): the **median** of the raster cells whose centres
  fall inside the footprint;
* LoD1 instances: the height of the instance whose centroid is **nearest** the
  OSM footprint centroid, accepted only within `LOD1_MATCH_RADIUS_M`.

Data availability, measured 2026-09-11
--------------------------------------
* `GBA.Height` (the raster) — **gated**: the Hugging Face API returns HTTP 401.
* `GBA.LoD1` — public, but the JSON is keyed by GBA's own building ids
  (`ours25wMk4CHN`) and carries `{"height", "var"}` with **no geometry**, so
  spatial matching additionally needs the companion `GBA.ODbLPolygon` dataset.
  The relevant 5-degree cells are ~0.55 GB each.

So the plumbing here is complete and tested, and the acquisition is not. With no
source attached, `NullGbaHeights` returns nothing for every footprint and the
hierarchy degrades to exactly its Stage 12-A behaviour — which is why the
reported fallback fractions are unchanged and remain a stated blocker.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Sequence

__all__ = ["GbaHeightSource", "NullGbaHeights", "RasterGbaHeights",
           "Lod1GbaHeights", "GBA_MATCH_STATISTIC", "LOD1_MATCH_RADIUS_M",
           "GBA_NODATA", "HEIGHT_SOURCE_WORDING", "GbaSource"]

#: Frozen before any city comparison. One statistic, all cities.
GBA_MATCH_STATISTIC = "footprint_median"

#: An LoD1 instance is accepted only if its centroid is this close to the OSM
#: footprint's centroid. Beyond it, the match is refused and the hierarchy falls
#: through -- a wrong building's height is worse than the honest fallback.
LOD1_MATCH_RADIUS_M = 15.0

#: GBA marks missing heights with -999.0.
GBA_NODATA = -999.0

HEIGHT_SOURCE_WORDING: dict[str, str] = {
    "osm_height": "OpenStreetMap explicit height tag",
    "osm_levels": "derived from OpenStreetMap building:levels",
    "gba_estimated": ("satellite-derived, globally estimated building height "
                      "(GlobalBuildingAtlas) -- an estimate, not ground truth, "
                      "not surveyed and not cadastral"),
    "fallback": "deterministic configured fallback constant",
}


@dataclass(frozen=True)
class GbaSource:
    """Provenance of the GBA product."""

    provider: str = "Technical University of Munich / DLR (zhu-xlab)"
    product: str = "GlobalBuildingAtlas GBA.LoD1 / GBA.Height"
    estimation: str = "satellite-derived global estimate"
    match_statistic: str = GBA_MATCH_STATISTIC
    lod1_match_radius_m: float = LOD1_MATCH_RADIUS_M
    wording_rule: str = HEIGHT_SOURCE_WORDING["gba_estimated"]

    def as_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "product": self.product,
                "estimation": self.estimation,
                "match_statistic": self.match_statistic,
                "lod1_match_radius_m": self.lod1_match_radius_m,
                "wording_rule": self.wording_rule}


class GbaHeightSource(abc.ABC):
    """Supplies an estimated height for one OSM footprint, or None."""

    name = "abstract"

    @abc.abstractmethod
    def height_for(self, exterior: Sequence[tuple[float, float]]) -> float | None:
        """Metres, or None when this source has nothing for that footprint."""

    def stats(self) -> dict[str, Any]:
        return {"source": self.name}


class NullGbaHeights(GbaHeightSource):
    """No GBA attached. Every lookup misses, so the hierarchy is unchanged."""

    name = "none"

    def height_for(self, exterior: Sequence[tuple[float, float]]) -> float | None:
        return None


class RasterGbaHeights(GbaHeightSource):
    """GBA.Height raster, sampled as the footprint median (the frozen rule)."""

    name = "gba_height_raster"

    def __init__(self, path: Any, band: int = 1) -> None:
        self.path = path
        self.band = int(band)
        self._hits = 0
        self._misses = 0

    def height_for(self, exterior: Sequence[tuple[float, float]]) -> float | None:
        import numpy as np
        import rasterio
        from rasterio.mask import mask
        from shapely.geometry import Polygon, mapping

        polygon = Polygon(exterior)
        if polygon.is_empty or polygon.area <= 0.0:
            self._misses += 1
            return None
        try:
            with rasterio.open(self.path) as source:
                window, _ = mask(source, [mapping(polygon)], crop=True,
                                 filled=False, indexes=self.band)
        except Exception:
            self._misses += 1
            return None
        values = np.ma.compressed(np.ma.masked_invalid(window))
        values = values[values > GBA_NODATA + 1.0]
        if values.size == 0:
            self._misses += 1
            return None
        self._hits += 1
        return float(np.median(values))

    def stats(self) -> dict[str, Any]:
        return {"source": self.name, "statistic": GBA_MATCH_STATISTIC,
                "hits": self._hits, "misses": self._misses}


class Lod1GbaHeights(GbaHeightSource):
    """GBA.LoD1 instances, matched by nearest centroid within a fixed radius.

    `instances` is a sequence of `(lon, lat, height_m)`. Deliberately dumb and
    deterministic: nearest centroid, one fixed radius, and a refusal beyond it.
    Anything cleverer would become a per-city tuning knob.
    """

    name = "gba_lod1_instances"

    def __init__(self, instances: Sequence[tuple[float, float, float]],
                 radius_m: float = LOD1_MATCH_RADIUS_M) -> None:
        self.instances = [(float(a), float(b), float(c))
                          for a, b, c in instances
                          if float(c) > GBA_NODATA + 1.0]
        self.radius_m = float(radius_m)
        self._hits = 0
        self._misses = 0

    def height_for(self, exterior: Sequence[tuple[float, float]]) -> float | None:
        import math

        if not self.instances or not exterior:
            self._misses += 1
            return None
        lon = sum(p[0] for p in exterior) / len(exterior)
        lat = sum(p[1] for p in exterior) / len(exterior)
        # Local flat-earth metres. The radius is 15 m; projection error over
        # that distance is far below the match tolerance.
        scale_lat = 111_320.0
        scale_lon = 111_320.0 * math.cos(math.radians(lat))

        best, best_distance = None, float("inf")
        for ilon, ilat, height in self.instances:
            dx = (ilon - lon) * scale_lon
            dy = (ilat - lat) * scale_lat
            distance = math.hypot(dx, dy)
            if distance < best_distance:
                best, best_distance = height, distance
        if best is None or best_distance > self.radius_m:
            self._misses += 1
            return None
        self._hits += 1
        return float(best)

    def stats(self) -> dict[str, Any]:
        return {"source": self.name, "statistic": "nearest_centroid",
                "radius_m": self.radius_m,
                "instances": len(self.instances),
                "hits": self._hits, "misses": self._misses}
