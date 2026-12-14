"""
environment/real_city/gba_fetch.py
----------------------------------
Acquiring GlobalBuildingAtlas geometry and heights, and matching them to OSM.

Two public Hugging Face datasets, neither gated:

* **`GBA.ODbLPolygon`** — building footprints, one 5°×5° GeoJSON cell per file,
  **EPSG:3857**, ~170–185 MB per cell. Crucially the features are written **one
  per line**, so a cell can be filtered by a streaming line scan without ever
  holding it in memory.
* **`GBA.LoD1`** — `{gba_key: {"height", "var"}}`, ~550–575 MB per cell.
  Missing heights are `-999.0`.

The join key is the thing to get right. A LoD1 key is
`{source}{id}{region}` — `ours25wMk4CHN`, `clsm2XGqFCHN`, **`osm566040087CHN`** —
while the polygon file carries those three fields separately in its properties.
Joining on the bare `id` finds nothing at all: measured on the Shenzhen cell, 26
candidate polygons against the full 575 MB produced 0 hits and 0 nodata, which
reads exactly like "GBA has no heights here" and is simply a malformed key. A
sampled census of 134 167 keys shows the real composition: 51% `ours…`, 41%
`clsm…`, **8% `osm…`**.

That 8% matters here, because in the smoke areas GBA's polygons are themselves
OSM-sourced: every candidate around Shenzhen came back with `source: "osm"`. For
those the frozen overlap rule degenerates to an identity match with overlap ≈ 1,
which is a property worth stating rather than a reason to swap in an id join —
the spatial rule was frozen first and it returns the same answer.

`GBA.Height`, the raster, is **gated** (HTTP 401) and is therefore not a formal
dependency of this project.

The frozen matching rule
------------------------
Fixed here, before any city-level coverage was examined, and identical for all
three cities:

1. consider only OSM footprints with neither `height` nor `building:levels`;
2. candidate GBA polygons are those intersecting the footprint;
3. a candidate qualifies only if the intersection covers at least
   `MIN_OVERLAP_FRACTION` of the **OSM footprint's** area;
4. if several qualify, the one with the **largest overlap** wins; exact ties
   break on the lexicographically smallest GBA id, so the result cannot depend
   on dictionary ordering;
5. if none qualifies, or the matched id has no usable LoD1 height, the frozen
   9 m fallback applies.

Overlap is computed in the city's own **UTM metres**, not in degrees — an
overlap fraction computed on lon/lat would be distorted by latitude and would
make the threshold mean something different in each city.

Nothing here replaces OSM footprints. GBA supplies a height for a building whose
geometry still comes from OSM.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

__all__ = ["GbaCell", "cell_for", "fetch_polygons", "fetch_heights",
           "GbaPolygonHeights", "MIN_OVERLAP_FRACTION", "MATCHING_RULE",
           "MATCHING_RULE_VERSION", "POLYGON_REPO", "LOD1_REPO"]

POLYGON_REPO = "zhu-xlab/GBA.ODbLPolygon"
LOD1_REPO = "zhu-xlab/GBA.LoD1"
USER_AGENT = ("MT-BP-LHA-research/0.1 "
              "(academic multi-UAV path-planning study)")

#: FROZEN before any city coverage was examined. A candidate must cover at least
#: this fraction of the OSM footprint to be considered the same building.
MIN_OVERLAP_FRACTION = 0.30

#: FROZEN. Ties on overlap break on the smallest GBA id.
MATCHING_RULE = "max_overlap_above_min_fraction"
MATCHING_RULE_VERSION = "stage12b.1"

_ID = re.compile(r'"id"\s*:\s*"([^"]+)"')
_SOURCE = re.compile(r'"source"\s*:\s*"([^"]+)"')


@dataclass(frozen=True)
class GbaCell:
    """One 5x5 degree GBA cell, and where its two halves live."""

    region: str
    name: str

    @property
    def polygon_path(self) -> str:
        return f"{self.region}/{self.name}.geojson"

    @property
    def lod1_path(self) -> str:
        return f"LoD1/{self.region}/{self.name}.json"

    def as_dict(self) -> dict[str, Any]:
        return {"region": self.region, "cell": self.name,
                "polygon_repo": POLYGON_REPO, "polygon_file": self.polygon_path,
                "lod1_repo": LOD1_REPO, "lod1_file": self.lod1_path}


def cell_for(lat: float, lon: float, session: Any = None) -> GbaCell:
    """Find the 5-degree cell containing a point, by asking the repo index.

    The region prefix is not derivable from the coordinates -- 106 E is
    `asiawest` while 110 E is `asiaeast` -- so the listing is the authority
    rather than a guessed rule.
    """
    import math

    import requests

    session = session or requests.Session()
    lat0 = int(math.floor(lat / 5.0) * 5)
    lon0 = int(math.floor(lon / 5.0) * 5)
    name = f"e{lon0:03d}_n{lat0 + 5:02d}_e{lon0 + 5:03d}_n{lat0:02d}"
    listing = session.get(f"https://huggingface.co/api/datasets/{POLYGON_REPO}",
                          timeout=90, headers={"User-Agent": USER_AGENT})
    listing.raise_for_status()
    files = [s["rfilename"] for s in listing.json().get("siblings", [])]
    matches = [f for f in files if f.endswith(f"{name}.geojson")]
    if not matches:
        raise FileNotFoundError(
            f"no GBA polygon cell {name} in {POLYGON_REPO}; the point "
            f"({lat}, {lon}) may be outside GBA coverage")
    return GbaCell(region=matches[0].split("/")[0], name=name)


#: Network retry budget for a resumable stream. Raised from 40 to 500 at the
#: Stage 15 final test: the GBA host drops the connection every few MB, and a
#: 575 MB scan needs far more resumes than 40. This is a ROBUSTNESS number --
#: how many times the same byte range may be re-requested -- and touches no
#: data semantics: the bytes fetched, the chunk carry and the parse are
#: unchanged, and a resume that makes no progress still ends the stream.
def _stream(repo: str, path: str, session: Any = None, attempts: int = 500):
    """Yield decoded lines of a remote file, RESUMING after a dropped connection.

    A 550 MB cell takes long enough that the connection breaks fairly often --
    measured, breaks at 5, 9, 9, 14 and 423 MB in a single fetch, and Shenzhen's
    183 MB polygon cell exhausted a 6-attempt budget outright. Because each retry
    RESUMES, progress is monotone and a large attempt budget costs nothing when
    the link is healthy, so it is set generously rather than tightly. Restarting from zero each time
    would make a large cell effectively unfetchable, so progress is tracked in
    bytes and a retry resumes with a `Range` header. The first partial line
    after a resume is discarded because its head was already yielded.
    """
    import requests

    session = session or requests.Session()
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    offset = 0
    for attempt in range(attempts):
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            response = session.get(url, timeout=600, stream=True,
                                   headers=headers)
            response.raise_for_status()
            pending = b""
            skip_first = offset > 0
            for chunk in response.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                offset += len(chunk)
                pending += chunk
                *lines, pending = pending.split(b'\n')
                for line in lines:
                    if skip_first:
                        skip_first = False
                        continue
                    if line:
                        yield line.decode("utf-8", "replace")
            if pending and not skip_first:
                yield pending.decode("utf-8", "replace")
            return
        except Exception as error:                   # pragma: no cover - network
            if attempt + 1 >= attempts:
                raise
            print(f"    stream broke at {offset / 1e6:.0f} MB "
                  f"({type(error).__name__}); resuming", flush=True)
            time.sleep(min(2.0 * (attempt + 1), 15.0))


def _stream_chunks(repo: str, path: str, session: Any = None,
                   attempts: int = 500, chunk_size: int = 1 << 20):
    """Yield raw byte chunks of a remote file, resuming after a dropped stream.

    Needed because `GBA.LoD1` is ONE JSON object on ONE line: a line-oriented
    reader yields nothing until EOF, and after a resume it discards that single
    line as a partial and yields nothing at all. Measured, that failure looks
    exactly like "the dataset has no heights for these buildings" -- 0 found,
    0 nodata -- which is why the height scan works on chunks instead.
    """
    import requests

    session = session or requests.Session()
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    offset = 0
    for attempt in range(attempts):
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            response = session.get(url, timeout=600, stream=True,
                                   headers=headers)
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                offset += len(chunk)
                yield chunk
            return
        except Exception as error:                   # pragma: no cover - network
            if attempt + 1 >= attempts:
                raise
            print(f"    stream broke at {offset / 1e6:.0f} MB "
                  f"({type(error).__name__}); resuming", flush=True)
            time.sleep(min(2.0 * (attempt + 1), 15.0))


def fetch_polygons(cell: GbaCell, bbox_3857: tuple[float, float, float, float],
                   session: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Polygons intersecting `bbox_3857`, keyed by GBA id.

    A cheap numeric prefilter runs before any JSON parsing: a feature whose line
    contains no coordinate inside the box cannot intersect it, and skipping the
    parse for the other ~99.99% of a 183 MB cell is what makes this practical.
    """
    from shapely.geometry import box, shape

    min_x, min_y, max_x, max_y = bbox_3857
    window = box(min_x, min_y, max_x, max_y)
    kept: dict[str, Any] = {}
    stats: dict[str, Any] = {"lines": 0, "parsed": 0, "kept": 0, "sources": {},
                             "meta": {}}

    for line in _stream(POLYGON_REPO, cell.polygon_path, session):
        stats["lines"] += 1
        text = line.rstrip(",")
        if '"Feature"' not in text:
            continue
        # Prefilter on the first coordinate pair, which is enough to reject
        # almost everything without building a geometry.
        head = text.find("[ [ [")
        if head < 0:
            head = text.find("[[[")
        if head < 0:
            continue
        try:
            first = text[head:head + 80].replace("[", " ").replace(",", " ")
            parts = first.split()
            x0, y0 = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            continue
        # A building is far smaller than the smoke window, so a generous pad
        # around the box keeps every plausible candidate.
        if not (min_x - 500 <= x0 <= max_x + 500
                and min_y - 500 <= y0 <= max_y + 500):
            continue

        stats["parsed"] += 1
        try:
            feature = json.loads(text)
        except json.JSONDecodeError:
            continue
        geometry = shape(feature["geometry"])
        if not geometry.intersects(window):
            continue
        properties = feature.get("properties", {})
        raw_id = str(properties.get("id", ""))
        if not raw_id:
            continue
        source = str(properties.get("source", "?"))
        region = str(properties.get("region", ""))
        # The LoD1 key is source + id + region. Keying on the bare id silently
        # matches nothing.
        key = f"{source}{raw_id}{region}"
        stats["sources"][source] = stats["sources"].get(source, 0) + 1
        kept[key] = geometry
        stats["meta"][key] = {"source": source, "raw_id": raw_id,
                              "region": region}
        stats["kept"] += 1
    return kept, stats


def fetch_heights(cell: GbaCell, wanted: Iterable[str],
                  session: Any = None) -> tuple[dict[str, float], dict[str, Any]]:
    """LoD1 heights for the wanted GBA KEYS (`source + id + region`).

    Pass the keys `fetch_polygons` returns, not the raw ids from the polygon
    properties -- see the module docstring for why that distinction is not
    cosmetic.
    """
    want = set(str(w) for w in wanted)
    found: dict[str, float] = {}
    stats = {"wanted": len(want), "found": 0, "nodata": 0, "bytes": 0}
    if not want:
        return found, stats

    pattern = re.compile(rb'"([^"]+)":\s*\{\s*"height":\s*(-?\d+(?:\.\d+)?)')
    # A key/value pair can straddle a chunk boundary, so the tail of each chunk
    # is carried into the next. 4 KB is far longer than the longest pair.
    carry = b""
    overlap = 4096
    for chunk in _stream_chunks(LOD1_REPO, cell.lod1_path, session):
        stats["bytes"] += len(chunk)
        buffer = carry + chunk
        for raw_key, raw_value in pattern.findall(buffer):
            gba_key = raw_key.decode("utf-8", "replace")
            if gba_key not in want:
                continue
            value = float(raw_value)
            if value <= -998.0:
                stats["nodata"] += 1
                continue
            found[gba_key] = value
        carry = buffer[-overlap:]
    stats["found"] = len(found)
    return found, stats


@dataclass
class GbaPolygonHeights:
    """The frozen overlap rule, over pre-fetched polygons and heights.

    `frame` converts both sides into the city's UTM metres, so the overlap
    fraction means the same thing in Shenzhen and in Chongqing.
    """

    polygons: dict[str, Any]
    heights: dict[str, float]
    frame: Any
    min_overlap: float = MIN_OVERLAP_FRACTION
    name: str = "gba_lod1_polygon_overlap"
    last_match: dict[str, Any] | None = field(default=None, init=False)
    _hits: int = field(default=0, init=False)
    _misses: int = field(default=0, init=False)
    _no_height: int = field(default=0, init=False)
    _below_overlap: int = field(default=0, init=False)
    _projected: dict[str, Any] | None = field(default=None, init=False)

    def _utm(self) -> dict[str, Any]:
        """GBA polygons, once, in the city's UTM metres."""
        if self._projected is None:
            from pyproj import Transformer
            from shapely.ops import transform

            to_utm = Transformer.from_crs("EPSG:3857", f"EPSG:{self.frame.epsg}",
                                          always_xy=True).transform
            self._projected = {gid: transform(to_utm, geom)
                               for gid, geom in self.polygons.items()}
        return self._projected

    def height_for(self, exterior) -> float | None:
        from shapely.geometry import Polygon

        self.last_match = None
        try:
            east, north = self.frame.to_world(
                [p[0] for p in exterior], [p[1] for p in exterior])
        except Exception:
            self._misses += 1
            return None
        # `to_world` subtracts the local origin; add it back so both sides are
        # in the same projected frame.
        footprint = Polygon(zip(
            [float(v) + self.frame.local_origin_e for v in east],
            [float(v) + self.frame.local_origin_n for v in north]))
        if footprint.is_empty or footprint.area <= 0.0:
            self._misses += 1
            return None

        best: tuple[float, str] | None = None
        for gba_id, geometry in self._utm().items():
            if not geometry.intersects(footprint):
                continue
            try:
                overlap = geometry.intersection(footprint).area
            except Exception:
                continue
            fraction = overlap / footprint.area
            if fraction < self.min_overlap:
                continue
            # Largest overlap wins; exact ties break on the smallest id so the
            # answer cannot depend on dict ordering.
            if best is None or (fraction, ) > (best[0], ) or (
                    fraction == best[0] and gba_id < best[1]):
                best = (fraction, gba_id)

        if best is None:
            self._below_overlap += 1
            self._misses += 1
            return None
        fraction, gba_id = best
        height = self.heights.get(gba_id)
        if height is None or height <= 0.0:
            self._no_height += 1
            self._misses += 1
            self.last_match = {"gba_id": gba_id, "overlap_fraction": fraction,
                               "height_m": None,
                               "rule_version": MATCHING_RULE_VERSION,
                               "outcome": "matched polygon has no LoD1 height"}
            return None

        self._hits += 1
        self.last_match = {"gba_id": gba_id, "overlap_fraction": fraction,
                           "height_m": float(height),
                           "rule_version": MATCHING_RULE_VERSION,
                           "outcome": "matched"}
        return float(height)

    def stats(self) -> dict[str, Any]:
        return {"source": self.name, "rule": MATCHING_RULE,
                "rule_version": MATCHING_RULE_VERSION,
                "min_overlap_fraction": self.min_overlap,
                "polygons_available": len(self.polygons),
                "heights_available": len(self.heights),
                "hits": self._hits, "misses": self._misses,
                "below_overlap": self._below_overlap,
                "matched_but_no_height": self._no_height}
