"""
environment/real_city/osm_buildings.py
--------------------------------------
OSM building footprints: Overpass query, parsing, and height resolution.

Dependencies are deliberately minimal -- `requests` for the query, `shapely` for
geometry. `osmnx` and `geopandas` are NOT used: everything needed here is one
Overpass call and polygon assembly, and both packages would pull a large
transitive tree (including a second GEOS binding and a pandas dependency) to
save a few dozen lines.

Fetching and parsing are separate on purpose. Every test in this stage runs
against a saved fixture through `parse_overpass_json`, so the offline suite never
touches the network.

Height resolution follows the frozen priority in `config.HeightPolicy`:
explicit `height` tag, then `building:levels` x floor height, then a single
deterministic configured fallback. Nothing is randomised, and the per-source
counts are reported so the fallback's share of a city is always visible.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = ["BuildingFeature", "OverpassError", "build_query", "USER_AGENT", "MIRRORS",
           "parse_overpass_json", "fetch_overpass", "parse_height_tag",
           "resolve_height"]

DEFAULT_ENDPOINT = "https://overpass-api.de/api/interpreter"
USER_AGENT = ("MT-BP-LHA-research/0.1 "
              "(academic multi-UAV path-planning study)")

#: Public Overpass instances, tried in order. The main endpoint answers 504 under
#: load often enough that a single attempt is not a usable interface; mirrors run
#: the same software over the same database.
MIRRORS: tuple[str, ...] = (
    DEFAULT_ENDPOINT,
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.osm.jp/api/interpreter",
)

#: "12", "12.5", "12 m", "12m", "12.5 metres". Feet/inches are handled
#: separately because OSM permits `height=40'` on some imports.
_NUMBER = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(m|metre|metres|meter|meters)?\s*$",
                     re.IGNORECASE)
_FEET = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:'|ft|feet)\s*$", re.IGNORECASE)
_FEET_INCHES = re.compile(r"^\s*([+-]?\d+)\s*'\s*(\d+(?:\.\d+)?)\s*\"\s*$")

_FOOT_M = 0.3048


class OverpassError(RuntimeError):
    """The Overpass query failed. Never downgraded to an empty result."""


@dataclass
class BuildingFeature:
    """One parsed OSM building: geometry in WGS84, plus its provenance."""

    osm_id: str
    #: Exterior ring as (lon, lat) pairs, and any interior rings (holes).
    exterior: list[tuple[float, float]]
    interiors: list[list[tuple[float, float]]] = field(default_factory=list)
    tags: dict[str, str] = field(default_factory=dict)
    height_m: float = 0.0
    #: Which frozen rule produced `height_m`, from `config.HEIGHT_SOURCES`.
    height_source: str = "fallback"
    #: Present only for `gba_estimated`: the matched GBA id, the overlap
    #: statistic that justified it, and the matching-rule version. Kept so a
    #: reader can reproduce the match without re-running the join.
    match: dict[str, Any] | None = None

    def as_metadata(self) -> dict[str, Any]:
        record = {"osm_id": self.osm_id, "height_m": round(self.height_m, 3),
                  "height_source": self.height_source,
                  "vertices": len(self.exterior), "holes": len(self.interiors)}
        if self.match:
            record["match"] = self.match
        return record


# --------------------------------------------------------------------------- #
# height resolution
# --------------------------------------------------------------------------- #
def parse_height_tag(raw: Any) -> float | None:
    """Parse an OSM height string to metres, or None if it is not usable.

    Returns None rather than a guess for anything unparseable, so a malformed
    tag falls through to the next frozen rule instead of inventing a number.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    match = _FEET_INCHES.match(text)
    if match:
        return (float(match.group(1)) + float(match.group(2)) / 12.0) * _FOOT_M
    match = _FEET.match(text)
    if match:
        return float(match.group(1)) * _FOOT_M
    match = _NUMBER.match(text)
    if match:
        return float(match.group(1))
    return None


def resolve_height(tags: Mapping[str, str], policy,
                   gba_height: float | None = None) -> tuple[float, str]:
    """Apply the frozen four-level priority. Returns (metres, source).

    `gba_height` is consulted ONLY when OSM offers neither a height tag nor
    levels -- GBA is an enrichment for the gap, never a replacement for a
    measured tag.
    """
    explicit = parse_height_tag(tags.get("height"))
    if explicit is not None and explicit > 0.0:
        return _clamp(explicit, policy), "osm_height"

    levels = parse_height_tag(tags.get("building:levels"))
    if levels is not None and levels > 0.0:
        return _clamp(levels * policy.floor_height_m, policy), "osm_levels"

    if gba_height is not None and gba_height > 0.0:
        return _clamp(float(gba_height), policy), "gba_estimated"

    return _clamp(policy.fallback_height_m, policy), "fallback"


def _clamp(value: float, policy) -> float:
    return float(min(max(value, policy.min_height_m), policy.max_height_m))


# --------------------------------------------------------------------------- #
# query
# --------------------------------------------------------------------------- #
def build_query(bbox: Sequence[float], timeout_s: int = 180) -> str:
    """Overpass QL for every building in `bbox` = (south, west, north, east).

    `out geom` returns node coordinates inline, which is what lets this module
    assemble polygons without a second lookup pass and without osmnx.
    """
    south, west, north, east = (float(v) for v in bbox)
    if not (south < north and west < east):
        raise ValueError(f"degenerate bbox {bbox}")
    area = f"{south},{west},{north},{east}"
    return (
        f"[out:json][timeout:{int(timeout_s)}];\n"
        f"(\n"
        f"  way[\"building\"]({area});\n"
        f"  relation[\"building\"][\"type\"=\"multipolygon\"]({area});\n"
        f");\n"
        f"out geom;\n"
    )


def fetch_overpass(query: str, endpoint: str | None = None,
                   timeout_s: float = 240.0, attempts: int = 2,
                   backoff_s: float = 5.0) -> bytes:
    """Run one Overpass query and return the RAW bytes.

    Raw bytes, not parsed JSON, because the provenance record hashes exactly what
    the server sent. Hashing a re-serialised structure would record a hash of our
    own formatting.

    Tries each mirror in turn, twice, with a short backoff. A 429 or 504 from a
    free public API is a load condition rather than a fault in the query, and
    treating one as fatal would make the interface look broken when it is not.
    The delay is deliberate politeness, not just resilience.
    """
    import time

    import requests

    # Overpass answers 406 to a request with no User-Agent. Identifying the
    # client is also the etiquette its operators ask for.
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    endpoints = (endpoint,) if endpoint else MIRRORS
    failures: list[str] = []

    for attempt in range(max(1, int(attempts))):
        for target in endpoints:
            try:
                response = requests.post(target, data={"data": query},
                                         headers=headers, timeout=timeout_s)
            except Exception as error:               # pragma: no cover - network
                failures.append(f"{target}: {type(error).__name__}: {error}")
                continue
            if response.status_code == 200:
                return response.content
            failures.append(f"{target}: HTTP {response.status_code}")
            if response.status_code not in (429, 502, 503, 504):
                # A 400 means the query itself is wrong; retrying elsewhere
                # would just repeat the same mistake more slowly.
                raise OverpassError(
                    f"Overpass returned HTTP {response.status_code}: "
                    f"{response.text[:200]}")
        if attempt + 1 < attempts:                   # pragma: no cover - network
            time.sleep(backoff_s * (attempt + 1))

    raise OverpassError(
        "every Overpass endpoint failed:\n  " + "\n  ".join(failures))


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _ring(geometry: Iterable[Mapping[str, Any]]) -> list[tuple[float, float]]:
    return [(float(node["lon"]), float(node["lat"])) for node in geometry
            if "lon" in node and "lat" in node]


def _closed(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(ring) >= 2 and ring[0] != ring[-1]:
        return [*ring, ring[0]]
    return ring


def _gba_match(gba: Any) -> dict[str, Any] | None:
    """The provenance of the last lookup, if the source records one."""
    record = getattr(gba, "last_match", None)
    return dict(record) if isinstance(record, dict) else None


def _gba_height(gba: Any, tags: Mapping[str, str],
                ring: Sequence[tuple[float, float]]) -> float | None:
    """Ask the GBA source, but only when OSM has nothing.

    Skipping the lookup when OSM already answers is not just an optimisation:
    it makes the hierarchy's order structural rather than a convention someone
    could reorder later without noticing.
    """
    if gba is None:
        return None
    if parse_height_tag(tags.get("height")) or \
            parse_height_tag(tags.get("building:levels")):
        return None
    try:
        return gba.height_for(ring)
    except Exception:
        return None


def parse_overpass_json(raw: bytes | str | Mapping[str, Any], policy,
                        gba: Any = None,
                        ) -> tuple[list[BuildingFeature], dict[str, int]]:
    """Parse an Overpass response into building features.

    Returns the features and a rejection tally. A feature is REJECTED, never
    repaired, when its geometry cannot form a ring -- a two-point "polygon" is
    not a building, and silently closing it would stamp occupancy that no source
    data supports.
    """
    if isinstance(raw, (bytes, bytearray)):
        payload = json.loads(bytes(raw).decode("utf-8"))
    elif isinstance(raw, str):
        payload = json.loads(raw)
    else:
        payload = raw

    features: list[BuildingFeature] = []
    rejected = {"too_few_vertices": 0, "no_geometry": 0, "empty_outer": 0,
                "unsupported_type": 0}

    for element in payload.get("elements", []):
        kind = element.get("type")
        if kind == "way":
            ring = _ring(element.get("geometry") or [])
            if not ring:
                rejected["no_geometry"] += 1
                continue
            ring = _closed(ring)
            if len(ring) < 4:                        # 3 distinct points + closure
                rejected["too_few_vertices"] += 1
                continue
            tags = {str(k): str(v) for k, v in (element.get("tags") or {}).items()}
            height, source = resolve_height(
                tags, policy, _gba_height(gba, tags, ring))
            features.append(BuildingFeature(
                osm_id=f"way/{element.get('id')}", exterior=ring, interiors=[],
                tags=tags, height_m=height, height_source=source,
                match=_gba_match(gba) if source == "gba_estimated" else None))

        elif kind == "relation":
            outers: list[list[tuple[float, float]]] = []
            inners: list[list[tuple[float, float]]] = []
            for member in element.get("members") or []:
                ring = _ring(member.get("geometry") or [])
                if len(ring) < 3:
                    continue
                ring = _closed(ring)
                if len(ring) < 4:
                    continue
                (inners if member.get("role") == "inner" else outers).append(ring)
            if not outers:
                rejected["empty_outer"] += 1
                continue
            tags = {str(k): str(v) for k, v in (element.get("tags") or {}).items()}
            height, source = resolve_height(
                tags, policy, _gba_height(gba, tags, outers[0]))
            match = _gba_match(gba) if source == "gba_estimated" else None
            # A multipolygon relation becomes one feature per outer ring, all
            # carrying the relation's tags and holes. Holes that fall outside an
            # outer ring are dropped by the rasteriser, which tests containment.
            for index, outer in enumerate(outers):
                features.append(BuildingFeature(
                    osm_id=f"relation/{element.get('id')}"
                           + (f"#{index}" if len(outers) > 1 else ""),
                    exterior=outer, interiors=list(inners), tags=tags,
                    height_m=height, height_source=source, match=match))

        elif kind is not None and kind != "node":
            rejected["unsupported_type"] += 1

    return features, rejected
