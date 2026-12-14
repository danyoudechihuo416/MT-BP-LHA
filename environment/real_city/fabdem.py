"""
environment/real_city/fabdem.py
-------------------------------
FABDEM V1.2 — the formal real-city terrain source.

FABDEM ("Forest And Buildings removed Copernicus DEM") is a global **bare-earth**
terrain product: Copernicus GLO-30 with forest canopy and building surfaces
removed by a machine-learning correction. That is precisely the defect Stage 12-A
measured in the AWS terrain tiles, which are a SURFACE model — elevation there ran
1.6–6.1 m higher under building footprints than over open ground, so building
heights were partially double-counted.

    Hawker, L., Uhe, P., Paulo, L., Sosa, J., Savage, J., Sampson, C. and Neal,
    J. (2022). "A 30 m global map of elevation with forests and buildings
    removed." *Environmental Research Letters* 17, 024016.

Distribution and access
-----------------------
Published by the University of Bristol at data.bris, dataset
`s5hqmjcdj8yo2ibzi9b4ew3sn`, licensed **CC BY-NC-SA 4.0** (non-commercial —
appropriate for academic work, and it must be cited).

The tiles are 1°×1° GeoTIFFs bundled into 10°×10° zip archives of 0.6–2.9 GB. A
city needs one 1° tile, so this module range-fetches the archive's central
directory and then just that member, rather than downloading gigabytes to use a
few megabytes. The server advertises `Accept-Ranges: bytes` and answers 206.

It goes through the existing `DEMProvider` API. There is no parallel real-city
path: `FabdemProvider` materialises a local GeoTIFF and hands it to `RasterDEM`,
so the reprojection, the nodata policy, the unit assertion and the north-up flip
all stay in one authoritative place.

**Resolution honesty.** FABDEM is ~30 m / 1 arc-second natively. Resampling it
onto a 10 m planner grid does NOT create 10 m terrain information, and any paper
wording must state the native source resolution rather than the grid spacing.
`NATIVE_RESOLUTION_M` is carried through every provenance record so the number is
never lost.
"""

from __future__ import annotations

import io
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

__all__ = ["FabdemSource", "FabdemProvider", "HttpRangeFile", "tile_name",
           "archive_name", "archives_for_bbox", "NATIVE_RESOLUTION_M"]

BASE_URL = "https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4ew3sn/"
USER_AGENT = ("MT-BP-LHA-research/0.1 "
              "(academic multi-UAV path-planning study)")

#: Native ground sample distance. Stated everywhere; never silently replaced by
#: the planner's voxel size.
NATIVE_RESOLUTION_M = 30.0


@dataclass(frozen=True)
class FabdemSource:
    """Provenance of the product. Recorded with every fetch."""

    provider: str = "University of Bristol (data.bris)"
    product: str = "FABDEM V1.2 (Forest And Buildings removed Copernicus DEM)"
    version: str = "V1-2"
    dataset_id: str = "s5hqmjcdj8yo2ibzi9b4ew3sn"
    native_resolution_m: float = NATIVE_RESOLUTION_M
    native_resolution_note: str = "~30 m / 1 arc-second"
    vertical_unit: str = "metre"
    vertical_datum: str = "EGM2008 geoid (inherited from Copernicus GLO-30)"
    source_crs: str = "EPSG:4326"
    nodata: float = -9999.0
    licence: str = "CC BY-NC-SA 4.0 (non-commercial)"
    citation: str = (
        "Hawker, L., Uhe, P., Paulo, L., Sosa, J., Savage, J., Sampson, C., "
        "Neal, J. (2022). A 30 m global map of elevation with forests and "
        "buildings removed. Environmental Research Letters 17, 024016.")
    terrain_model: str = "bare earth (DTM)"

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "product": self.product,
            "version": self.version, "dataset_id": self.dataset_id,
            "nominal_resolution_m": self.native_resolution_m,
            "nominal_resolution_note": self.native_resolution_note,
            "vertical_unit": self.vertical_unit,
            "vertical_datum": self.vertical_datum,
            "source_crs": self.source_crs, "nodata_value": self.nodata,
            "licence": self.licence, "citation": self.citation,
            "terrain_model": self.terrain_model,
            "resolution_caveat": (
                "native ~30 m; resampling onto the 10 m planner grid does not "
                "create 10 m terrain information"),
        }


# --------------------------------------------------------------------------- #
# tile naming
# --------------------------------------------------------------------------- #
def _ns(lat: int) -> str:
    return f"{'N' if lat >= 0 else 'S'}{abs(int(lat)):02d}"


def _ew(lon: int) -> str:
    return f"{'E' if lon >= 0 else 'W'}{abs(int(lon)):03d}"


def tile_name(lat: float, lon: float) -> str:
    """The 1x1 degree FABDEM tile containing a point, by its south-west corner."""
    return (f"{_ns(math.floor(lat))}{_ew(math.floor(lon))}"
            f"_FABDEM_V1-2.tif")


def archive_name(lat: float, lon: float) -> str:
    """The 10x10 degree archive containing that tile."""
    lat0 = int(math.floor(lat / 10.0) * 10)
    lon0 = int(math.floor(lon / 10.0) * 10)
    return (f"{_ns(lat0)}{_ew(lon0)}-{_ns(lat0 + 10)}{_ew(lon0 + 10)}"
            f"_FABDEM_V1-2.zip")


def archives_for_bbox(bbox: Iterable[float]) -> list[tuple[str, str]]:
    """(archive, tile) pairs covering `bbox` = (south, west, north, east)."""
    south, west, north, east = (float(v) for v in bbox)
    out: list[tuple[str, str]] = []
    lat = math.floor(south)
    while lat <= math.floor(north):
        lon = math.floor(west)
        while lon <= math.floor(east):
            pair = (archive_name(lat, lon), tile_name(lat, lon))
            if pair not in out:
                out.append(pair)
            lon += 1
        lat += 1
    return out


# --------------------------------------------------------------------------- #
# range-reading a remote zip
# --------------------------------------------------------------------------- #
class HttpRangeFile(io.RawIOBase):
    """A seekable read-only file over HTTP range requests.

    Lets `zipfile` open a multi-gigabyte remote archive and pull one member,
    fetching only the central directory and that member's bytes. Without this a
    single 1 degree tile would cost a 0.6-2.9 GB download.
    """

    def __init__(self, url: str, session: Any = None, timeout_s: float = 120.0):
        import requests

        self.url = str(url)
        self.timeout_s = float(timeout_s)
        self._session = session or requests.Session()
        head = self._session.head(self.url, timeout=self.timeout_s,
                                  headers={"User-Agent": USER_AGENT},
                                  allow_redirects=True)
        if head.status_code != 200:
            raise RuntimeError(f"HEAD {self.url} returned {head.status_code}")
        if head.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise RuntimeError(
                f"{self.url} does not advertise byte ranges; a whole-archive "
                "download would be needed and this module refuses to start one "
                "silently")
        self._size = int(head.headers["Content-Length"])
        self._position = 0
        self.bytes_fetched = 0

    # --- io plumbing -------------------------------------------------- #
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._position = int(offset)
        elif whence == io.SEEK_CUR:
            self._position += int(offset)
        else:
            self._position = self._size + int(offset)
        self._position = max(0, min(self._position, self._size))
        return self._position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._position
        if size <= 0 or self._position >= self._size:
            return b""
        last = min(self._position + size, self._size) - 1
        response = self._session.get(
            self.url, timeout=self.timeout_s,
            headers={"User-Agent": USER_AGENT,
                     "Range": f"bytes={self._position}-{last}"})
        if response.status_code != 206:
            raise RuntimeError(
                f"range request returned {response.status_code}, not 206")
        payload = response.content
        self._position += len(payload)
        self.bytes_fetched += len(payload)
        return payload

    def readinto(self, buffer) -> int:
        payload = self.read(len(buffer))
        buffer[:len(payload)] = payload
        return len(payload)


def fetch_tile(archive: str, member: str, destination: Path,
               session: Any = None) -> tuple[Path, dict[str, Any]]:
    """Extract one 1x1 degree tile from a remote FABDEM archive."""
    from .cache import sha256_bytes

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = BASE_URL + archive
    handle = HttpRangeFile(url, session=session)
    with zipfile.ZipFile(io.BufferedReader(handle)) as bundle:
        names = bundle.namelist()
        match = next((n for n in names if n.endswith(member)), None)
        if match is None:
            raise FileNotFoundError(
                f"{member} is not in {archive}; the archive holds "
                f"{len(names)} members, e.g. {names[:3]}")
        payload = bundle.read(match)
    destination.write_bytes(payload)
    return destination, {
        "archive": archive, "member": match,
        "archive_url": url, "sha256": sha256_bytes(payload),
        "bytes": len(payload), "range_bytes_fetched": handle.bytes_fetched,
    }


# --------------------------------------------------------------------------- #
# the provider
# --------------------------------------------------------------------------- #
class FabdemProvider:
    """`DEMProvider` backed by FABDEM V1.2 tiles.

    Materialises the tiles covering the frame's bbox into `cache_dir`, mosaics
    them if there is more than one, and delegates to `RasterDEM`. Delegating is
    the point: the reprojection, nodata policy, unit assertion and orientation
    flip stay in the one authoritative raster path.
    """

    name = "fabdem_v1-2"

    def __init__(self, cache_dir: Path | str, session: Any = None,
                 resampling: str = "bilinear") -> None:
        self.cache_dir = Path(cache_dir)
        self.session = session
        self.resampling = str(resampling)
        self.source = FabdemSource()
        self.tiles: list[dict[str, Any]] = []

    def materialise(self, bbox: Iterable[float]) -> Path:
        """Ensure a local GeoTIFF covering `bbox` exists; return its path."""
        import rasterio
        from rasterio.merge import merge

        pairs = archives_for_bbox(bbox)
        if not pairs:
            raise ValueError(f"no FABDEM tile covers bbox {tuple(bbox)}")

        paths: list[Path] = []
        self.tiles = []
        for archive, member in pairs:
            target = self.cache_dir / member
            if target.exists():
                from .cache import sha256_file

                record = {"archive": archive, "member": member,
                          "archive_url": BASE_URL + archive,
                          "sha256": sha256_file(target),
                          "bytes": target.stat().st_size,
                          "range_bytes_fetched": 0, "cached": True}
            else:
                target, record = fetch_tile(archive, member, target,
                                            session=self.session)
                record["cached"] = False
            paths.append(target)
            self.tiles.append(record)

        if len(paths) == 1:
            return paths[0]
        mosaic_path = self.cache_dir / f"mosaic_{len(paths)}_tiles.tif"
        datasets = [rasterio.open(p) for p in paths]
        try:
            data, transform = merge(datasets)
            profile = datasets[0].profile
            profile.update(height=data.shape[1], width=data.shape[2],
                           transform=transform, count=1, driver="GTiff")
            with rasterio.open(mosaic_path, "w", **profile) as out:
                out.write(data[0], 1)
        finally:
            for dataset in datasets:
                dataset.close()
        return mosaic_path

    def sample(self, frame, cells: int, voxel_size: float, policy):
        from .dem import RasterDEM

        raster = self.materialise(frame.wgs84_bbox())
        sample = RasterDEM(raster, resampling=self.resampling).sample(
            frame, cells, voxel_size, policy)
        sample.provider = self.name
        sample.metadata.update(self.source.as_dict())
        sample.metadata["tiles"] = [t["member"] for t in self.tiles]
        sample.metadata["tile_count"] = len(self.tiles)
        return sample
