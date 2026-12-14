"""
environment/real_city/dem.py
----------------------------
DEM terrain: a provider abstraction and the raster -> `Terrain` conversion.

The pipeline is

    source elevation raster (any CRS, any resolution)
        -> reprojected + resampled onto the planner's (nx, ny) column grid
        -> `environment.terrain.Terrain`, absolute metres in the local datum

`Terrain` is the project's existing terrain representation and is not changed;
this module only produces one.

Missing data
------------
Nodata is never silently replaced by zero. A zero-filled hole in Chongqing would
read as a sea-level plateau -- a plausible-looking map that is simply false, and
one that would quietly change every AGL in that column. The policy is
`nearest` (fill from the closest valid cell in the clipped window) or `fail`, the
nodata fraction is measured and reported, and an import whose window is more than
`max_nodata_fraction` missing is refused outright.

Vertical units are asserted, not assumed: the planner works in metres and a DEM
in feet would produce a map whose relief is 3.28x too large while every
individual number still looked reasonable.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["DEMProvider", "FlatDEM", "RasterDEM", "DEMSample", "sample_to_terrain"]


@dataclass
class DEMSample:
    """Elevations on the planner's column grid, plus how they were obtained."""

    #: (nx, ny) absolute elevation in metres, x fastest -- matching `Terrain`.
    elevation: np.ndarray
    nodata_fraction: float
    filled_cells: int
    provider: str
    metadata: dict[str, Any]

    @property
    def min(self) -> float:
        return float(self.elevation.min())

    @property
    def max(self) -> float:
        return float(self.elevation.max())

    @property
    def relief(self) -> float:
        return self.max - self.min

    def summary(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "min_elevation_m": round(self.min, 3),
            "median_elevation_m": round(float(np.median(self.elevation)), 3),
            "max_elevation_m": round(self.max, 3),
            "relief_m": round(self.relief, 3),
            "nodata_fraction": round(self.nodata_fraction, 6),
            "filled_cells": int(self.filled_cells),
            **self.metadata,
        }


class DEMProvider(abc.ABC):
    """Anything that can supply elevations on the planner's column grid."""

    name = "abstract"

    @abc.abstractmethod
    def sample(self, frame, cells: int, voxel_size: float, policy) -> DEMSample:
        """Return an (cells, cells) elevation grid in the frame's world extent."""


class FlatDEM(DEMProvider):
    """A constant surface. For offline tests and deliberately flat baselines."""

    name = "flat"

    def __init__(self, elevation_m: float = 0.0) -> None:
        self.elevation_m = float(elevation_m)

    def sample(self, frame, cells: int, voxel_size: float, policy) -> DEMSample:
        grid = np.full((cells, cells), self.elevation_m, dtype=np.float32)
        return DEMSample(elevation=grid, nodata_fraction=0.0, filled_cells=0,
                         provider=self.name,
                         metadata={"constant_elevation_m": self.elevation_m})


class RasterDEM(DEMProvider):
    """A GeoTIFF (or anything rasterio opens), reprojected onto the grid.

    Reading through rasterio's own warped VRT keeps the reprojection, the
    resampling kernel and the nodata mask in one authoritative implementation
    rather than a hand-rolled interpolation that would have to re-derive the
    raster's affine transform.
    """

    name = "raster"

    def __init__(self, path: Path | str, band: int = 1,
                 resampling: str = "bilinear") -> None:
        self.path = Path(path)
        self.band = int(band)
        self.resampling = str(resampling)

    def sample(self, frame, cells: int, voxel_size: float, policy) -> DEMSample:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import from_origin
        from rasterio.vrt import WarpedVRT

        if not self.path.exists():
            raise FileNotFoundError(f"DEM raster not found: {self.path}")
        method = getattr(Resampling, self.resampling, Resampling.bilinear)
        min_e, min_n, max_e, max_n = frame.projected_bounds

        # Warp straight onto the planner's own column grid: same CRS, same
        # extent, same cell size. Reading a window out of a differently-gridded
        # VRT and resampling afterwards would resample twice, and WarpedVRT
        # refuses boundless windows anyway -- so the destination grid is stated
        # up front and everything outside the source comes back masked.
        destination = from_origin(min_e, max_n, voxel_size, voxel_size)

        with rasterio.open(self.path) as source:
            units = source.units or ()
            unit = units[self.band - 1] if len(units) >= self.band else None
            if unit not in (None, "", "metre", "meter", "m"):
                raise ValueError(
                    f"DEM vertical unit {unit!r} is not metres; the planner "
                    "works in metres throughout and a silent unit mismatch "
                    "would scale all relief")
            product = {
                "source_path": str(self.path),
                "source_crs": str(source.crs),
                "source_resolution_m": [abs(float(source.res[0])),
                                        abs(float(source.res[1]))],
                "nodata_value": (None if source.nodata is None
                                 else float(source.nodata)),
                "resampling": self.resampling,
            }
            with WarpedVRT(source, crs=f"EPSG:{frame.epsg}",
                           transform=destination, width=cells, height=cells,
                           resampling=method) as vrt:
                data = vrt.read(self.band, masked=True)

        array = np.ma.masked_invalid(np.ma.asarray(data, dtype=np.float64))
        missing = np.ma.getmaskarray(array)
        fraction = float(missing.mean())
        if fraction > policy.max_nodata_fraction:
            raise ValueError(
                f"DEM window is {fraction:.1%} nodata, above the "
                f"{policy.max_nodata_fraction:.0%} limit; refusing rather than "
                "reporting interpolated values as measured terrain")
        if fraction > 0.0 and policy.missing_data == "fail":
            raise ValueError(
                f"DEM window has {fraction:.3%} nodata and the terrain policy "
                "is 'fail'")

        filled = int(missing.sum())
        elevation = _fill_nearest(np.ma.filled(array, np.nan))

        # rasterio returns (row, col) = (north-down, east-right); the planner's
        # grid is (x=east, y=north) with y increasing upward, so transpose and
        # flip the row axis. Getting this wrong mirrors the whole city.
        grid = np.ascontiguousarray(elevation[::-1, :].T).astype(np.float32)
        return DEMSample(elevation=grid, nodata_fraction=fraction,
                         filled_cells=filled, provider=self.name,
                         metadata=product)


def _fill_nearest(values: np.ndarray) -> np.ndarray:
    """Replace NaN with the nearest valid value. Never with zero."""
    missing = np.isnan(values)
    if not missing.any():
        return values
    if missing.all():
        raise ValueError(
            "the DEM window contains no valid elevation at all; there is "
            "nothing to interpolate from")
    from scipy.ndimage import distance_transform_edt

    _, nearest = distance_transform_edt(missing, return_distances=True,
                                        return_indices=True)
    return values[tuple(nearest)]


def sample_to_terrain(sample: DEMSample, spec):
    """Wrap a sampled elevation grid in the project's `Terrain` object."""
    from environment.terrain import Terrain

    if sample.elevation.shape != (spec.nx, spec.ny):
        raise ValueError(
            f"DEM sample {sample.elevation.shape} does not match the grid "
            f"columns {(spec.nx, spec.ny)}")
    return Terrain(sample.elevation.astype(np.float32, copy=True),
                   spec.voxel_size, spec.origin)
