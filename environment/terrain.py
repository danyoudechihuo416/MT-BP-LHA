"""
environment/terrain.py
----------------------
Ground elevation model: a 2D height field lifted into the 3D voxel grid.

Stage      : 1
Status     : IMPLEMENTED (synthetic). Stage 11 will add a `from_dem()` path.

The terrain is the lower boundary of the airspace. It provides:
  * `height_at(x, y)`  -- bilinear ground elevation, used for AGL limits;
  * `stamp_into(map)`  -- fills the voxel `terrain_height` channel and marks
    every voxel whose centre lies below the surface as `occupied`.

The synthetic field is fractional Brownian motion (see `environment.noise`)
rescaled to `[base_height, base_height + max_relief]` and then smoothed, which
gives a rolling landscape without cliffs -- Chongqing's real relief comes later
from a DEM, not from cranking `roughness` up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

from .noise import fbm_2d, gaussian_blur_2d

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .voxel_map import VoxelGridSpec, VoxelMap

__all__ = ["Terrain", "TerrainConfig"]

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class TerrainConfig:
    """Parameters of the synthetic height field (`environment.terrain` in YAML)."""

    base_height: float = 0.0
    max_relief: float = 40.0
    roughness: float = 0.55
    smoothing_sigma: float = 2.0
    octaves: int = 5

    def __post_init__(self) -> None:
        if self.max_relief < 0.0:
            raise ValueError(f"max_relief must be >= 0, got {self.max_relief}")
        if not 0.0 < self.roughness < 1.0:
            raise ValueError(f"roughness must lie in (0, 1), got {self.roughness}")
        if self.smoothing_sigma < 0.0:
            raise ValueError(f"smoothing_sigma must be >= 0, got {self.smoothing_sigma}")

    @classmethod
    def from_config(cls, terrain_cfg: Mapping[str, Any]) -> "TerrainConfig":
        return cls(
            base_height=float(terrain_cfg.get("base_height", 0.0)),
            max_relief=float(terrain_cfg.get("max_relief", 40.0)),
            roughness=float(terrain_cfg.get("roughness", 0.55)),
            smoothing_sigma=float(terrain_cfg.get("smoothing_sigma", 2.0)),
            octaves=int(terrain_cfg.get("octaves", 5)),
        )


class Terrain:
    """A 2D ground-elevation field aligned with the voxel grid's (x, y) columns."""

    def __init__(
        self,
        height: FloatArray,
        voxel_size: float,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        if height.ndim != 2:
            raise ValueError(f"height must be 2D, got shape {height.shape}")
        if voxel_size <= 0.0:
            raise ValueError(f"voxel_size must be positive, got {voxel_size}")
        self.height: FloatArray = height.astype(np.float32, copy=False)
        self.voxel_size = float(voxel_size)
        self.origin = (float(origin[0]), float(origin[1]), float(origin[2]))

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def random(
        cls,
        spec: "VoxelGridSpec",
        config: TerrainConfig,
        rng: np.random.Generator,
    ) -> "Terrain":
        """Generate a synthetic rolling height field for the given grid."""
        field = fbm_2d(
            (spec.nx, spec.ny),
            rng,
            octaves=config.octaves,
            roughness=config.roughness,
        )
        field = gaussian_blur_2d(field, config.smoothing_sigma)
        lo, hi = float(field.min()), float(field.max())
        if hi - lo > 1e-12:
            field = (field - lo) / (hi - lo)
        else:
            field = np.zeros_like(field)
        height = config.base_height + field * config.max_relief
        return cls(height.astype(np.float32), spec.voxel_size, spec.origin)

    @classmethod
    def flat(cls, spec: "VoxelGridSpec", height: float = 0.0) -> "Terrain":
        """A perfectly flat terrain -- useful for unit tests and Shanghai-like maps."""
        field = np.full((spec.nx, spec.ny), float(height), dtype=np.float32)
        return cls(field, spec.voxel_size, spec.origin)

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.height.shape[0]), int(self.height.shape[1]))

    @property
    def min_height(self) -> float:
        return float(self.height.min())

    @property
    def max_height(self) -> float:
        return float(self.height.max())

    @property
    def relief(self) -> float:
        return self.max_height - self.min_height

    def height_at_index(self, ix: int, iy: int) -> float:
        """Ground elevation of column (ix, iy), clamped at the map border."""
        nx, ny = self.shape
        cx = int(np.clip(ix, 0, nx - 1))
        cy = int(np.clip(iy, 0, ny - 1))
        return float(self.height[cx, cy])

    def height_at(self, x: float, y: float) -> float:
        """Bilinearly interpolated ground elevation at a world (x, y) position."""
        nx, ny = self.shape
        fx = (float(x) - self.origin[0]) / self.voxel_size - 0.5
        fy = (float(y) - self.origin[1]) / self.voxel_size - 0.5
        fx = float(np.clip(fx, 0.0, nx - 1))
        fy = float(np.clip(fy, 0.0, ny - 1))
        x0, y0 = int(np.floor(fx)), int(np.floor(fy))
        x1, y1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1)
        tx, ty = fx - x0, fy - y0
        top = self.height[x0, y0] * (1.0 - ty) + self.height[x0, y1] * ty
        bottom = self.height[x1, y0] * (1.0 - ty) + self.height[x1, y1] * ty
        return float(top * (1.0 - tx) + bottom * tx)

    # ------------------------------------------------------------------ #
    # rasterisation
    # ------------------------------------------------------------------ #
    def stamp_into(self, voxel_map: "VoxelMap") -> None:
        """Write the terrain channel and occupy every sub-surface voxel."""
        if voxel_map.shape[:2] != self.shape:
            raise ValueError(
                f"terrain shape {self.shape} does not match map columns "
                f"{voxel_map.shape[:2]}"
            )
        voxel_map.terrain_height = self.height.astype(np.float32, copy=True)
        altitudes = voxel_map.altitude_grid()[None, None, :]
        below_surface = altitudes < self.height[:, :, None]
        voxel_map.occupied |= below_surface

    def summary(self) -> dict[str, float]:
        return {
            "min_height": round(self.min_height, 3),
            "max_height": round(self.max_height, 3),
            "mean_height": round(float(self.height.mean()), 3),
            "relief": round(self.relief, 3),
        }

    def __repr__(self) -> str:
        nx, ny = self.shape
        return f"Terrain({nx}x{ny}, relief={self.relief:.1f} m)"
