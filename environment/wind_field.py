"""
environment/wind_field.py
-------------------------
Three-dimensional wind field W = (Wx, Wy, Wz) over the urban airspace.

Stage      : 1
Status     : IMPLEMENTED.

The field is the sum of three physically motivated parts:

  1. a vertical profile  -- wind grows with height above ground following a
     power law (urban exponent ~0.16) or a log law, so low flight is calmer;
  2. correlated gusts    -- spatially smooth noise, not white noise, because a
     UAV experiences gusts over tens of metres, not per voxel;
  3. building wakes      -- downwind of a tall building the mean speed drops and
     turbulence rises; near roof level an updraft appears.

Only the mean profile is available analytically through `mean_wind_at()`; the
full field including gusts and wakes lives in the voxel grid and is produced by
`sample_grid()` / `stamp_into()`. That split matters later: the energy model
integrates the *grid* field, while quick feasibility estimates use the profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .noise import smooth_noise_3d, unit_vector_from_bearing

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .terrain import Terrain
    from .voxel_map import VoxelMap

__all__ = ["WindConfig", "WindField"]

FloatArray = NDArray[np.float32]

_MIN_AGL_FOR_PROFILE = 1.0  # m, keeps the power law finite at the ground
_ROUGHNESS_LENGTH = 1.0     # m, urban aerodynamic roughness z0 for the log law


@dataclass(frozen=True)
class WindConfig:
    """Parameters of the wind field (`environment.wind` in YAML)."""

    enabled: bool = True
    profile: str = "power_law"
    reference_speed: float = 6.0
    reference_height: float = 50.0
    power_law_exponent: float = 0.16
    direction_deg: float = 45.0
    direction_jitter_deg: float = 15.0
    vertical_scale: float = 0.15
    gust_enabled: bool = True
    gust_std: float = 1.5
    gust_correlation_length: float = 100.0
    wake_enabled: bool = True
    wake_downwind_length_factor: float = 3.0
    wake_speed_deficit: float = 0.45
    wake_turbulence_boost: float = 2.0

    def __post_init__(self) -> None:
        if self.profile not in ("uniform", "log", "power_law"):
            raise ValueError(f"unknown wind profile {self.profile!r}")
        if self.reference_speed < 0.0:
            raise ValueError(f"reference_speed must be >= 0, got {self.reference_speed}")
        if self.reference_height <= 0.0:
            raise ValueError("reference_height must be positive")
        if not 0.0 <= self.wake_speed_deficit < 1.0:
            raise ValueError("wake_speed_deficit must lie in [0, 1)")

    @classmethod
    def from_config(cls, wind_cfg: Mapping[str, Any]) -> "WindConfig":
        gust = dict(wind_cfg.get("gust", {}) or {})
        wake = dict(wind_cfg.get("building_wake", {}) or {})
        return cls(
            enabled=bool(wind_cfg.get("enabled", True)),
            profile=str(wind_cfg.get("profile", "power_law")),
            reference_speed=float(wind_cfg.get("reference_speed", 6.0)),
            reference_height=float(wind_cfg.get("reference_height", 50.0)),
            power_law_exponent=float(wind_cfg.get("power_law_exponent", 0.16)),
            direction_deg=float(wind_cfg.get("direction_deg", 45.0)),
            direction_jitter_deg=float(wind_cfg.get("direction_jitter_deg", 0.0)),
            vertical_scale=float(wind_cfg.get("vertical_scale", 0.15)),
            gust_enabled=bool(gust.get("enabled", False)),
            gust_std=float(gust.get("std", 0.0)),
            gust_correlation_length=float(gust.get("correlation_length", 100.0)),
            wake_enabled=bool(wake.get("enabled", False)),
            wake_downwind_length_factor=float(wake.get("downwind_length_factor", 3.0)),
            wake_speed_deficit=float(wake.get("speed_deficit", 0.45)),
            wake_turbulence_boost=float(wake.get("turbulence_boost", 2.0)),
        )


def _shift_2d(field: FloatArray, dx: int, dy: int) -> FloatArray:
    """Shift a 2D array by whole cells, filling the exposed border with zeros."""
    out = np.zeros_like(field)
    nx, ny = field.shape
    sx0, sx1 = max(0, -dx), min(nx, nx - dx)
    sy0, sy1 = max(0, -dy), min(ny, ny - dy)
    if sx0 >= sx1 or sy0 >= sy1:
        return out
    out[sx0 + dx: sx1 + dx, sy0 + dy: sy1 + dy] = field[sx0:sx1, sy0:sy1]
    return out


class WindField:
    """Mean wind profile plus gust and wake structure over the voxel grid."""

    def __init__(self, config: WindConfig, direction_deg: float | None = None) -> None:
        self.config = config
        self.direction_deg = float(
            config.direction_deg if direction_deg is None else direction_deg
        )
        self.direction: FloatArray = unit_vector_from_bearing(self.direction_deg)

    @classmethod
    def from_config(
        cls,
        wind_cfg: Mapping[str, Any],
        rng: np.random.Generator | None = None,
    ) -> "WindField":
        config = WindConfig.from_config(wind_cfg)
        direction = config.direction_deg
        if rng is not None and config.direction_jitter_deg > 0.0:
            direction += float(
                rng.uniform(-config.direction_jitter_deg, config.direction_jitter_deg)
            )
        return cls(config, direction_deg=direction)

    # ------------------------------------------------------------------ #
    # analytic mean profile
    # ------------------------------------------------------------------ #
    def profile_speed(self, agl: float | FloatArray) -> FloatArray:
        """Mean wind speed at a height above ground, m/s (vectorised)."""
        cfg = self.config
        if not cfg.enabled:
            return np.zeros_like(np.asarray(agl, dtype=np.float32))
        height = np.maximum(np.asarray(agl, dtype=np.float32), _MIN_AGL_FOR_PROFILE)
        if cfg.profile == "uniform":
            return np.full(height.shape, cfg.reference_speed, dtype=np.float32)
        if cfg.profile == "power_law":
            return (
                cfg.reference_speed
                * (height / cfg.reference_height) ** cfg.power_law_exponent
            ).astype(np.float32)
        denominator = np.log(cfg.reference_height / _ROUGHNESS_LENGTH)
        ratio = np.log(np.maximum(height, _ROUGHNESS_LENGTH * 1.01) / _ROUGHNESS_LENGTH)
        return (cfg.reference_speed * ratio / denominator).astype(np.float32)

    def mean_wind_at(self, agl: float) -> FloatArray:
        """Mean wind vector at a height above ground (no gust, no wake)."""
        speed = float(np.atleast_1d(self.profile_speed(np.float32(agl)))[0])
        return (self.direction * speed).astype(np.float32)

    def wind_at(self, point: Sequence[float], terrain: "Terrain") -> FloatArray:
        """Mean wind vector at a world point, using the terrain for AGL."""
        agl = float(point[2]) - terrain.height_at(float(point[0]), float(point[1]))
        return self.mean_wind_at(agl)

    # ------------------------------------------------------------------ #
    # full field over the grid
    # ------------------------------------------------------------------ #
    def sample_grid(
        self,
        voxel_map: "VoxelMap",
        building_heights: FloatArray | None = None,
        rng: np.random.Generator | None = None,
    ) -> FloatArray:
        """Full (nx, ny, nz, 3) wind field: profile + gusts + building wakes."""
        cfg = self.config
        shape = voxel_map.shape
        if not cfg.enabled:
            return np.zeros((*shape, 3), dtype=np.float32)

        generator = np.random.default_rng(0) if rng is None else rng
        agl = voxel_map.agl_grid()
        speed = self.profile_speed(agl)

        gust_std = np.full(shape, cfg.gust_std if cfg.gust_enabled else 0.0,
                           dtype=np.float32)

        if cfg.wake_enabled and building_heights is not None:
            shelter = self._shelter_height(building_heights, voxel_map.voxel_size)
            in_wake = agl < shelter[:, :, None]
            speed = np.where(in_wake, speed * (1.0 - cfg.wake_speed_deficit), speed)
            gust_std = np.where(in_wake, gust_std * cfg.wake_turbulence_boost, gust_std)

        wind = speed[..., None] * self.direction[None, None, None, :]

        if cfg.gust_enabled and cfg.gust_std > 0.0:
            correlation = max(1.0, cfg.gust_correlation_length / voxel_map.voxel_size)
            for axis in range(3):
                noise = smooth_noise_3d(shape, generator, correlation_cells=correlation)
                scale = gust_std if axis < 2 else gust_std * cfg.vertical_scale
                wind[..., axis] += noise * scale

        # Roof-level updraft: air forced over a building top rises.
        if building_heights is not None and cfg.vertical_scale > 0.0:
            roof_band = np.abs(agl - building_heights[:, :, None]) <= voxel_map.voxel_size
            wind[..., 2] = np.where(
                roof_band & (building_heights[:, :, None] > 0.0),
                wind[..., 2] + cfg.vertical_scale * speed,
                wind[..., 2],
            )

        return wind.astype(np.float32)

    def _shelter_height(self, building_heights: FloatArray, voxel_size: float) -> FloatArray:
        """Effective sheltering height per column, from buildings upwind of it."""
        cfg = self.config
        tallest = float(building_heights.max()) if building_heights.size else 0.0
        if tallest <= 0.0:
            return np.zeros_like(building_heights)
        length_m = cfg.wake_downwind_length_factor * tallest
        steps = max(1, int(round(length_m / voxel_size)))
        shelter = np.zeros_like(building_heights)
        for step in range(1, steps + 1):
            dx = int(round(self.direction[0] * step))
            dy = int(round(self.direction[1] * step))
            if dx == 0 and dy == 0:
                continue
            decay = 1.0 - (step - 1) / steps
            shelter = np.maximum(shelter, _shift_2d(building_heights, dx, dy) * decay)
        return shelter.astype(np.float32)

    def stamp_into(
        self,
        voxel_map: "VoxelMap",
        building_heights: FloatArray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Write the wind channels into the voxel map."""
        voxel_map.wind = self.sample_grid(voxel_map, building_heights, rng)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "profile": self.config.profile,
            "reference_speed": self.config.reference_speed,
            "reference_height": self.config.reference_height,
            "direction_deg": round(self.direction_deg, 2),
            "direction_unit_vector": [round(float(v), 4) for v in self.direction],
            "gust_enabled": self.config.gust_enabled,
            "wake_enabled": self.config.wake_enabled,
        }

    def __repr__(self) -> str:
        return (
            f"WindField({self.config.profile}, "
            f"{self.config.reference_speed:g} m/s @ "
            f"{self.config.reference_height:g} m, "
            f"bearing={self.direction_deg:.1f} deg)"
        )
