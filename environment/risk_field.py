"""
environment/risk_field.py
-------------------------
Ground-risk / crash-consequence field, the `risk` channel of the voxel map.

Stage      : 1
Status     : IMPLEMENTED.

Risk is what makes the planner prefer a slightly longer route over a park to a
shorter one straight above a crowded street. It is a dimensionless cost in
[0, 1] built from three contributions declared in `environment.risk`:

  population_weight     built-up density is a proxy for people below;
  low_altitude_penalty  the lower you fly over people, the worse an incident is;
  near_building_penalty proximity to a facade raises collision probability.

This is a modelled quantity rather than an inline helper, so it lives in its own
class: Stage 11 will swap the density proxy for real census or land-use data
without touching the generator or the planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

from .noise import gaussian_blur_2d

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .voxel_map import VoxelMap

__all__ = ["RiskConfig", "RiskField"]

FloatArray = NDArray[np.float32]

_REFERENCE_AGL = 120.0  # m; above this the low-altitude penalty has faded out


@dataclass(frozen=True)
class RiskConfig:
    """Parameters of the risk field (`environment.risk` in YAML)."""

    enabled: bool = True
    population_weight: float = 1.0
    low_altitude_penalty: float = 0.8
    near_building_penalty: float = 0.5
    density_smoothing_cells: float = 3.0

    def __post_init__(self) -> None:
        for name in ("population_weight", "low_altitude_penalty", "near_building_penalty"):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >= 0")

    @classmethod
    def from_config(cls, risk_cfg: Mapping[str, Any]) -> "RiskConfig":
        return cls(
            enabled=bool(risk_cfg.get("enabled", True)),
            population_weight=float(risk_cfg.get("population_weight", 1.0)),
            low_altitude_penalty=float(risk_cfg.get("low_altitude_penalty", 0.8)),
            near_building_penalty=float(risk_cfg.get("near_building_penalty", 0.5)),
            density_smoothing_cells=float(risk_cfg.get("density_smoothing_cells", 3.0)),
        )


class RiskField:
    """Builds the per-voxel risk cost from built-up density and altitude."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    @classmethod
    def from_config(cls, risk_cfg: Mapping[str, Any]) -> "RiskField":
        return cls(RiskConfig.from_config(risk_cfg))

    # ------------------------------------------------------------------ #
    def population_density(self, building_heights: FloatArray) -> FloatArray:
        """Smoothed [0, 1] proxy for how built-up (hence populated) a column is."""
        if building_heights.size == 0:
            return np.zeros_like(building_heights)
        peak = float(building_heights.max())
        if peak <= 0.0:
            return np.zeros_like(building_heights)
        normalised = (building_heights / peak).astype(np.float32)
        smoothed = gaussian_blur_2d(normalised, self.config.density_smoothing_cells)
        top = float(smoothed.max())
        return (smoothed / top).astype(np.float32) if top > 0.0 else smoothed

    def sample_grid(
        self,
        voxel_map: "VoxelMap",
        building_heights: FloatArray,
    ) -> FloatArray:
        """Full (nx, ny, nz) risk field in [0, 1]."""
        cfg = self.config
        if not cfg.enabled:
            return np.zeros(voxel_map.shape, dtype=np.float32)

        density = self.population_density(building_heights)[:, :, None]
        agl = voxel_map.agl_grid()

        # 1 directly above ground, decaying to 0 at the reference altitude.
        lowness = np.clip(1.0 - agl / _REFERENCE_AGL, 0.0, 1.0).astype(np.float32)

        # Vertical proximity to a facade: 1 while below the roof, fading above it.
        roof = building_heights[:, :, None]
        gap = np.maximum(agl - roof, 0.0)
        proximity = np.where(
            roof > 0.0,
            np.exp(-gap / max(voxel_map.voxel_size, 1.0)).astype(np.float32),
            np.float32(0.0),
        )

        risk = (
            cfg.population_weight * density
            + cfg.low_altitude_penalty * density * lowness
            + cfg.near_building_penalty * proximity
        ).astype(np.float32)

        peak = float(risk.max())
        if peak > 0.0:
            risk /= peak
        return np.clip(risk, 0.0, 1.0).astype(np.float32)

    def stamp_into(self, voxel_map: "VoxelMap", building_heights: FloatArray) -> None:
        voxel_map.risk = self.sample_grid(voxel_map, building_heights)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "population_weight": self.config.population_weight,
            "low_altitude_penalty": self.config.low_altitude_penalty,
            "near_building_penalty": self.config.near_building_penalty,
        }

    def __repr__(self) -> str:
        return f"RiskField(enabled={self.config.enabled})"
