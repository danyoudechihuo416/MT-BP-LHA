"""
environment/voxel_map.py
------------------------
Voxel occupancy grid M(x, y, z) of the low-altitude urban airspace.

Stage      : 1
Status     : IMPLEMENTED.

Every voxel carries the six channels the rest of the system consumes:

    occupied        building / terrain volume, i.e. not flyable
    terrain_height  ground elevation of the voxel's column, m
    risk            crash-consequence / population exposure cost, [0, 1]
    wind_x/y/z      local wind vector, m/s

Internally the channels are stored in the most compact natural layout
(`occupied` as bool, `terrain_height` as one value per column) and
`to_array()` materialises the dense (6, nx, ny, nz) float32 tensor that gets
written to `voxel.npy` and later fed to the learning-heuristic Transformer.

Index convention
----------------
`index = (ix, iy, iz)`, `world = origin + (index + 0.5) * voxel_size`, so a
world point maps to `floor((world - origin) / voxel_size)`. z is an absolute
altitude, NOT height above ground; use `height_agl()` for AGL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["CHANNEL_NAMES", "VoxelGridSpec", "VoxelMap"]

CHANNEL_NAMES: Final[tuple[str, ...]] = (
    "occupied",
    "terrain_height",
    "risk",
    "wind_x",
    "wind_y",
    "wind_z",
)

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
Index = tuple[int, int, int]


@dataclass(frozen=True)
class VoxelGridSpec:
    """Geometry of the voxel grid: extent, resolution and world origin."""

    size_x: float
    size_y: float
    size_z: float
    voxel_size: float
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.voxel_size <= 0.0:
            raise ValueError(f"voxel_size must be positive, got {self.voxel_size}")
        for name in ("size_x", "size_y", "size_z"):
            extent = float(getattr(self, name))
            if extent <= 0.0:
                raise ValueError(f"{name} must be positive, got {extent}")
            if abs(extent / self.voxel_size - round(extent / self.voxel_size)) > 1e-9:
                raise ValueError(
                    f"{name}={extent} is not an integer multiple of "
                    f"voxel_size={self.voxel_size}"
                )
        if len(self.origin) != 3:
            raise ValueError(f"origin must have 3 components, got {self.origin}")

    @classmethod
    def from_config(cls, map_cfg: Mapping[str, Any]) -> "VoxelGridSpec":
        origin = tuple(float(v) for v in map_cfg.get("origin", (0.0, 0.0, 0.0)))
        return cls(
            size_x=float(map_cfg["size_x"]),
            size_y=float(map_cfg["size_y"]),
            size_z=float(map_cfg["size_z"]),
            voxel_size=float(map_cfg["voxel_size"]),
            origin=(origin[0], origin[1], origin[2]),
        )

    @property
    def nx(self) -> int:
        return int(round(self.size_x / self.voxel_size))

    @property
    def ny(self) -> int:
        return int(round(self.size_y / self.voxel_size))

    @property
    def nz(self) -> int:
        return int(round(self.size_z / self.voxel_size))

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)

    @property
    def voxel_count(self) -> int:
        return self.nx * self.ny * self.nz

    def as_dict(self) -> dict[str, Any]:
        return {
            "size_x": self.size_x,
            "size_y": self.size_y,
            "size_z": self.size_z,
            "voxel_size": self.voxel_size,
            "origin": list(self.origin),
            "shape": list(self.shape),
        }


def _neighbor_offsets(connectivity: int) -> tuple[Index, ...]:
    if connectivity not in (6, 18, 26):
        raise ValueError(f"connectivity must be 6, 18 or 26, got {connectivity}")
    offsets: list[Index] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                manhattan = abs(dx) + abs(dy) + abs(dz)
                if manhattan == 0:
                    continue
                if connectivity == 6 and manhattan != 1:
                    continue
                if connectivity == 18 and manhattan > 2:
                    continue
                offsets.append((dx, dy, dz))
    return tuple(offsets)


_OFFSETS: Final[dict[int, tuple[Index, ...]]] = {
    c: _neighbor_offsets(c) for c in (6, 18, 26)
}


class VoxelMap:
    """Dense 3D airspace map M(x, y, z) with occupancy, terrain, risk and wind."""

    def __init__(self, spec: VoxelGridSpec) -> None:
        self.spec = spec
        shape = spec.shape
        self.occupied: BoolArray = np.zeros(shape, dtype=bool)
        self.terrain_height: FloatArray = np.full(
            (spec.nx, spec.ny), spec.origin[2], dtype=np.float32
        )
        self.risk: FloatArray = np.zeros(shape, dtype=np.float32)
        self.wind: FloatArray = np.zeros((*shape, 3), dtype=np.float32)

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int, int]:
        return self.spec.shape

    @property
    def voxel_size(self) -> float:
        return self.spec.voxel_size

    def world_to_index(self, point: Sequence[float]) -> Index:
        """Voxel containing `point`. May be out of bounds; check `in_bounds`."""
        origin = self.spec.origin
        size = self.spec.voxel_size
        return (
            int(np.floor((float(point[0]) - origin[0]) / size)),
            int(np.floor((float(point[1]) - origin[1]) / size)),
            int(np.floor((float(point[2]) - origin[2]) / size)),
        )

    def index_to_world(self, index: Sequence[int]) -> FloatArray:
        """World coordinate of the CENTRE of the given voxel."""
        origin = np.asarray(self.spec.origin, dtype=np.float32)
        idx = np.asarray(index, dtype=np.float32)
        return (origin + (idx + 0.5) * self.spec.voxel_size).astype(np.float32)

    def in_bounds(self, index: Sequence[int]) -> bool:
        nx, ny, nz = self.shape
        ix, iy, iz = int(index[0]), int(index[1]), int(index[2])
        return 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz

    def clamp_index(self, index: Sequence[int]) -> Index:
        nx, ny, nz = self.shape
        return (
            int(np.clip(index[0], 0, nx - 1)),
            int(np.clip(index[1], 0, ny - 1)),
            int(np.clip(index[2], 0, nz - 1)),
        )

    # ------------------------------------------------------------------ #
    # per-voxel channel access
    # ------------------------------------------------------------------ #
    def is_occupied(self, index: Sequence[int]) -> bool:
        """Out-of-bounds voxels count as occupied: you cannot fly outside the map."""
        if not self.in_bounds(index):
            return True
        return bool(self.occupied[index[0], index[1], index[2]])

    def risk_at(self, index: Sequence[int]) -> float:
        if not self.in_bounds(index):
            return float("inf")
        return float(self.risk[index[0], index[1], index[2]])

    def wind_at(self, index: Sequence[int]) -> FloatArray:
        if not self.in_bounds(index):
            return np.zeros(3, dtype=np.float32)
        return self.wind[index[0], index[1], index[2]].copy()

    def terrain_height_at(self, index: Sequence[int]) -> float:
        """Ground elevation of the voxel's column -- the per-voxel terrain channel."""
        ix, iy = int(index[0]), int(index[1])
        nx, ny = self.spec.nx, self.spec.ny
        if not (0 <= ix < nx and 0 <= iy < ny):
            return float(self.spec.origin[2])
        return float(self.terrain_height[ix, iy])

    def height_agl(self, index: Sequence[int]) -> float:
        """Height of the voxel centre above the local ground, m."""
        return float(self.index_to_world(index)[2]) - self.terrain_height_at(index)

    def ground_index(self, ix: int, iy: int) -> int:
        """Lowest z index whose voxel centre lies above the terrain surface."""
        column_ground = self.terrain_height_at((ix, iy, 0))
        offset = (column_ground - self.spec.origin[2]) / self.spec.voxel_size
        return int(np.clip(np.ceil(offset - 0.5), 0, self.spec.nz - 1))

    def neighbors(self, index: Sequence[int], connectivity: int = 26) -> Iterator[Index]:
        """In-bounds neighbours of a voxel (occupancy is NOT filtered here)."""
        offsets = _OFFSETS.get(connectivity)
        if offsets is None:
            raise ValueError(f"connectivity must be 6, 18 or 26, got {connectivity}")
        ix, iy, iz = int(index[0]), int(index[1]), int(index[2])
        nx, ny, nz = self.shape
        for dx, dy, dz in offsets:
            jx, jy, jz = ix + dx, iy + dy, iz + dz
            if 0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz:
                yield (jx, jy, jz)

    # ------------------------------------------------------------------ #
    # aggregate views
    # ------------------------------------------------------------------ #
    @property
    def occupancy_ratio(self) -> float:
        return float(self.occupied.mean())

    def altitude_grid(self) -> FloatArray:
        """Absolute altitude of every z layer's voxel centres, shape (nz,)."""
        return (
            self.spec.origin[2]
            + (np.arange(self.spec.nz, dtype=np.float32) + 0.5) * self.spec.voxel_size
        ).astype(np.float32)

    def agl_grid(self) -> FloatArray:
        """Height above ground of every voxel, shape (nx, ny, nz)."""
        return (
            self.altitude_grid()[None, None, :] - self.terrain_height[:, :, None]
        ).astype(np.float32)

    def flyable_mask(self, min_agl: float, max_altitude: float) -> BoolArray:
        """Voxels that are free, above `min_agl` AGL and below `max_altitude`."""
        agl = self.agl_grid()
        altitude = self.altitude_grid()[None, None, :]
        return (~self.occupied) & (agl >= min_agl) & (altitude <= max_altitude)

    def wind_speed(self) -> FloatArray:
        return np.linalg.norm(self.wind, axis=-1).astype(np.float32)

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_array(self) -> FloatArray:
        """Dense (6, nx, ny, nz) float32 tensor in `CHANNEL_NAMES` order."""
        nx, ny, nz = self.shape
        stack = np.empty((len(CHANNEL_NAMES), nx, ny, nz), dtype=np.float32)
        stack[0] = self.occupied.astype(np.float32)
        stack[1] = np.broadcast_to(self.terrain_height[:, :, None], (nx, ny, nz))
        stack[2] = self.risk
        stack[3] = self.wind[..., 0]
        stack[4] = self.wind[..., 1]
        stack[5] = self.wind[..., 2]
        return stack

    @classmethod
    def from_array(cls, array: FloatArray, spec: VoxelGridSpec) -> "VoxelMap":
        """Inverse of `to_array()` (terrain is constant per column, so lossless)."""
        expected = (len(CHANNEL_NAMES), *spec.shape)
        if tuple(array.shape) != expected:
            raise ValueError(f"expected array of shape {expected}, got {array.shape}")
        voxel_map = cls(spec)
        voxel_map.occupied = array[0] > 0.5
        voxel_map.terrain_height = array[1][:, :, 0].astype(np.float32)
        voxel_map.risk = array[2].astype(np.float32)
        voxel_map.wind = np.stack([array[3], array[4], array[5]], axis=-1).astype(np.float32)
        return voxel_map

    def save(self, path: str | Path) -> Path:
        """Write the map. `.npy` -> dense tensor; `.npz` -> compressed channels."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".npy":
            np.save(target, self.to_array())
        elif target.suffix == ".npz":
            np.savez_compressed(
                target,
                occupied=self.occupied,
                terrain_height=self.terrain_height,
                risk=self.risk,
                wind=self.wind,
                spec=np.array(
                    [
                        self.spec.size_x,
                        self.spec.size_y,
                        self.spec.size_z,
                        self.spec.voxel_size,
                        *self.spec.origin,
                    ],
                    dtype=np.float64,
                ),
            )
        else:
            raise ValueError(f"unsupported extension {target.suffix!r}, use .npy or .npz")
        return target

    @classmethod
    def load(cls, path: str | Path, spec: VoxelGridSpec | None = None) -> "VoxelMap":
        source = Path(path)
        if source.suffix == ".npy":
            if spec is None:
                raise ValueError(".npy files carry no geometry; pass `spec` explicitly")
            return cls.from_array(np.load(source), spec)
        if source.suffix == ".npz":
            with np.load(source) as data:
                values = data["spec"]
                loaded_spec = VoxelGridSpec(
                    size_x=float(values[0]),
                    size_y=float(values[1]),
                    size_z=float(values[2]),
                    voxel_size=float(values[3]),
                    origin=(float(values[4]), float(values[5]), float(values[6])),
                )
                voxel_map = cls(loaded_spec)
                voxel_map.occupied = data["occupied"].astype(bool)
                voxel_map.terrain_height = data["terrain_height"].astype(np.float32)
                voxel_map.risk = data["risk"].astype(np.float32)
                voxel_map.wind = data["wind"].astype(np.float32)
            return voxel_map
        raise ValueError(f"unsupported extension {source.suffix!r}, use .npy or .npz")

    def metadata(self) -> dict[str, Any]:
        """Human- and machine-readable summary, written to `metadata.yaml`."""
        speed = self.wind_speed()
        return {
            "grid": self.spec.as_dict(),
            "channels": list(CHANNEL_NAMES),
            "voxel_count": self.spec.voxel_count,
            "occupancy": {
                "occupied_voxels": int(self.occupied.sum()),
                "occupied_ratio": round(self.occupancy_ratio, 6),
            },
            "terrain": {
                "min_height": round(float(self.terrain_height.min()), 3),
                "max_height": round(float(self.terrain_height.max()), 3),
                "mean_height": round(float(self.terrain_height.mean()), 3),
            },
            "risk": {
                "min": round(float(self.risk.min()), 6),
                "max": round(float(self.risk.max()), 6),
                "mean": round(float(self.risk.mean()), 6),
            },
            "wind": {
                "min_speed": round(float(speed.min()), 3),
                "max_speed": round(float(speed.max()), 3),
                "mean_speed": round(float(speed.mean()), 3),
            },
        }

    def __repr__(self) -> str:
        nx, ny, nz = self.shape
        return (
            f"VoxelMap({nx}x{ny}x{nz} @ {self.spec.voxel_size:g} m, "
            f"occupied={self.occupancy_ratio:.1%})"
        )
