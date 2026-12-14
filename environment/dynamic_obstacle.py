"""
environment/dynamic_obstacle.py
-------------------------------
Dynamic obstacle INTERFACE plus one deliberately trivial implementation.

Stage      : 1  (interface)  /  4-5  (used by the planner and the simulator)
Status     : INTERFACE IMPLEMENTED. No prediction or avoidance logic here --
             that belongs to `planner/constraints.py` (Stage 4).

Why an interface now
--------------------
The planner will ask exactly two questions of a moving obstacle:

    occupies(point, t) -> bool          "is this point blocked at time t?"
    swept_bounds(t0, t1) -> AABB        "what region should I even check?"

Fixing that contract in Stage 1 means Stage 4 can be written against it, and
richer obstacle models (predicted airliner corridors, crowd density, temporary
NOTAM volumes) can be added later without touching the planner. `LinearObstacle`
is the minimum concrete class needed to test the contract: a sphere moving at
constant velocity, bouncing off the map walls.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .voxel_map import VoxelGridSpec, VoxelMap

__all__ = [
    "AABB",
    "DynamicObstacle",
    "DynamicObstacleManager",
    "LinearObstacle",
]

FloatArray = NDArray[np.float32]
Index = tuple[int, int, int]


@dataclass(frozen=True)
class AABB:
    """Axis-aligned bounding box in world coordinates, metres."""

    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]

    def contains(self, point: Sequence[float]) -> bool:
        return all(
            self.min_corner[axis] <= float(point[axis]) <= self.max_corner[axis]
            for axis in range(3)
        )

    def index_range(self, spec: "VoxelGridSpec") -> tuple[Index, Index]:
        """Half-open voxel index range [lo, hi) covering this box, clipped to the grid."""
        lo: list[int] = []
        hi: list[int] = []
        for axis, extent in enumerate((spec.nx, spec.ny, spec.nz)):
            a = int(np.floor((self.min_corner[axis] - spec.origin[axis]) / spec.voxel_size))
            b = int(np.ceil((self.max_corner[axis] - spec.origin[axis]) / spec.voxel_size))
            lo.append(int(np.clip(a, 0, extent)))
            hi.append(int(np.clip(b, 0, extent)))
        return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


class DynamicObstacle(abc.ABC):
    """Contract every moving obstacle must satisfy.

    Time `t` is seconds since the start of the episode. Implementations must be
    pure functions of `t`: given the same `t` they must return the same answer,
    with no dependence on how often `step()` was called. That is what lets the
    planner reason about the future without mutating the world.
    """

    def __init__(self, obstacle_id: int, radius: float) -> None:
        if radius <= 0.0:
            raise ValueError(f"obstacle {obstacle_id}: radius must be positive")
        self.obstacle_id = int(obstacle_id)
        self.radius = float(radius)

    @abc.abstractmethod
    def position_at(self, t: float) -> FloatArray:
        """Centre position at time `t`, shape (3,)."""

    def occupies(self, point: Sequence[float], t: float) -> bool:
        """Whether a world point lies inside the obstacle at time `t`."""
        delta = np.asarray(point, dtype=np.float32) - self.position_at(t)
        return bool(float(np.dot(delta, delta)) <= self.radius * self.radius)

    def swept_bounds(self, t0: float, t1: float, samples: int = 8) -> AABB:
        """Conservative AABB of the obstacle over the interval [t0, t1]."""
        if t1 < t0:
            t0, t1 = t1, t0
        times = np.linspace(t0, t1, max(2, samples), dtype=np.float32)
        centres = np.stack([self.position_at(float(t)) for t in times], axis=0)
        low = centres.min(axis=0) - self.radius
        high = centres.max(axis=0) + self.radius
        return AABB(
            (float(low[0]), float(low[1]), float(low[2])),
            (float(high[0]), float(high[1]), float(high[2])),
        )

    def occupied_indices(self, voxel_map: "VoxelMap", t: float) -> Iterator[Index]:
        """Voxels whose centre the obstacle covers at time `t`."""
        lo, hi = self.swept_bounds(t, t, samples=2).index_range(voxel_map.spec)
        for ix in range(lo[0], hi[0]):
            for iy in range(lo[1], hi[1]):
                for iz in range(lo[2], hi[2]):
                    if self.occupies(voxel_map.index_to_world((ix, iy, iz)), t):
                        yield (ix, iy, iz)

    def as_dict(self) -> dict[str, Any]:
        position = self.position_at(0.0)
        return {
            "id": self.obstacle_id,
            "type": type(self).__name__,
            "radius": round(self.radius, 2),
            "position_t0": [round(float(v), 2) for v in position],
        }


class LinearObstacle(DynamicObstacle):
    """A sphere moving at constant velocity, reflecting off the map boundary.

    Reflection is computed analytically from `t` (a folded coordinate), not by
    integrating, so `position_at()` stays a pure function of time as the
    interface requires.
    """

    def __init__(
        self,
        obstacle_id: int,
        origin: Sequence[float],
        velocity: Sequence[float],
        radius: float,
        bounds_min: Sequence[float],
        bounds_max: Sequence[float],
    ) -> None:
        super().__init__(obstacle_id, radius)
        self.origin: FloatArray = np.asarray(origin, dtype=np.float32)
        self.velocity: FloatArray = np.asarray(velocity, dtype=np.float32)
        self.bounds_min: FloatArray = np.asarray(bounds_min, dtype=np.float32)
        self.bounds_max: FloatArray = np.asarray(bounds_max, dtype=np.float32)
        if np.any(self.bounds_max <= self.bounds_min):
            raise ValueError(f"obstacle {obstacle_id}: empty bounds")

    def position_at(self, t: float) -> FloatArray:
        raw = self.origin + self.velocity * float(t)
        span = self.bounds_max - self.bounds_min
        # Triangle-wave folding gives perfect specular reflection at the walls.
        folded = np.abs(np.mod(raw - self.bounds_min, 2.0 * span) - span)
        return (self.bounds_max - folded).astype(np.float32)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))


@dataclass
class DynamicObstacleManager:
    """Holds the obstacle set, owns the simulation clock, answers occupancy."""

    obstacles: list[DynamicObstacle] = field(default_factory=list)
    time: float = 0.0

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        obstacle_cfg: Mapping[str, Any],
        spec: "VoxelGridSpec",
        rng: np.random.Generator,
    ) -> "DynamicObstacleManager":
        """Sample `count` linear obstacles inside the configured altitude band."""
        if not bool(obstacle_cfg.get("enabled", False)):
            return cls()
        count = int(obstacle_cfg.get("count", 0))
        if count <= 0:
            return cls()

        radius_min = float(obstacle_cfg.get("radius_min", 15.0))
        radius_max = float(obstacle_cfg.get("radius_max", 40.0))
        speed_min = float(obstacle_cfg.get("speed_min", 3.0))
        speed_max = float(obstacle_cfg.get("speed_max", 12.0))
        altitude_min = float(obstacle_cfg.get("altitude_min", 40.0))
        altitude_max = float(obstacle_cfg.get("altitude_max", 130.0))
        motion = str(obstacle_cfg.get("motion", "linear_bounce"))
        if motion not in ("static", "linear_bounce"):
            raise ValueError(
                f"motion {motion!r} is not implemented in Stage 1; "
                "add a DynamicObstacle subclass for it"
            )

        ox, oy, oz = spec.origin
        bounds_min = (ox, oy, max(oz, altitude_min))
        bounds_max = (ox + spec.size_x, oy + spec.size_y, min(oz + spec.size_z, altitude_max))

        obstacles: list[DynamicObstacle] = []
        for index in range(count):
            radius = float(rng.uniform(radius_min, radius_max))
            position = [float(rng.uniform(bounds_min[a], bounds_max[a])) for a in range(3)]
            if motion == "static":
                velocity = [0.0, 0.0, 0.0]
            else:
                bearing = float(rng.uniform(0.0, 2.0 * np.pi))
                speed = float(rng.uniform(speed_min, speed_max))
                velocity = [
                    speed * float(np.cos(bearing)),
                    speed * float(np.sin(bearing)),
                    float(rng.normal(0.0, 0.1 * speed)),
                ]
            obstacles.append(
                LinearObstacle(
                    obstacle_id=index,
                    origin=position,
                    velocity=velocity,
                    radius=radius,
                    bounds_min=bounds_min,
                    bounds_max=bounds_max,
                )
            )
        return cls(obstacles=obstacles)

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.obstacles)

    def __iter__(self) -> Iterator[DynamicObstacle]:
        return iter(self.obstacles)

    def step(self, dt: float) -> float:
        """Advance the clock. Positions are functions of `t`, so nothing else moves."""
        if dt < 0.0:
            raise ValueError(f"dt must be >= 0, got {dt}")
        self.time += float(dt)
        return self.time

    def reset(self) -> None:
        self.time = 0.0

    def occupied(self, point: Sequence[float], t: float | None = None) -> bool:
        """Whether any obstacle covers `point` at time `t` (default: current clock)."""
        when = self.time if t is None else float(t)
        return any(obstacle.occupies(point, when) for obstacle in self.obstacles)

    def occupied_index(
        self,
        voxel_map: "VoxelMap",
        index: Sequence[int],
        t: float | None = None,
    ) -> bool:
        return self.occupied(voxel_map.index_to_world(index), t)

    def occupancy_mask(
        self,
        voxel_map: "VoxelMap",
        t: float | None = None,
    ) -> NDArray[np.bool_]:
        """Boolean grid of obstacle coverage at time `t` (for plots and tests)."""
        when = self.time if t is None else float(t)
        mask = np.zeros(voxel_map.shape, dtype=bool)
        for obstacle in self.obstacles:
            for index in obstacle.occupied_indices(voxel_map, when):
                mask[index] = True
        return mask

    def swept_bounds(self, t0: float, t1: float) -> list[AABB]:
        return [obstacle.swept_bounds(t0, t1) for obstacle in self.obstacles]

    def summary(self) -> dict[str, Any]:
        return {
            "count": len(self.obstacles),
            "time": round(self.time, 3),
            "obstacles": [obstacle.as_dict() for obstacle in self.obstacles],
        }

    def __repr__(self) -> str:
        return f"DynamicObstacleManager({len(self.obstacles)} obstacles, t={self.time:.1f}s)"
