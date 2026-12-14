"""
planner/constraints.py
----------------------
Every flight constraint the 3D planner must respect, in one place.

Stage      : 4
Status     : IMPLEMENTED.

Six families, exactly as the model demands:

  (1) 3D collision     buildings, terrain and the map boundary, from the Stage-1
                       voxel occupancy grid.
  (2) altitude         z_min <= z <= z_max, expressed as a minimum height ABOVE
                       GROUND plus an absolute ceiling, so a hill does not silently
                       eat the clearance.
  (3) safety distance  a UAV is not a point. The occupancy grid is dilated by
                       `building_clearance`, and diagonal steps must not cut a
                       corner between two occupied voxels.
  (4) battery          the remaining energy is carried in the search state and a
                       node is pruned as soon as it drops below the reserve.
  (5) payload          edge energy comes from the Stage-2 `EnergyModel` evaluated
                       at m = empty_mass + payload_weight, so the same geometry
                       costs more on the delivery leg than on the return leg.
  (6) return           E_out(so far) + E_return(from here) + E_reserve must stay
                       within the battery. Inside the search this uses the
                       straight-line lower bound, which is admissible: a real
                       return path can only be longer. `plan_path()` then verifies
                       the actual planned return leg.

The expensive parts -- dilation and the flyable mask -- are precomputed once per
map, so the per-expansion cost is a handful of array lookups.
"""

from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from uav.energy_model import EnergyModel

from .node import Index, SearchNode

__all__ = ["DYNAMIC_MODES", "ConstraintChecker", "ConstraintConfig", "EdgeCost"]

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]

_EPSILON = 1e-9

#: How a search treats moving obstacles. See `configs/default.yaml`
#: `planner.common.dynamic_collision_mode` for why each exists.
#:   swept_mask   -- avoid the union over the whole prediction horizon (Stage 4)
#:   time_indexed -- judge each node at its own arrival time (Stage 5 replanning)
#:   ignore       -- static geometry only. For questions asked about a time BEYOND
#:                   `prediction_horizon`, where obstacle positions are not
#:                   knowable and pretending otherwise just invents a blockage.
DYNAMIC_MODES: tuple[str, ...] = ("swept_mask", "time_indexed", "ignore")


def _as_double_array(flat: FloatArray) -> array:
    """Copy a flat float64 numpy array into an `array.array('d')`."""
    out = array("d")
    out.frombytes(np.ascontiguousarray(flat, dtype=np.float64).tobytes())
    return out


def _dilate(mask: BoolArray, radius: int) -> BoolArray:
    """Dilate a boolean grid by `radius` voxels (separable, box-shaped).

    Box dilation is conservative in the sense that matters here: it never leaves a
    voxel un-inflated that a spherical kernel would inflate, so the resulting
    corridor is never wider than the safety envelope allows.
    """
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    for axis in range(mask.ndim):
        accumulated = out.copy()
        for shift in range(1, radius + 1):
            accumulated |= np.roll(out, shift, axis=axis)
            accumulated |= np.roll(out, -shift, axis=axis)
        # np.roll wraps around; clear the wrapped border explicitly.
        slicer_lo: list[slice] = [slice(None)] * mask.ndim
        slicer_hi: list[slice] = [slice(None)] * mask.ndim
        slicer_lo[axis] = slice(0, radius)
        slicer_hi[axis] = slice(mask.shape[axis] - radius, mask.shape[axis])
        border_lo = mask[tuple(slicer_lo)].any(axis=axis, keepdims=True)
        border_hi = mask[tuple(slicer_hi)].any(axis=axis, keepdims=True)
        accumulated[tuple(slicer_lo)] |= border_lo
        accumulated[tuple(slicer_hi)] |= border_hi
        out = accumulated
    return out


@dataclass(frozen=True)
class ConstraintConfig:
    """Constraint parameters (`environment.airspace` + `planner.*` in YAML)."""

    min_agl: float = 30.0
    max_altitude: float = 150.0
    safety_clearance: float = 10.0
    enforce_climb_angle: bool = False
    max_climb_angle_deg: float = 30.0
    forbid_corner_cutting: bool = True
    energy_state_bins: int = 32
    mass_state_bins: int = 1
    enforce_return: bool = True
    extra_reserve_wh: float = 0.0
    return_estimate: str = "straight_line"
    dynamic_prediction_horizon: float = 30.0
    dynamic_collision_mode: str = "swept_mask"
    dynamic_slice_s: float = 5.0
    snap_radius_voxels: int = 6

    def __post_init__(self) -> None:
        if self.min_agl < 0.0:
            raise ValueError(f"min_agl must be >= 0, got {self.min_agl}")
        if self.max_altitude <= self.min_agl:
            raise ValueError("max_altitude must exceed min_agl")
        if self.safety_clearance < 0.0:
            raise ValueError("safety_clearance must be >= 0")
        if self.energy_state_bins < 1 or self.mass_state_bins < 1:
            raise ValueError("state bin counts must be >= 1")
        if self.return_estimate not in ("straight_line", "planned"):
            raise ValueError(f"unknown return_estimate {self.return_estimate!r}")
        if self.extra_reserve_wh < 0.0:
            raise ValueError("extra_reserve_wh must be >= 0")
        if self.dynamic_collision_mode not in DYNAMIC_MODES:
            raise ValueError(
                f"dynamic_collision_mode must be one of {DYNAMIC_MODES}, "
                f"got {self.dynamic_collision_mode!r}"
            )
        if self.dynamic_slice_s <= 0.0:
            raise ValueError(f"dynamic_slice_s must be > 0, got {self.dynamic_slice_s}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "ConstraintConfig":
        airspace = dict(cfg.get("environment", {}).get("airspace", {}) or {})
        common = dict(cfg.get("planner", {}).get("common", {}) or {})
        battery = dict(cfg.get("planner", {}).get("battery_constraint", {}) or {})
        return cls(
            min_agl=float(airspace.get("min_agl", 30.0)),
            max_altitude=float(airspace.get("max_altitude", 150.0)),
            safety_clearance=float(airspace.get("building_clearance", 10.0)),
            enforce_climb_angle=bool(common.get("enforce_climb_angle", False)),
            max_climb_angle_deg=float(cfg.get("uav", {}).get("kinematics", {})
                                      .get("max_climb_angle", 30.0)),
            forbid_corner_cutting=bool(common.get("forbid_corner_cutting", True)),
            energy_state_bins=int(common.get("energy_state_bins", 32)),
            mass_state_bins=int(common.get("mass_state_bins", 1)),
            enforce_return=bool(battery.get("enforce_return", True)),
            extra_reserve_wh=float(battery.get("extra_reserve_wh", 0.0)),
            return_estimate=str(battery.get("return_estimate", "straight_line")),
            dynamic_prediction_horizon=float(
                cfg.get("environment", {}).get("dynamic_obstacles", {})
                .get("prediction_horizon", 30.0)
            ),
            dynamic_collision_mode=str(
                common.get("dynamic_collision_mode", "swept_mask")
            ),
            dynamic_slice_s=float(common.get("dynamic_slice_s", 5.0)),
            snap_radius_voxels=int(common.get("snap_radius_voxels", 6)),
        )


@dataclass(frozen=True)
class EdgeCost:
    """Physical cost of one voxel-to-voxel step."""

    distance_m: float
    duration_s: float
    energy_wh: float
    risk: float
    feasible: bool = True
    reason: str = "ok"


class ConstraintChecker:
    """Answers every feasibility question the planner asks."""

    def __init__(
        self,
        voxel_map: Any,
        energy_model: EnergyModel,
        config: ConstraintConfig,
        obstacles: Any = None,
    ) -> None:
        self.map = voxel_map
        self.energy_model = energy_model
        self.config = config
        self.obstacles = obstacles

        voxel_size = float(voxel_map.voxel_size)
        self.inflation_voxels = int(np.ceil(config.safety_clearance / voxel_size - 1e-9))
        self.inflation_voxels = max(0, self.inflation_voxels)

        # (1) + (3): occupancy grown by the safety envelope.
        self.inflated: BoolArray = _dilate(voxel_map.occupied, self.inflation_voxels)
        # (2): the altitude band, evaluated per column so terrain is respected.
        agl = voxel_map.agl_grid()
        altitude = voxel_map.altitude_grid()[None, None, :]
        self.altitude_ok_grid: BoolArray = (
            (agl >= config.min_agl - _EPSILON) & (altitude <= config.max_altitude + _EPSILON)
        )
        self.flyable: BoolArray = (~self.inflated) & self.altitude_ok_grid

        # ---- fast lookup tables for the A* hot loop --------------------- #
        # Numpy scalar indexing is too slow to run once per candidate edge, so the
        # boolean grids become `bytes` (C-level integer indexing) and the float
        # fields become flat float64 views. `linear()` does the stride arithmetic.
        nx, ny, nz = voxel_map.shape
        self._shape = (nx, ny, nz)
        self._stride_x = ny * nz
        self._stride_y = nz
        self.flyable_bytes: bytes = np.ascontiguousarray(self.flyable).tobytes()
        self.free_bytes: bytes = np.ascontiguousarray(~self.inflated).tobytes()
        self.risk_flat: FloatArray = np.ascontiguousarray(
            voxel_map.risk, dtype=np.float64
        ).ravel()
        wind = np.ascontiguousarray(voxel_map.wind, dtype=np.float64)
        self.wind_x_flat: FloatArray = np.ascontiguousarray(wind[..., 0]).ravel()
        self.wind_y_flat: FloatArray = np.ascontiguousarray(wind[..., 1]).ravel()
        self.wind_z_flat: FloatArray = np.ascontiguousarray(wind[..., 2]).ravel()
        # `array.array('d')` indexing yields a real Python float at C speed, whereas
        # numpy indexing yields an np.float64: slower to compute with, and it would
        # leak into the YAML output as an unrepresentable object.
        self.risk_fast = _as_double_array(self.risk_flat)
        self.wind_x_fast = _as_double_array(self.wind_x_flat)
        self.wind_y_fast = _as_double_array(self.wind_y_flat)
        self.wind_z_fast = _as_double_array(self.wind_z_flat)
        self._return_cache: dict[Index, float] = {}
        self._return_cache_key: tuple[Any, ...] | None = None
        self._cache_home: Index = (0, 0, 0)
        self._cache_return_mass: float = 0.0

        # Voxel-centre coordinates, for stamping obstacle swept volumes.
        origin = voxel_map.spec.origin
        self._cx = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * voxel_size
        self._cy = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * voxel_size
        self._cz = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * voxel_size
        self.dynamic_bytes: bytes | None = None
        self.dynamic_ratio: float = 0.0
        # Time-indexed mode: one lazily-built mask per time slice, keyed by slice
        # number. Lazy because a search only ever visits the slices its own flight
        # time reaches, and building all of them up front would cost more than the
        # search itself on a long leg.
        self._slice_masks: dict[int, bytes] = {}
        self._slice_t0: float = 0.0
        self._slice_width: float = 0.0
        self._slice_samples: int = 3
        self._ignore_dynamic: bool = False

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        voxel_map: Any,
        energy_model: EnergyModel | None = None,
        obstacles: Any = None,
    ) -> "ConstraintChecker":
        model = EnergyModel.from_config(cfg) if energy_model is None else energy_model
        return cls(voxel_map, model, ConstraintConfig.from_config(cfg), obstacles)

    # ------------------------------------------------------------------ #
    # (1)(2)(3) static feasibility
    # ------------------------------------------------------------------ #
    def in_bounds(self, index: Sequence[int]) -> bool:
        return self.map.in_bounds(index)

    def collision_free(self, index: Sequence[int]) -> bool:
        """(1) + (3): outside every building/terrain volume plus its safety envelope."""
        if not self.map.in_bounds(index):
            return False
        return not bool(self.inflated[index[0], index[1], index[2]])

    def altitude_ok(self, index: Sequence[int]) -> bool:
        """(2): min_agl <= height above ground and altitude <= ceiling."""
        if not self.map.in_bounds(index):
            return False
        return bool(self.altitude_ok_grid[index[0], index[1], index[2]])

    def dynamic_free(self, index: Sequence[int], t: float = 0.0) -> bool:
        """No moving obstacle covers this voxel at time `t`."""
        if self._ignore_dynamic:
            return True
        if self.obstacles is None or len(self.obstacles) == 0:
            return True
        return not self.obstacles.occupied(self.map.index_to_world(index), t)

    def is_valid_voxel(self, index: Sequence[int], t: float = 0.0) -> bool:
        """All of (1), (2), (3) and the dynamic obstacles.

        Once `prepare_dynamic_mask()` has run, the swept-volume mask is the single
        authority on moving obstacles -- including for start/goal snapping. Mixing
        the mask with an exact `dynamic_free(t)` check inside one search caused a
        real bug: a start voxel could pass snapping at t=0 and then be surrounded by
        blocked edges under the mask, so the search failed with a misleading
        "blocked by geometry".
        """
        if not self.map.in_bounds(index):
            return False
        if not bool(self.flyable[index[0], index[1], index[2]]):
            return False
        if self._ignore_dynamic:
            return True
        if self.time_indexed:
            return self.is_dynamic_free_at(
                self.linear(index[0], index[1], index[2]), t
            )
        if self.dynamic_bytes is not None:
            return self.is_dynamic_free_fast(self.linear(index[0], index[1], index[2]))
        return self.dynamic_free(index, t)

    def is_valid_transition(self, a: Index, b: Index, t: float = 0.0) -> bool:
        """Whether the step a -> b is allowed (corner cutting, climb angle)."""
        if not self.is_valid_voxel(b, t):
            return False
        delta = (b[0] - a[0], b[1] - a[1], b[2] - a[2])

        if self.config.forbid_corner_cutting and sum(abs(d) for d in delta) > 1:
            # A diagonal step may not squeeze between two occupied voxels: require
            # the axis-aligned intermediates to be collision free.
            for axis, step in enumerate(delta):
                if step == 0:
                    continue
                probe = list(a)
                probe[axis] += step
                if not self.collision_free(tuple(probe)):
                    return False

        if self.config.enforce_climb_angle and delta[2] != 0:
            horizontal = float(np.hypot(delta[0], delta[1]))
            if horizontal > 0.0:
                angle = float(np.degrees(np.arctan2(abs(delta[2]), horizontal)))
                if angle > self.config.max_climb_angle_deg + _EPSILON:
                    return False
        return True

    def snap_to_flyable(
        self, index: Index, max_radius: int | None = None, t: float = 0.0
    ) -> Index | None:
        """Nearest voxel satisfying (1)(2)(3), searched outwards from `index`.

        Depots sit on the ground and delivery points hover close to facades, so the
        literal start/goal voxels are often invalid. Snapping keeps the search
        graph clean; `plan_path()` then flies the vertical stub separately.

        `t` matters only in time-indexed mode, where it selects the slice the
        endpoint is judged against; in swept-mask mode the mask is time-free.
        """
        radius = self.config.snap_radius_voxels if max_radius is None else int(max_radius)
        start = self.map.clamp_index(index)
        if self.is_valid_voxel(start, t):
            return start

        seen = {start}
        queue: deque[tuple[Index, int]] = deque([(start, 0)])
        while queue:
            current, depth = queue.popleft()
            if depth >= radius:
                continue
            for neighbour in self.map.neighbors(current, 26):
                if neighbour in seen:
                    continue
                seen.add(neighbour)
                if self.is_valid_voxel(neighbour, t):
                    return neighbour
                queue.append((neighbour, depth + 1))
        return None

    # ------------------------------------------------------------------ #
    # fast lookups used by the A* inner loop
    # ------------------------------------------------------------------ #
    def linear(self, ix: int, iy: int, iz: int) -> int:
        """Row-major flat offset of a voxel. Caller guarantees bounds."""
        return ix * self._stride_x + iy * self._stride_y + iz

    def is_flyable_fast(self, ix: int, iy: int, iz: int) -> bool:
        """Bounds + (1)(2)(3) in one call, without numpy indexing."""
        nx, ny, nz = self._shape
        if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
            return False
        return self.flyable_bytes[ix * self._stride_x + iy * self._stride_y + iz] != 0

    def is_free_fast(self, ix: int, iy: int, iz: int) -> bool:
        """(1) + (3) only -- no altitude band. Used for the corner-cutting probe."""
        nx, ny, nz = self._shape
        if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
            return False
        return self.free_bytes[ix * self._stride_x + iy * self._stride_y + iz] != 0

    def wind_flat(self, offset: int) -> tuple[float, float, float]:
        return (
            float(self.wind_x_flat[offset]),
            float(self.wind_y_flat[offset]),
            float(self.wind_z_flat[offset]),
        )

    def prepare_dynamic_mask(
        self,
        t0: float = 0.0,
        horizon: float | None = None,
        samples: int = 8,
    ) -> float:
        """Stamp the swept volume of every moving obstacle over the horizon.

        Calling `dynamic_free()` per candidate edge means a numpy `position_at()` and
        a distance test per obstacle -- on a 2 km map that alone dominated the search.
        Instead the planner avoids the UNION of each obstacle's positions over
        `prediction_horizon` seconds, stamped once into a byte mask.

        The union is conservative: it forbids more than a time-indexed check would,
        so a path found here is safe for any arrival time inside the horizon. Exact
        time-indexed avoidance is a Stage-5 replanning concern, and
        `dynamic_free(index, t)` remains available for it.
        """
        if self.obstacles is None or len(self.obstacles) == 0:
            self.dynamic_bytes = None
            self.dynamic_ratio = 0.0
            self._slice_masks.clear()
            self._slice_width = 0.0
            self._ignore_dynamic = False
            return 0.0

        window = (
            self.config.dynamic_prediction_horizon if horizon is None else float(horizon)
        )
        times = np.linspace(float(t0), float(t0) + window, max(1, int(samples)))
        mask = self._stamp_obstacles(times)
        self.dynamic_bytes = np.ascontiguousarray(mask).tobytes()
        self.dynamic_ratio = float(mask.mean())
        self._slice_masks.clear()
        self._slice_width = 0.0
        self._ignore_dynamic = False
        return self.dynamic_ratio

    def _stamp_obstacles(self, times: Sequence[float]) -> BoolArray:
        """Union of every obstacle's occupied voxels over the given sample times."""
        mask = np.zeros(self._shape, dtype=bool)
        if self.obstacles is None or len(self.obstacles) == 0:
            return mask
        voxel = float(self.map.voxel_size)
        for obstacle in self.obstacles:
            radius = float(obstacle.radius)
            padded = radius + 0.5 * voxel          # a voxel is not a point either
            for when in times:
                centre = np.asarray(obstacle.position_at(float(when)), dtype=np.float64)
                lo = [
                    int(np.searchsorted(axis, centre[i] - padded, side="left"))
                    for i, axis in enumerate((self._cx, self._cy, self._cz))
                ]
                hi = [
                    int(np.searchsorted(axis, centre[i] + padded, side="right"))
                    for i, axis in enumerate((self._cx, self._cy, self._cz))
                ]
                if any(a >= b for a, b in zip(lo, hi)):
                    continue
                dx = self._cx[lo[0]:hi[0]] - centre[0]
                dy = self._cy[lo[1]:hi[1]] - centre[1]
                dz = self._cz[lo[2]:hi[2]] - centre[2]
                distance_sq = (
                    dx[:, None, None] ** 2 + dy[None, :, None] ** 2 + dz[None, None, :] ** 2
                )
                mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= distance_sq <= padded ** 2
        return mask

    # ------------------------------------------------------------------ #
    # time-indexed dynamic occupancy  (Stage 5 replanning)
    # ------------------------------------------------------------------ #
    def prepare_dynamic_slices(
        self,
        t0: float = 0.0,
        slice_s: float | None = None,
        samples: int = 3,
    ) -> None:
        """Switch this checker to time-indexed dynamic occupancy from `t0`.

        Unlike `prepare_dynamic_mask()`, which unions every obstacle position over
        the whole horizon and therefore blocks a voxel that an obstacle merely
        *passes* later, this splits time into slices of `slice_s` seconds and asks
        only about the slice a node actually arrives in. Each slice is still a small
        union over its own sub-window, so it stays conservative *within* a slice --
        a UAV cannot slip through an obstacle by arriving between two samples.

        Slices are built on demand and cached; nothing is computed here.
        """
        self.dynamic_bytes = None
        self.dynamic_ratio = 0.0
        self._slice_masks.clear()
        # Arming a mode must fully replace the previous one. Leaving `ignore` set
        # here would silently carry "no moving obstacles" into the next search.
        self._ignore_dynamic = False
        self._slice_t0 = float(t0)
        self._slice_width = (
            float(self.config.dynamic_slice_s) if slice_s is None else float(slice_s)
        )
        if self._slice_width <= 0.0:
            raise ValueError(f"slice_s must be > 0, got {self._slice_width}")
        self._slice_samples = max(2, int(samples))

    @property
    def time_indexed(self) -> bool:
        """Whether time-indexed occupancy is armed (as opposed to the swept mask)."""
        return self._slice_width > 0.0

    def clear_dynamic(self) -> None:
        """Forget both cached representations; exact `dynamic_free(t)` resumes."""
        self.dynamic_bytes = None
        self.dynamic_ratio = 0.0
        self._slice_masks.clear()
        self._slice_width = 0.0
        self._ignore_dynamic = False

    def dynamic_state(self) -> tuple[Any, ...]:
        """Opaque snapshot of the dynamic-obstacle view, for save/restore."""
        return (self.dynamic_bytes, self.dynamic_ratio, dict(self._slice_masks),
                self._slice_t0, self._slice_width, self._ignore_dynamic)

    def restore_dynamic_state(self, state: tuple[Any, ...]) -> None:
        """Put back a view captured by `dynamic_state()`."""
        (self.dynamic_bytes, self.dynamic_ratio, masks, self._slice_t0,
         self._slice_width, self._ignore_dynamic) = state
        self._slice_masks = dict(masks)

    def disable_dynamic(self) -> None:
        """Ignore moving obstacles entirely (static geometry only).

        Only defensible when the question is about a time beyond
        `prediction_horizon`, where obstacle positions are a guess rather than a
        prediction. The pre-flight return estimate is exactly that case.
        """
        self.clear_dynamic()
        self._ignore_dynamic = True

    def slice_index(self, t: float) -> int:
        """Which time slice an absolute time falls in. Times before `t0` clamp to 0."""
        offset = float(t) - self._slice_t0
        if offset <= 0.0:
            return 0
        return int(offset / self._slice_width)

    def slice_mask(self, k: int) -> bytes:
        """The occupancy mask for slice `k`, built and cached on first use."""
        cached = self._slice_masks.get(k)
        if cached is not None:
            return cached
        start = self._slice_t0 + k * self._slice_width
        times = np.linspace(start, start + self._slice_width, self._slice_samples)
        built = np.ascontiguousarray(self._stamp_obstacles(times)).tobytes()
        self._slice_masks[k] = built
        return built

    def is_dynamic_free_at(self, offset: int, t: float) -> bool:
        """Whether a voxel is clear of moving obstacles at absolute time `t`."""
        if not self.time_indexed:
            return self.is_dynamic_free_fast(offset)
        return self.slice_mask(self.slice_index(t))[offset] == 0

    def is_dynamic_free_fast(self, offset: int) -> bool:
        """Whether a voxel is outside every obstacle's swept volume."""
        blocked = self.dynamic_bytes
        return blocked is None or blocked[offset] == 0

    def prepare_return_cache(self, home: Index, return_mass: float) -> None:
        """Reset the per-voxel return-energy memo for a new (home, mass) pair.

        Called once per `plan()`; the per-lookup path then does nothing but a dict
        get, which matters because it runs on every candidate edge.
        """
        key = (home, round(float(return_mass), 4))
        if self._return_cache_key != key:
            self._return_cache = {}
            self._return_cache_key = key
        self._cache_home = home
        self._cache_return_mass = float(return_mass)

    def return_energy_cached(self, index: Index) -> float:
        """`return_energy_estimate` memoised per voxel (it depends only on it)."""
        cache = self._return_cache
        cached = cache.get(index)
        if cached is None:
            cached = self.return_energy_estimate(
                index, self._cache_home, self._cache_return_mass
            )
            cache[index] = cached
        return cached

    # ------------------------------------------------------------------ #
    # (5) payload-aware edge cost
    # ------------------------------------------------------------------ #
    def wind_between(self, a: Index, b: Index) -> FloatArray:
        """Mean wind over the step, sampled at both ends."""
        return 0.5 * (self.map.wind_at(a).astype(np.float64)
                      + self.map.wind_at(b).astype(np.float64))

    def edge_cost(self, a: Index, b: Index, mass: float,
                  carrying_payload: bool) -> EdgeCost:
        """Physical cost of a -> b at total mass `mass`, via the Stage-2 model."""
        start = self.map.index_to_world(a).astype(np.float64)
        end = self.map.index_to_world(b).astype(np.float64)
        segment = self.energy_model.edge_energy(
            start, end, mass,
            wind=self.wind_between(a, b),
            carrying_payload=carrying_payload,
        )
        return EdgeCost(
            distance_m=segment.distance_m,
            duration_s=segment.duration_s,
            energy_wh=segment.energy_wh,
            risk=self.map.risk_at(b),
        )

    # ------------------------------------------------------------------ #
    # (4) battery and (6) return feasibility
    # ------------------------------------------------------------------ #
    def energy_ok(self, remaining_energy: float, reserve_energy: float) -> bool:
        """(4): never plan below the reserve."""
        if remaining_energy == float("inf"):
            return True
        return remaining_energy >= reserve_energy + self.config.extra_reserve_wh - _EPSILON

    def return_energy_estimate(
        self,
        index: Index,
        home: Index,
        return_mass: float,
    ) -> float:
        """Straight-line lower bound on the energy needed to get home, Wh.

        Admissible on purpose: any real return path is at least this long, so using
        it to prune can never discard a feasible plan.
        """
        start = self.map.index_to_world(index).astype(np.float64)
        end = self.map.index_to_world(home).astype(np.float64)
        return self.energy_model.edge_energy(
            start, end, return_mass, wind=None
        ).energy_wh

    def return_feasible(
        self,
        index: Index,
        remaining_energy: float,
        home: Index | None,
        return_mass: float,
        reserve_energy: float,
    ) -> bool:
        """(6): E_return(from here) + E_reserve must fit in what is left."""
        if not self.config.enforce_return or home is None:
            return True
        if remaining_energy == float("inf"):
            return True
        needed = self.return_energy_estimate(index, home, return_mass)
        return (
            remaining_energy - needed
            >= reserve_energy + self.config.extra_reserve_wh - _EPSILON
        )

    def node_feasible(
        self,
        node: SearchNode,
        home: Index | None,
        return_mass: float,
        reserve_energy: float,
        t: float | None = None,
    ) -> tuple[bool, str]:
        """All constraints for a candidate node, with the failing one named."""
        when = node.time_s if t is None else float(t)
        if not self.map.in_bounds(node.index):
            return False, "outside the map"
        if not self.collision_free(node.index):
            return False, "collision (building/terrain + safety clearance)"
        if not self.altitude_ok(node.index):
            return False, "altitude band violated"
        if not self.dynamic_free(node.index, when):
            return False, "dynamic obstacle"
        if not self.energy_ok(node.remaining_energy, reserve_energy):
            return False, "battery below reserve"
        if not self.return_feasible(node.index, node.remaining_energy, home,
                                    return_mass, reserve_energy):
            return False, "return leg would breach the reserve"
        return True, "ok"

    # ------------------------------------------------------------------ #
    # diagnostics
    # ------------------------------------------------------------------ #
    @property
    def flyable_ratio(self) -> float:
        return float(self.flyable.mean())

    def flyable_indices(self) -> Iterator[Index]:
        for ix, iy, iz in zip(*np.nonzero(self.flyable)):
            yield (int(ix), int(iy), int(iz))

    def summary(self) -> dict[str, Any]:
        return {
            "min_agl": self.config.min_agl,
            "max_altitude": self.config.max_altitude,
            "safety_clearance": self.config.safety_clearance,
            "inflation_voxels": self.inflation_voxels,
            "occupied_ratio": round(float(self.map.occupied.mean()), 4),
            "inflated_ratio": round(float(self.inflated.mean()), 4),
            "flyable_ratio": round(self.flyable_ratio, 4),
            "enforce_return": self.config.enforce_return,
            "forbid_corner_cutting": self.config.forbid_corner_cutting,
            "enforce_climb_angle": self.config.enforce_climb_angle,
            "dynamic_obstacles": 0 if self.obstacles is None else len(self.obstacles),
        }

    def __repr__(self) -> str:
        return (
            f"ConstraintChecker(flyable={self.flyable_ratio:.1%}, "
            f"inflation={self.inflation_voxels} voxels)"
        )
