"""
planner/astar3d.py
------------------
Constraint-aware 3D A* on the 26-connected voxel graph, plus its two baselines.

Stage      : 4
Status     : IMPLEMENTED. This is the reference planner Stage 10 must beat and
             Stage 8 draws its cost-to-go labels from, so correctness here matters
             more than speed.

    f(n) = g(n) + h(n)

    g(n) = w_distance * distance
         + w_energy   * energy          <- from the Stage-2 payload/wind model
         + w_time     * duration
         + w_risk     * risk            <- from the Stage-1 risk field
         + w_turn     * heading change

Everything is expressed in Wh-equivalent: `w_energy` is 1 Wh per Wh and the other
weights convert their quantity into the same unit, so `f` is one number with one
meaning. The risk and turn terms are additionally scaled by the minimum energy per
metre at the current mass, which keeps them commensurate with the energy term
instead of swamping it by three orders of magnitude.

Heuristics (all admissible, i.e. never over-estimating):

    euclidean         straight-line distance x minimum cost per metre
    euclidean_energy  the same, plus the unavoidable climb energy to the goal
                      altitude -- tighter, still a lower bound          <- default
    octile3d          grid-exact 26-connected distance x min cost per metre
    zero              Dijkstra

Admissibility is what makes the Stage-12 optimality-gap column meaningful: with
`epsilon = 1` these planners return an optimal path for the given cost function,
so `Weighted A*` and `BP-LHA*` can be measured against it.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from uav.energy_model import EnergyModel
from uav.uav_state import MissionState

from .constraints import DYNAMIC_MODES, ConstraintChecker
from .energy_bound import ENERGY_TOL, required_terminal_reserve
from .resource_frontier import (COST_TOL, ParetoFrontier,
                                assert_resource_scope, structural_key_of)
from .node import (HEADING_START, Index, SearchNode, heading_index, path_indices,
                   reconstruct_path)

if TYPE_CHECKING:  # pragma: no cover
    from .energy_bound import ReverseEnergyTable
    from .incumbent_bound import FeasibleIncumbent

__all__ = [
    "BLOCKED_BY_MOVER",
    "AStar3D",
    "CostWeights",
    "Dijkstra3D",
    "PlanResult",
    "STATE_KEY_MODES",
    "TransitionModel",
    "WeightedAStar3D",
    "build_planner",
]

#: Substring stamped into `failure_reason` when an endpoint is blocked by a moving
#: obstacle rather than by static geometry. `DeliveryManager` matches on it to
#: decide whether holding position could possibly help, so do not reword it
#: without updating `execution/delivery_manager.py`.
BLOCKED_BY_MOVER = "blocked by a moving obstacle"

FloatArray = NDArray[np.float64]
HEURISTICS = ("zero", "euclidean", "euclidean_energy", "octile3d")

#: How a state is identified in the closed set.
#:
#: `legacy_voxel`   (x, y, z, energy_bin, mass_bin, phase). The Stage-4 default.
#:                  Kept because every published expansion count, runtime and path
#:                  cost was measured under it; it is the only way to reproduce
#:                  those numbers. It is NOT a complete Markov state while
#:                  `w_turn > 0`.
#: `voxel_heading`  the above plus the incoming heading. Correct under the turn
#:                  penalty, and the authoritative static state from Stage 9 on.
#: `voxel_heading_timebin`
#:                  the above plus `floor(time_s / state_time_bin_s)`. A CANDIDATE
#:                  under Stage 8.5 diagnosis, not a default: under `time_indexed`
#:                  movers a voxel's feasibility depends on arrival time, so the
#:                  other two modes can close a state at a bad time and never
#:                  revisit it at a good one. It multiplies the state space by the
#:                  number of occupied bins, which is why it has to earn its place
#:                  on measurements rather than on the argument alone.
#:
#: Switching modes changes expansion counts and can change the returned path. It
#: is a correctness correction, not a tuning knob, and results from different
#: modes are different planners that must not be pooled.
STATE_KEY_MODES = ("legacy_voxel", "voxel_heading", "voxel_heading_timebin")

_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)


@dataclass(frozen=True, slots=True)
class _Primitive:
    """A pre-solved voxel step: geometry fixed, energy tabulated against airspeed."""

    delta: tuple[int, int, int]
    diagonal: bool
    distance: float
    duration: float
    vx: float
    vy: float
    vz: float
    table: list[float]
    table_step: float
    base_cost: float
    risk_coeff: float
    turn_coeff: float

    def energy(self, airspeed: float) -> float:
        """Linear interpolation of the tabulated energy, Wh."""
        position = airspeed / self.table_step
        low = int(position)
        table = self.table
        if low >= len(table) - 1:
            return table[-1]
        fraction = position - low
        return table[low] + (table[low + 1] - table[low]) * fraction


@dataclass(frozen=True)
class CostWeights:
    """Weights of the g-cost terms (`planner.common.cost` in YAML)."""

    w_distance: float = 0.0
    w_energy: float = 1.0
    w_time: float = 0.2
    w_risk: float = 0.4
    w_turn: float = 0.05

    def __post_init__(self) -> None:
        for name in ("w_distance", "w_energy", "w_time", "w_risk", "w_turn"):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >= 0")
        if self.w_energy <= 0.0 and self.w_distance <= 0.0 and self.w_time <= 0.0:
            raise ValueError("at least one of w_distance/w_energy/w_time must be > 0")

    @classmethod
    def from_config(cls, cost_cfg: Mapping[str, Any]) -> "CostWeights":
        return cls(
            w_distance=float(cost_cfg.get("w_distance", 0.0)),
            w_energy=float(cost_cfg.get("w_energy", 1.0)),
            w_time=float(cost_cfg.get("w_time", 0.2)),
            w_risk=float(cost_cfg.get("w_risk", 0.4)),
            w_turn=float(cost_cfg.get("w_turn", 0.05)),
        )


@dataclass
class PlanResult:
    """Outcome of one path query."""

    success: bool
    planner: str = "astar3d"
    path: list[Index] = field(default_factory=list)
    waypoints: list[list[float]] = field(default_factory=list)
    distance_m: float = 0.0
    duration_s: float = 0.0
    energy_wh: float = 0.0
    risk_accum: float = 0.0
    cost: float = 0.0
    remaining_energy_wh: float | None = None
    expanded_nodes: int = 0
    generated_nodes: int = 0
    max_open_size: int = 0
    runtime_ms: float = 0.0
    failure_reason: str = ""

    @property
    def waypoint_count(self) -> int:
        return len(self.path)

    @property
    def mean_speed(self) -> float:
        return self.distance_m / self.duration_s if self.duration_s > 0.0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "planner": self.planner,
            "waypoints": self.waypoint_count,
            "distance_m": round(self.distance_m, 2),
            "duration_s": round(self.duration_s, 2),
            "energy_wh": round(self.energy_wh, 3),
            "risk_accum": round(self.risk_accum, 4),
            "cost": round(self.cost, 4),
            "remaining_energy_wh": (
                None if self.remaining_energy_wh is None
                else round(self.remaining_energy_wh, 3)
            ),
            "expanded_nodes": self.expanded_nodes,
            "generated_nodes": self.generated_nodes,
            "max_open_size": self.max_open_size,
            "runtime_ms": round(self.runtime_ms, 2),
            "failure_reason": self.failure_reason,
        }

    def __repr__(self) -> str:
        if not self.success:
            return f"PlanResult(FAILED: {self.failure_reason})"
        return (
            f"PlanResult({self.planner}, {self.distance_m:.0f} m, "
            f"{self.energy_wh:.1f} Wh, {self.duration_s:.0f} s, "
            f"{self.expanded_nodes} expanded)"
        )


@dataclass(frozen=True)
class TransitionModel:
    """The weighted g-increment of one voxel step, at a fixed mass.

    Built by `AStar3D.transition_model()`. Holds the planner's own primitives and
    turn table, so a caller outside the search evaluates exactly the cost the
    search would have charged.

    The step cost depends on FOUR things, and the third is the one that catches
    people out:

      * the edge `a -> b` (its geometry, the wind at both ends, the risk at `b`);
      * the mass, baked into the primitives at construction;
      * `previous`, the direction the UAV arrived at `a` by -- the turn penalty is
        a function of the incoming heading, so the cost of leaving a voxel is not
        determined by the voxel alone. `None` means "no incoming edge", which is
        what the search charges at the root: the first step is never a turn.

    It does NOT depend on the arrival time or on the remaining energy. Those two
    enter the search through feasibility only. Stage 8 leans on that fact and
    `tests/test_stage8_heuristic_data.py` pins it.
    """

    primitives: dict[tuple[int, int, int], _Primitive]
    turn_table: dict[tuple[int, int, int], dict[tuple[int, int, int], float]]
    checker: ConstraintChecker
    w_energy: float

    def delta_of(self, a: Index, b: Index) -> tuple[int, int, int]:
        delta = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        if delta not in self.primitives:
            raise ValueError(
                f"{a} -> {b} is not a single step of this connectivity "
                f"(delta {delta})"
            )
        return delta

    def step_energy(self, a: Index, b: Index) -> float:
        """Wh charged for the edge a -> b, exactly as the search charges it.

        The search does NOT price an edge with `ConstraintChecker.edge_cost`: it
        uses the tabulated `_Primitive.energy(airspeed)` with the mean wind of the
        two endpoint voxels, and that tabulated value is what both the battery
        pruning and the reported `PlanResult.energy_wh` are made of. A replay that
        called `edge_cost` instead would be a second, slightly different energy
        model -- close enough to look right and wrong at the reserve boundary.

        Energy does not depend on the incoming heading, so unlike `step_cost`
        this takes no `previous`.
        """
        delta = self.delta_of(a, b)
        primitive = self.primitives[delta]
        checker = self.checker
        here = checker.linear(*a)
        there = checker.linear(*b)
        wx = 0.5 * (checker.wind_x_fast[here] + checker.wind_x_fast[there])
        wy = 0.5 * (checker.wind_y_fast[here] + checker.wind_y_fast[there])
        wz = 0.5 * (checker.wind_z_fast[here] + checker.wind_z_fast[there])
        rx = primitive.vx - wx
        ry = primitive.vy - wy
        rz = primitive.vz - wz
        return primitive.energy(math.sqrt(rx * rx + ry * ry + rz * rz))

    def step_cost(
        self,
        a: Index,
        b: Index,
        previous: tuple[int, int, int] | None = None,
    ) -> float:
        """g(b) - g(a) for the edge a -> b, arrived at `a` heading `previous`."""
        delta = self.delta_of(a, b)
        primitive = self.primitives[delta]
        checker = self.checker
        here = checker.linear(*a)
        there = checker.linear(*b)
        wx = 0.5 * (checker.wind_x_fast[here] + checker.wind_x_fast[there])
        wy = 0.5 * (checker.wind_y_fast[here] + checker.wind_y_fast[there])
        wz = 0.5 * (checker.wind_z_fast[here] + checker.wind_z_fast[there])
        rx = primitive.vx - wx
        ry = primitive.vy - wy
        rz = primitive.vz - wz
        airspeed = math.sqrt(rx * rx + ry * ry + rz * rz)
        cost = (
            primitive.base_cost
            + self.w_energy * primitive.energy(airspeed)
            + primitive.risk_coeff * checker.risk_fast[there]
        )
        if previous is not None and primitive.turn_coeff:
            cost += primitive.turn_coeff * self.turn_table[previous][delta]
        return cost


class AStar3D:
    """Constraint-aware 3D A* over a `VoxelMap`."""

    name = "astar3d"
    default_heuristic = "euclidean_energy"

    def __init__(
        self,
        voxel_map: Any,
        energy_model: EnergyModel,
        constraints: ConstraintChecker,
        weights: CostWeights | None = None,
        heuristic: str | None = None,
        epsilon: float = 1.0,
        connectivity: int = 26,
        max_expansions: int = 400_000,
        timeout_s: float = 30.0,
        post_smoothing: bool = False,
        state_key_mode: str = "legacy_voxel",
        state_time_bin_s: float = 5.0,
        heuristic_provider: Any = None,
    ) -> None:
        if connectivity not in (6, 18, 26):
            raise ValueError(f"connectivity must be 6, 18 or 26, got {connectivity}")
        if state_key_mode not in STATE_KEY_MODES:
            raise ValueError(
                f"state_key_mode must be one of {STATE_KEY_MODES}, "
                f"got {state_key_mode!r}"
            )
        chosen = heuristic or self.default_heuristic
        if chosen not in HEURISTICS:
            raise ValueError(f"unknown heuristic {chosen!r}, expected one of {HEURISTICS}")
        if epsilon < 1.0:
            raise ValueError(f"epsilon must be >= 1, got {epsilon}")

        self.map = voxel_map
        self.energy_model = energy_model
        self.constraints = constraints
        self.weights = weights or CostWeights()
        self.heuristic_name = chosen
        self.epsilon = float(epsilon)
        self.connectivity = int(connectivity)
        self.max_expansions = int(max_expansions)
        self.timeout_s = float(timeout_s)
        self.post_smoothing = bool(post_smoothing)
        self.state_key_mode = str(state_key_mode)
        if float(state_time_bin_s) <= 0.0:
            raise ValueError(
                f"state_time_bin_s must be > 0, got {state_time_bin_s}")
        self.state_time_bin_s = float(state_time_bin_s)
        # When set, h(n) comes from the provider in BATCHES and this class never
        # imports torch. When None the Stage-4 inline path runs unchanged, so
        # every published baseline number stays reproducible byte for byte.
        self.heuristic_provider = heuristic_provider
        self._min_cost_cache: dict[int, float] = {}

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        voxel_map: Any,
        energy_model: EnergyModel | None = None,
        constraints: ConstraintChecker | None = None,
        obstacles: Any = None,
        **overrides: Any,
    ) -> "AStar3D":
        planner_cfg = dict(cfg.get("planner", {}) or {})
        common = dict(planner_cfg.get("common", {}) or {})
        model = EnergyModel.from_config(cfg) if energy_model is None else energy_model
        checker = (
            ConstraintChecker.from_config(cfg, voxel_map, model, obstacles)
            if constraints is None
            else constraints
        )
        smoothing = dict(common.get("post_smoothing", {}) or {})
        kwargs: dict[str, Any] = {
            "weights": CostWeights.from_config(common.get("cost", {}) or {}),
            "heuristic": dict(planner_cfg.get("astar", {}) or {}).get("heuristic"),
            "connectivity": int(common.get("connectivity", 26)),
            "max_expansions": int(common.get("max_expansions", 400_000)),
            "timeout_s": float(common.get("timeout_s", 30.0)),
            "post_smoothing": bool(smoothing.get("enabled", False)),
            "state_key_mode": str(
                dict(planner_cfg.get("astar", {}) or {})
                .get("state_key_mode", "legacy_voxel")
            ),
            "state_time_bin_s": float(
                dict(planner_cfg.get("astar", {}) or {})
                .get("state_time_bin_s", 5.0)
            ),
        }
        kwargs.update(overrides)
        return cls(voxel_map, model, checker, **kwargs)

    # ------------------------------------------------------------------ #
    # heuristic
    # ------------------------------------------------------------------ #
    def min_cost_per_metre(self, mass: float) -> float:
        """Lowest achievable cost per metre at this mass -- the admissibility scale.

        Two facts make this a genuine lower bound while still being tight:

          * `EnergyModel.segment_velocity()` never exceeds `cruise_speed`, and the
            per-metre cost falls with speed, so cruise speed is the cheapest case;
          * the wind can help or hurt, so the best case is the airspeed in
            `[cruise - max_wind, cruise + max_wind]` that minimises power.

        Granting an arbitrary tailwind at `max_speed` (the obvious first guess)
        would be admissible but far too loose -- it made the heuristic worth about a
        third of the true cost and turned A* into Dijkstra.
        """
        key = int(round(mass * 1000.0))
        cached = self._min_cost_cache.get(key)
        if cached is not None:
            return cached

        cfg = self.energy_model.config
        max_wind = (
            float(np.max(np.linalg.norm(self.map.wind, axis=-1)))
            if self.map.wind.size
            else 0.0
        )
        cruise = cfg.cruise_speed
        low = max(0.0, cruise - max_wind)
        high = cruise + max_wind
        samples = 60
        best_power = min(
            self.energy_model.power(
                mass, low + (high - low) * i / samples, 0.0, carrying_payload=False
            )
            for i in range(samples + 1)
        )
        value = (
            self.weights.w_energy * best_power / (cruise * 3600.0)
            + self.weights.w_time / cruise
            + self.weights.w_distance
        )
        self._min_cost_cache[key] = value
        return value

    def heuristic(self, index: Index, goal: Index, mass: float) -> float:
        """Admissible estimate of the remaining cost from `index` to `goal`."""
        if self.heuristic_name == "zero":
            return 0.0

        voxel = self.map.voxel_size
        dx = abs(index[0] - goal[0]) * voxel
        dy = abs(index[1] - goal[1]) * voxel
        dz = abs(index[2] - goal[2]) * voxel
        scale = self.min_cost_per_metre(mass)

        if self.heuristic_name == "octile3d":
            # Exact 26-connected grid distance: cheap diagonals first.
            a, b, c = sorted((dx, dy, dz))
            distance = _SQRT3 * a + _SQRT2 * (b - a) + (c - b)
        else:
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)

        estimate = distance * scale
        if self.heuristic_name == "euclidean_energy" and index[2] < goal[2]:
            # Climbing to the goal altitude is unavoidable, so its potential-energy
            # cost may be added without breaking the lower-bound property.
            climb = dz
            cfg = self.energy_model.config
            joules = mass * cfg.gravity * climb / cfg.climb_efficiency
            estimate += self.weights.w_energy * joules / 3600.0
        return estimate

    # ------------------------------------------------------------------ #
    # the transition cost, as an addressable object
    # ------------------------------------------------------------------ #
    def transition_model(self, mass: float, carrying: bool) -> "TransitionModel":
        """The g-increment of one voxel step, callable from outside the search.

        Stage 8 needs to evaluate `g` on edges the search is not currently walking
        (a reverse Dijkstra runs the graph backwards), and CLAUDE.md rule 7 forbids
        a second implementation of any cost. This hands out the same primitives,
        the same turn table and the same weights the hot loop uses.

        It is a delegate, not a re-implementation, but it is not literally the same
        few lines either: `plan()` keeps its arithmetic inlined because hoisting it
        into a call costs ~26 calls per expansion and that loop is the difference
        between 80 and 20 000 expansions/s. `test_transition_model_reproduces_the_
        search_cost` replays every edge of a real plan through this object and
        requires the sum to equal `PlanResult.cost` exactly, so the duplication
        cannot drift silently.
        """
        primitives = self._build_primitives(mass, carrying)
        return TransitionModel(
            primitives={p.delta: p for p in primitives},
            turn_table=self._turn_table(primitives),
            checker=self.constraints,
            w_energy=self.weights.w_energy,
        )

    # ------------------------------------------------------------------ #
    # precomputed motion primitives
    # ------------------------------------------------------------------ #
    def _build_primitives(self, mass: float, carrying: bool) -> list[_Primitive]:
        """One motion primitive per neighbour offset, with its energy pre-tabulated.

        The geometry of a voxel step is fixed, so distance, the speed-limited ground
        velocity, the duration and the climb rate can all be computed once. Only the
        airspeed varies (through the wind), so the energy is tabulated against
        airspeed and looked up with a linear interpolation. This turns the inner
        loop into arithmetic instead of ~26 `EnergyModel.edge_energy()` calls per
        expansion, which is the difference between 80 and 20 000 expansions/s.
        """
        voxel = float(self.map.voxel_size)
        cfg = self.energy_model.config
        scale = self.min_cost_per_metre(mass)
        weights = self.weights

        max_wind = (
            float(np.max(np.abs(self.map.wind))) if self.map.wind.size else 0.0
        )
        table_max = cfg.max_speed + 3.0 * max_wind + 5.0
        step = 0.25
        samples = int(table_max / step) + 2

        primitives: list[_Primitive] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    manhattan = abs(dx) + abs(dy) + abs(dz)
                    if manhattan == 0:
                        continue
                    if self.connectivity == 6 and manhattan != 1:
                        continue
                    if self.connectivity == 18 and manhattan > 2:
                        continue
                    start = (0.0, 0.0, 0.0)
                    end = (dx * voxel, dy * voxel, dz * voxel)
                    velocity, distance, duration = self.energy_model.segment_velocity(
                        start, end
                    )
                    vx, vy, vz = (float(velocity[0]), float(velocity[1]),
                                  float(velocity[2]))
                    energy_table = [
                        self.energy_model.power(mass, i * step, vz, carrying)
                        * duration
                        / 3600.0
                        for i in range(samples)
                    ]
                    primitives.append(
                        _Primitive(
                            delta=(dx, dy, dz),
                            diagonal=manhattan > 1,
                            distance=distance,
                            duration=duration,
                            vx=vx,
                            vy=vy,
                            vz=vz,
                            table=energy_table,
                            table_step=step,
                            base_cost=(weights.w_distance * distance
                                       + weights.w_time * duration),
                            risk_coeff=weights.w_risk * distance * scale,
                            turn_coeff=weights.w_turn * distance * scale,
                        )
                    )
        return primitives

    # ------------------------------------------------------------------ #
    # search
    # ------------------------------------------------------------------ #
    def prepare_dynamic(self, t0: float = 0.0,
                        dynamic_mode: str | None = None) -> str:
        """Install the dynamic-obstacle view for one search, and name the mode.

        The dynamic representation must exist before anything resolves a voxel,
        so that snapping and expansion share one view of the moving obstacles.
        `plan()` calls this first for that reason.

        It is a method rather than an inline block because a caller that needs to
        resolve a voxel the way this search will -- Stage 11-C's A1 anchor builds
        its table for the SEARCH's goal, not the raw world point -- has to install
        the same view first. Duplicating the block there resolved goals under
        whatever the previous leg happened to leave behind.
        """
        mode = (
            self.constraints.config.dynamic_collision_mode
            if dynamic_mode is None else str(dynamic_mode)
        )
        if mode not in DYNAMIC_MODES:
            raise ValueError(
                f"dynamic_mode must be one of {DYNAMIC_MODES}, got {mode!r}"
            )
        if mode == "time_indexed":
            self.constraints.prepare_dynamic_slices(t0)
        elif mode == "ignore":
            self.constraints.disable_dynamic()
        else:
            self.constraints.prepare_dynamic_mask(t0)
        return mode

    def plan(
        self,
        start: Sequence[float],
        goal: Sequence[float],
        payload_weight: float = 0.0,
        mission_state: MissionState = MissionState.DELIVERY,
        start_energy_wh: float | None = None,
        resource_dominance: bool = False,
        incumbent: "FeasibleIncumbent | None" = None,
        energy_bound: "ReverseEnergyTable | None" = None,
        terminal_energy_wh: float = 0.0,
        trace: list | None = None,
        reserve_energy_wh: float = 0.0,
        home: Sequence[float] | None = None,
        empty_mass: float | None = None,
        t0: float = 0.0,
        snap: bool = True,
        dynamic_mode: str | None = None,
    ) -> PlanResult:
        """Plan one leg from `start` to `goal` (both in world coordinates).

        `resource_dominance` swaps the scalar `best_g` duplicate test for the
        shared `ParetoFrontier` over `(g_cost, remaining_energy)`. It defaults to
        False so every published Stage 4/10-A/10-B1 number stays reproducible;
        formal finite-battery runs turn it on, and MUST, because the scalar test
        is unsound under a finite battery (Stage 10-B2.1 section 16).

        `start_energy_wh=None` disables the battery and return constraints, which
        is what the Stage-8 label generator wants; `plan_path()` always passes the
        real battery state.

        `dynamic_mode` overrides `planner.common.dynamic_collision_mode` for this
        one search: `"swept_mask"` avoids the union over the whole horizon (the
        Stage-4 baseline), `"time_indexed"` judges each node at its own arrival
        time. The two are never mixed inside a search -- see `prepare_dynamic_mask`
        versus `prepare_dynamic_slices` in `constraints.py`.
        """
        started = time.perf_counter()
        mass_offset = payload_weight if mission_state is MissionState.DELIVERY else 0.0
        base_mass = (
            self.energy_model.config.empty_mass if empty_mass is None else float(empty_mass)
        )
        mass = base_mass + mass_offset
        carrying = mass_offset > 1e-9
        energy_capacity = float(start_energy_wh) if start_energy_wh is not None else 0.0
        remaining0 = float("inf") if start_energy_wh is None else float(start_energy_wh)

        mode = self.prepare_dynamic(t0, dynamic_mode)
        time_indexed = mode == "time_indexed"

        start_index = self._resolve(start, snap, t0)
        goal_index = self._resolve(goal, snap, t0)
        if start_index is None:
            return self._failure(self._blocked_reason(start, "start", t0), started)
        if goal_index is None:
            return self._failure(self._blocked_reason(goal, "goal", t0), started)

        home_index = None
        if home is not None:
            home_index = self.constraints.snap_to_flyable(self.map.world_to_index(home))
        return_mass = base_mass

        bins = self.constraints.config
        root = SearchNode(
            index=start_index,
            remaining_energy=remaining0,
            payload_weight=mass_offset,
            mission_state=mission_state,
            g_cost=0.0,
            h_cost=(self.epsilon * self.heuristic(start_index, goal_index, mass)
                    if self.heuristic_provider is None else 0.0),
            time_s=t0,
            energy_bins=bins.energy_state_bins,
            energy_capacity=energy_capacity,
            mass_bins=bins.mass_state_bins,
            payload_capacity=max(mass_offset, 1e-6),
        )
        ok, reason = self.constraints.node_feasible(
            root, home_index, return_mass, reserve_energy_wh, t=t0
        )
        if not ok:
            return self._failure(f"start state infeasible: {reason}", started)

        # The root has no incoming edge, so under `voxel_heading` it occupies the
        # distinct HEADING_START state rather than borrowing one of the 26
        # directions -- borrowing one would invent a turn penalty on the first
        # step that the search never actually charges.
        heading_keyed = self.state_key_mode != "legacy_voxel"
        time_keyed = self.state_key_mode == "voxel_heading_timebin"
        time_bin = self.state_time_bin_s
        root_key = root.heading_key if heading_keyed else root.key
        if time_keyed:
            root_key = (*root_key, int(t0 // time_bin))

        # The provider is told what is constant for this query BEFORE the search
        # starts, so nothing per-node has to re-derive the goal, the mass or the
        # battery -- and so its statistics cover exactly one plan() call.
        if self.heuristic_provider is not None:
            from .heuristic_provider import QueryContext

            self.heuristic_provider.reset(QueryContext(
                goal=goal_index,
                home=home_index if home_index is not None else start_index,
                mass=mass,
                payload_kg=mass_offset,
                mission_state_code=0 if mission_state is MissionState.DELIVERY else 1,
                battery_capacity_wh=(energy_capacity if energy_capacity > 0.0
                                     else 1.0),
                reserve_wh=reserve_energy_wh,
                voxel_map=self.map,
                checker=self.constraints,
            ))
            root.h_cost = self.epsilon * float(self.heuristic_provider.h_batch(
                [(start_index, HEADING_START, remaining0, t0)])[0])

        counter = 0
        open_heap: list[tuple[float, float, int, SearchNode]] = [
            (root.f_cost, root.h_cost, counter, root)
        ]
        best_g: dict[tuple[int, ...], float] = {root_key: 0.0}
        closed: set[tuple[int, ...]] = set()
        # One frontier implementation for every formal method -- see
        # planner/resource_frontier.py for why this is infrastructure.
        frontier = ParetoFrontier()
        # Exposed for audits only. Nothing in the search reads it back, so it
        # cannot influence a result; `+inf` degeneration is checked through it.
        self.last_frontier = frontier
        # Same contract as `last_frontier`: audit-only, never read back by the
        # search. Reset per call so a previous leg's bound cannot be reported
        # as this one's.
        self._bound_stats: dict[str, Any] = {"bound_active": False}
        self._energy_bound_stats: dict[str, Any] = {"energy_bound_active": False}
        label_by_counter: dict[int, int] = {}

        def _admit(child_node) -> bool:
            """Frontier admission for one child, at the current `counter`.

            Returns False when the label is dominated by one already on the
            frontier, which is the resource-aware replacement for the scalar
            `best_g` duplicate test. A no-op when dominance is off, so the
            legacy path keeps its exact behaviour and its expansion counts.
            """
            if not resource_dominance:
                return True
            label = frontier.offer(
                structural_key_of(child_node, heading_keyed),
                child_node.g_cost, child_node.remaining_energy,
                child_node, counter)
            if label is None:
                return False
            label_by_counter[counter] = label.label_id
            return True
        if resource_dominance:
            assert_resource_scope(mode)
            root_struct = structural_key_of(root, heading_keyed)
            label_by_counter[counter] = frontier.offer(
                root_struct, 0.0, remaining0, root, counter).label_id

        # --- exact incumbent branch-and-bound (Stage 13-A) ---------------- #
        # Proposition 2 needs an ADMISSIBLE h. Two things in this class can make
        # `h_cost` inadmissible, and both must refuse rather than silently
        # produce an unsound prune:
        #   * epsilon > 1 inflates h by construction (Weighted A*);
        #   * a learned provider replaces h entirely, and Stage 9-A measured
        #     h_theta over-estimating on ~45% of states.
        # There is deliberately no fallback-to-unbounded here: a caller that
        # asked for a bound and silently did not get one would report the wrong
        # method's numbers.
        bound_active = incumbent is not None
        if bound_active:
            if abs(self.epsilon - 1.0) > 1e-12:
                raise PermissionError(
                    f"incumbent branch-and-bound requires an admissible h, but "
                    f"epsilon={self.epsilon!r} inflates it. Proposition 2 (P3) "
                    "fails and the prune would not be exact.")
            if self.heuristic_provider is not None:
                raise PermissionError(
                    "incumbent branch-and-bound requires an admissible h, but a "
                    "learned heuristic provider is installed. h_theta is NOT "
                    "admissible (Stage 9-A: over-estimates on ~45% of states), "
                    "so Proposition 2 (P3) fails and the prune would not be "
                    "exact.")
        # `-COST_TOL` exactly as Proposition 2 states it; COST_TOL is the
        # project's existing float-noise constant, not a new knob.
        bound_cut = (incumbent.cost - COST_TOL if bound_active
                     else float("inf"))
        bound_pruned = 0
        bound_improvements = 0
        best_cost = incumbent.cost if bound_active else float("inf")

        # --- Proposition 3: resource-feasibility pruning (Stage 13-B) ------ #
        # A FEASIBILITY test, not a quality one: it discards only labels that
        # provably cannot reach the goal at all. Independent of the incumbent
        # above -- separate parameter, separate counter -- so that a diagnostic
        # running one of them can attribute the effect to it.
        _unbounded = remaining0 == float("inf")
        energy_active = energy_bound is not None and not _unbounded
        energy_pruned = 0
        terminal_reserve = 0.0
        if energy_bound is not None:
            if _unbounded:
                raise PermissionError(
                    "energy-feasibility pruning needs a finite battery; with "
                    "start_energy_wh=None every label has infinite energy and "
                    "the test is vacuous. Refusing rather than silently doing "
                    "nothing.")
            if tuple(energy_bound.goal) != tuple(goal_index):
                raise PermissionError(
                    f"the reverse-energy table was built for goal "
                    f"{tuple(energy_bound.goal)} but this search resolved "
                    f"{tuple(goal_index)}. Stage 11-C1R is the precedent: a "
                    "table built for the wrong goal degrades the search "
                    "silently.")
            if energy_bound.dynamic_mode != mode:
                raise PermissionError(
                    f"the reverse-energy table was built under dynamic mode "
                    f"{energy_bound.dynamic_mode!r} but this search runs "
                    f"{mode!r}. The two graphs would differ.")
            # What must remain AT THE GOAL. Constraint (4) enforces exactly
            # `reserve_total` there -- which now carries the landing stub and
            # the return-from-target term -- so that is the terminal quantity
            # Proposition 3 needs. `required_terminal_reserve` supplies a
            # second necessary lower bound on the same thing (the goal-side
            # return bound); the max of two necessary bounds is necessary, and
            # is the tightest available.
            #
            # Passing the raw reserve here instead is what silently crippled the
            # prune once the stub moved inside `reserve_total`.
            terminal_reserve = max(
                float(reserve_energy_wh)
                + float(self.constraints.config.extra_reserve_wh)
                + float(terminal_energy_wh),
                required_terminal_reserve(
                    self.constraints, goal_index,
                    reserve_energy_wh=reserve_energy_wh,
                    home_index=home_index, return_mass=return_mass))
            energy_lookup = energy_bound.lookup

        expanded = 0
        generated = 1
        max_open = 1
        # Why edges were rejected, so a failure can name the real blocker instead of
        # the generic "no path": geometry and energy fail very differently.
        pruned_energy = 0
        pruned_return = 0
        pruned_static = 0
        pruned_dynamic = 0
        deadline = started + self.timeout_s

        # Hot-loop locals: attribute lookups inside the loop are not free.
        checker = self.constraints
        primitives = self._build_primitives(mass, carrying)
        turn_table = self._turn_table(primitives)
        is_flyable = checker.is_flyable_fast
        is_free = checker.is_free_fast
        linear = checker.linear
        risk_flat = checker.risk_fast
        wind_x, wind_y, wind_z = (checker.wind_x_fast, checker.wind_y_fast,
                                 checker.wind_z_fast)
        w_energy = self.weights.w_energy
        epsilon = self.epsilon
        heuristic = self.heuristic
        no_corner_cutting = checker.config.forbid_corner_cutting
        check_climb = checker.config.enforce_climb_angle
        max_climb_angle = checker.config.max_climb_angle_deg
        dynamic_blocked = checker.dynamic_bytes
        dynamic_free_at = checker.is_dynamic_free_at
        enforce_return = checker.config.enforce_return and home_index is not None
        if enforce_return:
            checker.prepare_return_cache(home_index, return_mass)
        return_energy = checker.return_energy_cached
        # Stage 13-C full-leg contract: whatever must still happen AFTER the
        # search reaches the goal -- the landing stub, and the return-from-target
        # term when a home is enforced -- is energy this leg may never spend.
        # From ANY node the remaining flight still has to land and finish at or
        # above the reserve, so this is a necessary condition everywhere, not
        # only at the goal. Folding it into `reserve_total` therefore needs no
        # new predicate and invents no new reserve definition: constraints (4)
        # and (6) enforce it unchanged.
        #
        # Defaults to 0.0, so `AStar3D.plan` called directly -- Stage 10, Stage
        # 11-A, every voxel-to-voxel benchmark -- is bit-identical.
        reserve_total = (reserve_energy_wh + checker.config.extra_reserve_wh
                         + float(terminal_energy_wh))
        unbounded = remaining0 == float("inf")
        energy_bins = bins.energy_state_bins
        mass_bins = bins.mass_state_bins
        payload_capacity = max(mass_offset, 1e-6)
        goal_x, goal_y, goal_z = goal_index
        # Hoisted: `heading_index()` is a dict lookup behind a function call, and
        # this runs once per generated edge.
        heading_of = {p.delta: heading_index(p.delta) for p in primitives}
        provider = self.heuristic_provider

        while open_heap:
            if len(open_heap) > max_open:
                max_open = len(open_heap)
            _, _, popped_counter, node = heapq.heappop(open_heap)
            if resource_dominance:
                label_id = label_by_counter.get(popped_counter)
                if label_id is None or not frontier.is_live(label_id):
                    continue          # dominated or already expanded label
                frontier.mark_expanded(label_id)
            else:
                node_key = node.heading_key if heading_keyed else node.key
                if time_keyed:
                    node_key = (*node_key, int(node.time_s // time_bin))
                if node_key in closed:
                    continue
                closed.add(node_key)
            if bound_active and node.f_cost >= bound_cut:
                # Its own lower bound already reaches the incumbent, so nothing
                # below it can beat what is already in hand.
                bound_pruned += 1
                continue
            expanded += 1
            if trace is not None:
                # Pure observation: appended after the state is committed to be
                # expanded, so it cannot change what the search does.
                trace.append({
                    "event": "expand", "step": expanded,
                    "index": tuple(node.index),
                    "legacy_key": tuple(node.heading_key if heading_keyed
                                        else node.key),
                    "structural_key": tuple(structural_key_of(node, heading_keyed)),
                    "phase_code": int(node.phase_code),
                    "g": float(node.g_cost), "h": float(node.h_cost),
                    "f": float(node.f_cost),
                    "counter": int(popped_counter),
                    "remaining": float(node.remaining_energy),
                    "parent": (tuple(node.parent.index)
                               if node.parent is not None else None),
                })

            ix, iy, iz = node.index
            if ix == goal_x and iy == goal_y and iz == goal_z:
                self._record_energy_stats(energy_active, energy_pruned,
                                          terminal_reserve)
                if not bound_active:
                    return self._success(node, expanded, generated, max_open,
                                         started)
                # With an admissible h and a consistent pop order this is
                # already the optimum among surviving labels, and everything
                # pruned was proved no better than the incumbent. Recording the
                # improvement before returning keeps the audit honest about
                # whether the seed or the search produced the answer.
                if node.g_cost < best_cost - COST_TOL:
                    best_cost = node.g_cost
                    bound_improvements += 1
                self._bound_stats = {
                    "bound_active": True,
                    "initial_incumbent_cost": float(incumbent.cost),
                    "final_cost": float(best_cost),
                    "incumbent_improved": bool(bound_improvements),
                    "incumbent_improvements": int(bound_improvements),
                    "bound_pruned": int(bound_pruned),
                    "returned": "search",
                    "optimality_proved": True,
                }
                return self._success(node, expanded, generated, max_open,
                                     started)

            if expanded >= self.max_expansions:
                self._record_energy_stats(energy_active, energy_pruned,
                                          terminal_reserve)
                if bound_active:
                    # A feasible path IS in hand; what was not achieved is the
                    # optimality proof. Those are different facts and the
                    # Stage 12-D record shows how easily they get folded
                    # together, so they are recorded separately and this is
                    # still reported as a failure to solve exactly.
                    self._bound_stats = {
                        "bound_active": True,
                        "initial_incumbent_cost": float(incumbent.cost),
                        "final_cost": float(best_cost),
                        "incumbent_improved": bool(bound_improvements),
                        "incumbent_improvements": int(bound_improvements),
                        "bound_pruned": int(bound_pruned),
                        "returned": "none",
                        "optimality_proved": False,
                        "feasible_path_in_hand": True,
                    }
                return self._failure(
                    f"search budget exhausted after {expanded} expansions", started,
                    expanded, generated, max_open,
                )
            if not expanded % 256 and time.perf_counter() > deadline:
                return self._failure(
                    f"timeout after {self.timeout_s:g} s ({expanded} expansions)",
                    started, expanded, generated, max_open,
                )

            here = linear(ix, iy, iz)
            here_wx = wind_x[here]
            here_wy = wind_y[here]
            here_wz = wind_z[here]
            previous = node.direction_from_parent()
            pending_children: list[SearchNode] = []
            node_g = node.g_cost
            node_remaining = node.remaining_energy
            node_time = node.time_s

            for primitive in primitives:
                dx, dy, dz = primitive.delta
                jx, jy, jz = ix + dx, iy + dy, iz + dz
                if not is_flyable(jx, jy, jz):
                    pruned_static += 1
                    continue

                # (3) a diagonal step must not cut a building corner
                if no_corner_cutting and primitive.diagonal:
                    if dx and not is_free(ix + dx, iy, iz):
                        continue
                    if dy and not is_free(ix, iy + dy, iz):
                        continue
                    if dz and not is_free(ix, iy, iz + dz):
                        continue
                if check_climb and dz:
                    horizontal = math.hypot(dx, dy)
                    if horizontal > 0.0:
                        angle = math.degrees(math.atan2(abs(dz), horizontal))
                        if angle > max_climb_angle + 1e-9:
                            continue

                there = linear(jx, jy, jz)
                child_time = node_time + primitive.duration
                if time_indexed:
                    # Sample the whole temporal extent of the edge, not just its
                    # end: the UAV occupies the target voxel from the moment it
                    # sets off until it arrives, so an obstacle crossing during the
                    # step must still block it.
                    if not dynamic_free_at(there, node_time):
                        pruned_dynamic += 1
                        continue
                    if not dynamic_free_at(there, child_time):
                        pruned_dynamic += 1
                        continue
                elif dynamic_blocked is not None and dynamic_blocked[there]:
                    pruned_dynamic += 1
                    continue
                # mean wind over the step, from the two endpoint voxels
                wx = 0.5 * (here_wx + wind_x[there])
                wy = 0.5 * (here_wy + wind_y[there])
                wz = 0.5 * (here_wz + wind_z[there])
                rx = primitive.vx - wx
                ry = primitive.vy - wy
                rz = primitive.vz - wz
                airspeed = math.sqrt(rx * rx + ry * ry + rz * rz)
                energy = primitive.energy(airspeed)

                if unbounded:
                    child_remaining = float("inf")
                else:
                    child_remaining = node_remaining - energy
                    # (4) never plan below the reserve
                    if child_remaining < reserve_total - 1e-9:
                        pruned_energy += 1
                        continue
                    # (6) and always keep enough to get home from here
                    if enforce_return:
                        needed = return_energy((jx, jy, jz))
                        if child_remaining - needed < reserve_total - 1e-9:
                            pruned_return += 1
                            continue
                    # Proposition 3: even the cheapest legal continuation from
                    # this voxel cannot reach the goal and still clear the
                    # terminal reserve. Nothing about cost is claimed.
                    if energy_active:
                        if (child_remaining
                                < energy_lookup((jx, jy, jz)) + terminal_reserve
                                - ENERGY_TOL):
                            energy_pruned += 1
                            continue

                risk = risk_flat[there]
                cost = (
                    node_g
                    + primitive.base_cost
                    + w_energy * energy
                    + primitive.risk_coeff * risk
                )
                if previous is not None and primitive.turn_coeff:
                    cost += primitive.turn_coeff * turn_table[previous][primitive.delta]

                if energy_bins <= 1 or energy_capacity <= 0.0 or unbounded:
                    energy_bin = 0 if energy_bins <= 1 else energy_bins - 1
                else:
                    ratio = child_remaining / energy_capacity
                    ratio = 0.0 if ratio < 0.0 else (1.0 if ratio > 1.0 else ratio)
                    energy_bin = min(energy_bins - 1, int(ratio * energy_bins))
                child_key = (jx, jy, jz, energy_bin, 0 if mass_bins <= 1 else
                             min(mass_bins - 1,
                                 int(min(1.0, mass_offset / payload_capacity) * mass_bins)),
                             root.phase_code)
                if heading_keyed:
                    child_key = (*child_key, heading_of[primitive.delta])
                    if time_keyed:
                        child_key = (*child_key, int(child_time // time_bin))
                if not resource_dominance:
                    if child_key in closed:
                        continue
                    known = best_g.get(child_key)
                    if known is not None and known <= cost + 1e-12:
                        continue
                    best_g[child_key] = cost

                # Hoisted out of the constructor so the bound can be tested
                # before a node is built. Same expression, same order, so the
                # unbounded path computes bit-identically.
                child_h = (0.0 if provider is not None
                           else epsilon * heuristic((jx, jy, jz), goal_index, mass))
                if bound_active and cost + child_h >= bound_cut:
                    # Proposition 2: h admissible and J_inc achievable, so no
                    # completion through this child can beat the incumbent.
                    bound_pruned += 1
                    continue
                child = SearchNode(
                    index=(jx, jy, jz),
                    remaining_energy=child_remaining,
                    payload_weight=mass_offset,
                    mission_state=mission_state,
                    g_cost=cost,
                    h_cost=child_h,
                    parent=node,
                    time_s=child_time,
                    distance_m=node.distance_m + primitive.distance,
                    energy_wh=node.energy_wh + energy,
                    risk_accum=node.risk_accum + risk * primitive.distance,
                    energy_bins=energy_bins,
                    energy_capacity=energy_capacity,
                    mass_bins=mass_bins,
                    payload_capacity=payload_capacity,
                )
                # Admission happens HERE, before batching, in both policies.
                # `generated` therefore counts children that survive the
                # duplicate test either way -- and, more importantly, the set of
                # children handed to `h_batch` is identical, so the learned
                # provider sees the same batch composition. Deferring admission
                # until after `h_batch` changed that composition, and float32
                # batched GEMM is not associative: h shifted by ~1e-6, A*
                # tie-breaks differently, and the +inf equivalence audit failed
                # with a 2.16e-02 cost difference on a real scenario.
                counter += 1
                admitted = _admit(child)
                if trace is not None:
                    trace.append({
                        "event": "generate", "admitted": bool(admitted),
                        "index": (jx, jy, jz),
                        "legacy_key": tuple(child_key),
                        "structural_key": tuple(
                            structural_key_of(child, heading_keyed)),
                        "phase_code": int(child.phase_code),
                        "root_phase_code": int(root.phase_code),
                        "g": float(cost), "counter": int(counter),
                        "remaining": float(child_remaining),
                        "parent": tuple(node.index),
                    })
                if not admitted:
                    continue
                generated += 1
                if provider is None:
                    heapq.heappush(open_heap,
                                   (child.f_cost, child.h_cost, counter, child))
                else:
                    pending_children.append((child, counter))

            # One forward pass per EXPANSION, never across the frontier: the
            # successors of exactly one popped node are batched together, they
            # are all pushed before the next pop, and the next pop still takes
            # the global minimum f. Ordering semantics are therefore unchanged
            # by batching -- only h itself differs.
            if provider is not None and pending_children:
                values = provider.h_batch([
                    (c.index, heading_index(c.direction_from_parent()),
                     c.remaining_energy, c.time_s)
                    for c, _ in pending_children
                ])
                for (child, child_counter), value in zip(pending_children, values):
                    child.h_cost = epsilon * float(value)
                    heapq.heappush(open_heap,
                                   (child.f_cost, child.h_cost, child_counter, child))
                pending_children.clear()

        self._record_energy_stats(energy_active, energy_pruned, terminal_reserve)
        if bound_active:
            # OPEN is empty and every discarded label was proved no better than
            # the incumbent, so the incumbent is optimal (within COST_TOL). This
            # is the branch the Shanghai-west case needs: the answer was in hand
            # from the start and the search's job was to prove it.
            self._bound_stats = {
                "bound_active": True,
                "initial_incumbent_cost": float(incumbent.cost),
                "final_cost": float(incumbent.cost),
                "incumbent_improved": False,
                "incumbent_improvements": int(bound_improvements),
                "bound_pruned": int(bound_pruned),
                "returned": "incumbent",
                "optimality_proved": True,
            }
            return self._incumbent_success(incumbent, mass, mass_offset,
                                           mission_state, remaining0,
                                           expanded, generated, max_open,
                                           started, carrying)

        # Any energy pruning at all means the battery contributed to the failure; a
        # purely geometric dead end leaves both energy counters at zero. Comparing
        # the counts would be misleading, because `pruned_static` also counts every
        # map-border and altitude-band edge and is therefore always large.
        if pruned_energy or pruned_return:
            reason = (
                "no path within the battery budget: "
                f"{pruned_energy} edges fell below the reserve and {pruned_return} "
                "would have stranded the UAV on the return leg "
                f"({pruned_static} edges were blocked by geometry)"
            )
        elif pruned_dynamic:
            # Naming the mover matters: "blocked by geometry" sent a previous
            # investigation looking for a building that was never there.
            reason = (
                f"dynamic obstacles block every route ({pruned_dynamic} edges "
                f"blocked by a moving obstacle, {pruned_static} by geometry)"
            )
        else:
            reason = (
                f"no feasible path exists ({pruned_static} edges blocked by geometry)"
            )
        self._record_energy_stats(energy_active, energy_pruned, terminal_reserve)
        return self._failure(reason, started, expanded, generated, max_open)

    @staticmethod
    def _turn_table(
        primitives: Sequence[_Primitive],
    ) -> dict[tuple[int, int, int], dict[tuple[int, int, int], float]]:
        """Pre-computed heading-change fractions between every pair of steps."""
        deltas = [p.delta for p in primitives]
        return {
            a: {b: _turn_fraction(a, b) for b in deltas}
            for a in deltas
        }

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _blocked_reason(
        self, position: Sequence[float], label: str, t: float = 0.0
    ) -> str:
        """Say WHY an endpoint could not be placed: static geometry or a mover.

        The wording is load-bearing: `DeliveryManager` distinguishes a *transient*
        mover over the drop point (worth waiting out) from a permanent geometric
        dead end (not worth waiting out) by looking for `BLOCKED_BY_MOVER`.
        """
        checker = self.constraints
        index = self.map.clamp_index(self.map.world_to_index(position))

        # Ask the movers FIRST. Depots sit on the ground and delivery points hover
        # by facades, so the literal voxel is routinely "inside terrain" and is
        # normally rescued by snapping. Reporting that static fact whenever
        # snapping fails blames the buildings for a blockage the movers caused --
        # which is exactly how the original defect stayed hidden. If taking the
        # movers away would have found a snap target, the movers are the reason.
        obstacles = checker.obstacles
        if obstacles is not None and len(obstacles) > 0:
            saved = checker.dynamic_state()
            try:
                checker.disable_dynamic()
                rescued = checker.snap_to_flyable(index) is not None
            finally:
                checker.restore_dynamic_state(saved)
            if rescued:
                when = f" at t={t:.1f} s" if checker.time_indexed else ""
                return f"{label} voxel is {BLOCKED_BY_MOVER}{when}"

        if not checker.collision_free(index):
            return f"{label} voxel is inside a building or its safety envelope"
        if not checker.altitude_ok(index):
            return f"{label} voxel is outside the altitude band"
        return f"{label} voxel is not flyable and no flyable voxel is near enough"

    def _resolve(
        self, position: Sequence[float], snap: bool, t: float = 0.0
    ) -> Index | None:
        index = self.map.world_to_index(position)
        if self.constraints.is_valid_voxel(index, t):
            return self.map.clamp_index(index)
        if not snap:
            return None
        return self.constraints.snap_to_flyable(index, t=t)

    def _step_cost(self, node: SearchNode, neighbour: Index, step: Any,
                   mass: float) -> float:
        """g-increment: distance + energy + time + risk + turn, all in Wh-equivalent."""
        weights = self.weights
        scale = self.min_cost_per_metre(mass)
        cost = (
            weights.w_distance * step.distance_m
            + weights.w_energy * step.energy_wh
            + weights.w_time * step.duration_s
        )
        cost += weights.w_risk * step.risk * step.distance_m * scale
        if weights.w_turn > 0.0:
            previous = node.direction_from_parent()
            if previous is not None:
                current = (
                    neighbour[0] - node.index[0],
                    neighbour[1] - node.index[1],
                    neighbour[2] - node.index[2],
                )
                cost += (
                    weights.w_turn
                    * _turn_fraction(previous, current)
                    * step.distance_m
                    * scale
                )
        return cost

    def _success(self, node: SearchNode, expanded: int, generated: int,
                 max_open: int, started: float) -> PlanResult:
        indices = path_indices(node)
        chain = reconstruct_path(node)
        return PlanResult(
            success=True,
            planner=self.name,
            path=indices,
            waypoints=[[float(v) for v in self.map.index_to_world(i)] for i in indices],
            distance_m=node.distance_m,
            duration_s=node.time_s - chain[0].time_s,
            energy_wh=node.energy_wh,
            risk_accum=node.risk_accum,
            cost=node.g_cost,
            remaining_energy_wh=(
                None if node.remaining_energy == float("inf") else node.remaining_energy
            ),
            expanded_nodes=expanded,
            generated_nodes=generated,
            max_open_size=max_open,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _record_energy_stats(self, active: bool, pruned: int,
                             terminal_reserve: float) -> None:
        """Audit-only, same contract as `last_frontier`: never read back."""
        self._energy_bound_stats = {
            "energy_bound_active": bool(active),
            "energy_pruned": int(pruned),
            "required_terminal_reserve_wh": float(terminal_reserve),
        }

    def _incumbent_success(self, incumbent, mass: float, mass_offset: float,
                           mission_state: MissionState, remaining0: float,
                           expanded: int, generated: int, max_open: int,
                           started: float, carrying: bool) -> PlanResult:
        """Return the incumbent path through the SAME result builder as a search hit.

        The node chain is rebuilt with the planner's own `TransitionModel`, so
        every reported quantity -- cost, energy, distance, duration, risk -- is
        charged by the code the search charges with. There is deliberately no
        second scoring path here: a result that agreed with the search on cost
        but not on energy would be worse than no result at all.
        """
        transition = self.transition_model(mass, carrying)
        primitives = transition.primitives
        voxels = [tuple(int(v) for v in node) for node in incumbent.path]

        node = SearchNode(
            index=voxels[0], remaining_energy=remaining0,
            payload_weight=mass_offset, mission_state=mission_state,
            g_cost=0.0, h_cost=0.0, parent=None, time_s=0.0,
            distance_m=0.0, energy_wh=0.0, risk_accum=0.0)
        previous: tuple[int, int, int] | None = None
        for here, there in zip(voxels, voxels[1:]):
            delta = (there[0] - here[0], there[1] - here[1], there[2] - here[2])
            primitive = primitives[delta]
            energy = transition.step_energy(here, there)
            node = SearchNode(
                index=there,
                remaining_energy=(node.remaining_energy - energy
                                  if remaining0 != float("inf")
                                  else float("inf")),
                payload_weight=mass_offset, mission_state=mission_state,
                g_cost=node.g_cost + transition.step_cost(here, there, previous),
                h_cost=0.0, parent=node,
                time_s=node.time_s + primitive.duration,
                distance_m=node.distance_m + primitive.distance,
                energy_wh=node.energy_wh + energy,
                risk_accum=(node.risk_accum
                            + self.constraints.risk_fast[
                                self.constraints.linear(*there)]
                            * primitive.distance))
            previous = delta
        return self._success(node, expanded, generated, max_open, started)

    def _failure(self, reason: str, started: float, expanded: int = 0,
                 generated: int = 0, max_open: int = 0) -> PlanResult:
        return PlanResult(
            success=False,
            planner=self.name,
            expanded_nodes=expanded,
            generated_nodes=generated,
            max_open_size=max_open,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            failure_reason=reason,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(h={self.heuristic_name}, eps={self.epsilon:g}, "
            f"{self.connectivity}-connected)"
        )


def _turn_fraction(previous: tuple[int, int, int], current: tuple[int, int, int]) -> float:
    """Heading change between two unit steps, normalised to [0, 1]."""
    a = np.asarray(previous, dtype=np.float64)
    b = np.asarray(current, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    cosine = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.acos(cosine) / math.pi


class Dijkstra3D(AStar3D):
    """A* with h = 0: the optimality reference for the Stage-12 gap column."""

    name = "dijkstra3d"
    default_heuristic = "zero"

    def __init__(self, *args: Any, heuristic: str | None = None, **kwargs: Any) -> None:
        # h is zero by definition; a config-supplied heuristic must not leak in.
        super().__init__(*args, heuristic="zero", **kwargs)


class WeightedAStar3D(AStar3D):
    """f = g + epsilon * h: faster, bounded-suboptimal by the factor epsilon."""

    name = "weighted_astar3d"

    def __init__(self, *args: Any, epsilon: float | None = None, **kwargs: Any) -> None:
        super().__init__(*args, epsilon=2.0 if epsilon is None else epsilon, **kwargs)


_PLANNERS: dict[str, type[AStar3D]] = {
    "dijkstra": Dijkstra3D,
    "astar": AStar3D,
    "astar3d": AStar3D,
    "weighted_astar": WeightedAStar3D,
}


def build_planner(
    cfg: Mapping[str, Any],
    voxel_map: Any,
    energy_model: EnergyModel | None = None,
    constraints: ConstraintChecker | None = None,
    obstacles: Any = None,
    variant: str = "astar",
) -> AStar3D:
    """Factory for the Stage-4 baselines. `bp_lha` arrives in Stage 10."""
    if variant == "bp_lha":
        raise NotImplementedError(
            "Stage 10 is not implemented yet.\n"
            "  will live in : planner/learned_astar.py\n"
            "  will do      : f(n) = g(n) + h_theta(n) with the Stage-9 network\n"
            "Use --planner astar | weighted_astar | dijkstra for the baselines."
        )
    if variant not in _PLANNERS:
        raise ValueError(
            f"unknown planner {variant!r}, expected one of "
            f"{sorted(_PLANNERS)} (or bp_lha from Stage 10)"
        )
    overrides: dict[str, Any] = {}
    if variant == "weighted_astar":
        epsilon = float(
            cfg.get("planner", {}).get("weighted_astar", {}).get("epsilon", 2.0)
        )
        overrides["epsilon"] = epsilon
    return _PLANNERS[variant].from_config(
        cfg, voxel_map, energy_model, constraints, obstacles, **overrides
    )
