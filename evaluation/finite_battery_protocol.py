"""
evaluation/finite_battery_protocol.py
-------------------------------------
The frozen finite-battery evaluation protocol for Stage 10-B2.

Stage      : 10-B2 correctness closure (sections 1-4).
Status     : FROZEN before `stage10b_search_validation` was ever read.

Why this exists
---------------
Stage 10-A and Stage 10-B1 ran every formal search with `start_energy_wh=None`.
That is unbounded energy: every resource label carried `E = inf`, the Pareto
frontier degenerated to `best_g`, and the battery never bound. Those results are
valid *unbounded-energy static-search* evidence and nothing more. Stage 10-B2 is
the first formal FINITE-battery evaluation, so it needs a start-energy rule that
was fixed before anybody looked at a candidate's score.

What was reused, and what was not
---------------------------------
An authoritative rule already existed. `transformer/heuristic_data_generator.py`
(Stage 8) sets a scenario's battery as::

    lower_bound = checker.return_energy_estimate(index, goal, mass)
    remaining   = reserve_wh + lower_bound * factor        # factor ~ U(0.7, 3.0)
    remaining   = min(remaining, battery_capacity_wh)
    battery_blocks = (remaining - reserve_wh) < lower_bound - 1e-9

That is exactly the `reserve + kappa * E_min` form, it is deterministic given the
seed, it varies with scenario geometry, it includes the reserve explicitly, and
it refuses to pretend a scenario is feasible when kappa puts it below an
admissible bound. All of that is reused verbatim in spirit.

One component is NOT reused. `return_energy_estimate` is a straight-line,
wind-free, *admissible* bound -- deliberately loose. `kappa = 1.0` against it
proves nothing about feasibility: it only proves INfeasibility when `kappa < 1`.
For a formal evaluation that distinction matters, because a scenario nobody can
solve would otherwise be scored as a search failure. So `E_min` here is the true
minimum-energy path cost from an energy-only Dijkstra over the real edge set.
With that, `kappa >= 1.0` guarantees at least one battery-feasible path exists:
the minimum-energy path itself.

`E_min` is method-independent by construction. It minimises ENERGY, not the
planning objective `g`; it uses no learned heuristic, no FOCAL, no candidate
result, and no operational expansion cap.

Stress strata
-------------
`stage8.energy_tight_ratio: 1.15` already existed in `configs/default.yaml`,
commented "battery margin over the admissible energy bound", and is the
project's pre-existing boundary for calling a battery *tight*. It is reused
unchanged as the tight stratum. The moderate and loose values sit inside Stage
8's historical `U(0.7, 3.0)` sampling range, so no new territory is invented.

Assignment of a scenario to a stratum is by seed, never by how a candidate
performed on it.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = [
    "STRESS_STRATA",
    "PROTOCOL_VERSION",
    "BatteryBudget",
    "assign_stratum",
    "minimum_energy_to_goal",
    "battery_budget",
]

#: Frozen before `stage10b_search_validation` was read. Bump the version rather
#: than editing a value: changing kappa silently would make old and new runs
#: incomparable while looking identical in the logs.
PROTOCOL_VERSION = "stage10b2.finite_battery.v1"

#: kappa per stress stratum. `tight` is `stage8.energy_tight_ratio`, unchanged.
#: All three are >= 1.0, so a battery-feasible path always exists and a failure
#: is always a search failure, never a scenario that was impossible.
STRESS_STRATA: tuple[tuple[str, float], ...] = (
    ("tight", 1.15),
    ("moderate", 1.50),
    ("loose", 2.50),
)


@dataclass(frozen=True)
class BatteryBudget:
    """One scenario's frozen battery, plus the evidence behind it."""

    stratum: str
    kappa: float
    energy_min_wh: float
    reserve_wh: float
    start_energy_wh: float
    capacity_wh: float
    capacity_limited: bool
    hardware_infeasible: bool
    protocol_version: str = PROTOCOL_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "stratum": self.stratum,
            "kappa": self.kappa,
            "energy_min_wh": self.energy_min_wh,
            "reserve_wh": self.reserve_wh,
            "start_energy_wh": self.start_energy_wh,
            "capacity_wh": self.capacity_wh,
            "capacity_limited": self.capacity_limited,
            "hardware_infeasible": self.hardware_infeasible,
        }


def assign_stratum(seed: int) -> tuple[str, float]:
    """Deterministic seed -> stratum. Never depends on candidate performance."""
    name, kappa = STRESS_STRATA[int(seed) % len(STRESS_STRATA)]
    return name, kappa


def minimum_energy_to_goal(planner, start_index, goal_index, mass: float,
                           max_settled: int | None = None) -> float | None:
    """Exact minimum edge-energy from start to goal, Wh.

    A plain Dijkstra whose edge weight is the authoritative per-edge energy at
    airspeed -- the same `_Primitive.energy` the search uses -- over the real
    edge set with `forbid_corner_cutting` applied. Energy does not depend on
    incoming heading (only `w_turn` does, and that prices cost, not energy), so
    voxels are a sufficient state here.

    Returns None when the goal is unreachable by geometry alone.
    """
    checker = planner.constraints
    model = planner.transition_model(mass, True)
    primitives = model.primitives
    wind_x, wind_y = checker.wind_x_fast, checker.wind_y_fast
    wind_z = checker.wind_z_fast
    linear = checker.linear
    corner = checker.config.forbid_corner_cutting

    best: dict[tuple[int, int, int], float] = {tuple(start_index): 0.0}
    heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, tuple(start_index))]
    goal = tuple(goal_index)
    settled = 0
    while heap:
        energy, here = heapq.heappop(heap)
        if energy > best.get(here, math.inf) + 1e-15:
            continue
        if here == goal:
            return energy
        settled += 1
        if max_settled is not None and settled > max_settled:
            return None
        hx, hy, hz = here
        here_flat = linear(hx, hy, hz)
        here_wx, here_wy = wind_x[here_flat], wind_y[here_flat]
        here_wz = wind_z[here_flat]
        for delta, primitive in primitives.items():
            jx, jy, jz = hx + delta[0], hy + delta[1], hz + delta[2]
            if not checker.is_flyable_fast(jx, jy, jz):
                continue
            if corner and primitive.diagonal:
                if delta[0] and not checker.is_free_fast(hx + delta[0], hy, hz):
                    continue
                if delta[1] and not checker.is_free_fast(hx, hy + delta[1], hz):
                    continue
                if delta[2] and not checker.is_free_fast(hx, hy, hz + delta[2]):
                    continue
            there = linear(jx, jy, jz)
            wx = 0.5 * (here_wx + wind_x[there])
            wy = 0.5 * (here_wy + wind_y[there])
            wz = 0.5 * (here_wz + wind_z[there])
            rx, ry, rz = primitive.vx - wx, primitive.vy - wy, primitive.vz - wz
            step = primitive.energy(math.sqrt(rx * rx + ry * ry + rz * rz))
            candidate = energy + step
            child = (jx, jy, jz)
            if candidate < best.get(child, math.inf) - 1e-15:
                best[child] = candidate
                heapq.heappush(heap, (candidate, child))
    return None


def battery_budget(planner, start_index, goal_index, mass: float, seed: int,
                   reserve_wh: float, capacity_wh: float,
                   max_settled: int | None = None) -> BatteryBudget | None:
    """The frozen start energy for one scenario.

    `hardware_infeasible` is set, never hidden, when the stratum asks for more
    than the airframe can carry. Silently clipping to capacity and then treating
    the scenario as solvable is how an evaluation starts scoring the battery
    instead of the planner.
    """
    energy_min = minimum_energy_to_goal(planner, start_index, goal_index, mass,
                                        max_settled=max_settled)
    if energy_min is None:
        return None
    stratum, kappa = assign_stratum(seed)
    wanted = reserve_wh + kappa * energy_min
    capacity_limited = wanted > capacity_wh
    start_energy = min(wanted, capacity_wh)
    # Below this the minimum-energy path itself cannot be flown, so no method
    # can succeed and the scenario is not a search test.
    hardware_infeasible = (start_energy - reserve_wh) < energy_min - 1e-9
    return BatteryBudget(
        stratum=stratum, kappa=kappa, energy_min_wh=float(energy_min),
        reserve_wh=float(reserve_wh), start_energy_wh=float(start_energy),
        capacity_wh=float(capacity_wh), capacity_limited=bool(capacity_limited),
        hardware_infeasible=bool(hardware_infeasible))
