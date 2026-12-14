"""
evaluation/path_validity.py
---------------------------
Authoritative end-to-end path validation for executed legs.

Why a naive replay is wrong
---------------------------
`PathPlanner.plan_leg` returns

    waypoints = [origin_world, *search.waypoints, target_world]

where `search.waypoints` are the voxel centres of the A* path and the two outer
points are the RAW mission endpoints. A depot sits on the ground, below
`min_agl`, so its raw point is deliberately not a flyable voxel. Sweeping
`is_flyable_fast` over every waypoint therefore reports a violation on a path the
simulator considers perfectly legal -- which is why Stage 11-C1/C1R never claimed
a measured validity figure.

The fix is not to exempt "waypoints that look terminal". It is to derive the
validation semantics from what the execution model actually permits.

What the execution model permits
--------------------------------
`plan_leg` composes exactly three pieces:

1. a take-off stub from `origin` to `search.waypoints[0]`,
2. the searched cruise path,
3. a landing stub from `search.waypoints[-1]` to `target`.

The stubs are priced by `_vertical_leg` and are not searched: they are the
authorised transition between a mission endpoint and the voxel the SEARCH
resolved for it. So the exception is narrow and checkable:

    a terminal transition is authorised iff the interior endpoint it attaches to
    is exactly `AStar3D._resolve(endpoint, snap=True, t=t0)`

Nothing else is exempt. An interior waypoint below `min_agl` is a violation, and
a terminal stub that lands on any voxel other than the resolved one is a
violation -- that is the same defect class as Stage 11-C1's anchor bug, where a
raw endpoint and a resolved endpoint were silently different voxels.

Note that the stub is NOT necessarily vertical despite `_vertical_leg`'s name:
`_resolve` may snap in x and y as well (a depot at (40,40,0) resolved to
(35,36,5) in Stage 11-C1). The rule is stated in terms of the resolved voxel, not
in terms of a vertical column, because that is what the code does.

Single source of truth
----------------------
Every predicate here comes from the scenario's own `ConstraintChecker` and
`AStar3D` -- `is_valid_voxel`, `is_valid_transition`, `collision_free`,
`altitude_ok`, `in_bounds`, `_resolve`, `prepare_dynamic`. No geometry rule is
re-implemented. `is_valid_transition` already covers corner-cutting and the climb
angle, so this module never reasons about diagonals itself; the one rule it adds
is 26-neighbour ADJACENCY, which the checker does not encode because the search
generates its own neighbours.

There is no separate no-fly-zone layer in this project. Restricted airspace is
expressed through the `flyable` mask -- inflated static occupancy plus the
`[min_agl, max_altitude]` band -- so a restricted region is exactly a region the
mask excludes, and `is_valid_voxel` is the check for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

__all__ = ["Violation", "LegValidation", "validate_leg_path", "RESERVE_TOL_WH"]

#: Reserve comparisons are in Wh and accumulate over a leg's edges; this is the
#: same order of tolerance the finite-battery protocol uses for energy.
RESERVE_TOL_WH = 1e-9


@dataclass(frozen=True)
class Violation:
    """One specific reason a path is not legal, with enough detail to act on."""

    kind: str
    at: int
    detail: str

    def __str__(self) -> str:                       # pragma: no cover - display
        return f"[{self.kind}] at waypoint {self.at}: {self.detail}"


@dataclass
class LegValidation:
    """The verdict for one executed leg."""

    valid: bool
    violations: list[Violation] = field(default_factory=list)
    interior_voxels: int = 0
    takeoff_authorised: bool = False
    landing_authorised: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "interior_voxels": int(self.interior_voxels),
            "takeoff_authorised": bool(self.takeoff_authorised),
            "landing_authorised": bool(self.landing_authorised),
            "violations": [{"kind": v.kind, "at": v.at, "detail": v.detail}
                           for v in self.violations],
        }


def _voxel_reason(checker: Any, index: tuple[int, int, int], t: float) -> str:
    """Name the specific family that rejected a voxel, using its own predicates."""
    if not checker.in_bounds(index):
        return "outside the map"
    if not checker.collision_free(index):
        return "static collision or inside the safety envelope"
    if not checker.altitude_ok(index):
        return "outside the [min_agl, max_altitude] band"
    return "blocked by a dynamic obstacle under the active dynamic view"


def validate_leg_path(
    waypoints: Sequence[Sequence[float]],
    planner: Any,
    origin: Sequence[float],
    target: Sequence[float],
    *,
    t0: float = 0.0,
    dynamic_mode: str | None = None,
    start_energy_wh: float | None = None,
    reserve_energy_wh: float = 0.0,
    energy_used_wh: float | None = None,
) -> LegValidation:
    """Replay one executed leg through the scenario's own constraint model.

    `waypoints` is `LegPlan.waypoints` verbatim: raw origin, cruise voxels, raw
    target. `planner` is the `PathPlanner` that produced it, so the checker, the
    map and the resolution rule are the same objects the leg was planned against.
    """
    search = planner.search
    checker = search.constraints
    voxel_map = planner.map
    result = LegValidation(valid=True)

    def fail(kind: str, at: int, detail: str) -> None:
        result.valid = False
        result.violations.append(Violation(kind, at, detail))

    if waypoints is None or len(waypoints) < 3:
        fail("malformed_path", 0,
             f"expected [origin, *cruise, target], got {0 if waypoints is None else len(waypoints)} waypoints")
        return result

    # The dynamic view must be installed before ANY resolution, exactly as
    # `plan()` does it -- resolving under a stale view is how Stage 11-C1R's
    # second run built anchors for the wrong goal.
    search.prepare_dynamic(t0, dynamic_mode)

    interior = [tuple(int(v) for v in
                      voxel_map.world_to_index(np.asarray(p, dtype=np.float64)))
                for p in waypoints[1:-1]]
    result.interior_voxels = len(interior)
    if not interior:
        fail("malformed_path", 0, "no cruise waypoints between the endpoints")
        return result

    # ---- B. authorised terminal transitions ---------------------------- #
    # Authorised iff the cruise endpoint IS the voxel the search resolved for
    # the mission endpoint. This is the only exception in this module.
    for label, point, voxel, at in (
            ("takeoff", origin, interior[0], 0),
            ("landing", target, interior[-1], len(waypoints) - 1)):
        resolved = search._resolve(point, snap=True, t=t0)
        expected = (tuple(int(v) for v in resolved)
                    if resolved is not None else None)
        if expected is None:
            fail("unresolvable_terminal", at,
                 f"{label}: no flyable voxel hosts this endpoint, so no "
                 "authorised terminal transition exists")
        elif expected != voxel:
            fail("terminal_mismatch", at,
                 f"{label}: cruise endpoint {voxel} is not the resolved voxel "
                 f"{expected} for this mission endpoint -- the stub is not an "
                 "authorised transition")
        elif label == "takeoff":
            result.takeoff_authorised = True
        else:
            result.landing_authorised = True

    # ---- A. normal airborne transitions -------------------------------- #
    # Interior waypoints get the ordinary rules with no exception whatsoever,
    # which is what stops the terminal allowance from legalising a low-altitude
    # shortcut in the middle of a leg.
    for position, voxel in enumerate(interior, start=1):
        if not checker.is_valid_voxel(voxel, t0):
            fail("invalid_voxel", position,
                 f"{voxel}: {_voxel_reason(checker, voxel, t0)}")

    for position, (here, there) in enumerate(zip(interior, interior[1:]), start=1):
        delta = tuple(there[i] - here[i] for i in range(3))
        span = max(abs(d) for d in delta)
        if span == 0:
            fail("non_adjacent", position, f"repeated voxel {here}")
            continue
        if span != 1:
            fail("non_adjacent", position,
                 f"{here} -> {there} is not a 26-neighbour step")
            continue
        if not checker.is_valid_transition(here, there, t0):
            # is_valid_voxel already ran above, so a failure here is the
            # transition itself: corner cutting or the climb-angle limit.
            reason = ("corner cutting between occupied voxels"
                      if checker.is_valid_voxel(there, t0)
                      else _voxel_reason(checker, there, t0))
            fail("blocked_transition", position, f"{here} -> {there}: {reason}")

    # ---- battery / reserve semantics ----------------------------------- #
    if start_energy_wh is not None and energy_used_wh is not None:
        remaining = float(start_energy_wh) - float(energy_used_wh)
        if remaining < float(reserve_energy_wh) - RESERVE_TOL_WH:
            fail("reserve_violation", len(waypoints) - 1,
                 f"{remaining:.6f} Wh left against a {float(reserve_energy_wh):.6f} "
                 "Wh reserve")

    return result
