"""
planner/energy_bound.py
-----------------------
Stage 13-B: `energy_feasibility_pruning`.

A reverse minimum-energy potential over voxels, and the feasibility prune it
licenses. This is a FEASIBILITY proof, not an objective-quality prune: it
removes only labels that provably cannot reach the goal at all, whatever they
cost.

Full audit and proof: `docs/STAGE13B_ENERGY_FEASIBILITY_BOUND_AUDIT.md`.


PROPOSITION 3 (resource-feasibility pruning)
============================================
For a label `s` at voxel `v` with `remaining(s)` Wh, under dynamic mode in
`{ignore, swept_mask}` at fixed query mass:

  (Q1) every edge has `step_energy >= 0`  -- measured, min 0.2026 Wh;
  (Q2) `E_rev(v)` is the minimum of `sum step_energy` over paths `v -> goal` in
       the graph of FORWARD-LEGAL transitions under the installed dynamic view;
  (Q3) a solution through `s` is a legal continuation all of whose prefixes
       satisfy (4) and (6).

Then if

    remaining(s) < E_rev(v) + required_terminal_reserve - ENERGY_TOL

no legal continuation from `s` reaches the goal feasibly, so discarding `s`
cannot change the set of feasible solutions, hence cannot change the optimum.

Proof. Any legal continuation `P` from `s` is a path in (Q2)'s graph, so it
consumes `E_P >= E_rev(v)`. At the goal, (4) and (6) together give
`remaining(goal) >= required_terminal_reserve`. Since
`remaining(goal) = remaining(s) - E_P`,
`remaining(s) >= required_terminal_reserve + E_rev(v)`. Contrapositive. []


Why the bound is EXACT for its sub-problem
------------------------------------------
`step_energy(a, b)` takes only `(a, b)`: energy carries no turn term, no time
and no dependence on remaining energy. So minimum energy-to-go is a function of
the VOXEL alone at fixed mass -- a per-voxel table is not an approximation of a
per-(voxel, heading) quantity, it is that quantity.

The only relaxation is dropping the intermediate (4)/(6) constraints, which can
only demand MORE energy. Omitting them makes the requirement smaller and keeps
the prune condition necessary.


The two traps this code exists to avoid
---------------------------------------
1. **Backward edges are not forward edges reversed.** With
   `forbid_corner_cutting`, `u -> v` legal does not imply `v -> u` legal. The
   predecessor enumeration therefore tests the legality of the FORWARD edge
   `u -> v`, evaluating the corner probes at `u`. Stage 10-B2.1 is the
   precedent: an adjacency audit that skipped this reported 60 usable edges
   where the search saw 36.

2. **The goal must be the RESOLVED goal, under the installed dynamic view.**
   Stage 11-C1R: building an anchor for the raw world target, whose voxel is
   below `min_agl`, settled 1 state and returned `inf` everywhere, silently
   degrading every return leg to uniform-cost search.


What this is NOT
----------------
Not an objective bound. It says nothing about cost and cannot replace the
admissible heuristic. It is deliberately not combined with Stage 13-A's
incumbent branch-and-bound in the primary diagnostic, so that each mechanism's
contribution is attributable.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from planner.resource_labels import (ENERGY_TOL, RESOURCE_SAFE_DYNAMIC_MODES,
                                     assert_resource_scope)

__all__ = ["ENERGY_TOL", "ReverseEnergyTable", "build_reverse_energy",
           "required_terminal_reserve"]


@dataclass
class ReverseEnergyTable:
    """Minimum energy-to-go per voxel, for one (goal, mass, dynamic view)."""

    goal: tuple[int, int, int]
    mass: float
    dynamic_mode: str
    build_seconds: float
    settled: dict[tuple[int, int, int], float] = field(default_factory=dict)

    def lookup(self, voxel: Sequence[int]) -> float:
        """`inf` for a voxel from which the goal is unreachable.

        `inf` is the correct answer, not a failure: no continuation exists, so
        the prune condition is satisfied for any finite battery. A large
        constant would be a silent approximation -- the Stage 8 rule about
        unreachable states applies here too.
        """
        return self.settled.get(tuple(int(v) for v in voxel), math.inf)

    def __len__(self) -> int:
        return len(self.settled)

    def as_dict(self) -> dict[str, Any]:
        finite = [v for v in self.settled.values() if math.isfinite(v)]
        return {
            "goal": list(self.goal), "mass": float(self.mass),
            "dynamic_mode": self.dynamic_mode,
            "build_seconds": float(self.build_seconds),
            "entries": len(self.settled),
            "min_wh": (min(finite) if finite else None),
            "max_wh": (max(finite) if finite else None),
        }


def required_terminal_reserve(checker: Any, goal: Sequence[int], *,
                              reserve_energy_wh: float,
                              home_index: Sequence[int] | None,
                              return_mass: float) -> float:
    """What constraint (4) and (6) demand AT THE GOAL.

    This is where the leg ends, so this is the only place the return term can be
    taken without reasoning about an unknown continuation. `return_energy_estimate`
    bounds energy to HOME, a different endpoint from the goal -- it is used here
    as constraint (6)'s own quantity at the goal node, never as a goal-energy
    bound.

    Intermediate (6) constraints are deliberately NOT folded in: they can only
    demand more, so omitting them keeps the prune condition necessary. They are
    also not monotone along a path (Stage 12-B measured the minimum at a
    turnaround while the final node still held positive slack).
    """
    reserve_total = (float(reserve_energy_wh)
                     + float(checker.config.extra_reserve_wh))
    if not (checker.config.enforce_return and home_index is not None):
        return reserve_total
    goal_index = tuple(int(v) for v in goal)
    home = tuple(int(v) for v in home_index)
    return reserve_total + float(
        checker.return_energy_estimate(goal_index, home, float(return_mass)))


def build_reverse_energy(search: Any, transition: Any,
                         goal: Sequence[int], *, mass: float,
                         dynamic_mode: str | None = None,
                         t0: float = 0.0,
                         budget: int | None = None) -> ReverseEnergyTable:
    """Backward Dijkstra on `step_energy` from the RESOLVED goal.

    The caller must pass the goal the SEARCH will use. This function installs
    the dynamic view itself so the table and the search share one graph, and
    refuses any mode outside the proved scope rather than falling back.
    """
    mode = search.prepare_dynamic(t0, dynamic_mode)
    assert_resource_scope(mode)

    checker = search.constraints
    primitives = transition.primitives
    step_energy = transition.step_energy
    is_flyable = checker.is_flyable_fast
    is_free = checker.is_free_fast
    no_corner = checker.config.forbid_corner_cutting
    check_climb = checker.config.enforce_climb_angle
    max_climb = checker.config.max_climb_angle_deg
    # `is_flyable_fast` is GEOMETRY ONLY. `plan()` tests the swept mask
    # separately, on the edge's TARGET voxel -- so the reverse build must too,
    # or its graph is larger than the search's. A larger graph would still be
    # admissible (a smaller minimum is a weaker prune) but needlessly loose.
    dynamic_blocked = checker.dynamic_bytes
    linear = checker.linear

    goal_index = tuple(int(v) for v in goal)
    started = time.perf_counter()
    best: dict[tuple[int, int, int], float] = {goal_index: 0.0}
    settled: dict[tuple[int, int, int], float] = {}
    heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, goal_index)]

    while heap and (budget is None or len(settled) < budget):
        value, voxel = heapq.heappop(heap)
        if voxel in settled:
            continue
        settled[voxel] = value
        vx, vy, vz = voxel
        if dynamic_blocked is not None and dynamic_blocked[linear(vx, vy, vz)]:
            # No forward edge may enter a masked voxel, so it has no
            # predecessors. Its own distance stays recorded -- it is reachable
            # as a SOURCE, which is how the start voxel behaves in `plan()`.
            continue
        for delta in primitives:
            dx, dy, dz = delta
            # Which `u` reaches `v` by this delta. The legality tested below is
            # that of the FORWARD edge u -> v, because corner cutting makes the
            # relation asymmetric.
            ux, uy, uz = vx - dx, vy - dy, vz - dz
            if not is_flyable(ux, uy, uz):
                continue
            if no_corner and primitives[delta].diagonal:
                if dx and not is_free(ux + dx, uy, uz):
                    continue
                if dy and not is_free(ux, uy + dy, uz):
                    continue
                if dz and not is_free(ux, uy, uz + dz):
                    continue
            if check_climb and dz:
                horizontal = math.hypot(dx, dy)
                if horizontal > 0.0:
                    angle = math.degrees(math.atan2(abs(dz), horizontal))
                    if angle > max_climb + 1e-9:
                        continue
            key = (ux, uy, uz)
            if key in settled:
                continue
            candidate = value + step_energy(key, voxel)
            known = best.get(key)
            if known is not None and known <= candidate + 1e-15:
                continue
            best[key] = candidate
            heapq.heappush(heap, (candidate, key))

    return ReverseEnergyTable(
        goal=goal_index, mass=float(mass), dynamic_mode=mode,
        build_seconds=time.perf_counter() - started, settled=settled)
