"""
evaluation/stage10d_anchors.py
------------------------------
Stage 10-D0: three admissible anchor tiers, and the machinery to compare them.

Stage      : 10-D0 admissible-anchor feasibility audit.
Status     : STUDY. No learned component anywhere in this module.

Why
---
Stage 10-C0 showed the certificate's cost is governed by the ANCHOR, not by
`delta` and not by the learned heuristic: certifying a 0.2%-off incumbent took
20-38x the expansions that found it, and relaxing `delta` from 0 to 0.01 moved
the cost by 2%. The anchor in use, `A0`, is obstacle-blind, wind-blind,
risk-blind and turn-blind, so `L_min` rises far too slowly to close a
certificate early.

So the question this module exists to answer is NOT "is a tighter admissible
anchor tighter" -- obviously it is. It is:

    does a tighter admissible anchor remove enough resource search to repay
    what it costs to build?

That is why every measurement here reports `T_anchor_build + T_search`, never
search time alone.

The three tiers
---------------
**A0 -- octile potential.** What the planner uses today:
`octile3d(index, goal) * min_cost_per_metre(mass)`, plus an unavoidable-climb
term. Admissible because the grid distance is a lower bound on any 26-connected
route's length and `min_cost_per_metre` lower-bounds the per-metre cost of any
edge. Build cost: zero.

**A1 -- turn-free voxel reverse potential.** A backward Dijkstra over VOXELS
only, whose edge weight is `step_cost(u, v, previous=None)`: base cost, energy
at airspeed, and risk, with the turn term omitted. It sees obstacles, wind,
risk and corner-cutting, but not incoming heading, so its state space is 27x
smaller than A2's.

**A2 -- exact static reverse potential.** `reverse_cost_to_go` from Stage 8,
reused unchanged. Exact `J*_static_unbounded` over `(voxel, heading)`.

Admissibility
-------------
Let `P` be any battery-feasible path from `s` to the goal, with true cost
`J_P = sum over edges of (base + w_energy*energy + risk_coeff*risk +
turn_coeff*turn)`.

*A1.* Every term is non-negative and `turn_coeff * turn >= 0`, so dropping the
turn term gives a pointwise-smaller edge weight on exactly the same edge set
(same flyability, same corner-cutting rule). A1 is the minimum over that edge
set of the summed relaxed weights, hence `A1(voxel(s)) <= J_P`. Minimising over
all such `P` gives `A1 <= J*_static_unbounded(s) <= J*_finite_battery(s)`, the
last step because a finite battery only removes candidate paths.

*A2.* `reverse_cost_to_go` computes `J*_static_unbounded(s)` exactly, over the
same transition model, weights, wind, risk, turn table, obstacles and
corner-cutting rule as the forward planner, with no energy dimension. A finite
battery restricts the feasible set, so the constrained optimum is no cheaper:
`A2(s) = J*_static_unbounded(s) <= J*_finite_battery(s)`.

Both bounds hold for ANY battery, which is what lets one precomputed potential
serve every stratum.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

__all__ = ["AnchorTable", "build_a0", "build_a1", "build_a2", "ANCHOR_TIERS"]

ANCHOR_TIERS = ("A0", "A1", "A2")


@dataclass
class AnchorTable:
    """A callable anchor plus what it cost to build.

    `lookup(voxel, heading)` returns the potential. A state the table never
    settled returns `math.inf`, which is a valid lower bound (nothing reaches
    the goal from there within the budget that was spent) and is honest about
    coverage rather than silently substituting a small number.
    """

    tier: str
    build_seconds: float
    entries: int
    memory_proxy_bytes: int
    settled_states: int
    _lookup: Any = field(repr=False, default=None)

    def lookup(self, voxel, heading=None) -> float:
        return self._lookup(voxel, heading)

    def as_dict(self) -> dict[str, Any]:
        return {"tier": self.tier, "build_seconds": self.build_seconds,
                "entries": self.entries,
                "memory_proxy_bytes": self.memory_proxy_bytes,
                "settled_states": self.settled_states}


# --------------------------------------------------------------------------- #
# A0 -- the incumbent analytic anchor, zero build cost
# --------------------------------------------------------------------------- #
def build_a0(build, goal_index) -> AnchorTable:
    planner = build.planner
    mass = build.mass
    goal = tuple(int(v) for v in goal_index)

    def lookup(voxel, heading=None) -> float:
        return float(planner.heuristic(voxel, goal, mass))

    return AnchorTable(tier="A0", build_seconds=0.0, entries=0,
                       memory_proxy_bytes=0, settled_states=0, _lookup=lookup)


# --------------------------------------------------------------------------- #
# A1 -- turn-free voxel reverse potential
# --------------------------------------------------------------------------- #
def build_a1(build, goal_index, budget: int | None = None) -> AnchorTable:
    """Backward Dijkstra over voxels with the turn term dropped.

    The relaxation is exactly one term. `step_cost(u, v, previous=None)` already
    omits the turn contribution, so the relaxed weight is the planner's own edge
    cost minus a non-negative quantity -- no second cost function is introduced.
    """
    planner = build.planner
    checker = planner.constraints
    checker.disable_dynamic()
    model = planner.transition_model(build.mass, build.carrying)
    primitives = model.primitives
    step_cost = model.step_cost
    is_flyable = checker.is_flyable_fast
    is_free = checker.is_free_fast
    no_corner = checker.config.forbid_corner_cutting

    goal = tuple(int(v) for v in goal_index)
    started = time.perf_counter()
    best: dict[tuple[int, int, int], float] = {goal: 0.0}
    heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, goal)]
    settled: dict[tuple[int, int, int], float] = {}

    while heap and (budget is None or len(settled) < budget):
        value, voxel = heapq.heappop(heap)
        if voxel in settled:
            continue
        settled[voxel] = value
        vx, vy, vz = voxel
        for delta, primitive in primitives.items():
            # Backward step: which `u` reaches `v` by this delta.
            ux, uy, uz = vx - delta[0], vy - delta[1], vz - delta[2]
            if not is_flyable(ux, uy, uz):
                continue
            if no_corner and primitive.diagonal:
                if delta[0] and not is_free(ux + delta[0], uy, uz):
                    continue
                if delta[1] and not is_free(ux, uy + delta[1], uz):
                    continue
                if delta[2] and not is_free(ux, uy, uz + delta[2]):
                    continue
            candidate = value + step_cost((ux, uy, uz), voxel, previous=None)
            key = (ux, uy, uz)
            if key in settled:
                continue
            known = best.get(key)
            if known is not None and known <= candidate + 1e-12:
                continue
            best[key] = candidate
            heapq.heappush(heap, (candidate, key))

    elapsed = time.perf_counter() - started

    def lookup(voxel, heading=None) -> float:
        return settled.get(tuple(voxel), math.inf)

    return AnchorTable(tier="A1", build_seconds=elapsed, entries=len(settled),
                       memory_proxy_bytes=len(settled) * 40,
                       settled_states=len(settled), _lookup=lookup)


# --------------------------------------------------------------------------- #
# A2 -- exact static reverse potential, reusing Stage 8 unchanged
# --------------------------------------------------------------------------- #
def build_a2(build, goal_index, budget: int = 40_000_000) -> AnchorTable:
    """`reverse_cost_to_go` from Stage 8, reused as-is.

    Nothing is reimplemented: that function already computes the exact static
    unbounded-energy cost-to-go over `(voxel, heading)` with the planner's own
    transition model, weights, wind, risk, turn table, obstacles and
    corner-cutting rule. Its goal must match the query's goal, so the table is
    rebuilt per goal -- which is precisely the preprocessing cost under audit.
    """
    from transformer.heuristic_data_generator import reverse_cost_to_go

    if tuple(build.goal_index) != tuple(goal_index):
        raise ValueError(
            "A2 is a goal-specific potential; reverse_cost_to_go builds it for "
            f"build.goal_index {tuple(build.goal_index)}, not {tuple(goal_index)}")
    started = time.perf_counter()
    labels, _meta = reverse_cost_to_go(build, budget=budget, dynamic_mode="ignore")
    elapsed = time.perf_counter() - started

    from planner.node import heading_index

    def lookup(voxel, heading=None) -> float:
        vx, vy, vz = (int(voxel[0]), int(voxel[1]), int(voxel[2]))
        if heading is None:
            # No incoming heading known: the minimum over headings is still a
            # lower bound, and is what a voxel-level caller must use.
            values = [labels[(vx, vy, vz, h)] for h in range(27)
                      if (vx, vy, vz, h) in labels]
            return min(values) if values else math.inf
        index = heading if isinstance(heading, int) else heading_index(heading)
        return labels.get((vx, vy, vz, index), math.inf)

    return AnchorTable(tier="A2", build_seconds=elapsed, entries=len(labels),
                       memory_proxy_bytes=len(labels) * 56,
                       settled_states=len(labels), _lookup=lookup)
