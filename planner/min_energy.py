"""
planner/min_energy.py
---------------------
The exact minimum-edge-energy path over the planner's own graph.

Stage      : 13-A (moved here from `evaluation/stage12c_fallback_audit`).
Status     : IMPLEMENTED.

Why it moved
------------
Stage 12-C wrote this to construct a binding battery budget; Stage 13-A needs
the same path as a feasible incumbent inside the search. Copying it would have
created a second minimum-energy implementation, which CLAUDE.md rule 7 forbids
for exactly the reason that matters here: the incumbent's cost is compared
against the search's own optimum, and two implementations that drift by one
tie-break would turn a correctness result into a mystery.

So there is ONE implementation, it lives in `planner/` because `planner/` now
uses it, and `evaluation.stage12c_fallback_audit.minimum_energy_path` re-exports
this exact function object. A test asserts they are the same object, so the
Stage 12-C records stay attributable to the code that produced them.

What it is, and is not
----------------------
The legality test is the planner's own `is_valid_transition` and the weight is
`TransitionModel.step_energy` -- the same tabulated `_Primitive.energy` the
finite-battery pruning charges. So this is a different OBJECTIVE over the
IDENTICAL feasible set, not a second physics model.

Heading is not part of the state. Energy carries no turn term (only the
objective does, through `w_turn`), so voxels are a sufficient state for this
question and would not be for the objective.
"""

from __future__ import annotations

import heapq
from typing import Any

__all__ = ["minimum_energy_path"]


def minimum_energy_path(search: Any, transition: Any, start, goal, *,
                        t0: float = 0.0, dynamic_mode: str | None = None,
                        max_settled: int = 3_000_000):
    """Dijkstra on `TransitionModel.step_energy` over the planner's own graph.

    Returns `(path, energy_wh, settled)`; `path` is None when the goal is not
    reachable within `max_settled`.
    """
    checker = search.constraints
    search.prepare_dynamic(t0, dynamic_mode)
    start = tuple(int(v) for v in start)
    goal = tuple(int(v) for v in goal)

    best: dict[tuple[int, int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, start)]
    settled = 0
    while heap:
        energy, node = heapq.heappop(heap)
        if energy > best.get(node, float("inf")) + 1e-15:
            continue
        if node == goal:
            path = [node]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return list(reversed(path)), energy, settled
        settled += 1
        if settled > max_settled:
            return None, float("inf"), settled
        for delta in transition.primitives:
            neighbour = (node[0] + delta[0], node[1] + delta[1],
                         node[2] + delta[2])
            if not checker.is_valid_transition(node, neighbour, t0):
                continue
            step = transition.step_energy(node, neighbour)
            candidate = energy + step
            if candidate + 1e-15 < best.get(neighbour, float("inf")):
                best[neighbour] = candidate
                parent[neighbour] = node
                heapq.heappush(heap, (candidate, neighbour))
    return None, float("inf"), settled
