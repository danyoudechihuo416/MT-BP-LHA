"""
evaluation/resource_exact_reference.py
--------------------------------------
Independent finite-battery exact reference for Stage 10-B2.

Stage      : 10-B2 correctness closure (sections 2, 3, 5).
Status     : IMPLEMENTED.

What it computes
----------------
`J*_battery`: the minimum of the project's own path objective `g` over paths that
are flyable under the static constraints AND stay above the reserve at every
step, given a finite start energy.

This is NOT the energy-only `E_min` of `evaluation/finite_battery_protocol.py`.
That one minimises Wh to pick a battery; this one minimises the planning
objective under that battery, and is what a search's cost is compared against.

Why it is written out longhand
------------------------------
Stage 10-B1's offline reference was a reverse spatial field with no battery in
it. Under a binding battery that is simply the wrong quantity: the cheapest path
may be unflyable. And calling the planner with `heuristic = 0` would not be an
independent check -- a bug in admission, staleness or termination would appear
identically in the "reference" and in the thing being referenced.

So this module has its own priority queue, its own label admission, its own
stale handling and its own goal settlement. It shares only what MUST be shared
for the comparison to mean anything: `TransitionModel`, `ConstraintChecker`, the
battery accounting, and the `dominates` relation whose soundness Stage 10-B2.1
proved.

Why uniform-cost label-setting is exact here
--------------------------------------------
1. Edge objective costs are nonnegative -- measured over 120 008 real
   transitions, minimum 0.311, zero negatives (section 1A). So settling labels in
   non-decreasing `g` never has to revisit a settled one.
2. Future edge cost does not depend on `remaining_energy`; energy gates
   feasibility only (Stage 8, identical cost to 12 decimals across batteries).
   That is exactly the premise `dominates` needs.
3. Therefore the first goal label popped as the global minimum-`g` ACTIVE label
   is optimal. Generating the goal, or merely inserting it, proves nothing --
   both are refused here, and `test_goal_generated_early_is_not_returned` pins it.

There is no expansion cap by default. The 400 000 operational budget is a
deployment constraint on a planner, not a property of the optimum; applying it
here would produce a "reference" that inherits the planner's failures.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

from planner.resource_frontier import (ParetoFrontier, assert_resource_scope,
                                       dominates)

__all__ = ["ExactReferenceResult", "resource_exact_reference"]


@dataclass
class ExactReferenceResult:
    """The optimum, plus enough evidence to tell a real answer from a timeout."""

    success: bool
    cost: float = math.inf
    path: tuple = ()
    energy_wh: float = 0.0
    remaining_energy_wh: float = math.inf
    settled_labels: int = 0
    generated_labels: int = 0
    admitted_labels: int = 0
    dominance_pruned: int = 0
    stale_pops: int = 0
    peak_open: int = 0
    states_with_multiple_labels: int = 0
    labels_per_state_mean: float = 0.0
    labels_per_state_p95: float = 0.0
    labels_per_state_max: int = 0
    runtime_s: float = 0.0
    failure_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": self.success, "cost": self.cost,
            "energy_wh": self.energy_wh,
            "remaining_energy_wh": self.remaining_energy_wh,
            "settled_labels": self.settled_labels,
            "generated_labels": self.generated_labels,
            "admitted_labels": self.admitted_labels,
            "dominance_pruned": self.dominance_pruned,
            "stale_pops": self.stale_pops, "peak_open": self.peak_open,
            "states_with_multiple_labels": self.states_with_multiple_labels,
            "labels_per_state_mean": self.labels_per_state_mean,
            "labels_per_state_p95": self.labels_per_state_p95,
            "labels_per_state_max": self.labels_per_state_max,
            "memory_proxy": self.admitted_labels,
            "runtime_s": self.runtime_s, "failure_reason": self.failure_reason,
        }


def resource_exact_reference(planner, start_index, goal_index, mass: float,
                             start_energy_wh: float | None,
                             reserve_energy_wh: float = 0.0,
                             heading_keyed: bool = True,
                             max_settled: int | None = None,
                             timeout_s: float | None = None,
                             dynamic_mode: str = "ignore") -> ExactReferenceResult:
    """Exact `J*_battery` by resource-aware uniform-cost label setting.

    `start_energy_wh=None` means unbounded energy, in which case every label
    carries `E = inf`, the frontier degenerates to `best_g`, and the result is
    the ordinary exact cost -- the same degeneration the search has.
    """
    assert_resource_scope(dynamic_mode)
    started = time.perf_counter()

    checker = planner.constraints
    model = planner.transition_model(mass, True)
    primitives = list(model.primitives.items())
    turn_table = model.turn_table
    wind_x, wind_y, wind_z = (checker.wind_x_fast, checker.wind_y_fast,
                              checker.wind_z_fast)
    risk_flat = checker.risk_fast
    linear = checker.linear
    corner = checker.config.forbid_corner_cutting
    w_energy = planner.weights.w_energy

    unbounded = start_energy_wh is None
    remaining0 = math.inf if unbounded else float(start_energy_wh)
    reserve = 0.0 if unbounded else float(reserve_energy_wh)

    start = tuple(int(v) for v in start_index)
    goal = tuple(int(v) for v in goal_index)

    # Own state identity: voxel + incoming heading delta. Energy lives on the
    # label, never in the key -- the defect Stage 10-B2.1 fixed.
    START_HEADING = None
    frontier = ParetoFrontier()
    # (g, tie, voxel, heading, label_id)
    root_label = frontier.offer((*start, START_HEADING), 0.0, remaining0,
                                None, 0)
    open_heap: list[tuple[float, int, tuple, Any, int]] = [
        (0.0, 0, start, START_HEADING, root_label.label_id)]
    parent: dict[int, tuple[int | None, tuple]] = {root_label.label_id: (None, start)}
    energy_used: dict[int, float] = {root_label.label_id: 0.0}
    tie = 1
    settled = stale = 0
    peak_open = 1

    while open_heap:
        peak_open = max(peak_open, len(open_heap))
        g_cost, _, here, heading, label_id = heapq.heappop(open_heap)

        # Own stale handling: a label invalidated by dominance after being queued
        # must be skipped, and a settled one must never be reopened.
        if not frontier.is_live(label_id):
            stale += 1
            continue
        label = frontier.get(label_id)
        frontier.mark_expanded(label_id)
        settled += 1

        # Goal settlement: only here, only for an ACTIVE, resource-feasible label
        # that has just been popped as the global minimum-g active label.
        if here == goal:
            path: list[tuple] = []
            cursor: int | None = label_id
            while cursor is not None:
                previous, voxel = parent[cursor]
                path.append(voxel)
                cursor = previous
            path.reverse()
            sizes = [len([lab for lab in labs if lab.active])
                     for labs in frontier.labels.values()]
            sizes = [s for s in sizes if s]
            import numpy as np

            array = np.asarray(sizes, dtype=np.float64)
            return ExactReferenceResult(
                success=True, cost=float(g_cost), path=tuple(path),
                energy_wh=energy_used[label_id],
                remaining_energy_wh=label.remaining_energy,
                settled_labels=settled,
                generated_labels=frontier.stats.labels_offered,
                admitted_labels=frontier.stats.labels_admitted,
                dominance_pruned=frontier.stats.labels_rejected,
                stale_pops=stale, peak_open=peak_open,
                states_with_multiple_labels=int(sum(1 for s in sizes if s > 1)),
                labels_per_state_mean=float(array.mean()),
                labels_per_state_p95=float(np.percentile(array, 95)),
                labels_per_state_max=int(array.max()),
                runtime_s=time.perf_counter() - started)

        if max_settled is not None and settled > max_settled:
            return ExactReferenceResult(
                success=False, settled_labels=settled, stale_pops=stale,
                peak_open=peak_open, runtime_s=time.perf_counter() - started,
                failure_reason=f"reference budget exhausted after {settled} labels")
        if timeout_s is not None and time.perf_counter() - started > timeout_s:
            return ExactReferenceResult(
                success=False, settled_labels=settled, stale_pops=stale,
                peak_open=peak_open, runtime_s=time.perf_counter() - started,
                failure_reason=f"reference timed out after {timeout_s} s")

        hx, hy, hz = here
        here_flat = linear(hx, hy, hz)
        here_wx, here_wy, here_wz = (wind_x[here_flat], wind_y[here_flat],
                                     wind_z[here_flat])
        for delta, primitive in primitives:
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
            energy = primitive.energy(math.sqrt(rx * rx + ry * ry + rz * rz))

            if unbounded:
                child_remaining = math.inf
            else:
                child_remaining = label.remaining_energy - energy
                if child_remaining < reserve - 1e-9:
                    continue                       # would breach the reserve

            cost = (g_cost + primitive.base_cost + w_energy * energy
                    + primitive.risk_coeff * risk_flat[there])
            if heading is not None and primitive.turn_coeff:
                cost += primitive.turn_coeff * turn_table[heading][delta]

            child_key = (jx, jy, jz, delta if heading_keyed else None)
            child_label = frontier.offer(child_key, cost, child_remaining,
                                         None, tie, label_id)
            if child_label is None:
                continue                           # dominated on the frontier
            parent[child_label.label_id] = (label_id, (jx, jy, jz))
            energy_used[child_label.label_id] = energy_used[label_id] + energy
            heapq.heappush(open_heap,
                           (cost, tie, (jx, jy, jz), delta, child_label.label_id))
            tie += 1

    return ExactReferenceResult(
        success=False, settled_labels=settled, stale_pops=stale,
        peak_open=peak_open, runtime_s=time.perf_counter() - started,
        failure_reason="no battery-feasible path exists to the goal")
