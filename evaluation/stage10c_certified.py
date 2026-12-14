"""
evaluation/stage10c_certified.py
--------------------------------
Stage 10-C0 prototype: certified anytime finite-battery search.

Stage      : 10-C0 feasibility design.
Status     : PROTOTYPE. Deliberately in `evaluation/`, not `planner/` -- this is
             a feasibility instrument, not a shipped planner, and no Stage 10-C
             candidate set or selection protocol exists yet.

The question Stage 10-C asks
----------------------------
Stage 10-B2 measured two extremes and nothing in between. Direct learned search
reaches 86.5% of scenarios in 15.68 s median against Corrected A*'s 55.5% in
116.70 s, but is 19.04% off the optimum at worst. Bounded-Focal is accurate and
inherits A*'s budget exhaustion. Neither passes a guardrail that wants both.

So: keep the learned search's ability to find a battery-valid incumbent fast,
and attach a *verifiable* quality certificate that does not depend on the
learned heuristic being any good.

The certificate
---------------
Let `h_analytic` be admissible, let

    L_min = min over ACTIVE OPEN resource labels of (g + h_analytic)

and let `J_inc` be the cost of a battery-valid incumbent path. Then any
completion of any label still on OPEN costs at least `L_min`, and any solution
not yet found must pass through such a label, so

    J* >= min(J_inc, L_min).

If additionally `J_inc <= (1 + delta) * L_min`, then `J_inc <= (1 + delta) * J*`.

**This holds however wrong the learned heuristic is.** `h_theta` only chooses
which node to expand next; it never touches `g`, the constraints, resource
dominance, battery feasibility, or `h_analytic`. A bad `h_theta` costs time --
a worse incumbent, a later certificate -- and cannot produce an uncertified
answer, because the return condition is checked against `L_min`, which it does
not influence.

`delta = 0` degenerates to "return only when the incumbent provably equals the
optimum", i.e. exact search with an early exit.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

from planner.resource_frontier import ParetoFrontier, assert_resource_scope

__all__ = ["CertifiedResult", "certified_anytime_search"]


@dataclass
class CertifiedResult:
    """An answer plus the evidence that licenses returning it."""

    success: bool = False
    certified: bool = False
    cost: float = math.inf
    path: tuple = ()
    energy_wh: float = 0.0
    remaining_energy_wh: float = math.inf
    delta: float = 0.0
    lower_bound: float = 0.0
    ratio: float = math.inf              # J_inc / L_min at return
    expansions_total: int = 0
    expansions_to_first_incumbent: int = 0
    expansions_to_certificate: int = 0
    seconds_to_first_incumbent: float = 0.0
    seconds_total: float = 0.0
    first_incumbent_cost: float = math.inf
    incumbent_updates: int = 0
    #: (expansions, seconds, J_inc, L_min) each time either side moves.
    trace: list = field(default_factory=list)
    labels_admitted: int = 0
    labels_pruned: int = 0
    states_with_multiple_labels: int = 0
    failure_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k not in ("path", "trace")}
        out["path_length"] = len(self.path)
        out["trace_points"] = len(self.trace)
        return out


def certified_anytime_search(planner, start_index, goal_index, mass: float,
                             start_energy_wh: float, reserve_energy_wh: float,
                             delta: float = 0.0, provider=None,
                             payload_kg: float = 0.0,
                             anchor_table=None,
                             max_expansions: int = 400_000,
                             heading_keyed: bool = True,
                             dynamic_mode: str = "ignore") -> CertifiedResult:
    """Learned-priority search with an analytic lower-bound certificate.

    `provider` supplies expansion PRIORITY only. It is called with the same
    signature the deployment providers use and its values are never mixed into
    `g`, the anchor, or any feasibility test. Passing `None` orders by the
    analytic anchor, which makes this ordinary resource-aware A* with an early
    exit at `delta`.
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
    reserve = float(reserve_energy_wh)

    start = tuple(int(v) for v in start_index)
    goal = tuple(int(v) for v in goal_index)

    if provider is not None:
        # Providers allocate their per-query buffers and cache in `reset`, and
        # bake goal/payload/reserve into every feature vector, so a provider
        # carried over from a previous query would answer the wrong question.
        from planner.heuristic_provider import QueryContext

        provider.reset(QueryContext(
            goal=goal, home=start, mass=mass, payload_kg=payload_kg,
            mission_state_code=0,
            battery_capacity_wh=float(start_energy_wh),
            reserve_wh=float(reserve_energy_wh),
            voxel_map=planner.map, checker=checker))

    def anchor(voxel, heading=None) -> float:
        """The admissible potential that supplies `L_min`.

        Swappable so Stage 10-D0 can audit whether a tighter admissible anchor
        repays its construction cost. Whatever is passed must be a genuine lower
        bound -- `tests/test_stage10d_anchors.py` is what establishes that -- and
        it is never a learned prediction.
        """
        if anchor_table is None:
            return float(planner.heuristic(voxel, goal, mass))
        return float(anchor_table.lookup(voxel, heading))

    def priority(voxel, heading, g_cost, remaining) -> float:
        if provider is None:
            return g_cost + anchor(voxel)
        from planner.node import heading_index

        value = provider.h_batch([(voxel, heading_index(heading)
                                   if heading is not None else 26,
                                   remaining, 0.0)])[0]
        return g_cost + float(value)

    frontier = ParetoFrontier()
    root = frontier.offer((*start, None), 0.0, float(start_energy_wh), None, 0)
    parent: dict[int, tuple[int | None, tuple]] = {root.label_id: (None, start)}
    used: dict[int, float] = {root.label_id: 0.0}
    anchor_of: dict[int, float] = {root.label_id: anchor(start)}

    tie = 1
    # Two views of the same labels: `open_priority` decides what to expand next
    # (learned, untrusted); `open_anchor` supplies L_min (analytic, trusted).
    open_priority = [(priority(start, None, 0.0, start_energy_wh), 0,
                      start, None, root.label_id)]
    open_anchor = [(anchor_of[root.label_id], 0, root.label_id)]

    incumbent: CertifiedResult | None = None
    best_cost = math.inf
    best_path: tuple = ()
    best_energy = 0.0
    best_remaining = math.inf
    first_incumbent_expansions = 0
    first_incumbent_seconds = 0.0
    first_incumbent_cost = math.inf
    incumbent_updates = 0
    trace: list = []
    expansions = 0
    certificate_expansions = 0

    def current_lower_bound() -> float:
        """L_min over ACTIVE, unexpanded OPEN labels. Stale entries are dropped."""
        while open_anchor:
            value, _, label_id = open_anchor[0]
            if frontier.is_live(label_id):
                return value
            heapq.heappop(open_anchor)
        return math.inf

    while open_priority:
        _, _, here, heading, label_id = heapq.heappop(open_priority)
        if not frontier.is_live(label_id):
            continue
        label = frontier.get(label_id)

        # Certificate check BEFORE expanding: if the bound has risen to meet the
        # incumbent, there is nothing left worth expanding.
        if best_cost < math.inf:
            bound = current_lower_bound()
            if best_cost <= (1.0 + delta) * bound + 1e-9:
                certificate_expansions = expansions
                break

        frontier.mark_expanded(label_id)
        expansions += 1
        if expansions > max_expansions:
            break

        if here == goal:
            if label.g_cost < best_cost - 1e-12:
                path: list = []
                cursor: int | None = label_id
                while cursor is not None:
                    previous, voxel = parent[cursor]
                    path.append(voxel)
                    cursor = previous
                path.reverse()
                best_cost = label.g_cost
                best_path = tuple(path)
                best_energy = used[label_id]
                best_remaining = label.remaining_energy
                incumbent_updates += 1
                if first_incumbent_expansions == 0:
                    first_incumbent_expansions = expansions
                    first_incumbent_seconds = time.perf_counter() - started
                    first_incumbent_cost = best_cost
                trace.append((expansions, time.perf_counter() - started,
                              best_cost, current_lower_bound()))
            continue

        hx, hy, hz = here
        here_flat = linear(hx, hy, hz)
        here_wx, here_wy, here_wz = (wind_x[here_flat], wind_y[here_flat],
                                     wind_z[here_flat])
        for delta_step, primitive in primitives:
            jx, jy, jz = hx + delta_step[0], hy + delta_step[1], hz + delta_step[2]
            if not checker.is_flyable_fast(jx, jy, jz):
                continue
            if corner and primitive.diagonal:
                if delta_step[0] and not checker.is_free_fast(hx + delta_step[0], hy, hz):
                    continue
                if delta_step[1] and not checker.is_free_fast(hx, hy + delta_step[1], hz):
                    continue
                if delta_step[2] and not checker.is_free_fast(hx, hy, hz + delta_step[2]):
                    continue
            there = linear(jx, jy, jz)
            wx = 0.5 * (here_wx + wind_x[there])
            wy = 0.5 * (here_wy + wind_y[there])
            wz = 0.5 * (here_wz + wind_z[there])
            rx, ry, rz = primitive.vx - wx, primitive.vy - wy, primitive.vz - wz
            energy = primitive.energy(math.sqrt(rx * rx + ry * ry + rz * rz))
            child_remaining = label.remaining_energy - energy
            if child_remaining < reserve - 1e-9:
                continue                                  # battery gates, always
            cost = (label.g_cost + primitive.base_cost + w_energy * energy
                    + primitive.risk_coeff * risk_flat[there])
            if heading is not None and primitive.turn_coeff:
                cost += primitive.turn_coeff * turn_table[heading][delta_step]
            if cost >= best_cost - 1e-12:
                continue                    # cannot improve on the incumbent

            child_key = (jx, jy, jz, delta_step if heading_keyed else None)
            child = frontier.offer(child_key, cost, child_remaining, None, tie)
            if child is None:
                continue
            child_voxel = (jx, jy, jz)
            parent[child.label_id] = (label_id, child_voxel)
            used[child.label_id] = used[label_id] + energy
            h_a = anchor(child_voxel, delta_step)
            anchor_of[child.label_id] = cost + h_a
            heapq.heappush(open_anchor, (cost + h_a, tie, child.label_id))
            heapq.heappush(open_priority,
                           (priority(child_voxel, delta_step, cost, child_remaining),
                            tie, child_voxel, delta_step, child.label_id))
            tie += 1

    bound = current_lower_bound()
    if bound == math.inf and best_cost < math.inf:
        bound = best_cost                  # OPEN exhausted: the incumbent is exact
    ratio = (best_cost / bound) if bound not in (0.0, math.inf) else math.inf
    certified = (best_cost < math.inf
                 and best_cost <= (1.0 + delta) * bound + 1e-9)
    sizes = [sum(1 for lab in labels if lab.active)
             for labels in frontier.labels.values()]
    return CertifiedResult(
        success=certified, certified=certified,
        cost=best_cost if certified else math.inf,
        path=best_path if certified else (),
        energy_wh=best_energy, remaining_energy_wh=best_remaining,
        delta=delta, lower_bound=bound, ratio=ratio,
        expansions_total=expansions,
        expansions_to_first_incumbent=first_incumbent_expansions,
        expansions_to_certificate=certificate_expansions or expansions,
        seconds_to_first_incumbent=first_incumbent_seconds,
        seconds_total=time.perf_counter() - started,
        first_incumbent_cost=first_incumbent_cost,
        incumbent_updates=incumbent_updates, trace=trace,
        labels_admitted=frontier.stats.labels_admitted,
        labels_pruned=frontier.stats.labels_rejected,
        states_with_multiple_labels=sum(1 for s in sizes if s > 1),
        failure_reason="" if certified else (
            "no battery-feasible path found" if best_cost == math.inf else
            f"incumbent {best_cost:.6f} not certified against bound {bound:.6f} "
            f"at delta {delta}"))
