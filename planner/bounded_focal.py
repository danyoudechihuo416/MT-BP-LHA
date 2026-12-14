"""
planner/bounded_focal.py
------------------------
Bounded-Focal BP-LHA*: an admissible anchor bounds the cost, a learned heuristic
only decides the order inside the bound.

Stage      : 10-B2
Status     : IMPLEMENTED.

Stage 10-A used `h_theta` as the whole heuristic, so the returned cost inherited
whatever the network got wrong -- up to 25 % on a bad scenario. Here the network
cannot affect the bound at all:

    f_anchor(n)   = g(n) + h_analytic(n)        <- admissible, the ONLY bound
    f_anchor_min  = min over OPEN of f_anchor
    FOCAL         = { n in OPEN : f_anchor(n) <= w * f_anchor_min + tol }
    f_secondary(n)= g(n) + h_theta(n)           <- ordering INSIDE focal only

Expand the FOCAL node with the smallest `f_secondary`. Ties break on lower
`f_anchor`, then lower `h_analytic`, then a stable insertion counter -- fixed
before validation, never adjusted after.

Why this is bounded
-------------------
Standard focal-search argument: `h_analytic` is admissible, so
`f_anchor_min <= C*` at every iteration. Any node expanded satisfies
`f_anchor <= w * f_anchor_min <= w * C*`, and the goal is returned only when it
is itself expanded, so `J_returned <= w * C*`.

That argument needs `f_anchor_min` to be a genuine lower bound on the remaining
optimum, which requires that no cheaper route was thrown away. With an
INCONSISTENT `h_analytic` that means a node whose `g` improves after it was
closed must be reopened -- otherwise the bound is not sound. Stage 10-B2
measures the consistency violations rather than assuming them away
(`docs/STAGE10B2_BOUNDED_FOCAL.md`), and relies on **admissibility + reopen**,
never on consistency.

Lazy learned inference
----------------------
`h_theta` is computed only when a state actually enters FOCAL and therefore needs
a secondary score. Most generated states never do. Direct BP-LHA* scored every
successor; this scores a fraction, and `learned_score_fraction` reports it.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from uav.uav_state import MissionState

from .astar3d import AStar3D, PlanResult
from .constraints import DYNAMIC_MODES
from .node import HEADING_START, Index, SearchNode, heading_index, reconstruct_path
from .resource_frontier import structural_key_of
from .resource_labels import (COST_TOL, ENERGY_TOL, ParetoFrontier,
                              assert_resource_scope)

__all__ = ["BoundedFocalAStar", "FocalStats", "FOCAL_TOLERANCE",
           "structural_key_of"]


#: Absolute slack on the FOCAL membership test. `f_anchor` is a sum of ~10^2
#: float64 terms, so an exact `<=` would drop nodes that are equal to the bound
#: in exact arithmetic and larger by one ulp in practice.
FOCAL_TOLERANCE = 1e-9


@dataclass
class FocalStats:
    """Everything Stage 10-B2 has to report about the focal machinery."""

    expansions: int = 0
    generated: int = 0
    reopen_count: int = 0
    focal_eligible_states: int = 0
    learned_states_scored: int = 0
    stale_skipped: int = 0
    demoted_from_focal: int = 0
    admission_batches: list[int] = field(default_factory=list)
    peak_open: int = 0
    peak_focal: int = 0
    anchor_seconds: float = 0.0
    focal_seconds: float = 0.0
    learned_seconds: float = 0.0

    @property
    def learned_score_fraction(self) -> float:
        return (self.learned_states_scored / self.generated) if self.generated else 0.0

    def as_dict(self) -> dict[str, Any]:
        sizes = np.asarray(self.admission_batches, dtype=np.float64)
        return {
            "reopen_count": self.reopen_count,
            "focal_eligible_states": self.focal_eligible_states,
            "learned_states_scored": self.learned_states_scored,
            "learned_score_fraction": round(self.learned_score_fraction, 6),
            "stale_skipped": self.stale_skipped,
            "demoted_from_focal": self.demoted_from_focal,
            "peak_focal": self.peak_focal,
            "focal_batch_mean": float(sizes.mean()) if sizes.size else 0.0,
            "focal_batch_median": float(np.median(sizes)) if sizes.size else 0.0,
            "focal_batch_p95": (float(np.percentile(sizes, 95))
                                if sizes.size else 0.0),
            "focal_batch_max": int(sizes.max()) if sizes.size else 0,
            "admission_batches": len(self.admission_batches),
            "anchor_seconds": round(self.anchor_seconds, 6),
            "focal_seconds": round(self.focal_seconds, 6),
            "learned_seconds": round(self.learned_seconds, 6),
        }


class BoundedFocalAStar(AStar3D):
    """A* whose bound comes from the analytic heuristic and whose order does not.

    `heuristic_provider` supplies the SECONDARY score only. The anchor is always
    `AStar3D.heuristic()` -- the same admissible bound Stage 4 shipped and Stage 8
    verified on 1 743/1 743 exactly-labelled states.
    """

    name = "bounded_focal_bp_lha"

    def __init__(self, *args: Any, focal_weight: float = 1.0,
                 allow_reopen: bool = True,
                 resource_dominance: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if focal_weight < 1.0:
            raise ValueError(f"focal_weight must be >= 1, got {focal_weight}")
        self.focal_weight = float(focal_weight)
        # `allow_reopen=False` exists ONLY so a test can demonstrate that the
        # bound genuinely needs it. It must never be used for a result.
        self.allow_reopen = bool(allow_reopen)
        # Formal battery-aware mode. With unbounded energy it degenerates
        # EXACTLY to best-g, which is how Stage 10-A/B1 stay reproducible.
        self.resource_dominance = bool(resource_dominance)
        self.frontier: ParetoFrontier | None = None
        self.focal_stats = FocalStats()

    # ------------------------------------------------------------------ #
    def plan(
        self,
        start: Sequence[float],
        goal: Sequence[float],
        payload_weight: float = 0.0,
        mission_state: MissionState = MissionState.DELIVERY,
        start_energy_wh: float | None = None,
        reserve_energy_wh: float = 0.0,
        home: Sequence[float] | None = None,
        empty_mass: float | None = None,
        t0: float = 0.0,
        snap: bool = True,
        dynamic_mode: str | None = None,
    ) -> PlanResult:
        started = time.perf_counter()
        self.focal_stats = FocalStats()
        stats = self.focal_stats

        mass_offset = payload_weight if mission_state is MissionState.DELIVERY else 0.0
        base_mass = (self.energy_model.config.empty_mass
                     if empty_mass is None else float(empty_mass))
        mass = base_mass + mass_offset
        carrying = mass_offset > 1e-9
        energy_capacity = float(start_energy_wh) if start_energy_wh is not None else 0.0
        remaining0 = float("inf") if start_energy_wh is None else float(start_energy_wh)

        mode = (self.constraints.config.dynamic_collision_mode
                if dynamic_mode is None else str(dynamic_mode))
        if mode not in DYNAMIC_MODES:
            raise ValueError(f"dynamic_mode must be one of {DYNAMIC_MODES}")
        if self.resource_dominance:
            # Refuse to produce a 'bounded' result in a regime whose proof
            # does not cover it, rather than quietly producing one.
            assert_resource_scope(mode)
        time_indexed = mode == "time_indexed"
        if time_indexed:
            self.constraints.prepare_dynamic_slices(t0)
        elif mode == "ignore":
            self.constraints.disable_dynamic()
        else:
            self.constraints.prepare_dynamic_mask(t0)

        start_index = self._resolve(start, snap, t0)
        goal_index = self._resolve(goal, snap, t0)
        if start_index is None:
            return self._failure(self._blocked_reason(start, "start", t0), started)
        if goal_index is None:
            return self._failure(self._blocked_reason(goal, "goal", t0), started)

        home_index = (self.constraints.snap_to_flyable(self.map.world_to_index(home))
                      if home is not None else None)
        bins = self.constraints.config
        checker = self.constraints
        provider = self.heuristic_provider

        root = SearchNode(
            index=start_index, remaining_energy=remaining0,
            payload_weight=mass_offset, mission_state=mission_state,
            g_cost=0.0, h_cost=0.0, time_s=t0,
            energy_bins=bins.energy_state_bins, energy_capacity=energy_capacity,
            mass_bins=bins.mass_state_bins,
            payload_capacity=max(mass_offset, 1e-6))
        ok, reason = checker.node_feasible(root, home_index, base_mass,
                                           reserve_energy_wh, t=t0)
        if not ok:
            return self._failure(f"start state infeasible: {reason}", started)

        if provider is not None:
            from .heuristic_provider import QueryContext

            provider.reset(QueryContext(
                goal=goal_index,
                home=home_index if home_index is not None else start_index,
                mass=mass, payload_kg=mass_offset,
                mission_state_code=0 if mission_state is MissionState.DELIVERY else 1,
                battery_capacity_wh=energy_capacity if energy_capacity > 0.0 else 1.0,
                reserve_wh=reserve_energy_wh, voxel_map=self.map, checker=checker))

        heading_keyed = self.state_key_mode != "legacy_voxel"

        def state_key(node: SearchNode) -> tuple:
            return node.heading_key if heading_keyed else node.key

        # --- containers ------------------------------------------------- #
        # `open_anchor` holds EVERY open node ordered by f_anchor, so
        # `f_anchor_min` is always exact. `unadmitted` mirrors the open nodes
        # that have not yet entered FOCAL. `focal` holds the admitted ones
        # ordered by the learned secondary score. All three use lazy deletion.
        counter = 0
        # Heaps address LABELS, not structural keys: one structural state may
        # hold several non-dominated (g, remaining_energy) trade-offs, and the
        # cheaper one is not always the one that can finish.
        frontier = ParetoFrontier()
        self.frontier = frontier
        anchor_h: dict[tuple, float] = {}
        secondary: dict[int, float] = {}
        admitted: set[int] = set()

        open_anchor: list[tuple[float, float, int, int]] = []
        unadmitted: list[tuple[float, float, int, int]] = []
        focal: list[tuple[float, float, float, int, int]] = []

        root_struct = structural_key_of(root, heading_keyed)
        root_h = self.heuristic(start_index, goal_index, mass)
        anchor_h[root_struct] = root_h
        root.h_cost = root_h
        # `resource_dominance=False` is the PRE-Stage-10-B2.1 scalar policy: the
        # battery still gates every edge, but the duplicate test sees no energy
        # coordinate. Feeding +inf as the label energy makes `offer`'s weak
        # redundancy test collapse to `existing.g <= new.g`, i.e. exactly the old
        # scalar `best_g[structural_key]`. Keeping one code path means the two
        # policies differ only in the thing under test.
        def label_energy(value: float) -> float:
            return value if self.resource_dominance else float("inf")

        root_label = frontier.offer(root_struct, 0.0, label_energy(remaining0),
                                    root, counter)
        heapq.heappush(open_anchor, (root_h, root_h, counter, root_label.label_id))
        heapq.heappush(unadmitted, (root_h, root_h, counter, root_label.label_id))
        counter += 1
        stats.generated = 1

        primitives = self._build_primitives(mass, carrying)
        turn_table = self._turn_table(primitives)
        heading_of = {p.delta: heading_index(p.delta) for p in primitives}
        is_flyable = checker.is_flyable_fast
        is_free = checker.is_free_fast
        linear = checker.linear
        risk_flat = checker.risk_fast
        wind_x, wind_y, wind_z = (checker.wind_x_fast, checker.wind_y_fast,
                                  checker.wind_z_fast)
        w_energy = self.weights.w_energy
        no_corner_cutting = checker.config.forbid_corner_cutting
        dynamic_blocked = checker.dynamic_bytes
        dynamic_free_at = checker.is_dynamic_free_at
        enforce_return = checker.config.enforce_return and home_index is not None
        if enforce_return:
            checker.prepare_return_cache(home_index, base_mass)
        return_energy = checker.return_energy_cached
        reserve_total = reserve_energy_wh + checker.config.extra_reserve_wh
        unbounded = remaining0 == float("inf")
        energy_bins = bins.energy_state_bins
        mass_bins = bins.mass_state_bins
        payload_capacity = max(mass_offset, 1e-6)
        goal_x, goal_y, goal_z = goal_index
        weight = self.focal_weight
        deadline = started + self.timeout_s
        pruned_energy = pruned_return = pruned_static = pruned_dynamic = 0
        idle = 0

        def score_batch(label_ids: Sequence[int]) -> None:
            """Learned secondary score for newly eligible LABELS."""
            pending = [i for i in label_ids if i not in secondary]
            if not pending:
                return
            stats.focal_eligible_states += len(pending)
            if provider is None:
                for label_id in pending:
                    secondary[label_id] = anchor_h[
                        frontier.get(label_id).structural_key]
                return
            began = time.perf_counter()
            values = provider.h_batch([
                (frontier.get(i).node.index,
                 heading_index(frontier.get(i).node.direction_from_parent()),
                 frontier.get(i).node.remaining_energy,
                 frontier.get(i).node.time_s) for i in pending])
            stats.learned_seconds += time.perf_counter() - began
            stats.learned_states_scored += len(pending)
            stats.admission_batches.append(len(pending))
            for label_id, value in zip(pending, values):
                secondary[label_id] = float(value)

        while open_anchor:
            stats.peak_open = max(stats.peak_open, len(open_anchor))
            # --- exact f_anchor_min from the full open set --------------- #
            anchor_started = time.perf_counter()
            while open_anchor:
                f_anchor, h_a, _, label_id = open_anchor[0]
                # An inactive (dominated) or already-expanded label must never
                # define f_anchor_min: the bound would then rest on a state the
                # search has discarded.
                if not frontier.is_live(label_id):
                    heapq.heappop(open_anchor)
                    stats.stale_skipped += 1
                    continue
                break
            if not open_anchor:
                break
            f_anchor_min = open_anchor[0][0]
            bound = weight * f_anchor_min + FOCAL_TOLERANCE

            # --- admit newly eligible nodes, then score them in ONE batch -- #
            admitting: list[tuple[int, int]] = []
            while unadmitted and unadmitted[0][0] <= bound:
                stored, h_a, order, label_id = heapq.heappop(unadmitted)
                if not frontier.is_live(label_id) or label_id in admitted:
                    continue                      # a genuinely obsolete duplicate
                admitted.add(label_id)
                admitting.append((label_id, order))
            stats.anchor_seconds += time.perf_counter() - anchor_started
            if admitting:
                score_batch([i for i, _ in admitting])
                for label_id, order in admitting:
                    label = frontier.get(label_id)
                    h_a = anchor_h[label.structural_key]
                    heapq.heappush(focal,
                                   (label.g_cost + secondary[label_id],
                                    label.g_cost + h_a, h_a, order, label_id))
            stats.peak_focal = max(stats.peak_focal, len(focal))

            # --- pick the FOCAL node with the lowest secondary score ------ #
            focal_started = time.perf_counter()
            chosen: int | None = None
            while focal:
                f_sec, f_anc, h_a, order, label_id = focal[0]
                if not frontier.is_live(label_id):
                    heapq.heappop(focal)
                    continue
                # A label's g never changes once created -- a better route makes
                # a NEW label -- so the only membership question left is whether
                # the moving bound still admits it. Re-checked HERE, never
                # trusted from admission time.
                if f_anc > bound:
                    heapq.heappop(focal)
                    admitted.discard(label_id)
                    stats.demoted_from_focal += 1
                    heapq.heappush(unadmitted, (f_anc, h_a, order, label_id))
                    continue
                if label_id not in secondary:
                    # Never expand a FOCAL candidate that has no secondary score.
                    score_batch([label_id])
                    continue
                chosen = label_id
                heapq.heappop(focal)
                break
            stats.focal_seconds += time.perf_counter() - focal_started

            if chosen is None:
                # Everything eligible was stale; recompute the bound next round.
                if not unadmitted and not focal:
                    break
                idle += 1
                if idle > 1000:
                    raise RuntimeError(
                        "bounded-focal made no progress for 1000 rounds: FOCAL is "
                        "empty while OPEN is not, which means a node was dropped "
                        "instead of re-inserted")
                continue
            idle = 0

            chosen_label = frontier.get(chosen)
            node = chosen_label.node
            frontier.mark_expanded(chosen)
            stats.expansions += 1
            ix, iy, iz = node.index
            if ix == goal_x and iy == goal_y and iz == goal_z:
                # The goal is returned only when its own label is selected out of
                # FOCAL -- never at successor-generation time.
                node.h_cost = anchor_h[chosen_label.structural_key]
                return self._success(node, stats.expansions, stats.generated,
                                     stats.peak_open, started)

            if stats.expansions >= self.max_expansions:
                return self._failure(
                    f"search budget exhausted after {stats.expansions} expansions",
                    started, stats.expansions, stats.generated, stats.peak_open)
            if not stats.expansions % 256 and time.perf_counter() > deadline:
                return self._failure(
                    f"timeout after {self.timeout_s:g} s ({stats.expansions} expansions)",
                    started, stats.expansions, stats.generated, stats.peak_open)

            here = linear(ix, iy, iz)
            here_wx, here_wy, here_wz = wind_x[here], wind_y[here], wind_z[here]
            previous = node.direction_from_parent()
            node_g = node.g_cost
            node_remaining = node.remaining_energy
            node_time = node.time_s

            for primitive in primitives:
                dx, dy, dz = primitive.delta
                jx, jy, jz = ix + dx, iy + dy, iz + dz
                if not is_flyable(jx, jy, jz):
                    pruned_static += 1
                    continue
                if no_corner_cutting and primitive.diagonal:
                    if dx and not is_free(ix + dx, iy, iz):
                        continue
                    if dy and not is_free(ix, iy + dy, iz):
                        continue
                    if dz and not is_free(ix, iy, iz + dz):
                        continue

                there = linear(jx, jy, jz)
                child_time = node_time + primitive.duration
                if time_indexed:
                    if not dynamic_free_at(there, node_time):
                        pruned_dynamic += 1
                        continue
                    if not dynamic_free_at(there, child_time):
                        pruned_dynamic += 1
                        continue
                elif dynamic_blocked is not None and dynamic_blocked[there]:
                    pruned_dynamic += 1
                    continue

                wx = 0.5 * (here_wx + wind_x[there])
                wy = 0.5 * (here_wy + wind_y[there])
                wz = 0.5 * (here_wz + wind_z[there])
                rx, ry, rz = primitive.vx - wx, primitive.vy - wy, primitive.vz - wz
                energy = primitive.energy(math.sqrt(rx * rx + ry * ry + rz * rz))

                if unbounded:
                    child_remaining = float("inf")
                else:
                    child_remaining = node_remaining - energy
                    if child_remaining < reserve_total - 1e-9:
                        pruned_energy += 1
                        continue
                    if enforce_return:
                        if child_remaining - return_energy((jx, jy, jz)) < \
                                reserve_total - 1e-9:
                            pruned_return += 1
                            continue

                risk = risk_flat[there]
                cost = (node_g + primitive.base_cost + w_energy * energy
                        + primitive.risk_coeff * risk)
                if previous is not None and primitive.turn_coeff:
                    cost += primitive.turn_coeff * turn_table[previous][primitive.delta]

                if energy_bins <= 1 or energy_capacity <= 0.0 or unbounded:
                    energy_bin = 0 if energy_bins <= 1 else energy_bins - 1
                else:
                    ratio = min(1.0, max(0.0, child_remaining / energy_capacity))
                    energy_bin = min(energy_bins - 1, int(ratio * energy_bins))
                child_key = (jx, jy, jz, energy_bin,
                             0 if mass_bins <= 1 else
                             min(mass_bins - 1,
                                 int(min(1.0, mass_offset / payload_capacity)
                                     * mass_bins)),
                             root.phase_code)
                if heading_keyed:
                    child_key = (*child_key, heading_of[primitive.delta])

                child = SearchNode(
                    index=(jx, jy, jz), remaining_energy=child_remaining,
                    payload_weight=mass_offset, mission_state=mission_state,
                    g_cost=cost, h_cost=0.0, parent=node, time_s=child_time,
                    distance_m=node.distance_m + primitive.distance,
                    energy_wh=node.energy_wh + energy,
                    risk_accum=node.risk_accum + risk * primitive.distance,
                    energy_bins=energy_bins, energy_capacity=energy_capacity,
                    mass_bins=mass_bins, payload_capacity=payload_capacity)

                child_struct = structural_key_of(child, heading_keyed)
                if child_struct not in anchor_h:
                    anchor_h[child_struct] = self.heuristic((jx, jy, jz),
                                                            goal_index, mass)
                child.h_cost = anchor_h[child_struct]
                stats.generated += 1

                had_expanded = any(lab.expanded for lab
                                   in frontier.labels.get(child_struct, ()))
                label = frontier.offer(child_struct, cost,
                                       label_energy(child_remaining), child,
                                       counter, chosen_label.label_id)
                if label is None:
                    continue          # dominated by a label already on the frontier
                if had_expanded:
                    # A NEW non-dominated resource label at a structural state
                    # that already has expanded labels. This is not "reopening a
                    # closed state": it is a genuinely different resource state,
                    # and refusing it is exactly the merge that broke the audit.
                    if not self.allow_reopen:
                        continue
                    stats.reopen_count += 1

                entry_anchor = cost + anchor_h[child_struct]
                heapq.heappush(open_anchor,
                               (entry_anchor, anchor_h[child_struct], counter,
                                label.label_id))
                heapq.heappush(unadmitted,
                               (entry_anchor, anchor_h[child_struct], counter,
                                label.label_id))
                counter += 1

        if pruned_energy or pruned_return:
            reason = (f"no path within the battery budget: {pruned_energy} edges "
                      f"fell below the reserve and {pruned_return} would have "
                      f"stranded the UAV")
        elif pruned_dynamic:
            reason = (f"dynamic obstacles block every route ({pruned_dynamic} edges)")
        else:
            reason = f"no feasible path exists ({pruned_static} edges blocked)"
        return self._failure(reason, started, stats.expansions, stats.generated,
                             stats.peak_open)
