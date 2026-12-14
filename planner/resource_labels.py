"""
planner/resource_labels.py
--------------------------
Resource-label Pareto dominance for battery-aware search.

Stage      : 10-B2.1
Status     : IMPLEMENTED.

Why this exists
---------------
The Stage 10-B2 energy-state audit failed. `SearchNode.key` carries an
`energy_bin`, and with the shipped `energy_state_bins: 1` a single bin spans the
whole 520 Wh battery -- so energy is effectively absent from the key. 16 of 16
targeted probes found pairs sharing voxel, heading, mass, phase and bin where the
low-energy state's future is infeasible and the high-energy state's is feasible,
the narrowest pair differing by 0.3 Wh. Under a finite battery the key is
therefore not a Markov identity, and a scalar `best_g` duplicate test can discard
the state that could actually finish.

The fix is exact, not approximate. A structural state may hold several
non-dominated **resource labels**, and a label is discarded only when another
label is at least as good in BOTH coordinates.

Why dominance is sound here
---------------------------
In static Tier-A/B2 semantics:

1. future edge cost does not depend on `remaining_energy` -- Stage 8 measured
   identical cost to 12 decimals across batteries, and `TransitionModel.step_cost`
   does not take an energy argument;
2. `remaining_energy` controls future FEASIBILITY only;
3. so for one structural state, any suffix feasible from `E_B` is feasible from
   `E_A >= E_B`, and costs the same;
4. therefore if also `g_A <= g_B`, no completion through B can beat the same
   completion through A, and B is safe to delete.

That argument needs energy to be the only coarse-merged future-bearing variable.
The Stage 10-B2.1 state-sufficiency audit checked position, heading, energy,
payload, phase and time and found exactly that -- **under static/ignore dynamics
only**. Under `time_indexed`, arrival time becomes a second resource and this
module's guarantee does not apply; `assert_resource_scope` refuses that case
rather than letting a bounded claim leak into a regime it was never proved for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

__all__ = [
    "COST_TOL",
    "ENERGY_TOL",
    "RESOURCE_SAFE_DYNAMIC_MODES",
    "ResourceLabel",
    "ParetoFrontier",
    "dominates",
    "assert_resource_scope",
    "FrontierStats",
]

#: Tolerances exist ONLY to absorb floating-point noise. They are not an
#: approximation knob: widening them to shrink the frontier would delete labels
#: that can genuinely finish, which is the exact defect this module fixes.
COST_TOL = 1e-12
ENERGY_TOL = 1e-9

#: Dynamic views under which `remaining_energy` is the only resource. Under
#: `time_indexed`, arrival time also gates feasibility and would need its own
#: dominance dimension.
RESOURCE_SAFE_DYNAMIC_MODES = ("ignore", "swept_mask")


def assert_resource_scope(dynamic_mode: str) -> None:
    """Refuse to claim resource-dominance correctness outside its proof."""
    if dynamic_mode not in RESOURCE_SAFE_DYNAMIC_MODES:
        raise PermissionError(
            f"resource-dominance Bounded-Focal is proved for static dynamics "
            f"{RESOURCE_SAFE_DYNAMIC_MODES}, not {dynamic_mode!r}. Under "
            "time_indexed, arrival time is a second future-feasibility resource "
            "and would need its own dominance dimension. Run the legacy "
            "unbounded path instead, and do not describe it as bounded."
        )


@dataclass
class ResourceLabel:
    """One (cost, remaining-energy) trade-off at a structural state."""

    label_id: int
    structural_key: tuple
    g_cost: float
    remaining_energy: float
    node: Any
    insertion_counter: int
    parent_label_id: int | None = None
    active: bool = True
    expanded: bool = False

    def __repr__(self) -> str:
        return (f"ResourceLabel(#{self.label_id}, g={self.g_cost:.6f}, "
                f"E={self.remaining_energy:.3f}, active={self.active}, "
                f"expanded={self.expanded})")


def dominates(a: ResourceLabel | tuple, b: ResourceLabel | tuple) -> bool:
    """True when `a` dominates `b` in the Pareto sense of section 6.

    `a` must be at least as good in BOTH coordinates and strictly better in at
    least one, beyond the corresponding tolerance. Exact ties do NOT dominate --
    see `ParetoFrontier.offer` for how duplicates are handled separately, so
    that the infinite-energy case degenerates exactly to `best_g`.
    """
    ag, ae = (a.g_cost, a.remaining_energy) if isinstance(a, ResourceLabel) else a
    bg, be = (b.g_cost, b.remaining_energy) if isinstance(b, ResourceLabel) else b
    if not (ag <= bg + COST_TOL):
        return False
    if not (ae >= be - ENERGY_TOL):
        return False
    cheaper = ag < bg - COST_TOL
    fuller = ae > be + ENERGY_TOL
    return cheaper or fuller


@dataclass
class FrontierStats:
    """Evidence that dominance avoids continuous-energy state explosion."""

    labels_offered: int = 0
    labels_admitted: int = 0
    labels_rejected: int = 0
    labels_invalidated: int = 0

    def as_dict(self, frontier: "ParetoFrontier") -> dict[str, Any]:
        sizes = [sum(1 for lab in labels if lab.active)
                 for labels in frontier.labels.values()]
        sizes = [s for s in sizes if s]
        import numpy as np

        array = np.asarray(sizes, dtype=np.float64) if sizes else np.zeros(1)
        return {
            "structural_states_visited": len(sizes),
            "labels_generated": self.labels_offered,
            "labels_admitted": self.labels_admitted,
            "labels_dominance_pruned": self.labels_rejected,
            "labels_invalidated": self.labels_invalidated,
            "active_labels": int(array.sum()) if sizes else 0,
            "labels_per_state_mean": float(array.mean()) if sizes else 0.0,
            "labels_per_state_p95": float(np.percentile(array, 95)) if sizes else 0.0,
            "labels_per_state_max": int(array.max()) if sizes else 0,
            "states_with_multiple_labels": int(sum(1 for s in sizes if s > 1)),
            "memory_proxy": self.labels_admitted,
        }


class ParetoFrontier:
    """Non-dominated `(g, remaining_energy)` labels per structural state.

    Replaces `best_g[structural_key] = scalar`. A label is never deleted for
    being costlier alone, nor for being emptier alone -- only for being no better
    in both coordinates.
    """

    def __init__(self) -> None:
        self.labels: dict[tuple, list[ResourceLabel]] = {}
        self.by_id: dict[int, ResourceLabel] = {}
        self.stats = FrontierStats()
        self._next_id = 0

    # ------------------------------------------------------------------ #
    def offer(self, structural_key: tuple, g_cost: float,
              remaining_energy: float, node: Any, insertion_counter: int,
              parent_label_id: int | None = None) -> ResourceLabel | None:
        """Admit a new label, or return None if it is redundant.

        Redundancy uses a WEAK test -- an existing label that is at least as good
        in both coordinates, ties included -- while invalidation uses the strict
        `dominates`. The asymmetry is deliberate: with unbounded energy every
        label has `E = inf`, so the weak test reduces to `existing.g <= new.g`,
        which is exactly the legacy `best_g` duplicate rule. Without it, two
        equal-cost arrivals would both survive and the infinite-energy case would
        stop reproducing Stage 10-A/B1.
        """
        self.stats.labels_offered += 1
        bucket = self.labels.setdefault(structural_key, [])

        for existing in bucket:
            if not existing.active:
                continue
            if (existing.g_cost <= g_cost + COST_TOL
                    and existing.remaining_energy >= remaining_energy - ENERGY_TOL):
                self.stats.labels_rejected += 1
                return None

        label = ResourceLabel(
            label_id=self._next_id, structural_key=structural_key,
            g_cost=float(g_cost), remaining_energy=float(remaining_energy),
            node=node, insertion_counter=int(insertion_counter),
            parent_label_id=parent_label_id)
        self._next_id += 1

        for existing in bucket:
            if existing.active and dominates(label, existing):
                # Lazy invalidation only: heap entries are skipped when popped.
                existing.active = False
                self.stats.labels_invalidated += 1

        bucket.append(label)
        self.by_id[label.label_id] = label
        self.stats.labels_admitted += 1
        return label

    # ------------------------------------------------------------------ #
    def active_labels(self, structural_key: tuple) -> list[ResourceLabel]:
        return [lab for lab in self.labels.get(structural_key, ()) if lab.active]

    def frontier_size(self, structural_key: tuple) -> int:
        return len(self.active_labels(structural_key))

    def get(self, label_id: int) -> ResourceLabel:
        return self.by_id[label_id]

    def is_live(self, label_id: int) -> bool:
        label = self.by_id.get(label_id)
        return bool(label is not None and label.active and not label.expanded)

    def mark_expanded(self, label_id: int) -> None:
        self.by_id[label_id].expanded = True

    def __len__(self) -> int:
        return len(self.by_id)

    def __iter__(self) -> Iterator[ResourceLabel]:
        return iter(self.by_id.values())

    def as_dict(self) -> dict[str, Any]:
        return self.stats.as_dict(self)
