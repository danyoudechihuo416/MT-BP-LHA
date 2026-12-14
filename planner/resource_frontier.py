"""
planner/resource_frontier.py
----------------------------
Shared resource-label infrastructure for every formal finite-battery search.

Stage      : 10-B2 correctness closure (section 7).
Status     : IMPLEMENTED.

Why this module exists
----------------------
Stage 10-B2.1 proved that a scalar `best_g[structural_key]` duplicate test is
unsound under a finite battery, and fixed it inside `planner/bounded_focal.py`.
That left an unfair comparison waiting to happen: if Bounded-Focal used Pareto
labels while Corrected A*, Weighted A* and Direct BP-LHA* kept the scalar test,
a fresh finite-battery validation would be measuring duplicate-handling
correctness, not search strategy.

So the frontier is infrastructure, not a Bounded-Focal feature. Exactly one
implementation of `ResourceStructuralKey`, `ResourceLabel`, `dominates`, `offer`,
lazy invalidation and frontier statistics exists, and every formal method calls
it. There are deliberately no second copies to drift apart.

Relationship to `planner/resource_labels.py`
--------------------------------------------
`resource_labels` owns the dominance theorem, its tolerances and its scope guard,
and is where the proof is written down. This module owns the STATE IDENTITY that
the labels hang on, and is the import site for search code. Nothing is
reimplemented here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from planner.node import heading_index
from planner.resource_labels import (COST_TOL, ENERGY_TOL,
                                     RESOURCE_SAFE_DYNAMIC_MODES, FrontierStats,
                                     ParetoFrontier, ResourceLabel,
                                     assert_resource_scope, dominates)

if TYPE_CHECKING:  # pragma: no cover
    from planner.node import SearchNode

__all__ = [
    "COST_TOL",
    "ENERGY_TOL",
    "RESOURCE_SAFE_DYNAMIC_MODES",
    "FrontierStats",
    "ParetoFrontier",
    "ResourceLabel",
    "assert_resource_scope",
    "dominates",
    "structural_key_of",
]


def structural_key_of(node: "SearchNode", heading_keyed: bool) -> tuple:
    """ResourceStructuralKey: voxel + phase (+ heading). NO energy bin.

    `energy_bin` is deliberately absent -- carrying it is what made the identity
    non-Markov, because with the shipped `energy_state_bins: 1` a single bin
    spans the whole 520 Wh battery and merges states with different futures.
    Energy lives on the LABEL instead, where dominance can reason about it.

    `mass_bin` is absent because payload and phase are query-constant within one
    `plan()`, which the Stage 10-B2.1 state-sufficiency audit checked and
    `test_payload_and_phase_are_query_constant` pins.
    """
    if heading_keyed:
        return (*node.index, node.phase_code,
                heading_index(node.direction_from_parent()))
    return (*node.index, node.phase_code)
