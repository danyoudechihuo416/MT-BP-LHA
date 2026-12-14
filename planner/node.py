"""
planner/node.py
---------------
Search node of the constraint-aware 3D planner.

Stage      : 4
Status     : IMPLEMENTED.

    Node = (x, y, z, remaining_energy, payload_weight, mission_state)
           + g_cost, h_cost, f_cost, parent

Why energy and payload belong in the STATE rather than in a post-hoc filter: the
cheapest route to a voxel is not necessarily the one that leaves the most energy
in the battery (a detour with a tailwind can arrive later but fuller), and the
return-feasibility constraint is a function of the energy left at that voxel. A
planner that carried only (x, y, z) would have to re-derive the energy after the
fact and could return a path it cannot actually fly.

`payload_weight` and `mission_state` are constant within one leg -- they change
only when cargo is dropped -- but they are part of the state anyway so that the
same node type serves the delivery leg, the return leg, and (Stage 8) the
cost-to-go labels that the heuristic Transformer learns from.

The closed set is keyed on `SearchNode.key`, which discretises the continuous
energy dimension into `planner.common.energy_state_bins` buckets. Without that
binning two arrivals differing by a milliwatt-hour would count as distinct states
and the search would never close.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from uav.uav_state import MissionState

__all__ = [
    "HEADINGS",
    "HEADING_START",
    "Index",
    "SearchNode",
    "heading_index",
    "path_indices",
    "reconstruct_path",
]

Index = tuple[int, int, int]

#: Phases a node may be in. Delivery carries cargo, return does not.
PLANNING_PHASES: tuple[MissionState, ...] = (MissionState.DELIVERY, MissionState.RETURN)


def _build_headings() -> tuple[Index, ...]:
    return tuple(
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx or dy or dz
    )


#: The 26 unit steps in a FIXED order. This ordering is written into every Stage 8
#: shard's `heading` column, so changing it silently reinterprets existing labels.
HEADINGS: tuple[Index, ...] = _build_headings()

#: The state of a node with no incoming edge. It is a distinct 27th value, not one
#: of the 26 directions, and that distinction is load-bearing: the first step of a
#: plan is never charged a turn, so pretending the root arrived along some
#: direction would invent a turn penalty that the search does not pay.
HEADING_START: int = len(HEADINGS)

_HEADING_INDEX: dict[Index, int] = {delta: i for i, delta in enumerate(HEADINGS)}


def heading_index(delta: Index | None) -> int:
    """Index of a unit step, or `HEADING_START` for "arrived by no edge"."""
    return HEADING_START if delta is None else _HEADING_INDEX[delta]


@dataclass(slots=True)
class SearchNode:
    """One state in the 3D search graph."""

    index: Index
    remaining_energy: float = float("inf")
    payload_weight: float = 0.0
    mission_state: MissionState = MissionState.DELIVERY
    g_cost: float = 0.0
    h_cost: float = 0.0
    parent: "SearchNode | None" = None
    # accumulated physical quantities along the path to this node
    time_s: float = 0.0
    distance_m: float = 0.0
    energy_wh: float = 0.0
    risk_accum: float = 0.0
    # discretisation, injected by the planner so `key` stays self-contained
    energy_bins: int = 1
    energy_capacity: float = 0.0
    mass_bins: int = 1
    payload_capacity: float = 1.0

    def __post_init__(self) -> None:
        if self.mission_state not in PLANNING_PHASES:
            raise ValueError(
                f"mission_state must be DELIVERY or RETURN for planning, "
                f"got {self.mission_state}"
            )
        if self.payload_weight < 0.0:
            raise ValueError(f"payload_weight must be >= 0, got {self.payload_weight}")

    # ------------------------------------------------------------------ #
    # costs
    # ------------------------------------------------------------------ #
    @property
    def f_cost(self) -> float:
        """f(n) = g(n) + h(n). Stage 10 swaps h for h_theta and nothing else changes."""
        return self.g_cost + self.h_cost

    def __lt__(self, other: "SearchNode") -> bool:
        """Order for the open list: lowest f, ties broken towards the goal."""
        if self.f_cost != other.f_cost:
            return self.f_cost < other.f_cost
        return self.h_cost < other.h_cost

    # ------------------------------------------------------------------ #
    # identity
    # ------------------------------------------------------------------ #
    @property
    def energy_bin(self) -> int:
        """Bucket index of the remaining energy, or 0 when energy is unbounded."""
        if self.energy_bins <= 1 or self.energy_capacity <= 0.0:
            return 0
        if self.remaining_energy == float("inf"):
            return self.energy_bins - 1
        ratio = max(0.0, min(1.0, self.remaining_energy / self.energy_capacity))
        return min(self.energy_bins - 1, int(ratio * self.energy_bins))

    @property
    def mass_bin(self) -> int:
        """Bucket index of the carried mass (constant within a leg by default)."""
        if self.mass_bins <= 1 or self.payload_capacity <= 0.0:
            return 0
        ratio = max(0.0, min(1.0, self.payload_weight / self.payload_capacity))
        return min(self.mass_bins - 1, int(ratio * self.mass_bins))

    @property
    def phase_code(self) -> int:
        return PLANNING_PHASES.index(self.mission_state)

    @property
    def key(self) -> tuple[int, int, int, int, int, int]:
        """Closed-set identity: voxel + energy bucket + mass bucket + phase.

        This is the LEGACY key, and it is deliberately unchanged: every published
        Stage-4 expansion count was measured under it. It is not a complete Markov
        state while `w_turn > 0` -- see `heading_key` and
        `docs/STAGE8_5_STATE_CONSISTENCY.md`.
        """
        return (*self.index, self.energy_bin, self.mass_bin, self.phase_code)

    @property
    def heading_key(self) -> tuple[int, int, int, int, int, int, int]:
        """The legacy key plus the incoming heading -- the corrected identity.

        With a non-zero turn penalty the cost of LEAVING a voxel depends on how
        the UAV arrived, so two arrivals on different headings are genuinely
        different states. Closing them as one is what makes the legacy search
        return sub-optimal paths on roughly 40% of scenarios.
        """
        return (*self.key, heading_index(self.direction_from_parent()))

    # ------------------------------------------------------------------ #
    # derived quantities
    # ------------------------------------------------------------------ #
    @property
    def total_mass_offset(self) -> float:
        """Mass the UAV carries beyond its own airframe, kg."""
        return self.payload_weight if self.mission_state is MissionState.DELIVERY else 0.0

    @property
    def depth(self) -> int:
        """Number of edges from the start node."""
        count = 0
        node: SearchNode | None = self.parent
        while node is not None:
            count += 1
            node = node.parent
        return count

    def ancestors(self) -> Iterator["SearchNode"]:
        node = self.parent
        while node is not None:
            yield node
            node = node.parent

    def direction_from_parent(self) -> tuple[int, int, int] | None:
        """Unit step that led to this node, used for the turn penalty."""
        if self.parent is None:
            return None
        return (
            self.index[0] - self.parent.index[0],
            self.index[1] - self.parent.index[1],
            self.index[2] - self.parent.index[2],
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "index": list(self.index),
            "remaining_energy_wh": round(self.remaining_energy, 3)
            if self.remaining_energy != float("inf")
            else None,
            "payload_weight_kg": round(self.payload_weight, 3),
            "mission_state": self.mission_state.value,
            "g_cost": round(self.g_cost, 4),
            "h_cost": round(self.h_cost, 4),
            "f_cost": round(self.f_cost, 4),
            "time_s": round(self.time_s, 2),
            "distance_m": round(self.distance_m, 2),
            "energy_wh": round(self.energy_wh, 3),
        }

    def __repr__(self) -> str:
        return (
            f"SearchNode({self.index}, {self.mission_state.value}, "
            f"payload={self.payload_weight:.2f} kg, "
            f"g={self.g_cost:.2f}, h={self.h_cost:.2f}, f={self.f_cost:.2f})"
        )


def reconstruct_path(node: SearchNode) -> list[SearchNode]:
    """Walk the parent chain from the start node to `node`."""
    chain: list[SearchNode] = []
    current: SearchNode | None = node
    while current is not None:
        chain.append(current)
        current = current.parent
    chain.reverse()
    return chain


def path_indices(node: SearchNode) -> list[Index]:
    """Voxel indices from the start node to `node`."""
    return [step.index for step in reconstruct_path(node)]
