"""
transformer/feature_schema.py
-----------------------------
The single definition of what `h_theta` sees. Training and deployment both read
it; neither owns a copy.

Stage      : 9-A' (v2), 9-A (v1, frozen)
Status     : IMPLEMENTED.

Why this file exists
--------------------
Stage 10-A found the learned heuristic making the search 7x worse while
reproducing its own validation metrics exactly. The cause was not the labels,
the checkpoint, the provider or the integration: it was the **feature set**.

`energy_ratio` spanned only 0.200-0.298 in training because Stage 8 sampled
`remaining_energy = reserve + straight_line_bound * factor`, and a real planner
starts at 1.0. A feature the target provably does not depend on, with support
that excludes the deployment regime, is the worst of both worlds -- the network
learned to lean on it, and then never saw its deployment value.

Three separate defects show up in the v1 audit, and all three are fixed here:

1. **Non-causal inputs.** Tier-A labels come from a reverse Dijkstra that takes
   neither energy nor time as arguments, run with the movers disabled. So
   `energy_ratio`, `time_norm`, `mover_count_near`, `mover_min_distance_norm`
   and `swept_blocked` cannot influence the target. They are noise with respect
   to it -- expensively acquired noise, since the last four also make the
   per-node cache useless by depending on the path.
2. **Zero-variance inputs.** `payload_ratio`, `mission_state_code`,
   `reserve_ratio` and `swept_blocked` are literally constant across all 200 000
   training rows. They carry no information and cost input width.
3. **A missing causal input, and the important one.** `payload_ratio` is
   constant because Stage 8 computed `payload_kg / max(payload_kg, 1e-6)`, which
   is 1.0 for every payload. So the *payload-sensitive* heuristic has never had
   a payload input -- while payload was swept 0-5 kg and `h*` scales with mass
   through the energy term. v2 computes it against the real payload capacity,
   from the `payload` column already stored in every shard.

No label, target, weight or solver is touched. v2 is a projection of the
existing 200 000 exact rows plus one arithmetic correction that uses a column
those rows already carry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "FEATURE_DEPENDENCY_V2",
    "dependency_blocks",
    "FEATURE_SCHEMA_V1",
    "FEATURE_SCHEMA_V2",
    "SCHEMA_REGISTRY",
    "FeatureSchema",
    "DROPPED_V2",
    "drop_reason",
    "project_v1_to_v2",
    "payload_capacity_from_config",
]


@dataclass(frozen=True)
class FeatureSchema:
    """A named, versioned, ordered list of model inputs."""

    version: str
    names: tuple[str, ...]

    @property
    def dim(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "dim": self.dim,
                "names": list(self.names)}


#: The Stage 9-A schema. FROZEN -- every v1 checkpoint is bound to it, and it is
#: kept so those checkpoints stay loadable and comparable.
FEATURE_SCHEMA_V1 = FeatureSchema(
    version="v1",
    names=(
        "x_norm", "y_norm", "z_norm",
        "dx_norm", "dy_norm", "dz_norm",
        "euclid_norm",
        "energy_ratio", "payload_ratio", "mission_state_code", "time_norm",
        "heading_x", "heading_y", "heading_z", "is_root",
        "goal_x_norm", "goal_y_norm", "goal_z_norm",
        "home_x_norm", "home_y_norm", "home_z_norm",
        "home_distance_norm", "reserve_ratio",
        "risk", "wind_x", "wind_y", "wind_z", "wind_along_goal",
        "clearance_voxels", "mover_count_near", "mover_min_distance_norm",
        "swept_blocked",
    ),
)

#: STATIC_CAUSAL_FEATURE_SCHEMA_V2 -- 25 inputs, every one of which the Tier-A
#: target can actually depend on, and every one determined by
#: `(voxel, incoming heading)` plus per-query constants.
FEATURE_SCHEMA_V2 = FeatureSchema(
    version="v2_static",
    names=(
        "x_norm", "y_norm", "z_norm",
        "dx_norm", "dy_norm", "dz_norm",
        "euclid_norm",
        # Corrected: payload / payload_capacity, not payload / payload. Mass sets
        # the energy of every edge, so this is the most causal input in the list
        # and v1 did not have it.
        "payload_ratio",
        "heading_x", "heading_y", "heading_z", "is_root",
        "goal_x_norm", "goal_y_norm", "goal_z_norm",
        "home_x_norm", "home_y_norm", "home_z_norm",
        "home_distance_norm",
        "risk", "wind_x", "wind_y", "wind_z", "wind_along_goal",
        "clearance_voxels",
    ),
)

SCHEMA_REGISTRY: dict[str, FeatureSchema] = {
    FEATURE_SCHEMA_V1.version: FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2.version: FEATURE_SCHEMA_V2,
}

#: Why each v1 input is absent from v2. Written down per feature because "we
#: dropped the ones that hurt" is not a reason.
DROPPED_V2: dict[str, str] = {
    "energy_ratio": (
        "NON-CAUSAL for Tier A and NARROW SUPPORT. `reverse_cost_to_go()` takes "
        "no energy argument, so the exact label cannot depend on it; Stage 8 "
        "measured cost identical to 12 decimals above the battery threshold and "
        "non-existent below it, i.e. energy gates a route, it does not price "
        "one. Training support was 0.200-0.298 against a deployment value of "
        "1.0, which is what made the v1 model over-estimate by 2.9x in search."
    ),
    "reserve_ratio": (
        "ZERO VARIANCE (0.2000 exactly, variance 9e-16) and non-causal for the "
        "same reason as energy_ratio. A constant input is width, not information."
    ),
    "time_norm": (
        "NON-CAUSAL for Tier A. The labels were generated with the movers "
        "disabled and the step cost has no time term, so arrival time cannot "
        "change the remaining cost. It is also PATH-DEPENDENT, which is what "
        "makes a per-node cache useless: two routes reaching one voxel almost "
        "never share a time."
    ),
    "mission_state_code": (
        "ZERO VARIANCE -- every Stage 9 row is DELIVERY. The distinction it was "
        "meant to carry (payload mass counts on the outbound leg only) is "
        "carried by the corrected payload_ratio instead."
    ),
    "mover_count_near": (
        "NON-CAUSAL for Tier A. Kept out on the SOLVER's semantics, not on "
        "cache grounds: `reverse_cost_to_go` runs with dynamic_mode='ignore', "
        "so no mover ever influenced a Tier-A label. Both mover features are "
        "also evaluated at the node's arrival time and are therefore "
        "path-dependent. They belong to a Tier-B time-dependent model, where "
        "they would be causal."
    ),
    "mover_min_distance_norm": (
        "NON-CAUSAL for Tier A: the SOLVER ran with dynamic_mode='ignore', so no "
        "mover reached a label. Note it does have real variance (3.8e-3), so it "
        "is dropped for causality, not for being constant, and it is also "
        "path-dependent through the node's arrival time."
    ),
    "swept_blocked": (
        "ZERO VARIANCE and non-causal: the Tier-A reverse search disables the "
        "dynamic mask, so `checker.dynamic_bytes` is None and this feature is "
        "0.0 on all 200 000 rows."
    ),
}


def drop_reason(name: str) -> str:
    return DROPPED_V2[name]


def payload_capacity_from_config(cfg: Mapping[str, Any]) -> float:
    capacity = float(((cfg.get("uav", {}) or {}).get("payload", {}) or {})
                     .get("capacity", 5.0))
    if capacity <= 0.0:
        raise ValueError(f"uav.payload.capacity must be > 0, got {capacity}")
    return capacity


def project_v1_to_v2(
    v1_inputs: NDArray[np.float32],
    payload_kg: NDArray[np.float32],
    payload_capacity: float,
) -> NDArray[np.float32]:
    """Build v2 inputs from stored v1 inputs plus the stored `payload` column.

    A projection, not a regeneration: every kept column is copied verbatim from
    the row it already occupied, and the single corrected column is recomputed
    from `payload`, which every shard already carries. No target, label, seed or
    split is touched.
    """
    v1 = np.asarray(v1_inputs, dtype=np.float32)
    if v1.shape[1] != FEATURE_SCHEMA_V1.dim:
        raise ValueError(
            f"expected {FEATURE_SCHEMA_V1.dim} v1 columns, got {v1.shape[1]}")
    out = np.empty((v1.shape[0], FEATURE_SCHEMA_V2.dim), dtype=np.float32)
    for target, name in enumerate(FEATURE_SCHEMA_V2.names):
        if name == "payload_ratio":
            out[:, target] = (np.asarray(payload_kg, dtype=np.float32)
                              / np.float32(payload_capacity))
        else:
            out[:, target] = v1[:, FEATURE_SCHEMA_V1.index(name)]
    return out


# --------------------------------------------------------------------------- #
# v2 dependency audit -- what each input actually varies with
# --------------------------------------------------------------------------- #
#: How each v2 feature depends on the search state, WITHIN one `plan()` call.
#:
#:   query   fixed for the whole query (goal, home, payload, map scale)
#:   voxel   a function of the node's voxel only, given the query constants
#:   heading a function of the incoming heading only
#:   both    a function of voxel AND heading jointly
#:
#: The result that matters for deployment: **`both` is empty**. No v2 feature
#: couples voxel and heading, so the 25-vector decomposes into three independent
#: blocks that can each be computed once -- 14 voxel values memoised per voxel,
#: 4 heading values in a 27-row lookup table, and 7 query constants. The hot
#: loop then assembles a successor by gathering rows rather than recomputing
#: distances, dot products and clearance for every one of ~26 successors.
#:
#: Energy, time and dynamic movers appear nowhere: Stage 9-A' removed them as
#: non-causal for Tier A, and a test keeps them out.
FEATURE_DEPENDENCY_V2: dict[str, str] = {
    "x_norm": "voxel", "y_norm": "voxel", "z_norm": "voxel",
    "dx_norm": "voxel", "dy_norm": "voxel", "dz_norm": "voxel",
    "euclid_norm": "voxel",
    "payload_ratio": "query",
    "heading_x": "heading", "heading_y": "heading", "heading_z": "heading",
    "is_root": "heading",
    "goal_x_norm": "query", "goal_y_norm": "query", "goal_z_norm": "query",
    "home_x_norm": "query", "home_y_norm": "query", "home_z_norm": "query",
    "home_distance_norm": "voxel",
    "risk": "voxel",
    "wind_x": "voxel", "wind_y": "voxel", "wind_z": "voxel",
    "wind_along_goal": "voxel",
    "clearance_voxels": "voxel",
}


def dependency_blocks() -> dict[str, tuple[str, ...]]:
    """v2 feature names grouped by dependency class, in schema order."""
    out: dict[str, list[str]] = {"query": [], "voxel": [], "heading": [], "both": []}
    for name in FEATURE_SCHEMA_V2.names:
        out[FEATURE_DEPENDENCY_V2[name]].append(name)
    return {k: tuple(v) for k, v in out.items()}
