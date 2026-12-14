"""
task_planning/geometry_features.py
----------------------------------
Stage 15: the frozen 14-feature online pairwise geometry vector.

Schema frozen at `experiments/manifests/stage15_feature_schema.json`
(`330b155dd5b2115f`) BEFORE any training or label generation.

Two rules govern every entry, and both come from measurement rather than taste:

1. **No absolute world coordinate.** Stage 15's audit measured the Stage 7
   allocator receiving a normalised UAV altitude of **+239.7** in Chongqing
   against **+0.0** in Shanghai, because the real-city datum places Chongqing's
   ground at 195-260 m while `uav_mean[2]=5.0, uav_std[2]=1.0` were fitted on
   synthetic maps with `origin_z = 0`. The city ordering of that shift is
   identical to the city ordering of Stage 14's performance reversal. So every
   feature here is a difference, a ratio, or an AGL-relative quantity.

2. **Causal at allocation time.** Nothing reads an executed route, a realised
   delivery outcome or a planner result. A1 and `E_rev` are excluded outright --
   measured at 142 s and 89 s per scenario against a 24.99 ms allocator
   inference, they are `TOO_EXPENSIVE_FOR_ONLINE_INPUT` and permitted only as
   offline teachers.

Energy uses `EnergyModel.edge_energy(..., wind=None)` -- the SAME frozen call
`ConstraintChecker.return_energy_estimate` and `PathPlanner._vertical_leg`
already make. No new physics is introduced by this module.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

#: The Stage 15 section-9 schema, `330b155dd5b2115f`. RETAINED VERBATIM as
#: historical provenance: it is the schema the proxy audit ran under, and
#: `pair_features` still computes exactly these 14 values so that audit
#: reproduces bit-for-bit.
FEATURE_NAMES_V1 = (
    "horizontal_distance_norm",
    "euclidean_distance_norm",
    "signed_altitude_difference_agl_norm",
    "climb_demand_ratio",
    "descent_demand_ratio",
    "travel_time_proxy_norm",
    "energy_proxy_ratio",
    "battery_slack_proxy",
    "deadline_slack_proxy",
    "projected_wind_proxy",
    "corridor_terrain_relief_norm",
    "corridor_obstructed_fraction",
    "task_clearance_norm",
    "payload_mass_ratio",
)
FEATURE_NAMES = FEATURE_NAMES_V1          # historical alias, do not repoint
FEATURE_DIM = len(FEATURE_NAMES_V1)
CORRIDOR_SAMPLES = 16

#: ---- v2, frozen at the Stage 15 PRE-TRAINING FREEZE ---------------------- #
#: Three removals, each on a MECHANICAL or SEMANTIC ground measured over the
#: 1 080 audited pairs. No feature was removed for low correlation, small
#: apparent importance, or because a model scored better without it, and no
#: target dimension was chosen in advance.
REMOVED_V2: dict[str, dict[str, str]] = {
    "battery_slack_proxy": {
        "classification": "REMOVE_EXACT_DUPLICATE",
        "duplicate_of": "energy_proxy_ratio",
        "evidence": "Pearson r = -1.000000000000 over 1080 pairs",
        "why": (
            "(remaining - energy_proxy - reserve) / capacity is an affine "
            "function of energy_proxy_ratio whenever remaining energy and "
            "reserve are shared across the fleet, which the scenario "
            "construction guarantees -- every UAV starts at the same charge. "
            "energy_proxy_ratio is kept as the representative because it is "
            "the primitive the other is derived FROM, and because keeping a "
            "feature named battery_slack invites exactly the misuse the "
            "freeze forbids: it is NOT a feasibility test."),
        "information_retained_in": (
            "the UAV token still carries soc and remaining capacity, so "
            "nothing about the battery leaves the model input"),
        "not_duplicate_if": (
            "a future protocol starts UAVs at DIFFERING charge. The "
            "duplication is a property of the initial-state policy, not of "
            "the definition."),
    },
    "deadline_slack_proxy": {
        "classification": "REMOVE_EXACT_DUPLICATE",
        "duplicate_of": "travel_time_proxy_norm",
        "evidence": "Pearson r = -1.000000000000 over 1080 pairs",
        "why": (
            "(deadline - release - t_proxy) / horizon is an affine function "
            "of travel_time_proxy_norm whenever deadline and release time are "
            "shared across the tasks of a scenario, which they are."),
        "information_retained_in": (
            "the task token carries release_time and deadline directly"),
        "not_duplicate_if": "tasks carry differing release times or deadlines",
    },
    "task_clearance_norm": {
        "classification": "REMOVE_ARCHITECTURALLY_NULL",
        "rule": "B",
        "evidence": (
            "constant across all 12 pairs in 90 of 90 audited scenarios; "
            "8 distinct values in the entire audit"),
        "why": (
            "agl_task / band involves the TASK ALONE -- the UAV appears "
            "nowhere in it. It is a per-token quantity wearing a pairwise "
            "feature's coat. Under rule B the same information already sits "
            "in the base task token, which under the M2b/M3 coordinate repair "
            "carries the task's AGL height directly; band is "
            "scenario-constant, so the two differ by a scenario-constant "
            "factor and carry the same ordering."),
        "depends_on": (
            "the coordinate repair. Under M2's absolute-z tokens rule B would "
            "NOT hold -- but M2 receives no geometry vector at all, so the "
            "removal is sound for every model that sees phi."),
    },
}

#: Kept although constant within every audited scenario. Rule A fails -- it is a
#: DIFFERENCE of two tokens and is not pair-invariant by definition; it is
#: constant only because the placement policy puts every task at one AGL and
#: every UAV at another. Rule B fails -- the base tokens carry the two
#: altitudes separately, and forming their difference is exactly the pairwise
#: combination the allocator has no stage to compute (section 1 of the
#: protocol). And phi passes through a NONLINEAR MLP, where a
#: scenario-constant input still modulates the response to the pair-varying
#: ones, so it is not architecturally null either. The freeze's default
#: therefore applies: retain.
KEPT_SCENARIO_CONTEXT_V2 = ("signed_altitude_difference_agl_norm",)

#: Kept DESPITE r = 0.9991 with each other. The freeze bars removal on
#: correlation, and 0.9991 is not 1.000000000000: a 3-D distance and a
#: horizontal distance differ exactly when a leg is vertical, which is the
#: case a payload-sensitive allocator most needs to see.
KEPT_DESPITE_COLLINEARITY_V2 = ("horizontal_distance_norm",
                                "euclidean_distance_norm")

FEATURE_NAMES_V2 = tuple(n for n in FEATURE_NAMES_V1 if n not in REMOVED_V2)
FEATURE_DIM_V2 = len(FEATURE_NAMES_V2)
V2_FROM_V1_INDICES = tuple(FEATURE_NAMES_V1.index(n) for n in FEATURE_NAMES_V2)

#: ---- v3, the OBSERVABILITY amendment ------------------------------------- #
#: The v2 vector is invariant to the dynamic swept mask, while the teacher and
#: the planner both depend on it: removing 12 dynamic obstacles from a Shenzhen
#: scenario cleared 9 189 masked voxels and moved every one of the 11 features
#: by exactly 0.000e+00. The training label therefore depended on a causal
#: variable hidden from the model. These append the minimum dynamic
#: accessibility information that exposes it. A third was specified, built and
#: then removed on a proof -- see `REMOVED_V3`.
#:
#: **Neither runs a search.** Each is a count over the LOCAL legal transitions
#: of a single voxel, or over the corridor samples the v1 schema already takes.
DYNAMIC_FEATURE_NAMES_V3 = (
    "dynamic_egress_block_fraction",
    "dynamic_corridor_block_fraction",
)
#: Specified, implemented, audited and then removed on a PROOF -- not on a
#: correlation and not on a model result.
#:
#: The planner tests the swept mask on an edge's TARGET voxel, so for an
#: incoming edge `u -> t` the test is `mask[t]`: the fraction of statically
#: legal incoming transitions that the mask blocks is `1.0` if the terminal is
#: masked and `0.0` otherwise. But `AStar3D._resolve` admits a voxel only
#: through `ConstraintChecker.is_valid_voxel`, which ALREADY excludes masked
#: voxels (`is_dynamic_free_fast`). A resolved terminal therefore cannot be
#: masked, and the quantity is identically `0.0` by construction.
#:
#: Measured, as a check on the proof rather than as its basis: identically
#: 0.000000 over 18 development scenarios in all three training cities -- one
#: distinct value, zero standard deviation everywhere -- and 0 of 60 resolved
#: terminals masked.
#:
#: The same asymmetry is why `dynamic_egress_block_fraction` is the feature
#: that matters: a GOAL is snapped away from the mask, a START is not, so a
#: depot can sit on an unmasked voxel whose every legal out-edge is masked.
#: That is exactly the sealed depot this amendment exists for.
REMOVED_V3 = {
    "dynamic_ingress_block_fraction": {
        "classification": "REMOVE_PROVABLY_CONSTANT",
        "proof": ("the planner tests the mask on an edge target, so the "
                  "quantity is 1.0 iff the resolved terminal is masked; "
                  "is_valid_voxel gates resolution and already excludes masked "
                  "voxels, so it is identically 0.0"),
        "measured": ("0.000000 on every pair of 18 development scenarios "
                     "across all three training cities; 0 of 60 resolved "
                     "terminals masked"),
        "not_removed_for": ["correlation", "model performance", "a target count"],
    },
}
FEATURE_NAMES_V3 = FEATURE_NAMES_V2 + DYNAMIC_FEATURE_NAMES_V3
FEATURE_DIM_V3 = len(FEATURE_NAMES_V3)

__all__ = ["FEATURE_NAMES", "FEATURE_NAMES_V1", "FEATURE_NAMES_V2",
           "FEATURE_NAMES_V3", "DYNAMIC_FEATURE_NAMES_V3", "REMOVED_V3",
           "DYNAMIC_TIME_CONVENTION",
           "FEATURE_DIM", "FEATURE_DIM_V2", "FEATURE_DIM_V3",
           "V2_FROM_V1_INDICES",
           "REMOVED_V2", "KEPT_SCENARIO_CONTEXT_V2",
           "KEPT_DESPITE_COLLINEARITY_V2", "CORRIDOR_SAMPLES",
           "GeometryContext", "pair_features", "batch_features",
           "pair_features_v2", "batch_features_v2",
           "pair_features_v3", "batch_features_v3",
           "local_edge_census"]


class GeometryContext:
    """Everything query-constant for one scenario, resolved once.

    Built per scenario rather than per pair because the map, the energy model
    and the airspace band do not vary within an allocation step, and rebuilding
    them per pair is what would make a "cheap" proxy expensive.
    """

    def __init__(self, voxel_map: Any, checker: Any, energy_model: Any,
                 min_agl: float, max_altitude: float,
                 battery_capacity_wh: float, reserve_wh: float,
                 cruise_speed: float, deadline_horizon_s: float,
                 payload_capacity_kg: float,
                 wind_reference_speed: float = 20.0,
                 search: Any = None, transition: Any = None,
                 t0: float = 0.0) -> None:
        self.map = voxel_map
        self.checker = checker
        self.energy_model = energy_model
        # v3 only. Left None by v1/v2 callers, and the v3 features RAISE rather
        # than quietly returning zeros -- a dynamic feature that silently reads
        # "nothing is blocked" is worse than no feature at all.
        self.search = search
        self.transition = transition
        self.t0 = float(t0)
        self._resolved: dict[tuple[float, float, float], Any] = {}
        self._egress: dict[Any, float] = {}
        self._ingress: dict[Any, float] = {}
        spec = voxel_map.spec
        self.voxel = float(spec.voxel_size)
        self.size_x, self.size_y = float(spec.size_x), float(spec.size_y)
        self.diag_xy = float(np.hypot(self.size_x, self.size_y)) or 1.0
        # The ALTITUDE BAND, not the absolute ceiling: a band is comparable
        # across cities, an absolute ceiling is exactly what broke Stage 14.
        self.band = max(float(max_altitude) - float(spec.origin[2]), self.voxel)
        self.diag_3d = float(np.sqrt(self.diag_xy ** 2 + self.band ** 2)) or 1.0
        self.min_agl = float(min_agl)
        self.capacity_wh = max(float(battery_capacity_wh), 1e-9)
        self.reserve_wh = float(reserve_wh)
        self.cruise_speed = max(float(cruise_speed), 1e-6)
        self.deadline_horizon = max(float(deadline_horizon_s), 1e-6)
        self.payload_capacity = max(float(payload_capacity_kg), 1e-9)
        self.wind_reference = max(float(wind_reference_speed), 1e-6)

    # ------------------------------------------------------------------ #
    def terrain_at(self, x: float, y: float) -> float:
        index = self.map.world_to_index((x, y, self.map.spec.origin[2]))
        return float(self.map.terrain_height_at((int(index[0]), int(index[1]))))

    def _corridor(self, a: np.ndarray, b: np.ndarray):
        """Sample the straight segment, uniformly, endpoints included."""
        ts = np.linspace(0.0, 1.0, CORRIDOR_SAMPLES)
        return [a + t * (b - a) for t in ts]


def pair_features(ctx: GeometryContext, uav: Any, task: Any) -> np.ndarray:
    """The 14 frozen features for one (UAV, task) pair."""
    p_u = np.asarray(uav.position, dtype=np.float64).reshape(3)
    p_t = np.asarray(task.location, dtype=np.float64).reshape(3)

    d_xy = float(np.hypot(p_t[0] - p_u[0], p_t[1] - p_u[1]))
    d_3d = float(np.linalg.norm(p_t - p_u))

    # AGL, never absolute altitude.
    agl_u = p_u[2] - ctx.terrain_at(p_u[0], p_u[1])
    agl_t = p_t[2] - ctx.terrain_at(p_t[0], p_t[1])
    d_agl = agl_t - agl_u

    denom = max(d_xy, ctx.voxel)
    climb = max(0.0, p_t[2] - p_u[2]) / denom
    descent = max(0.0, p_u[2] - p_t[2]) / denom

    time_proxy = d_3d / ctx.cruise_speed

    mass = float(uav.empty_mass) + float(task.payload_weight)
    energy_wh = float(ctx.energy_model.edge_energy(
        p_u, p_t, mass, wind=None).energy_wh)

    remaining = float(getattr(uav, "remaining_energy", ctx.capacity_wh))
    battery_slack = (remaining - energy_wh - ctx.reserve_wh) / ctx.capacity_wh

    now = float(getattr(task, "release_time", 0.0))
    deadline = float(min(getattr(task, "deadline", 1e9), 1e9))
    deadline_slack = (deadline - now - time_proxy) / ctx.deadline_horizon

    # --- corridor sampling: wind, relief, obstruction ------------------- #
    heading = (p_t - p_u)
    norm = float(np.linalg.norm(heading))
    unit = heading / norm if norm > 1e-9 else np.zeros(3)
    projected: list[float] = []
    terrain: list[float] = []
    blocked = 0
    samples = ctx._corridor(p_u, p_t)
    for point in samples:
        index = ctx.map.world_to_index(tuple(point))
        ix, iy, iz = (int(index[0]), int(index[1]), int(index[2]))
        try:
            wind = np.asarray(ctx.map.wind_at((ix, iy, iz)), dtype=np.float64)
            projected.append(float(np.dot(wind, unit)))
        except Exception:
            projected.append(0.0)
        terrain.append(ctx.terrain_at(float(point[0]), float(point[1])))
        # the SAME flyable mask the planner uses
        if not bool(ctx.checker.is_flyable_fast(ix, iy, iz)):
            blocked += 1

    wind_proxy = float(np.mean(projected)) / ctx.wind_reference
    relief = (float(np.max(terrain)) - float(np.min(terrain))) / ctx.band
    obstructed = blocked / float(len(samples))
    clearance = agl_t / ctx.band
    payload_ratio = float(task.payload_weight) / ctx.payload_capacity

    return np.array([
        d_xy / ctx.diag_xy,
        d_3d / ctx.diag_3d,
        d_agl / ctx.band,
        climb,
        descent,
        time_proxy / ctx.deadline_horizon,
        energy_wh / ctx.capacity_wh,
        battery_slack,
        deadline_slack,
        wind_proxy,
        relief,
        obstructed,
        clearance,
        payload_ratio,
    ], dtype=np.float64)


def batch_features(ctx: GeometryContext, uavs: Sequence[Any],
                   tasks: Sequence[Any]) -> np.ndarray:
    """`(n_tasks, n_uavs, FEATURE_DIM)` -- the shape the assignment logits use."""
    out = np.zeros((len(tasks), len(uavs), FEATURE_DIM), dtype=np.float64)
    for j, task in enumerate(tasks):
        for i, uav in enumerate(uavs):
            out[j, i] = pair_features(ctx, uav, task)
    return out


# --------------------------------------------------------------------------- #
# v2 -- the frozen training vector
# --------------------------------------------------------------------------- #
def pair_features_v2(ctx: GeometryContext, uav: Any, task: Any) -> np.ndarray:
    """The `FEATURE_DIM_V2` frozen features for one (UAV, task) pair.

    Deliberately a SELECTION from `pair_features`, never a reimplementation:
    every retained feature is then bit-identical to the value the section-9
    audit measured, and there is no second definition to drift.
    """
    return pair_features(ctx, uav, task)[list(V2_FROM_V1_INDICES)]


def batch_features_v2(ctx: GeometryContext, uavs: Sequence[Any],
                      tasks: Sequence[Any]) -> np.ndarray:
    """`(n_tasks, n_uavs, FEATURE_DIM_V2)` -- the shape the geometry bias uses."""
    return batch_features(ctx, uavs, tasks)[:, :, list(V2_FROM_V1_INDICES)]


# --------------------------------------------------------------------------- #
# v3 -- dynamic accessibility, local only, never a search
# --------------------------------------------------------------------------- #
#: The time convention, stated once. Every dynamic quantity below reads the
#: swept mask exactly as `AStar3D.prepare_dynamic(t0, "swept_mask")` installed
#: it -- the same frozen view the planner and the `E_rev` teacher use for this
#: decision, at the allocation instant `t0` and at no other time. Nothing here
#: reads a realised route, an execution outcome, a planner solve result, an
#: `E_rev` value, a `no_path` label or a final assignment.
DYNAMIC_TIME_CONVENTION = (
    "swept mask as installed by prepare_dynamic(t0, 'swept_mask'), evaluated "
    "at the allocation instant t0; no future state and no outcome is read"
)


def _require_dynamic(ctx: "GeometryContext") -> None:
    if ctx.search is None or ctx.transition is None:
        raise ValueError(
            "the v3 dynamic features need `search` and `transition` on the "
            "GeometryContext. Returning a default would report 'nothing is "
            "blocked' on a sealed depot, which is the very failure v3 exists "
            "to fix.")


def _resolve(ctx: "GeometryContext", world: Any):
    """The voxel the SEARCH would use, memoised per scenario."""
    key = tuple(float(v) for v in np.asarray(world, dtype=np.float64).reshape(3))
    if key not in ctx._resolved:
        got = ctx.search._resolve(key, snap=True, t=ctx.t0)
        ctx._resolved[key] = (None if got is None
                              else tuple(int(v) for v in got))
    return ctx._resolved[key]


def _statically_legal(ctx: "GeometryContext", src, delta, diagonal) -> bool:
    """The planner's own edge test, MINUS the dynamic mask.

    Replicated from `AStar3D.plan`'s expansion loop rather than approximated:
    static flyability of the target, corner cutting on each non-zero component,
    and the climb-angle limit. The Stage 10-B2.1 rule applies -- an adjacency
    audit that checks only flyability sees edges the search does not.
    """
    import math as _math

    checker = ctx.checker
    ix, iy, iz = src
    dx, dy, dz = delta
    jx, jy, jz = ix + dx, iy + dy, iz + dz
    if not checker.is_flyable_fast(jx, jy, jz):
        return False
    if checker.config.forbid_corner_cutting and diagonal:
        if dx and not checker.is_free_fast(ix + dx, iy, iz):
            return False
        if dy and not checker.is_free_fast(ix, iy + dy, iz):
            return False
        if dz and not checker.is_free_fast(ix, iy, iz + dz):
            return False
    if checker.config.enforce_climb_angle and dz:
        horizontal = _math.hypot(dx, dy)
        if horizontal > 0.0:
            angle = _math.degrees(_math.atan2(abs(dz), horizontal))
            if angle > checker.config.max_climb_angle_deg + 1e-9:
                return False
    return True


def _masked(ctx: "GeometryContext", voxel) -> bool:
    """Is this voxel blocked by the frozen swept mask?

    The planner tests the mask on the edge TARGET, so this is the whole of its
    dynamic rule under `swept_mask`.
    """
    blocked = ctx.checker.dynamic_bytes
    if blocked is None:
        return False
    ix, iy, iz = voxel
    return bool(blocked[ctx.checker.linear(ix, iy, iz)])


def local_edge_census(ctx: "GeometryContext", voxel,
                      direction: str = "out") -> tuple[int, int]:
    """`(statically legal edges, of which dynamically blocked)` at one voxel.

    `direction="out"` walks the primitives forward from `voxel`;
    `direction="in"` walks them backwards, so the edge under test is
    `u -> voxel` and its legality is the FORWARD edge's -- backward edges are
    not forward edges reversed once corner cutting is on (Stage 13-B).
    """
    _require_dynamic(ctx)
    legal = blocked = 0
    # `TransitionModel.primitives` is a dict {delta: _Primitive}; iterating it
    # bare yields the deltas and loses `diagonal`, which the corner-cutting
    # rule needs.
    for delta, primitive in ctx.transition.primitives.items():
        dx, dy, dz = delta
        if direction == "out":
            src, dst = voxel, (voxel[0] + dx, voxel[1] + dy, voxel[2] + dz)
        else:
            src, dst = (voxel[0] - dx, voxel[1] - dy, voxel[2] - dz), voxel
        if not ctx.checker.is_flyable_fast(*src):
            continue
        if not _statically_legal(ctx, src, primitive.delta, primitive.diagonal):
            continue
        legal += 1
        if _masked(ctx, dst):
            blocked += 1
    return legal, blocked


def _block_fraction(ctx: "GeometryContext", voxel, direction: str,
                    cache: dict) -> float:
    if voxel is None:
        # An unresolvable terminal is a scenario fact, and "no legal edge" is
        # the honest reading of it rather than 0.0.
        return 1.0
    if voxel not in cache:
        legal, blocked = local_edge_census(ctx, voxel, direction)
        cache[voxel] = (blocked / legal) if legal else 1.0
    return cache[voxel]


def dynamic_features(ctx: "GeometryContext", uav: Any,
                     task: Any) -> np.ndarray:
    """The three v3 dynamic accessibility descriptors for one pair."""
    _require_dynamic(ctx)
    start = _resolve(ctx, uav.position)
    egress = _block_fraction(ctx, start, "out", ctx._egress)

    p_u = np.asarray(uav.position, dtype=np.float64).reshape(3)
    p_t = np.asarray(task.location, dtype=np.float64).reshape(3)
    samples = ctx._corridor(p_u, p_t)
    corridor = 0
    for point in samples:
        index = ctx.map.world_to_index(tuple(point))
        if _masked(ctx, (int(index[0]), int(index[1]), int(index[2]))):
            corridor += 1
    return np.array([egress, corridor / float(len(samples))],
                    dtype=np.float64)


def pair_features_v3(ctx: "GeometryContext", uav: Any, task: Any) -> np.ndarray:
    """The `FEATURE_DIM_V3` frozen features for one (UAV, task) pair.

    The first `FEATURE_DIM_V2` entries are the v2 vector, bit-for-bit: v3
    APPENDS and changes nothing, so no redundancy, calibration, coordinate or
    teacher decision is reopened.
    """
    return np.concatenate([pair_features_v2(ctx, uav, task),
                           dynamic_features(ctx, uav, task)])


def batch_features_v3(ctx: "GeometryContext", uavs: Sequence[Any],
                      tasks: Sequence[Any]) -> np.ndarray:
    """`(n_tasks, n_uavs, FEATURE_DIM_V3)`."""
    out = np.zeros((len(tasks), len(uavs), FEATURE_DIM_V3), dtype=np.float64)
    for j, task in enumerate(tasks):
        for i, uav in enumerate(uavs):
            out[j, i] = pair_features_v3(ctx, uav, task)
    return out
