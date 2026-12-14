"""
planner/heuristic_provider.py
-----------------------------
The single interface through which `AStar3D` asks for `h(n)`.

Stage      : 10-A
Status     : IMPLEMENTED.

`torch` does not appear in `astar3d.py` and must not. The search asks a provider
for `h`, in batches, and the provider decides whether that means arithmetic, a
network, or a blend. Three consequences are load-bearing:

  * **`g(n)` is untouched.** Every provider here affects `h` only. Edge cost,
    constraints, feasibility, battery bookkeeping and transition semantics all
    still come from `TransitionModel` and `ConstraintChecker`. A learned
    heuristic that changed the cost would not be a heuristic.
  * **There is no second search.** Providers are swapped inside one `plan()`.
  * **The analytic provider is the planner's own bound**, delegated, not
    re-derived -- `AnalyticHeuristicProvider` calls `AStar3D.heuristic()`.

The cache identity audit
------------------------
Stage 9's `build_features()` reads 32 scalars. Classifying them against
`SearchNode.key` is the whole reason this module exists rather than a dict keyed
on voxels:

| feature | varies with | in `SearchNode.key`? |
|---|---|---|
| x, y, z, goal delta, euclid, home distance | node position | yes |
| heading unit vector, is_root | incoming heading | yes (`heading_key`) |
| risk, wind, wind-along-goal, clearance | node position | yes |
| payload ratio, mission code, goal/home/reserve | query constants | n/a |
| **energy_ratio** | `remaining_energy` | **NO** -- the key stores an energy *bin* (`energy_state_bins`, 1 by default), so two nodes with the same key can hold different energies and therefore different model inputs |
| **time_norm** | `time_s` | **NO** -- arrival time is not in the key at all |
| **mover_count, mover_min_distance** | `time_s` | **NO** -- both are evaluated at the node's arrival time |

So `SearchNode.key` is **not** a valid cache key for this model: caching on it
would silently return one node's prediction for another node's input.
`HeuristicFeatureKey` is built from the fields that actually determine the input,
at full precision, and `test_cache_key_does_not_merge_distinct_model_inputs`
pins that.

The honest consequence is measured, not hidden: `time_s` accumulates along the
path, so two routes reaching one voxel almost never share a key, and the hit
rate is low by construction. That is a finding about the Stage 9 feature schema
-- a static heuristic that consumes arrival time cannot be cached per voxel --
not a tuning failure.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .node import HEADING_START, HEADINGS, Index

__all__ = [
    "HeuristicFeatureKey",
    "HeuristicProvider",
    "AnalyticHeuristicProvider",
    "LearnedHeuristicProvider",
    "HybridHeuristicProvider",
    "MinClipHeuristicProvider",
    "ProviderStats",
    "QueryContext",
    "FEATURE_IDENTITY",
]

#: How each Stage 9 model input is determined. `query` = fixed for one plan();
#: `node` = varies per state and IS recoverable from `SearchNode.key`;
#: `path` = varies per state and is NOT in the key.
FEATURE_IDENTITY: dict[str, str] = {
    "x_norm": "node", "y_norm": "node", "z_norm": "node",
    "dx_norm": "node", "dy_norm": "node", "dz_norm": "node",
    "euclid_norm": "node",
    "energy_ratio": "path",
    "payload_ratio": "query",
    "mission_state_code": "query",
    "time_norm": "path",
    "heading_x": "node", "heading_y": "node", "heading_z": "node",
    "is_root": "node",
    "goal_x_norm": "query", "goal_y_norm": "query", "goal_z_norm": "query",
    "home_x_norm": "query", "home_y_norm": "query", "home_z_norm": "query",
    "home_distance_norm": "node",
    "reserve_ratio": "query",
    "risk": "node",
    "wind_x": "node", "wind_y": "node", "wind_z": "node",
    "wind_along_goal": "node",
    "clearance_voxels": "node",
    "mover_count_near": "path",
    "mover_min_distance_norm": "path",
    "swept_blocked": "node",
}


@dataclass(frozen=True, slots=True)
class HeuristicFeatureKey:
    """Everything that can change the model input for one state, at full precision.

    Not `SearchNode.key`: that bins energy and omits time. Two nodes sharing a
    `SearchNode.key` can produce different network inputs, so using it would make
    the cache return the wrong number -- quietly, and only sometimes.

    Query-constant features (goal, home, payload, reserve) are deliberately
    absent: the cache lives for one `plan()` call and is discarded with it, so
    they cannot vary within its lifetime.
    """

    index: Index
    heading: int
    remaining_energy_bits: int
    time_bits: int

    @classmethod
    def build(cls, index: Index, heading: int, remaining_energy: float,
              time_s: float) -> "HeuristicFeatureKey":
        # Raw bit patterns rather than rounded floats: rounding is a decision
        # about which distinct inputs may share a prediction, and that decision
        # belongs in a documented quantiser, not in a cache key's tie-breaking.
        energy = (0 if not math.isfinite(remaining_energy)
                  else int(np.float32(remaining_energy).view(np.int32)))
        return cls(index=index, heading=int(heading),
                   remaining_energy_bits=energy,
                   time_bits=int(np.float32(time_s).view(np.int32)))


@dataclass
class ProviderStats:
    """Everything Stage 10 has to report about where the time went."""

    calls: int = 0                       # h_batch() invocations
    states_requested: int = 0
    states_predicted: int = 0            # after cache and dedup
    forward_calls: int = 0               # network forward passes
    cache_hits: int = 0
    cache_misses: int = 0
    batch_sizes: list[int] = field(default_factory=list)
    feature_seconds: float = 0.0
    network_seconds: float = 0.0
    total_seconds: float = 0.0

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0

    def as_dict(self) -> dict[str, Any]:
        sizes = np.asarray(self.batch_sizes, dtype=np.float64)
        return {
            "calls": self.calls,
            "states_requested": self.states_requested,
            "states_predicted": self.states_predicted,
            "forward_calls": self.forward_calls,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(self.cache_hit_rate, 6),
            "batch_mean": float(sizes.mean()) if sizes.size else 0.0,
            "batch_median": float(np.median(sizes)) if sizes.size else 0.0,
            "batch_p95": float(np.percentile(sizes, 95)) if sizes.size else 0.0,
            "batch_max": int(sizes.max()) if sizes.size else 0,
            "feature_seconds": round(self.feature_seconds, 6),
            "network_seconds": round(self.network_seconds, 6),
            "heuristic_seconds": round(self.total_seconds, 6),
        }


@dataclass
class QueryContext:
    """The parts of a plan() call a provider needs and cannot infer per node."""

    goal: Index
    home: Index
    mass: float
    payload_kg: float
    mission_state_code: int
    battery_capacity_wh: float
    reserve_wh: float
    voxel_map: Any
    checker: Any
    scenario: Any = None


class HeuristicProvider:
    """Interface. `h_batch` is the only method the search calls."""

    name = "provider"
    #: Providers that cannot be trusted to under-estimate say so, in one place,
    #: so a caller never has to infer it from the class name.
    admissible = False

    def reset(self, context: QueryContext) -> None:
        self.stats = ProviderStats()
        self.context = context

    def h_batch(
        self,
        states: Sequence[tuple[Index, int, float, float]],
    ) -> list[float]:
        """`h` for each `(index, heading, remaining_energy, time_s)`."""
        raise NotImplementedError

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "admissible": self.admissible}


class AnalyticHeuristicProvider(HeuristicProvider):
    """The planner's own admissible bound, delegated rather than re-derived.

    `AStar3D.heuristic()` is called directly, so this provider cannot drift away
    from the baseline it is supposed to reproduce, and
    `test_analytic_provider_matches_the_planner_heuristic` checks it state by
    state.
    """

    name = "analytic"
    admissible = True

    def __init__(self, planner: Any) -> None:
        self.planner = planner
        self.stats = ProviderStats()
        self.context: QueryContext | None = None

    def h_batch(self, states):                             # noqa: ANN001, ANN201
        started = time.perf_counter()
        goal = self.context.goal
        mass = self.context.mass
        heuristic = self.planner.heuristic
        out = [heuristic(index, goal, mass) for index, _, _, _ in states]
        self.stats.calls += 1
        self.stats.states_requested += len(states)
        self.stats.states_predicted += len(states)
        self.stats.batch_sizes.append(len(states))
        self.stats.total_seconds += time.perf_counter() - started
        return out


class LearnedHeuristicProvider(HeuristicProvider):
    """`h_theta` from a frozen Stage 9-A checkpoint.

    The checkpoint is loaded ONCE per provider, not per search and certainly not
    per node, and the network stays in `eval()` under `inference_mode` for its
    whole life. Feature construction reproduces `build_features()` exactly --
    same order, same normalisation -- because the model's inputs are a contract
    with the dataset, not a convention.
    """

    name = "learned"
    admissible = False

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        cache_size: int = 16_384,
        patch_radius: int = 2,
        optimized: bool = True,
    ) -> None:
        import torch

        from transformer.heuristic_network import (
            CompactHeuristicNetwork, FeatureNormalizer, HeuristicNetworkConfig)

        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.checkpoint = str(checkpoint)
        self.network_config = HeuristicNetworkConfig(**blob["network_config"])
        self.model = CompactHeuristicNetwork(self.network_config)
        # strict=True: a checkpoint that does not exactly match the architecture
        # is a different model. Tolerating the difference is how a search reports
        # numbers for weights it did not load.
        self.model.load_state_dict(blob["state_dict"], strict=True)
        self.device = str(device)
        self.model.to(self.device).eval()
        self.normalizer = FeatureNormalizer.from_dict(blob["normalizer"])
        self.input_names = list(blob["input_names"])
        # A checkpoint is bound to its feature schema. Loading v1 weights under a
        # v2 builder would feed 25 columns to a 32-input network -- or worse,
        # feed 25 columns that happen to fit and mean something else. Both the
        # version and the exact name list must match.
        from transformer.feature_schema import SCHEMA_REGISTRY

        self.schema_version = str(blob.get("feature_schema_version", "v1"))
        if self.schema_version not in SCHEMA_REGISTRY:
            raise ValueError(
                f"{checkpoint} declares unknown feature schema "
                f"{self.schema_version!r}")
        self.schema = SCHEMA_REGISTRY[self.schema_version]
        if tuple(self.input_names) != self.schema.names:
            raise ValueError(
                f"{checkpoint} names do not match schema {self.schema_version}: "
                f"{self.input_names[:3]}... vs {list(self.schema.names[:3])}...")
        if self.schema.dim != self.network_config.input_dim:
            raise ValueError(
                f"{checkpoint} schema {self.schema_version} has {self.schema.dim} "
                f"inputs but the network expects {self.network_config.input_dim}")
        self.payload_capacity = float(blob.get("payload_capacity", 5.0))
        self.lambda_over = blob.get("lambda_over")
        self.provenance = {
            "checkpoint": self.checkpoint,
            "lambda_over": self.lambda_over,
            "selected_epoch": blob.get("selected_epoch"),
            "schema_version": blob.get("schema_version"),
            "dataset_commit": blob.get("dataset_manifest_commit"),
            "input_dim": self.network_config.input_dim,
            "feature_schema_version": self.schema_version,
        }
        if len(self.input_names) != self.network_config.input_dim:
            raise ValueError(
                f"checkpoint declares {len(self.input_names)} input names but "
                f"input_dim {self.network_config.input_dim}")

        self.cache_size = int(cache_size)
        self.patch_radius = int(patch_radius)
        # `optimized=False` keeps the Stage 10-A scalar builder available as
        # the reference implementation the fast path is verified against.
        self.optimized = bool(optimized)
        self._cache: "OrderedDict[HeuristicFeatureKey, float]" = OrderedDict()
        self.stats = ProviderStats()
        self.context: QueryContext | None = None
        self._torch = torch

    def reset(self, context: QueryContext) -> None:
        super().reset(context)
        # The cache is per-query: goal, home, payload and reserve are baked into
        # every feature vector, so a cache surviving into the next query would
        # answer with the previous query's goal.
        self._cache.clear()
        self._prepare_context()
        if self.schema_version == "v2_static" and self.optimized:
            self._prepare_v2_tables()

    def _prepare_context(self) -> None:
        """Hoist everything constant for this query out of the per-node path."""
        context = self.context
        voxel_map = context.voxel_map
        nx, ny, nz = voxel_map.shape[:3]
        self._shape = (nx, ny, nz)
        self._diag = math.sqrt(nx * nx + ny * ny + nz * nz)
        self._goal = context.goal
        self._capacity = context.battery_capacity_wh
        self._goal_block = np.array([
            context.goal[0] / nx, context.goal[1] / ny, context.goal[2] / nz,
            context.home[0] / nx, context.home[1] / ny, context.home[2] / nz,
            0.0,                                   # home_distance_norm, per node
            context.reserve_wh / max(context.battery_capacity_wh, 1e-9),
        ], dtype=np.float32)
        self._payload_ratio = 1.0
        self._mission_code = float(context.mission_state_code)
        self._obstacles = (context.scenario.obstacles
                           if context.scenario is not None else None)
        if self._obstacles is None and getattr(self, "_scenario_build", None):
            self._obstacles = self._scenario_build.scenario.obstacles
        self._flyable = context.checker.flyable

    def _clearance(self, index: Index) -> float:
        """`_clearance_voxels()` as a numpy slice test instead of a triple loop.

        Same definition -- the Chebyshev radius of the largest all-flyable cube
        centred on the voxel, capped at 4 -- but each radius is one `.all()` on a
        slice rather than up to 218 per-voxel calls. Out of bounds reads as
        blocked, matching `is_flyable_fast`.
        """
        flyable = self._flyable
        x, y, z = index
        nx, ny, nz = self._shape
        for radius in range(1, 5):
            if (x - radius < 0 or y - radius < 0 or z - radius < 0
                    or x + radius >= nx or y + radius >= ny or z + radius >= nz):
                return float(radius - 1)
            if not flyable[x - radius:x + radius + 1,
                           y - radius:y + radius + 1,
                           z - radius:z + radius + 1].all():
                return float(radius - 1)
        return 4.0

    # ------------------------------------------------------------------ #
    # Stage 10-B1: the optimized v2 builder
    # ------------------------------------------------------------------ #
    def _prepare_v2_tables(self) -> None:
        """Build the query constants, the heading LUT and the voxel memo table.

        The Stage 10-B1 dependency audit found that NO v2 feature depends on
        voxel and heading jointly (`FEATURE_DEPENDENCY_V2`: 14 voxel, 4 heading,
        7 query, 0 both). The 25-vector is therefore three independent blocks,
        and the hot loop can gather rows instead of recomputing a distance, a dot
        product and a clearance scan for each of ~26 successors.

        The voxel block is memoised LAZILY. A dense table for the largest map in
        the sweep (90x90x20) is 162 000 x 25 x 4 B = 16.2 MB, which is
        affordable, but a search touches a small fraction of it, so filling it
        eagerly would cost more than it saves. `_voxel_done` marks valid rows.
        """
        from transformer.feature_schema import FEATURE_DEPENDENCY_V2

        schema = self.schema
        columns = {name: i for i, name in enumerate(schema.names)}
        self._col = columns
        self._heading_cols = np.array(
            [columns[n] for n in schema.names
             if FEATURE_DEPENDENCY_V2[n] == "heading"], dtype=np.int64)
        self._query_cols = np.array(
            [columns[n] for n in schema.names
             if FEATURE_DEPENDENCY_V2[n] == "query"], dtype=np.int64)

        context = self.context
        nx, ny, nz = self._shape

        # --- query constants, computed once -------------------------------- #
        self._query_row = np.zeros(schema.dim, dtype=np.float32)
        self._query_row[columns["payload_ratio"]] = np.float32(
            context.payload_kg / self.payload_capacity)
        for name, value in (("goal_x_norm", self._goal[0] / nx),
                            ("goal_y_norm", self._goal[1] / ny),
                            ("goal_z_norm", self._goal[2] / nz),
                            ("home_x_norm", context.home[0] / nx),
                            ("home_y_norm", context.home[1] / ny),
                            ("home_z_norm", context.home[2] / nz)):
            self._query_row[columns[name]] = np.float32(value)

        # --- heading lookup table, 27 rows --------------------------------- #
        lut = np.zeros((HEADING_START + 1, schema.dim), dtype=np.float32)
        for index in range(HEADING_START + 1):
            if index == HEADING_START:
                lut[index, columns["is_root"]] = np.float32(1.0)
                continue
            delta = HEADINGS[index]
            norm = math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)
            lut[index, columns["heading_x"]] = np.float32(delta[0] / norm)
            lut[index, columns["heading_y"]] = np.float32(delta[1] / norm)
            lut[index, columns["heading_z"]] = np.float32(delta[2] / norm)
        self._heading_lut = lut

        # --- lazily filled voxel table ------------------------------------- #
        self._voxel_count = int(nx * ny * nz)
        self._voxel_table = np.zeros((self._voxel_count, schema.dim),
                                     dtype=np.float32)
        self._voxel_done = np.zeros(self._voxel_count, dtype=bool)
        self._voxel_stride = (int(ny * nz), int(nz), 1)
        self._voxel_table_bytes = int(self._voxel_table.nbytes
                                      + self._voxel_done.nbytes)
        self._batch_buffer = np.empty((32, schema.dim), dtype=np.float32)

    def _voxel_row(self, index: Index) -> int:
        """Flat offset of a voxel in the memo table, filling it on first use."""
        offset = (index[0] * self._voxel_stride[0]
                  + index[1] * self._voxel_stride[1] + index[2])
        if self._voxel_done[offset]:
            return offset

        context = self.context
        voxel_map = context.voxel_map
        nx, ny, nz = self._shape
        diag = self._diag
        goal = self._goal
        columns = self._col
        row = self._voxel_table[offset]

        dx, dy, dz = goal[0] - index[0], goal[1] - index[1], goal[2] - index[2]
        euclid = math.sqrt(dx * dx + dy * dy + dz * dz)
        wind = np.asarray(voxel_map.wind_at(index), dtype=np.float64)
        along = (float(np.dot(wind, np.array([dx, dy, dz], dtype=np.float64))
                       / euclid) if euclid > 0.0 else 0.0)

        row[columns["x_norm"]] = index[0] / nx
        row[columns["y_norm"]] = index[1] / ny
        row[columns["z_norm"]] = index[2] / nz
        row[columns["dx_norm"]] = dx / diag
        row[columns["dy_norm"]] = dy / diag
        row[columns["dz_norm"]] = dz / diag
        row[columns["euclid_norm"]] = euclid / diag
        row[columns["home_distance_norm"]] = math.dist(index, context.home) / diag
        row[columns["risk"]] = float(voxel_map.risk_at(index))
        row[columns["wind_x"]] = wind[0]
        row[columns["wind_y"]] = wind[1]
        row[columns["wind_z"]] = wind[2]
        row[columns["wind_along_goal"]] = along
        row[columns["clearance_voxels"]] = self._clearance(index)
        self._voxel_done[offset] = True
        return offset

    def _features_v2_fast(self, batch) -> NDArray[np.float32]:  # noqa: ANN001
        """build_static_features_v2_batch: gather rows, do not recompute them.

        Bit-exact against `_features_v2` by construction -- every value is
        produced by the identical expression and written into the identical
        float32 slot, then copied. `test_optimized_builder_is_bit_exact` checks
        that on 10 000 real search states rather than trusting the argument.
        """
        size = len(batch)
        if size > self._batch_buffer.shape[0]:
            self._batch_buffer = np.empty((size, self.schema.dim),
                                          dtype=np.float32)
        rows = self._batch_buffer[:size]

        offsets = np.empty(size, dtype=np.int64)
        headings = np.empty(size, dtype=np.int64)
        for i, state in enumerate(batch):
            offsets[i] = self._voxel_row(state[0])
            headings[i] = state[1]
        # Three vectorised writes replace 25 scalar assignments per successor.
        np.take(self._voxel_table, offsets, axis=0, out=rows)
        rows[:, self._heading_cols] = (
            self._heading_lut[headings][:, self._heading_cols])
        rows[:, self._query_cols] = self._query_row[self._query_cols]
        return rows

    def _features_v2(self, batch) -> NDArray[np.float32]:   # noqa: ANN001
        """`build_static_features_v2`: the 25 causal static inputs.

        Reads its column order from `FEATURE_SCHEMA_V2`, the same object the
        training projection reads, so "trained on one feature set, deployed on
        another" cannot happen again by construction rather than by discipline.

        Nothing here depends on `remaining_energy` or `time_s` -- the two
        arguments are accepted and ignored, which is the whole point of v2.
        """
        context = self.context
        voxel_map = context.voxel_map
        nx, ny, nz = self._shape
        diag = self._diag
        goal = self._goal
        columns = {name: i for i, name in enumerate(self.schema.names)}
        rows = np.zeros((len(batch), self.schema.dim), dtype=np.float32)
        payload_ratio = np.float32(context.payload_kg / self.payload_capacity)

        for i, (index, heading, _energy, _time_s) in enumerate(batch):
            dx, dy, dz = (goal[0] - index[0], goal[1] - index[1],
                          goal[2] - index[2])
            euclid = math.sqrt(dx * dx + dy * dy + dz * dz)
            if heading == HEADING_START:
                hx = hy = hz = 0.0
                is_root = 1.0
            else:
                delta = HEADINGS[heading]
                norm = math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)
                hx, hy, hz = delta[0] / norm, delta[1] / norm, delta[2] / norm
                is_root = 0.0
            wind = np.asarray(voxel_map.wind_at(index), dtype=np.float64)
            along = (float(np.dot(wind, np.array([dx, dy, dz], dtype=np.float64))
                           / euclid) if euclid > 0.0 else 0.0)

            rows[i, columns["x_norm"]] = index[0] / nx
            rows[i, columns["y_norm"]] = index[1] / ny
            rows[i, columns["z_norm"]] = index[2] / nz
            rows[i, columns["dx_norm"]] = dx / diag
            rows[i, columns["dy_norm"]] = dy / diag
            rows[i, columns["dz_norm"]] = dz / diag
            rows[i, columns["euclid_norm"]] = euclid / diag
            rows[i, columns["payload_ratio"]] = payload_ratio
            rows[i, columns["heading_x"]] = hx
            rows[i, columns["heading_y"]] = hy
            rows[i, columns["heading_z"]] = hz
            rows[i, columns["is_root"]] = is_root
            rows[i, columns["goal_x_norm"]] = goal[0] / nx
            rows[i, columns["goal_y_norm"]] = goal[1] / ny
            rows[i, columns["goal_z_norm"]] = goal[2] / nz
            rows[i, columns["home_x_norm"]] = context.home[0] / nx
            rows[i, columns["home_y_norm"]] = context.home[1] / ny
            rows[i, columns["home_z_norm"]] = context.home[2] / nz
            rows[i, columns["home_distance_norm"]] = (
                math.dist(index, context.home) / diag)
            rows[i, columns["risk"]] = float(voxel_map.risk_at(index))
            rows[i, columns["wind_x"]] = wind[0]
            rows[i, columns["wind_y"]] = wind[1]
            rows[i, columns["wind_z"]] = wind[2]
            rows[i, columns["wind_along_goal"]] = along
            rows[i, columns["clearance_voxels"]] = self._clearance(index)
        return rows

    def _features(self, batch) -> NDArray[np.float32]:      # noqa: ANN001
        """The 32 model inputs for a batch, without the discarded voxel patch.

        `build_features()` also builds a 5x5x5 occupancy patch, which this model
        does not consume. Calling it here cost 21.5 s of a 30 s search -- 125
        wasted `is_flyable_fast` calls per state, on the hot path of a search
        that evaluates tens of thousands of them.

        This is a fast path, not a second definition:
        `test_provider_features_match_build_features` compares the two on random
        states and requires exact float32 equality.
        """
        context = self.context
        voxel_map = context.voxel_map
        nx, ny, nz = self._shape
        diag = self._diag
        goal = self._goal
        capacity = self._capacity
        rows = np.empty((len(batch), self.network_config.input_dim),
                        dtype=np.float32)

        obstacles = self._obstacles
        has_movers = obstacles is not None and len(obstacles) > 0
        reach = 3.0 * float(voxel_map.voxel_size)
        blocked = context.checker.dynamic_bytes
        linear = context.checker.linear

        for i, (index, heading, energy, time_s) in enumerate(batch):
            dx, dy, dz = (goal[0] - index[0], goal[1] - index[1],
                          goal[2] - index[2])
            euclid = math.sqrt(dx * dx + dy * dy + dz * dz)
            if heading == HEADING_START:
                hx = hy = hz = 0.0
                is_root = 1.0
            else:
                delta = HEADINGS[heading]
                norm = math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)
                hx, hy, hz = delta[0] / norm, delta[1] / norm, delta[2] / norm
                is_root = 0.0

            wind = np.asarray(voxel_map.wind_at(index), dtype=np.float64)
            along = (float(np.dot(wind, np.array([dx, dy, dz], dtype=np.float64))
                           / euclid) if euclid > 0.0 else 0.0)

            mover_count, mover_min = 0, float("inf")
            if has_movers:
                world = np.asarray(voxel_map.index_to_world(index),
                                   dtype=np.float64)
                for obstacle in obstacles:
                    distance = float(np.linalg.norm(
                        np.asarray(obstacle.position_at(time_s),
                                   dtype=np.float64) - world))
                    if distance < mover_min:
                        mover_min = distance
                    if distance <= reach:
                        mover_count += 1

            rows[i, 0] = index[0] / nx
            rows[i, 1] = index[1] / ny
            rows[i, 2] = index[2] / nz
            rows[i, 3] = dx / diag
            rows[i, 4] = dy / diag
            rows[i, 5] = dz / diag
            rows[i, 6] = euclid / diag
            rows[i, 7] = ((energy / capacity) if math.isfinite(energy) else 1.0)
            rows[i, 8] = self._payload_ratio
            rows[i, 9] = self._mission_code
            rows[i, 10] = time_s / 600.0
            rows[i, 11] = hx
            rows[i, 12] = hy
            rows[i, 13] = hz
            rows[i, 14] = is_root
            rows[i, 15:23] = self._goal_block
            rows[i, 21] = math.dist(index, context.home) / diag
            rows[i, 23] = float(voxel_map.risk_at(index))
            rows[i, 24] = wind[0]
            rows[i, 25] = wind[1]
            rows[i, 26] = wind[2]
            rows[i, 27] = along
            rows[i, 28] = self._clearance(index)
            rows[i, 29] = float(mover_count)
            rows[i, 30] = ((mover_min / (diag * float(voxel_map.voxel_size)))
                           if math.isfinite(mover_min) else 1.0)
            rows[i, 31] = (1.0 if blocked is not None
                           and blocked[linear(*index)] else 0.0)
        return rows

    def bind_scenario(self, scenario_build: Any) -> None:
        """Attach the `ScenarioBuild` whose geometry the features are read from.

        Kept explicit rather than reconstructed: rebuilding a city per query
        would dominate the runtime this stage is trying to measure.
        """
        self._scenario_build = scenario_build

    def h_batch(self, states):                              # noqa: ANN001, ANN201
        started = time.perf_counter()
        self.stats.calls += 1
        self.stats.states_requested += len(states)

        # v2 consumes neither energy nor time, so the plan-local cache identity
        # collapses to (voxel, heading) -- semantically correct AND reusable,
        # rather than correct and useless. The measured hit rate is Stage 10's
        # to report, not something to claim here.
        if self.schema_version == "v2_static":
            keys = [HeuristicFeatureKey(index=state[0], heading=int(state[1]),
                                        remaining_energy_bits=0, time_bits=0)
                    for state in states]
        else:
            keys = [HeuristicFeatureKey.build(*state) for state in states]
        out: list[float | None] = [None] * len(states)
        pending: list[int] = []
        pending_keys: dict[HeuristicFeatureKey, int] = {}
        fresh: dict[HeuristicFeatureKey, float] = {}
        for i, key in enumerate(keys):
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                out[i] = hit
                self.stats.cache_hits += 1
                continue
            self.stats.cache_misses += 1
            # Deduplicate WITHIN the batch too: the same state can be generated
            # twice in one expansion round, and paying for it twice would
            # overstate the network cost this stage exists to measure.
            first = pending_keys.get(key)
            if first is None:
                pending_keys[key] = i
                pending.append(i)

        if pending:
            feature_started = time.perf_counter()
            if self.schema_version == "v2_static":
                builder = (self._features_v2_fast if self.optimized
                           else self._features_v2)
            else:
                builder = self._features
            rows = builder([states[i] for i in pending])
            rows = self.normalizer.transform(rows)
            self.stats.feature_seconds += time.perf_counter() - feature_started

            network_started = time.perf_counter()
            torch = self._torch
            with torch.inference_mode():
                tensor = torch.from_numpy(rows).to(self.device)
                predictions = self.model(tensor).cpu().numpy()
            self.stats.network_seconds += time.perf_counter() - network_started
            self.stats.forward_calls += 1
            self.stats.states_predicted += len(pending)
            self.stats.batch_sizes.append(len(pending))

            # Held locally as well as cached. Reading the answer back OUT of the
            # cache was a real bug: with `cache_size = 0` every prediction was
            # evicted before the read-back loop reached it, so an uncached
            # provider returned zeros for all but the last state in a batch.
            for slot, value in zip(pending, predictions):
                fresh[keys[slot]] = float(value)
                self._store(keys[slot], float(value))

        for i, key in enumerate(keys):
            if out[i] is None:
                out[i] = fresh[key]
        self.stats.total_seconds += time.perf_counter() - started
        return [float(v) for v in out]

    def _store(self, key: HeuristicFeatureKey, value: float) -> None:
        if self.cache_size <= 0:
            return                       # `cache_size = 0` means no cache at all
        self._cache[key] = value
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "device": self.device,
                "cache_size": self.cache_size, "optimized": self.optimized,
                "voxel_table_bytes": getattr(self, "_voxel_table_bytes", 0),
                **self.provenance}


class HybridHeuristicProvider(HeuristicProvider):
    """`h_beta = h_analytic + beta * max(0, h_theta - h_analytic)`.

    `beta = 0` is EXACTLY the analytic bound -- not approximately, and the test
    checks the returned floats, not just the search outcome. `beta = 1` is the
    learned value wherever it exceeds the bound and the bound elsewhere, i.e. the
    learned heuristic clamped from below.

    Deliberately NOT called admissible for any `beta > 0`. It interpolates
    towards a heuristic that over-estimates on ~45% of states; interpolation
    towards an unsafe value does not produce a bound. The honest name is
    *conservative* or *admissible-ish operating point*.
    """

    name = "hybrid"
    admissible = False

    def __init__(self, analytic: AnalyticHeuristicProvider,
                 learned: LearnedHeuristicProvider, beta: float) -> None:
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self.analytic = analytic
        self.learned = learned
        self.beta = float(beta)
        self.stats = ProviderStats()
        self.context: QueryContext | None = None

    @property
    def admissible_at_beta_zero(self) -> bool:
        return self.beta == 0.0

    def reset(self, context: QueryContext) -> None:
        super().reset(context)
        self.analytic.reset(context)
        self.learned.reset(context)

    def h_batch(self, states):                              # noqa: ANN001, ANN201
        started = time.perf_counter()
        base = self.analytic.h_batch(states)
        if self.beta == 0.0:
            # Short-circuit, so beta=0 does not merely AGREE with the analytic
            # heuristic to within float error -- it is the same computation.
            self.stats.calls += 1
            self.stats.states_requested += len(states)
            self.stats.total_seconds += time.perf_counter() - started
            return base
        learned = self.learned.h_batch(states)
        out = [b + self.beta * max(0.0, l - b) for b, l in zip(base, learned)]
        self.stats.calls += 1
        self.stats.states_requested += len(states)
        self.stats.total_seconds += time.perf_counter() - started
        return out

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "beta": self.beta,
                "learned": self.learned.as_dict()}


class MinClipHeuristicProvider(HeuristicProvider):
    """`h = min(h_learned, h_analytic)` -- the config's `clip_to_admissible_bound`.

    Kept as a SAFETY ABLATION and explicitly not a main Stage 10 route.

    The reason is arithmetic, not taste. `h_analytic` is admissible, so
    `min(h_theta, h_analytic) <= h_analytic <= h*` everywhere: the clipped
    heuristic is admissible, and it is also **never larger than the analytic
    bound**. A* expands every node whose `f < f*`, so a heuristic that is
    pointwise <= the analytic one can only expand MORE nodes, never fewer. It
    cannot produce a learned speed-up; the best it can do is match the baseline
    while paying for a network evaluation on every node.

    It is retained because "we clipped it, so it is safe" is a claim worth being
    able to demonstrate and cost, rather than one to accept or dismiss.
    """

    name = "min_clip"
    admissible = True

    def __init__(self, analytic: AnalyticHeuristicProvider,
                 learned: LearnedHeuristicProvider) -> None:
        self.analytic = analytic
        self.learned = learned
        self.stats = ProviderStats()
        self.context: QueryContext | None = None

    def reset(self, context: QueryContext) -> None:
        super().reset(context)
        self.analytic.reset(context)
        self.learned.reset(context)

    def h_batch(self, states):                              # noqa: ANN001, ANN201
        started = time.perf_counter()
        base = self.analytic.h_batch(states)
        learned = self.learned.h_batch(states)
        self.stats.calls += 1
        self.stats.states_requested += len(states)
        self.stats.total_seconds += time.perf_counter() - started
        return [min(b, l) for b, l in zip(base, learned)]
