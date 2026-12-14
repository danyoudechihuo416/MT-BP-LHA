"""
transformer/heuristic_data_generator.py
---------------------------------------
Stage 8: cost-to-go supervision for `h_theta`.

Stage      : 8
Status     : IMPLEMENTED (pilot).

What a label is
---------------
`h*(s, g)` -- the remaining cost from state `s` to goal `g`, in the SAME
Wh-equivalent unit as `AStar3D`'s `g(n)`, computed with the SAME weights, wind,
risk and energy model. Never a path, never an action.

Why the state carries a heading
-------------------------------
The audit in `docs/STAGE8_HEURISTIC_DATA.md` found that the planner's step cost
includes `w_turn * heading_change` (0.05, non-zero by default), so the cost of
leaving a voxel depends on the direction the UAV arrived by. `h*(x, y, z)` alone
is therefore not well defined. The exact state for cost purposes is

    (voxel, incoming heading, mass)

and the reverse search below runs on exactly that product space. Time and
remaining energy do NOT enter the cost -- they enter feasibility -- which is why
Tier A can be exact at all. See `LABEL_QUALITY` for what happens when they do
bind.

The reverse search
------------------
Dijkstra backwards from the goal over states `(v, d)`, where `d` is the edge
that arrived at `v`. Each such state has exactly one predecessor voxel
`u = v - d`, and the relaxation charges the real forward cost of `u -d-> v` for
each possible incoming heading `e` at `u`:

    H(u, e) <- C(u, e, d) + H(v, d)

`C` comes from `AStar3D.transition_model()`, so there is one cost implementation
in the project and this module does not own a copy of it.

Because Dijkstra settles states in non-decreasing order of their true remaining
cost, **every settled state carries an exact label even when the search is cut
short by a budget**. A budget costs coverage, never correctness -- which is what
makes a bounded pilot honest rather than approximate.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "HEADINGS",
    "HEADING_NONE",
    "LABEL_QUALITY",
    "SAMPLE_CATEGORIES",
    "Stage8Config",
    "ScenarioBuild",
    "build_scenario",
    "heading_index",
    "reverse_cost_to_go",
    "time_indexed_reference",
    "build_features",
    "optimal_path_from_labels",
    "sample_states",
    "build_sample_rows",
    "generate_pilot",
    "STATE_FEATURE_NAMES",
    "GOAL_FEATURE_NAMES",
    "ENV_SCALAR_NAMES",
    "LABEL_SOLVERS",
    "FORBIDDEN_FEATURE_SOURCES",
    "SEED_BLOCKS",
    "block_seeds",
    "DiversitySweep",
    "generate_scenarios",
    "shard_fingerprint",
    "HEADING_START",
    "stage8_seed",
    "STAGE7_SEED_MAX",
    "STAGE8_SEED_BASE",
    "STAGE8_SEED_STRIDE",
]

FloatArray = NDArray[np.float64]

# --------------------------------------------------------------------------- #
# seed space -- kept provably disjoint from every seed Stage 7 ever touched
# --------------------------------------------------------------------------- #
#: Stage 6/7 drew seeds as `2026 + 7919 * i` for i in [0, 1300): train 0-799,
#: val 800-899, development_test 900-999, sealed final_test 1000-1299. The
#: largest is 10 288 807. Stage 8 starts two orders of magnitude above it, so
#: disjointness is a single inequality anyone can check rather than a set
#: intersection anyone can get wrong.
STAGE7_SEED_MAX = 10_288_807
STAGE8_SEED_BASE = 100_000_000
STAGE8_SEED_STRIDE = 104_729           # the 10 000th prime


def stage8_seed(i: int) -> int:
    """The i-th Stage 8 scenario seed."""
    if i < 0:
        raise ValueError(f"scenario ordinal must be >= 0, got {i}")
    return STAGE8_SEED_BASE + STAGE8_SEED_STRIDE * int(i)


#: Named ORDINAL blocks of the Stage 8 seed family, `[start, stop)`.
#:
#: Every block draws from `stage8_seed(i)`, so disjointness from Stage 7 is the
#: single inequality `STAGE8_SEED_BASE > STAGE7_SEED_MAX`, and disjointness
#: between Stage 8 uses is a non-overlap check on integer ranges. Registering
#: them here rather than at each call site is what stops the next stage quietly
#: reusing the pilot's scenarios: `test_stage8_seed_blocks_do_not_overlap` reads
#: this table, not the code that consumes it.
#:
#: Gaps between blocks are deliberate headroom -- a block that needs to grow can
#: do so without renumbering its neighbours and invalidating shards already on
#: disk.
SEED_BLOCKS: dict[str, tuple[int, int]] = {
    "pilot": (0, 1_000),                 # Stage 8 pilot; ordinals 0-39 used
    "stage85_diagnostic": (1_000, 2_000),  # Stage 8.5 state-consistency scenarios
    "stage9_train": (10_000, 13_200),
    "stage9_val": (13_200, 13_600),
    "stage9_development": (13_600, 14_000),
    "stage9_heuristic_final": (20_000, 20_500),  # SEALED, not generated
    # Stage 10-A picks its search operating point on scenarios NO trained model
    # has ever seen. Reusing Stage 9's validation would select a search setting
    # on the same data that selected the network.
    "stage10_search_validation": (30_000, 30_200),
    "stage10_search_development": (30_200, 30_400),
    # Stage 10-B1 implementation profiling. Kept apart from the Stage 10-A
    # validation block because that block has already been fully inspected:
    # choosing an implementation on data whose results are known is how a
    # "faster" variant gets selected for fitting the numbers you remember.
    "stage10b_runtime_profiling": (31_000, 31_040),
    # Pre-registered for Stage 10-B2. NOT used in Stage 10-B1.
    # SPENT: read and scored at Stage 10-B2, verdict NO-SELECTION. Must never be
    # reused for method design -- a guardrail chosen after seeing these numbers
    # would be a selection on them.
    "stage10b_search_validation": (32_000, 32_200),
    # Stage 10-C0 feasibility profiling for certified anytime search. Separate
    # from every spent block so a design question can be asked on data whose
    # answers are not already known.
    "stage10c_feasibility_profiling": (33_000, 33_060),
    # Pre-registered for Stage 10-C. NOT read at Stage 10-C0: the candidate set
    # and selection protocol do not exist yet, and registering the split before
    # they do is what keeps the eventual comparison honest.
    "stage10c_search_validation": (34_000, 34_200),
    "stage10c_search_development": (34_200, 34_400),
    # Stage 10-D0 admissible-anchor feasibility. Design/profiling only, and
    # disjoint from the unread Stage 10-C splits so an anchor study cannot
    # contaminate a comparison that has not been designed yet.
    "stage10d_anchor_profiling": (35_000, 35_060),
    # Stage 10-D1 formal certified evaluation. NEW blocks rather than the
    # unread Stage 10-C ones: those were registered for a dual-queue comparison
    # that Stage 10-C0 stopped, and repurposing a split registered for a
    # different question quietly weakens what its freshness was meant to buy.
    "stage10d_search_validation": (36_000, 36_200),
    "stage10d_search_development": (36_200, 36_400),
    # ---- Stage 11 final experiments -------------------------------------
    # Registered, NOT read. Deliberately new ranges: no Stage 10 validation or
    # development block is reused as a design set, and the unread 10-C/10-D
    # development blocks stay unread rather than being repurposed.
    "stage11_synthetic_final": (40_000, 40_300),      # planner-focused benchmark
    "stage11_system_final": (41_000, 41_120),         # end-to-end system episodes
    "stage11_realcity_shenzhen": (42_000, 42_040),
    "stage11_realcity_chongqing": (42_100, 42_140),
    "stage11_realcity_shanghai": (42_200, 42_240),
    # ---- Stage 11-C2 controlled battery regime ---------------------------
    # C1 [41000,41120) is SPENT and stays a valid full-capacity result; it is
    # never reused and never superseded. C2 asks the same allocation question in
    # a regime where the planner can actually serve the tasks.
    "stage11c2_battery_profiling": (43_000, 43_030),   # design-only
    "stage11c2_system_validation": (43_100, 43_220),   # registered, NOT read
    # Stage 11-C1R: defect-corrected replication of C1. Old C1 [41000,41120) is
    # spent and stays as provenance; C1R is the paper-facing end-to-end result.
    "stage11c1r_system_validation": (43_300, 43_420),
    # Stage 12-B: the certificate's independent equality audit. Profiling only --
    # it verifies the screen against an exact reference and is explicitly NOT a
    # method-selection cohort.
    "stage12b_certificate_audit": (44_000, 44_040),
    # Stage 12-B: the certificate's REJECTION / fallback branch. A separate
    # split because the acceptance cohort is degenerate for that purpose --
    # appending to it would pretend both grids were registered together.
    "stage12b_screen_rejection_audit": (45_000, 45_030),
    # Stage 12-C: design-only scale profiling (3 cities x 3 extents x 5 fixed
    # subareas) and the one-case real-city fallback diagnostic. Neither selects
    # a method; both are registered so the discipline is uniform.
    "stage12c_realcity_scale_profiling": (46_000, 46_045),
    "stage12c_realcity_fallback_audit": (46_100, 46_110),
    # Stage 12-D: the final planner-v2 promotion audit. Correctness/diagnostic
    # data only -- it will never be used for an allocator comparison.
    "stage12d_promotion_audit": (47_000, 47_030),
}


def block_seeds(name: str, count: int | None = None) -> list[int]:
    """The seeds of a registered block, optionally just the first `count`."""
    if name not in SEED_BLOCKS:
        raise KeyError(f"unknown seed block {name!r}; known: {sorted(SEED_BLOCKS)}")
    start, stop = SEED_BLOCKS[name]
    if count is not None:
        if count > stop - start:
            raise ValueError(
                f"block {name!r} holds {stop - start} ordinals, asked for {count}")
        stop = start + count
    return [stage8_seed(i) for i in range(start, stop)]


# --------------------------------------------------------------------------- #
# headings
# --------------------------------------------------------------------------- #
# Re-exported from `planner.node`, which owns state identity, rather than defined
# twice. Stage 8.5 moved the canonical copy there when `AStar3D` began keying its
# closed set on the heading: two orderings that agreed by inspection would be one
# edit away from silently reinterpreting every `heading` column already on disk.
from planner.node import HEADINGS, HEADING_START, heading_index  # noqa: E402

#: Stage 8's name for `HEADING_START`. Both names are kept: the shards and the
#: Stage 8 tests were written against this one.
HEADING_NONE = HEADING_START


# --------------------------------------------------------------------------- #
# vocabularies
# --------------------------------------------------------------------------- #
#: What a label actually is. Never call anything but `exact` ground truth.
LABEL_QUALITY: tuple[str, ...] = ("exact", "reference", "approximate")

#: Where a sample sits in the scenario. A sample may satisfy several; the stored
#: `sample_category` is the first match in THIS order, and `category_mask` keeps
#: the rest. Ordering is by specificity: the rarer, more diagnostic categories
#: win, so a pilot's rare classes do not get swallowed by `open_space`.
SAMPLE_CATEGORIES: tuple[str, ...] = (
    "goal_near",
    "start_near",
    "dynamic_relevant",
    "energy_tight",
    "obstacle_near",
    "wind_adverse",
    "on_path",
    "near_path",
    "detour",
    "open_space",
)
_CATEGORY_INDEX = {name: i for i, name in enumerate(SAMPLE_CATEGORIES)}


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DiversitySweep:
    """Per-scenario parameter ranges for the Stage 9 full run.

    The Stage 8 pilot fixed 300 m and 2.0 kg so that per-scenario runtime was
    comparable while the label semantics were being proved. That is exactly the
    wrong dataset to train on: a network that has only seen one mass cannot learn
    a mass-sensitive heuristic, and `h*` scales with mass through the energy term.

    Ranges come from `data_generation.heuristic.vary`, never from literals here,
    and each drawn value is stored per scenario so results can be bucketed later.
    """

    map_size: tuple[float, float] = (300.0, 900.0)
    fill_ratio: tuple[float, float] = (0.25, 0.65)
    wind_speed: tuple[float, float] = (0.0, 12.0)
    payload_kg: tuple[float, float] = (0.0, 5.0)
    start_goal_fraction: tuple[float, float] = (0.30, 0.85)
    battery_margin: tuple[float, float] = (1.05, 3.0)
    enabled: bool = False

    @classmethod
    def from_config(cls, block: Mapping[str, Any]) -> "DiversitySweep":
        vary = dict(block.get("vary", {}) or {})
        defaults = cls()

        def pair(name: str, fallback: tuple[float, float]) -> tuple[float, float]:
            value = vary.get(name)
            if value is None:
                return fallback
            low, high = float(value[0]), float(value[1])
            if high < low:
                raise ValueError(f"{name} range is inverted: {value}")
            return (low, high)

        return cls(
            map_size=pair("map_size", defaults.map_size),
            fill_ratio=pair("fill_ratio", defaults.fill_ratio),
            wind_speed=pair("wind_speed", defaults.wind_speed),
            payload_kg=pair("payload_kg", defaults.payload_kg),
            start_goal_fraction=pair("start_goal_fraction",
                                     defaults.start_goal_fraction),
            battery_margin=pair("battery_margin", defaults.battery_margin),
            enabled=bool(vary.get("enabled", defaults.enabled)),
        )

    def draw(self, rng: np.random.Generator) -> dict[str, float]:
        """One scenario's parameters. Stored verbatim for bucketed analysis."""
        size = float(np.round(rng.uniform(*self.map_size) / 10.0) * 10.0)
        return {
            "map_size": size,
            "fill_ratio": float(rng.uniform(*self.fill_ratio)),
            "wind_speed": float(rng.uniform(*self.wind_speed)),
            "payload_kg": float(rng.uniform(*self.payload_kg)),
            "start_goal_fraction": float(rng.uniform(*self.start_goal_fraction)),
            "battery_margin": float(rng.uniform(*self.battery_margin)),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "map_size": list(self.map_size),
            "fill_ratio": list(self.fill_ratio),
            "wind_speed": list(self.wind_speed),
            "payload_kg": list(self.payload_kg),
            "start_goal_fraction": list(self.start_goal_fraction),
            "battery_margin": list(self.battery_margin),
        }


@dataclass(frozen=True)
class Stage8Config:
    """`data_generation.heuristic` in YAML. Every knob lives there, none here."""

    out_dir: Path = Path("data/heuristic")
    map_size: float = 300.0
    samples_per_scenario: int = 50
    scenarios: dict[str, int] = field(
        default_factory=lambda: {"train": 32, "val": 4, "development": 4}
    )
    reverse_budget: int = 120_000
    patch_radius: int = 2
    goal_near_voxels: float = 3.0
    start_near_voxels: float = 3.0
    near_path_voxels: float = 2.0
    detour_ratio: float = 1.6
    obstacle_near_voxels: float = 1.5
    wind_adverse_ms: float = 1.5
    energy_tight_ratio: float = 1.15
    dynamic_relevant_voxels: float = 3.0
    payload_kg: float = 2.0
    sweep: DiversitySweep = field(default_factory=DiversitySweep)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Stage8Config":
        block = dict((cfg.get("data_generation", {}) or {}).get("heuristic", {}) or {})
        defaults = cls()
        # `scenarios` is the full-run target (an int); the pilot's per-split counts
        # live under `scenarios_per_split` so the two cannot be confused.
        scenarios = dict(block.get("scenarios_per_split", {}) or {}) or defaults.scenarios
        return cls(
            out_dir=Path(str(block.get("out_dir", defaults.out_dir))),
            map_size=float(block.get("map_size", defaults.map_size)),
            samples_per_scenario=int(
                block.get("samples_per_scenario", defaults.samples_per_scenario)
            ),
            scenarios={str(k): int(v) for k, v in scenarios.items()},
            reverse_budget=int(block.get("reverse_budget", defaults.reverse_budget)),
            patch_radius=int(block.get("patch_radius", defaults.patch_radius)),
            goal_near_voxels=float(
                block.get("goal_near_voxels", defaults.goal_near_voxels)),
            start_near_voxels=float(
                block.get("start_near_voxels", defaults.start_near_voxels)),
            near_path_voxels=float(
                block.get("near_path_voxels", defaults.near_path_voxels)),
            detour_ratio=float(block.get("detour_ratio", defaults.detour_ratio)),
            obstacle_near_voxels=float(
                block.get("obstacle_near_voxels", defaults.obstacle_near_voxels)),
            wind_adverse_ms=float(
                block.get("wind_adverse_ms", defaults.wind_adverse_ms)),
            energy_tight_ratio=float(
                block.get("energy_tight_ratio", defaults.energy_tight_ratio)),
            dynamic_relevant_voxels=float(
                block.get("dynamic_relevant_voxels", defaults.dynamic_relevant_voxels)),
            payload_kg=float(block.get("payload_kg", defaults.payload_kg)),
            sweep=DiversitySweep.from_config(block),
        )

    @property
    def total_scenarios(self) -> int:
        return sum(self.scenarios.values())


# --------------------------------------------------------------------------- #
# scenario construction
# --------------------------------------------------------------------------- #
@dataclass
class ScenarioBuild:
    """One Stage 8 scenario: the city, the planner, and the query it poses."""

    seed: int
    scenario: Any
    planner: Any
    start_index: tuple[int, int, int]
    goal_index: tuple[int, int, int]
    home_index: tuple[int, int, int]
    mass: float
    payload_kg: float
    carrying: bool
    battery_capacity_wh: float
    reserve_wh: float
    #: The drawn scenario parameters, kept so results can be bucketed by map
    #: size, payload, wind and so on without regenerating anything.
    parameters: dict[str, Any] = field(default_factory=dict)


def _scenario_config(
    cfg: Mapping[str, Any], seed: int, stage8: Stage8Config
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A fixed-size city. Stage 8 varies the seed, not the map dimensions.

    Stage 6 varied map size per sample because the allocator had to generalise
    across fleet and city sizes. Here the map size sets the reverse search's
    state-space size, and a pilot whose runtime per scenario swings by 4x tells
    you much less about generation throughput.
    """
    import copy

    scenario_cfg = copy.deepcopy(dict(cfg))
    if not stage8.sweep.enabled:
        scenario_cfg["environment"]["map"]["size_x"] = float(stage8.map_size)
        scenario_cfg["environment"]["map"]["size_y"] = float(stage8.map_size)
        return scenario_cfg, {"map_size": float(stage8.map_size),
                              "payload_kg": float(stage8.payload_kg),
                              "swept": False}

    # Drawn from the seed alone, so a scenario's parameters are reproducible from
    # its seed with no shared state -- which is what lets workers be independent.
    drawn = stage8.sweep.draw(np.random.default_rng(int(seed) ^ 0x9E37_79B9))
    environment = scenario_cfg["environment"]
    environment["map"]["size_x"] = drawn["map_size"]
    environment["map"]["size_y"] = drawn["map_size"]
    environment["buildings"]["fill_ratio"] = drawn["fill_ratio"]
    environment["wind"]["reference_speed"] = drawn["wind_speed"]
    drawn["swept"] = True
    return scenario_cfg, drawn


def build_scenario(
    cfg: Mapping[str, Any], seed: int, stage8: Stage8Config | None = None
) -> ScenarioBuild:
    """Build scenario `seed`. A pure function of `(cfg, seed)`."""
    from environment import CityGenerator
    from planner.astar3d import AStar3D
    from uav.battery import Battery

    stage8 = stage8 or Stage8Config.from_config(cfg)
    if int(seed) <= STAGE7_SEED_MAX:
        raise PermissionError(
            f"seed {seed} lies in the Stage 6/7 range (<= {STAGE7_SEED_MAX}); "
            "Stage 8 must not reuse a seed Stage 7 trained, validated or sealed on"
        )
    scenario_cfg, drawn = _scenario_config(cfg, int(seed), stage8)
    scenario = CityGenerator.from_config(scenario_cfg).generate(seed=int(seed))
    voxel_map = scenario.voxel_map
    planner = AStar3D.from_config(
        scenario_cfg, voxel_map, obstacles=scenario.obstacles
    )
    checker = planner.constraints

    rng = np.random.default_rng(int(seed) ^ 0x5F8A_1C3D)
    start_index = _draw_flyable(voxel_map, checker, rng)
    separation = float(drawn.get("start_goal_fraction", 0.45))
    goal_index = _draw_flyable(voxel_map, checker, rng, away_from=start_index,
                               min_voxels=separation * max(voxel_map.shape[:2]))
    home_index = start_index

    battery = Battery.from_config(scenario_cfg["uav"]["battery"])
    payload = float(drawn.get("payload_kg", stage8.payload_kg))
    mass = planner.energy_model.config.empty_mass + payload
    return ScenarioBuild(
        seed=int(seed),
        scenario=scenario,
        planner=planner,
        start_index=start_index,
        goal_index=goal_index,
        home_index=home_index,
        mass=mass,
        payload_kg=payload,
        carrying=True,
        battery_capacity_wh=float(battery.capacity_wh),
        reserve_wh=float(battery.reserve_energy),
        parameters=drawn,
    )


def _draw_flyable(
    voxel_map: Any,
    checker: Any,
    rng: np.random.Generator,
    away_from: tuple[int, int, int] | None = None,
    min_voxels: float = 0.0,
) -> tuple[int, int, int]:
    """Draw a flyable voxel, optionally at least `min_voxels` from `away_from`.

    Enumerates the flyable set and permutes it rather than rejection-sampling.
    Rejection sampling worked at the pilot's fixed 300 m / 0.62 fill, then failed
    outright once the Stage 9 sweep started drawing 0.65-fill cities: 4 000
    misses in a row is not a rare event when the flyable fraction and the
    separation constraint fight each other, and "the map may be fully blocked"
    was the wrong diagnosis for a map that was merely dense.

    Falls back to the most distant flyable voxel when nothing meets the
    separation, so a legitimately cramped city yields a shorter query instead of
    killing the run.
    """
    candidates = np.argwhere(checker.flyable)
    if candidates.size == 0:
        raise RuntimeError("no flyable voxel exists in this map")

    order = rng.permutation(len(candidates))
    if away_from is None:
        chosen = candidates[order[0]]
        return (int(chosen[0]), int(chosen[1]), int(chosen[2]))

    anchor = np.asarray(away_from[:2], dtype=np.float64)
    planar = candidates[:, :2].astype(np.float64)
    distance = np.linalg.norm(planar - anchor, axis=1)
    far_enough = np.nonzero(distance >= min_voxels)[0]
    if far_enough.size:
        # Permute, then take the first match, so the draw stays a pure function
        # of the seed rather than of numpy's argwhere ordering.
        pick = next(i for i in order if distance[i] >= min_voxels)
    else:
        pick = int(np.argmax(distance))
    chosen = candidates[pick]
    return (int(chosen[0]), int(chosen[1]), int(chosen[2]))


# --------------------------------------------------------------------------- #
# Tier A: exact reverse cost-to-go
# --------------------------------------------------------------------------- #
def reverse_cost_to_go(
    build: ScenarioBuild,
    budget: int,
    dynamic_mode: str = "ignore",
) -> tuple[dict[tuple[int, int, int, int], float], dict[str, Any]]:
    """Exact `h*` over `(x, y, z, heading)` states, by Dijkstra from the goal.

    Returns `(labels, meta)`. Every entry of `labels` is EXACT for the planner's
    own cost function under `dynamic_mode`: Dijkstra settles in non-decreasing
    order, so a budget truncates coverage without ever admitting an over- or
    under-estimate. States never settled are simply absent -- they are not
    "unreachable", and the caller must not read them as such.

    `dynamic_mode` is the static view by construction. `"ignore"` uses static
    geometry only; `"swept_mask"` additionally forbids the union of the movers
    over the prediction horizon, which is still time-free and therefore still
    admits an exact reverse search. `"time_indexed"` is NOT accepted here -- see
    `time_indexed_reference()` for why it needs a different treatment.
    """
    if dynamic_mode not in ("ignore", "swept_mask"):
        raise ValueError(
            f"reverse_cost_to_go needs a time-free dynamic view, got "
            f"{dynamic_mode!r}; time_indexed labels come from "
            "time_indexed_reference()"
        )
    planner = build.planner
    checker = planner.constraints
    if dynamic_mode == "ignore":
        checker.disable_dynamic()
    else:
        checker.prepare_dynamic_mask(0.0)

    model = planner.transition_model(build.mass, build.carrying)
    primitives = model.primitives
    turn_table = model.turn_table
    deltas = tuple(primitives)
    is_flyable = checker.is_flyable_fast
    is_free = checker.is_free_fast
    no_corner_cutting = checker.config.forbid_corner_cutting
    dynamic_blocked = checker.dynamic_bytes
    step_cost = model.step_cost

    goal = build.goal_index
    started = time.perf_counter()

    # A state is (x, y, z, heading-that-arrived-here). The goal costs 0 to finish
    # from, whichever way you came in -- including HEADING_NONE, which is the
    # state a plan that starts on the goal is in.
    best: dict[tuple[int, int, int, int], float] = {}
    heap: list[tuple[float, tuple[int, int, int, int]]] = []
    for h in range(HEADING_NONE + 1):
        state = (goal[0], goal[1], goal[2], h)
        best[state] = 0.0
        heap.append((0.0, state))
    heapq.heapify(heap)

    settled: dict[tuple[int, int, int, int], float] = {}
    pushes = 0
    while heap and len(settled) < budget:
        value, state = heapq.heappop(heap)
        if state in settled:
            continue
        settled[state] = value
        vx, vy, vz, h_in = state
        if h_in == HEADING_NONE:
            # Nothing arrives at a state by "no edge" except the plan's own root,
            # so there is no predecessor to expand through. The value is still
            # meaningful and is exactly what a search rooted here would face.
            continue
        d = HEADINGS[h_in]
        ux, uy, uz = vx - d[0], vy - d[1], vz - d[2]
        if not is_flyable(ux, uy, uz):
            continue
        if no_corner_cutting and primitives[d].diagonal:
            # The forward search refuses a diagonal that squeezes past a corner,
            # so the reverse search must refuse the same edge or it would label a
            # route the planner cannot fly.
            if d[0] and not is_free(ux + d[0], uy, uz):
                continue
            if d[1] and not is_free(ux, uy + d[1], uz):
                continue
            if d[2] and not is_free(ux, uy, uz + d[2]):
                continue
        if dynamic_blocked is not None and dynamic_blocked[checker.linear(vx, vy, vz)]:
            continue

        # The e-independent part of C(u, e, d), paid once for all 27 headings.
        base = step_cost((ux, uy, uz), (vx, vy, vz), previous=None)
        turn_coeff = primitives[d].turn_coeff
        row = turn_table
        for e_index in range(HEADING_NONE + 1):
            if e_index == HEADING_NONE:
                candidate = base + value
            else:
                candidate = base + turn_coeff * row[HEADINGS[e_index]][d] + value
            key = (ux, uy, uz, e_index)
            if key in settled:
                continue
            known = best.get(key)
            if known is not None and known <= candidate + 1e-12:
                continue
            best[key] = candidate
            heapq.heappush(heap, (candidate, key))
            pushes += 1

    meta = {
        "solver": "reverse_dijkstra_heading",
        "dynamic_mode": dynamic_mode,
        "settled_states": len(settled),
        "budget": int(budget),
        "budget_exhausted": bool(len(settled) >= budget),
        "heap_pushes": pushes,
        "seconds": round(time.perf_counter() - started, 3),
        "optimality_known": True,
        "deltas": len(deltas),
    }
    return settled, meta


# --------------------------------------------------------------------------- #
# Tier B: time-dependent reference labels
# --------------------------------------------------------------------------- #
def time_indexed_reference(
    build: ScenarioBuild,
    index: tuple[int, int, int],
    t0: float,
    start_energy_wh: float | None = None,
) -> tuple[float | None, dict[str, Any]]:
    """Remaining cost from `index` at time `t0`, under time-indexed movers.

    This is a REFERENCE label, never `exact`, and the reason is structural rather
    than budgetary. `SearchNode.key` is `(x, y, z, energy_bin, mass_bin, phase)`;
    arrival time is not in it. Under `time_indexed` the feasibility of a voxel
    depends on when you get there, so a state closed at one arrival time is never
    reconsidered at a better one and the forward search is not guaranteed to
    return the optimum. Calling this `exact` would be the exact lie that
    `LABEL_QUALITY` exists to prevent.

    Returns `(cost, meta)` with `cost=None` when no plan was found -- the caller
    must record that as unreachable and must not substitute a large constant.
    """
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    result = build.planner.plan(
        voxel_map.index_to_world(index),
        voxel_map.index_to_world(build.goal_index),
        payload_weight=build.payload_kg,
        mission_state=MissionState.DELIVERY,
        start_energy_wh=start_energy_wh,
        snap=False,
        t0=float(t0),
        dynamic_mode="time_indexed",
    )
    meta = {
        "solver": "forward_astar_time_indexed",
        "expanded": int(result.expanded_nodes),
        "generated": int(result.generated_nodes),
        "runtime_ms": round(float(result.runtime_ms), 3),
        "optimality_known": False,
        "failure_reason": result.failure_reason,
    }
    return (float(result.cost) if result.success else None), meta


# --------------------------------------------------------------------------- #
# features -- everything here must be knowable when A* expands the node
# --------------------------------------------------------------------------- #
#: Index map of `state_features`. Written down because a bare float32 column in a
#: shard is unreadable six months later.
STATE_FEATURE_NAMES: tuple[str, ...] = (
    "x_norm", "y_norm", "z_norm",
    "dx_norm", "dy_norm", "dz_norm",
    "euclid_norm",
    "energy_ratio",
    "payload_ratio",
    "mission_state_code",
    "time_norm",
    "heading_x", "heading_y", "heading_z",
    "is_root",
)
GOAL_FEATURE_NAMES: tuple[str, ...] = (
    "goal_x_norm", "goal_y_norm", "goal_z_norm",
    "home_x_norm", "home_y_norm", "home_z_norm",
    "home_distance_norm",
    "reserve_ratio",
)
#: `environment_features` is the flattened local occupancy patch followed by
#: these scalars.
ENV_SCALAR_NAMES: tuple[str, ...] = (
    "risk",
    "wind_x", "wind_y", "wind_z",
    "wind_along_goal",
    "clearance_voxels",
    "mover_count_near",
    "mover_min_distance_norm",
    "swept_blocked",
)

#: Nothing derived from the optimal path, the reverse search, the label, or any
#: obstacle position beyond what the planner itself may forecast. A search that
#: could not compute a feature at expansion time cannot use it at inference time
#: either, so a leaked feature is not merely cheating -- it is unusable.
FORBIDDEN_FEATURE_SOURCES: tuple[str, ...] = (
    "target_cost_to_go", "optimal_path", "expert_path", "reverse_labels",
    "sample_category", "remaining_path_length",
)


def _clearance_voxels(checker: Any, index: tuple[int, int, int], limit: int = 4) -> float:
    """Chebyshev radius of the largest all-flyable cube centred on `index`."""
    ix, iy, iz = index
    for radius in range(1, limit + 1):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy), abs(dz)) != radius:
                        continue
                    if not checker.is_flyable_fast(ix + dx, iy + dy, iz + dz):
                        return float(radius - 1)
    return float(limit)


def build_features(
    build: ScenarioBuild,
    index: tuple[int, int, int],
    heading: int,
    remaining_energy: float,
    time_s: float,
    patch_radius: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """`(state_features, goal_features, environment_features)` for one state.

    Takes no label, no path and no reverse-search result -- by signature, not by
    convention. `test_features_carry_no_future_information` leans on that: it
    rebuilds every pilot row's features from the scenario alone and requires them
    to match exactly.
    """
    voxel_map = build.scenario.voxel_map
    checker = build.planner.constraints
    nx, ny, nz = voxel_map.shape[:3]
    diag = math.sqrt(nx * nx + ny * ny + nz * nz)
    goal = build.goal_index
    home = build.home_index

    dx, dy, dz = (goal[0] - index[0], goal[1] - index[1], goal[2] - index[2])
    euclid = math.sqrt(dx * dx + dy * dy + dz * dz)
    hv = (0.0, 0.0, 0.0) if heading == HEADING_NONE else HEADINGS[heading]
    hnorm = math.sqrt(hv[0] ** 2 + hv[1] ** 2 + hv[2] ** 2) or 1.0

    capacity = build.battery_capacity_wh
    state = np.array([
        index[0] / nx, index[1] / ny, index[2] / nz,
        dx / diag, dy / diag, dz / diag,
        euclid / diag,
        (remaining_energy / capacity) if math.isfinite(remaining_energy) else 1.0,
        build.payload_kg / max(build.payload_kg, 1e-6),
        0.0,                                     # DELIVERY; RETURN would be 1.0
        time_s / 600.0,
        hv[0] / hnorm, hv[1] / hnorm, hv[2] / hnorm,
        1.0 if heading == HEADING_NONE else 0.0,
    ], dtype=np.float64)

    goal_feat = np.array([
        goal[0] / nx, goal[1] / ny, goal[2] / nz,
        home[0] / nx, home[1] / ny, home[2] / nz,
        math.dist(index, home) / diag,
        build.reserve_wh / capacity,
    ], dtype=np.float64)

    # local occupancy: 1.0 where the UAV may fly, 0.0 where it may not. Out of
    # bounds reads as blocked, which is what the planner also does.
    r = int(patch_radius)
    side = 2 * r + 1
    patch = np.zeros(side * side * side, dtype=np.float64)
    k = 0
    for ox in range(-r, r + 1):
        for oy in range(-r, r + 1):
            for oz in range(-r, r + 1):
                patch[k] = 1.0 if checker.is_flyable_fast(
                    index[0] + ox, index[1] + oy, index[2] + oz) else 0.0
                k += 1

    wind = np.asarray(voxel_map.wind_at(index), dtype=np.float64)
    if euclid > 0.0:
        along = float(np.dot(wind, np.array([dx, dy, dz], dtype=np.float64)) / euclid)
    else:
        along = 0.0

    obstacles = build.scenario.obstacles
    world = np.asarray(voxel_map.index_to_world(index), dtype=np.float64)
    mover_count, mover_min = 0, float("inf")
    if obstacles is not None and len(obstacles) > 0:
        radius_m = 3.0 * float(voxel_map.voxel_size)
        for obstacle in obstacles:
            distance = float(np.linalg.norm(
                np.asarray(obstacle.position_at(time_s), dtype=np.float64) - world))
            mover_min = min(mover_min, distance)
            if distance <= radius_m:
                mover_count += 1
    blocked = checker.dynamic_bytes
    swept = 0.0
    if blocked is not None:
        swept = 1.0 if blocked[checker.linear(*index)] else 0.0

    scalars = np.array([
        float(voxel_map.risk_at(index)),
        wind[0], wind[1], wind[2],
        along,
        _clearance_voxels(checker, index),
        float(mover_count),
        (mover_min / (diag * float(voxel_map.voxel_size)))
        if math.isfinite(mover_min) else 1.0,
        swept,
    ], dtype=np.float64)
    return state, goal_feat, np.concatenate([patch, scalars])


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
def optimal_path_from_labels(
    build: ScenarioBuild,
    labels: dict[tuple[int, int, int, int], float],
) -> list[tuple[int, int, int]]:
    """The true optimal route, read straight off the exact labels.

    Greedy descent on `h*` is exact here precisely because `h*` is exact: at each
    state the successor minimising `C + h*` is on an optimal path by definition.
    Deliberately NOT taken from `AStar3D.plan()`: that search closes on a key
    without the incoming heading and so returns a slightly suboptimal route on
    about 40% of scenarios (see `docs/STAGE8_HEURISTIC_DATA.md`). Labelling
    `on_path` from it would mislabel the very samples the category exists for.
    """
    model = build.planner.transition_model(build.mass, build.carrying)
    goal = build.goal_index
    node, heading = build.start_index, HEADING_NONE
    if (*node, heading) not in labels:
        return []
    path = [node]
    for _ in range(4 * sum(build.scenario.voxel_map.shape[:3])):
        if node == goal:
            return path
        best: tuple[float, tuple[int, int, int], int] | None = None
        for delta, primitive in model.primitives.items():
            nxt = (node[0] + delta[0], node[1] + delta[1], node[2] + delta[2])
            successor = labels.get((*nxt, heading_index(delta)))
            if successor is None:
                continue
            try:
                step = model.step_cost(
                    node, nxt, None if heading == HEADING_NONE else HEADINGS[heading])
            except ValueError:
                continue
            total = step + successor
            if best is None or total < best[0]:
                best = (total, nxt, heading_index(delta))
        if best is None:
            return path
        node, heading = best[1], best[2]
        path.append(node)
    return path


def _category_mask(
    build: ScenarioBuild,
    index: tuple[int, int, int],
    on_path: set[tuple[int, int, int]],
    path_points: FloatArray,
    label: float,
    analytic: float,
    energy_factor: float,
    stage8: Stage8Config,
) -> int:
    """Every category the sample satisfies, as a bitmask over SAMPLE_CATEGORIES."""
    checker = build.planner.constraints
    voxel_map = build.scenario.voxel_map
    mask = 0
    point = np.array(index, dtype=np.float64)

    if math.dist(index, build.goal_index) <= stage8.goal_near_voxels:
        mask |= 1 << _CATEGORY_INDEX["goal_near"]
    if math.dist(index, build.start_index) <= stage8.start_near_voxels:
        mask |= 1 << _CATEGORY_INDEX["start_near"]

    obstacles = build.scenario.obstacles
    if obstacles is not None and len(obstacles) > 0:
        world = np.asarray(voxel_map.index_to_world(index), dtype=np.float64)
        reach = stage8.dynamic_relevant_voxels * float(voxel_map.voxel_size)
        for obstacle in obstacles:
            if float(np.linalg.norm(
                    np.asarray(obstacle.position_at(0.0), dtype=np.float64)
                    - world)) <= reach:
                mask |= 1 << _CATEGORY_INDEX["dynamic_relevant"]
                break

    if energy_factor <= stage8.energy_tight_ratio:
        mask |= 1 << _CATEGORY_INDEX["energy_tight"]
    if _clearance_voxels(checker, index) <= stage8.obstacle_near_voxels:
        mask |= 1 << _CATEGORY_INDEX["obstacle_near"]

    wind = np.asarray(voxel_map.wind_at(index), dtype=np.float64)
    direction = np.array(build.goal_index, dtype=np.float64) - point
    norm = float(np.linalg.norm(direction))
    if norm > 0.0 and float(np.dot(wind, direction) / norm) <= -stage8.wind_adverse_ms:
        mask |= 1 << _CATEGORY_INDEX["wind_adverse"]

    if index in on_path:
        mask |= 1 << _CATEGORY_INDEX["on_path"]
    elif path_points.size and float(
            np.min(np.linalg.norm(path_points - point, axis=1))
    ) <= stage8.near_path_voxels:
        mask |= 1 << _CATEGORY_INDEX["near_path"]

    if analytic > 1e-9 and label / analytic >= stage8.detour_ratio:
        mask |= 1 << _CATEGORY_INDEX["detour"]

    # `open_space` is the exact complement of `obstacle_near`, not an independent
    # test with its own threshold. That is deliberate: with two independent
    # thresholds the clearance band between them belonged to no category at all,
    # the mask came out 0, and `_primary_category` fell back to a bit it had not
    # set. Making them partition means every sample has at least one category and
    # the primary one is always present in its own mask.
    if not mask & (1 << _CATEGORY_INDEX["obstacle_near"]):
        mask |= 1 << _CATEGORY_INDEX["open_space"]
    return mask


def _primary_category(mask: int) -> int:
    for i, _ in enumerate(SAMPLE_CATEGORIES):
        if mask & (1 << i):
            return i
    raise AssertionError(
        "a sample matched no category; `_category_mask` must guarantee at least "
        "one bit, or the primary category will not be in its own mask"
    )


def sample_states(
    build: ScenarioBuild,
    labels: dict[tuple[int, int, int, int], float],
    stage8: Stage8Config,
    count: int,
) -> list[dict[str, Any]]:
    """Draw `count` labelled states, stratified over `SAMPLE_CATEGORIES`.

    Stratifying rather than sampling uniformly is the whole point of section 10:
    a uniform draw over settled states is overwhelmingly open space far from the
    route, and a network trained on it learns "how far is the goal" and nothing
    about the situations where a heuristic actually has to earn its keep.
    """
    rng = np.random.default_rng(build.seed ^ 0x2B7E_1516)
    checker = build.planner.constraints
    voxel_map = build.scenario.voxel_map
    planner = build.planner
    goal = build.goal_index

    path = optimal_path_from_labels(build, labels)
    on_path = set(path)
    path_points = (np.array(path, dtype=np.float64) if path
                   else np.zeros((0, 3), dtype=np.float64))

    states = list(labels)
    if not states:
        return []
    order = rng.permutation(len(states))
    # A pool rather than the whole settled set: categorising 180 000 states costs
    # more than the reverse search that produced them.
    pool_size = min(len(states), max(40 * count, 4000))

    buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(SAMPLE_CATEGORIES))}
    for position in order[:pool_size]:
        x, y, z, heading = states[int(position)]
        index = (x, y, z)
        label = labels[(x, y, z, heading)]
        analytic = float(planner.heuristic(index, goal, build.mass))
        lower_bound = float(
            checker.return_energy_estimate(index, goal, build.mass))
        factor = float(rng.uniform(0.7, 3.0))
        remaining = build.reserve_wh + lower_bound * factor
        remaining = min(remaining, build.battery_capacity_wh)
        # `lower_bound` is admissible, so `factor < 1` is a PROOF that no route
        # fits in the battery -- not a guess, and not a reason to invent a cost.
        battery_blocks = (remaining - build.reserve_wh) < lower_bound - 1e-9
        time_s = float(rng.uniform(0.0, 240.0))
        mask = _category_mask(build, index, on_path, path_points, label, analytic,
                              factor, stage8)
        buckets[_primary_category(mask)].append({
            "index": index,
            "heading": int(heading),
            "target": float("nan") if battery_blocks else float(label),
            "analytic": analytic,
            "reachable": not battery_blocks,
            "remaining_energy": float(remaining),
            "energy_lower_bound": lower_bound,
            "time_s": time_s,
            "category": _primary_category(mask),
            "category_mask": int(mask),
        })

    # Round-robin over non-empty buckets so a rare category is not crowded out.
    chosen: list[dict[str, Any]] = []
    cursors = {i: 0 for i in buckets}
    while len(chosen) < count:
        progressed = False
        for i in range(len(SAMPLE_CATEGORIES)):
            if len(chosen) >= count:
                break
            bucket = buckets[i]
            if cursors[i] < len(bucket):
                chosen.append(bucket[cursors[i]])
                cursors[i] += 1
                progressed = True
        if not progressed:
            break
    return chosen


# --------------------------------------------------------------------------- #
# rows and shards
# --------------------------------------------------------------------------- #
#: Solvers that may produce a label, and what each one's `optimality_known` is.
LABEL_SOLVERS: tuple[str, ...] = (
    "reverse_dijkstra_heading",     # exact, optimality known
    "forward_astar_time_indexed",   # reference, optimality NOT known
    "battery_lower_bound",          # proves unreachability, produces no cost
)
_SOLVER_INDEX = {name: i for i, name in enumerate(LABEL_SOLVERS)}


def build_sample_rows(
    cfg: Mapping[str, Any],
    seed: int,
    stage8: Stage8Config,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Everything one scenario contributes, as named arrays plus its provenance."""
    build = build_scenario(cfg, seed, stage8)
    labels, meta = reverse_cost_to_go(build, budget=stage8.reverse_budget,
                                      dynamic_mode="ignore")
    samples = sample_states(build, labels, stage8, stage8.samples_per_scenario)

    rows: dict[str, list[Any]] = {key: [] for key in (
        "state_features", "goal_features", "environment_features",
        "target_cost_to_go", "analytic_heuristic", "reachable",
        "state_position", "goal_position", "home_position",
        "heading", "remaining_energy", "energy_lower_bound", "payload",
        "mission_state", "time_s", "scenario_seed", "sample_category",
        "category_mask", "label_quality", "label_solver", "optimality_known",
        "solver_budget", "solver_settled_states",
    )}
    for sample in samples:
        state, goal_feat, env = build_features(
            build, sample["index"], sample["heading"],
            sample["remaining_energy"], sample["time_s"], stage8.patch_radius)
        reachable = bool(sample["reachable"])
        rows["state_features"].append(state)
        rows["goal_features"].append(goal_feat)
        rows["environment_features"].append(env)
        rows["target_cost_to_go"].append(sample["target"])
        rows["analytic_heuristic"].append(sample["analytic"])
        rows["reachable"].append(reachable)
        rows["state_position"].append(sample["index"])
        rows["goal_position"].append(build.goal_index)
        rows["home_position"].append(build.home_index)
        rows["heading"].append(sample["heading"])
        rows["remaining_energy"].append(sample["remaining_energy"])
        rows["energy_lower_bound"].append(sample["energy_lower_bound"])
        rows["payload"].append(build.payload_kg)
        rows["mission_state"].append(0)                  # DELIVERY
        rows["time_s"].append(sample["time_s"])
        rows["scenario_seed"].append(build.seed)
        rows["sample_category"].append(sample["category"])
        rows["category_mask"].append(sample["category_mask"])
        # Both branches are `exact`, and that is not an oversight: a reachable row
        # carries an exact cost from the reverse search, and an unreachable one
        # carries an exact PROOF of unreachability, because the straight-line
        # energy bound it failed is admissible. What differs is the solver, so
        # `label_solver` -- not `label_quality` -- is what tells them apart.
        rows["label_quality"].append(LABEL_QUALITY.index("exact"))
        rows["label_solver"].append(
            _SOLVER_INDEX["reverse_dijkstra_heading"] if reachable
            else _SOLVER_INDEX["battery_lower_bound"])
        rows["optimality_known"].append(True)
        rows["solver_budget"].append(stage8.reverse_budget)
        rows["solver_settled_states"].append(meta["settled_states"])

    arrays: dict[str, NDArray[Any]] = {
        "state_features": np.asarray(rows["state_features"], dtype=np.float32),
        "goal_features": np.asarray(rows["goal_features"], dtype=np.float32),
        "environment_features": np.asarray(rows["environment_features"],
                                           dtype=np.float32),
        "target_cost_to_go": np.asarray(rows["target_cost_to_go"], dtype=np.float32),
        "analytic_heuristic": np.asarray(rows["analytic_heuristic"], dtype=np.float32),
        "reachable": np.asarray(rows["reachable"], dtype=np.bool_),
        "state_position": np.asarray(rows["state_position"], dtype=np.int32),
        "goal_position": np.asarray(rows["goal_position"], dtype=np.int32),
        "home_position": np.asarray(rows["home_position"], dtype=np.int32),
        "heading": np.asarray(rows["heading"], dtype=np.int8),
        "remaining_energy": np.asarray(rows["remaining_energy"], dtype=np.float32),
        "energy_lower_bound": np.asarray(rows["energy_lower_bound"], dtype=np.float32),
        "payload": np.asarray(rows["payload"], dtype=np.float32),
        "mission_state": np.asarray(rows["mission_state"], dtype=np.uint8),
        "time_s": np.asarray(rows["time_s"], dtype=np.float32),
        "scenario_seed": np.asarray(rows["scenario_seed"], dtype=np.int64),
        "sample_category": np.asarray(rows["sample_category"], dtype=np.uint8),
        "category_mask": np.asarray(rows["category_mask"], dtype=np.int32),
        "label_quality": np.asarray(rows["label_quality"], dtype=np.uint8),
        "label_solver": np.asarray(rows["label_solver"], dtype=np.uint8),
        "optimality_known": np.asarray(rows["optimality_known"], dtype=np.bool_),
        "solver_budget": np.asarray(rows["solver_budget"], dtype=np.int64),
        "solver_settled_states": np.asarray(rows["solver_settled_states"],
                                            dtype=np.int64),
    }
    provenance = {
        "seed": build.seed,
        "samples": len(samples),
        "start_index": list(build.start_index),
        "goal_index": list(build.goal_index),
        "map_shape": [int(v) for v in build.scenario.voxel_map.shape[:3]],
        "flyable_ratio": round(float(build.planner.constraints.flyable_ratio), 6),
        # The drawn sweep values, so results can be bucketed by map size, payload
        # or wind without regenerating anything. `payload_kg` is stated
        # explicitly because it comes from the sweep when enabled and from the
        # fixed pilot value when not.
        "parameters": {**{k: (round(v, 6) if isinstance(v, float) else v)
                          for k, v in build.parameters.items()},
                       "payload_kg": round(float(build.payload_kg), 6)},
        "start_goal_voxels": round(float(math.dist(build.start_index,
                                                   build.goal_index)), 4),
        "reverse": meta,
    }
    return arrays, provenance


def _worker(payload: tuple[Mapping[str, Any], int, Stage8Config]
            ) -> tuple[int, dict[str, NDArray[Any]], dict[str, Any]]:
    """Module-level so it can be pickled by `ProcessPoolExecutor`."""
    cfg, seed, stage8 = payload
    arrays, provenance = build_sample_rows(cfg, seed, stage8)
    return int(seed), arrays, provenance


def generate_scenarios(
    cfg: Mapping[str, Any],
    seeds: Sequence[int],
    stage8: Stage8Config,
    workers: int = 1,
    progress: bool = False,
) -> tuple[list[dict[str, NDArray[Any]]], list[dict[str, Any]]]:
    """Build every scenario in `seeds`, optionally across processes.

    CPU multiprocessing, not CUDA: the reverse Dijkstra is a `heapq` workload with
    no batched arithmetic in it, exactly like the Stage 6 expert solver.

    **Worker count must not change the output.** Results are collected into a
    dict keyed by seed and re-emitted in the caller's order, so shard order is a
    function of `seeds` alone; each scenario's content is a pure function of its
    own seed, with no shared RNG. `test_multiprocessing_is_deterministic` compares
    a 1-worker and an N-worker run column by column.

    **Windows caller requirement.** `ProcessPoolExecutor` spawns rather than
    forks here, so every worker re-imports the calling `__main__` module. A
    script that calls this with `workers > 1` outside an
    `if __name__ == "__main__":` guard will re-run its own top level in each
    worker -- which does not corrupt the data, but silently multiplies the work
    and made a benchmark of this very function take four times as long as it
    should have. `main.py` is already guarded.
    """
    if workers <= 1:
        collected, provenances = [], []
        for seed in seeds:
            arrays, provenance = build_sample_rows(cfg, int(seed), stage8)
            collected.append(arrays)
            provenances.append(provenance)
            if progress:
                print(f"  seed {seed}: {provenance['samples']} samples", flush=True)
        return collected, provenances

    from concurrent.futures import ProcessPoolExecutor

    results: dict[int, tuple[dict[str, NDArray[Any]], dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        for seed, arrays, provenance in pool.map(
            _worker, [(cfg, int(s), stage8) for s in seeds]
        ):
            results[seed] = (arrays, provenance)
            if progress:
                print(f"  seed {seed}: {provenance['samples']} samples", flush=True)
    # Caller order, not completion order.
    ordered = [results[int(seed)] for seed in seeds]
    return [a for a, _ in ordered], [p for _, p in ordered]


def shard_fingerprint(arrays: Mapping[str, NDArray[Any]]) -> str:
    """A hash of the arrays themselves, independent of compression or file order.

    Comparing `.npz` bytes across runs would also compare zip metadata and
    timestamps, so a determinism test on file hashes can fail for reasons that
    have nothing to do with the data. This hashes the values.
    """
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(value.shape).encode("utf-8"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_pilot(
    cfg: Mapping[str, Any],
    stage8: Stage8Config | None = None,
    out_dir: Path | None = None,
    progress: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Generate the Stage 8 pilot: train / val / development shards + manifest.

    No `final_test` split is produced. Stage 8 is a pilot; sealing a heuristic
    test set before the schema has survived contact with a network would seal the
    wrong thing, and an unopened split cannot be un-designed later.
    """
    stage8 = stage8 or Stage8Config.from_config(cfg)
    root = Path(out_dir) if out_dir is not None else stage8.out_dir
    root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    ordinal = 0
    splits: dict[str, Any] = {}
    scenario_records: list[dict[str, Any]] = []

    for split in ("train", "val", "development"):
        n_scenarios = int(stage8.scenarios.get(split, 0))
        if n_scenarios <= 0:
            continue
        seeds = [stage8_seed(ordinal + i) for i in range(n_scenarios)]
        ordinal += n_scenarios
        collected, provenances = generate_scenarios(
            cfg, seeds, stage8, workers=workers, progress=False)
        for seed, provenance in zip(seeds, provenances):
            provenance["split"] = split
            scenario_records.append(provenance)
            if progress:
                print(f"  [{split}] seed {seed}: {provenance['samples']} samples, "
                      f"{provenance['reverse']['settled_states']} states, "
                      f"{provenance['reverse']['seconds']}s", flush=True)

        merged = {
            key: np.concatenate([block[key] for block in collected], axis=0)
            for key in collected[0]
        }
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        shard = split_dir / "shard_00000.npz"
        np.savez_compressed(shard, **merged)
        splits[split] = {
            "scenarios": n_scenarios,
            "seeds": seeds,
            "samples": int(merged["target_cost_to_go"].shape[0]),
            "shard": f"{split}/shard_00000.npz",
            "sha256": _sha256(shard),
            "bytes": shard.stat().st_size,
        }

    elapsed = time.perf_counter() - started
    total_samples = sum(block["samples"] for block in splits.values())
    manifest = {
        "created_by": "transformer/heuristic_data_generator.py (Stage 8 pilot)",
        "stage": 8,
        "kind": "pilot",
        "samples": total_samples,
        "splits": splits,
        "seed_space": {
            "base": STAGE8_SEED_BASE,
            "stride": STAGE8_SEED_STRIDE,
            "ordinals_used": ordinal,
            "reserved_range": [STAGE8_SEED_BASE,
                               STAGE8_SEED_BASE + STAGE8_SEED_STRIDE * 100_000],
            "stage7_seed_max": STAGE7_SEED_MAX,
            "disjoint_from_stage7": True,
            "note": (
                "Stage 6/7 used 2026 + 7919*i for i in [0, 1300), max 10 288 807. "
                "Every Stage 8 seed is >= 100 000 000, so disjointness is an "
                "inequality rather than a set comparison. The sealed Stage 7 "
                "final-test seeds are permanently barred from Stage 8."
            ),
        },
        "schema": {
            "state_features": list(STATE_FEATURE_NAMES),
            "goal_features": list(GOAL_FEATURE_NAMES),
            "environment_features": (
                [f"patch_{i}" for i in range((2 * stage8.patch_radius + 1) ** 3)]
                + list(ENV_SCALAR_NAMES)
            ),
            "label_quality": list(LABEL_QUALITY),
            "label_solver": list(LABEL_SOLVERS),
            "sample_categories": list(SAMPLE_CATEGORIES),
            "headings": [list(d) for d in HEADINGS] + [["none"]],
        },
        "generation": {
            "map_size_m": stage8.map_size,
            "samples_per_scenario": stage8.samples_per_scenario,
            "reverse_budget": stage8.reverse_budget,
            "patch_radius": stage8.patch_radius,
            "payload_kg": stage8.payload_kg,
            "seconds": round(elapsed, 2),
            "samples_per_second": round(total_samples / elapsed, 3) if elapsed else None,
            "workers": int(workers),
            "diversity_sweep": stage8.sweep.as_dict(),
        },
        "scenarios": scenario_records,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
