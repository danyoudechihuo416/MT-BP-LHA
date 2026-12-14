"""
evaluation/stage85_state_consistency.py
---------------------------------------
Stage 8.5: what the heading-blind closed set actually costs, and whether the
corrected one is right.

Stage      : 8.5
Status     : IMPLEMENTED (diagnostic only -- writes no training data).

Three planners are compared on identical scenarios, through one `TransitionModel`,
one `CostWeights` and one `ConstraintChecker`:

    A  legacy_voxel   A*   the Stage-4 default; the published numbers came from it
    B  voxel_heading  A*   the Stage 8.5 correction
    C  exact reverse Dijkstra over (voxel, heading)   the reference

The expectation this stage has to justify is narrow and falsifiable: on static,
deterministic scenarios **B must equal C to floating-point tolerance**. If it
does not, the correction is wrong and Stage 9 must not start.

Nothing here rewrites a Stage-4 log. Legacy numbers stay legacy numbers; these
are new measurements of a differently-keyed search.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "KeyModeResult",
    "ScenarioComparison",
    "compare_state_keys",
    "summarise_comparisons",
    "enumerate_reverse_exactness",
    "time_bin_diagnostic",
]

#: Costs below this are treated as equal. The transition model accumulates ~10^2
#: float64 additions per path, so the honest floor is a few ULP of the total,
#: not zero.
COST_TOLERANCE = 1e-9


@dataclass
class KeyModeResult:
    """One planner run, with the resource numbers Stage 10 will care about."""

    mode: str
    success: bool
    cost: float | None
    expansions: int
    generated: int
    max_open: int
    runtime_ms: float
    path_length: int
    failure_reason: str = ""

    @property
    def memory_proxy(self) -> int:
        """Peak distinct states the search had to remember.

        `max_open + generated` rather than a real allocator measurement: it is
        the quantity that actually scales with the key, it is deterministic, and
        it does not vary with what else the machine is doing. A number that moves
        when another process starts is not a regression signal.
        """
        return int(self.max_open + self.generated)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "success": self.success,
            "cost": self.cost,
            "expansions": self.expansions,
            "generated": self.generated,
            "max_open": self.max_open,
            "runtime_ms": round(self.runtime_ms, 3),
            "path_length": self.path_length,
            "memory_proxy": self.memory_proxy,
            "failure_reason": self.failure_reason,
        }


@dataclass
class ScenarioComparison:
    seed: int
    exact: float | None
    reverse_states: int
    reverse_seconds: float
    runs: dict[str, KeyModeResult] = field(default_factory=dict)

    def gap(self, mode: str) -> float | None:
        """Excess of a planner's path cost over the exact optimum, as a fraction."""
        run = self.runs.get(mode)
        if run is None or not run.success or self.exact is None or self.exact <= 0:
            return None
        return (run.cost - self.exact) / self.exact

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "exact_cost": self.exact,
            "reverse_states": self.reverse_states,
            "reverse_seconds": self.reverse_seconds,
            "runs": {name: run.as_dict() for name, run in self.runs.items()},
            "gaps": {name: self.gap(name) for name in self.runs},
        }


def _run_planner(cfg: Mapping[str, Any], build: Any, mode: str) -> KeyModeResult:
    from planner.astar3d import AStar3D
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    planner = AStar3D.from_config(
        cfg, voxel_map, obstacles=build.scenario.obstacles, state_key_mode=mode)
    started = time.perf_counter()
    result = planner.plan(
        voxel_map.index_to_world(build.start_index),
        voxel_map.index_to_world(build.goal_index),
        payload_weight=build.payload_kg,
        mission_state=MissionState.DELIVERY,
        start_energy_wh=None,
        snap=False,
        dynamic_mode="ignore",
    )
    return KeyModeResult(
        mode=mode,
        success=bool(result.success),
        cost=float(result.cost) if result.success else None,
        expansions=int(result.expanded_nodes),
        generated=int(result.generated_nodes),
        max_open=int(result.max_open_size),
        runtime_ms=(time.perf_counter() - started) * 1000.0,
        path_length=len(result.path),
        failure_reason=result.failure_reason,
    )


def compare_state_keys(
    cfg: Mapping[str, Any],
    seeds: Sequence[int],
    modes: Sequence[str] = ("legacy_voxel", "voxel_heading"),
    reverse_budget: int = 400_000,
    progress: bool = False,
) -> list[ScenarioComparison]:
    """Run every mode plus the exact reference on each scenario."""
    from planner.node import HEADING_START
    from transformer.heuristic_data_generator import (
        Stage8Config, build_scenario, reverse_cost_to_go)

    stage8 = Stage8Config.from_config(cfg)
    out: list[ScenarioComparison] = []
    for seed in seeds:
        build = build_scenario(cfg, int(seed), stage8)
        labels, meta = reverse_cost_to_go(
            build, budget=reverse_budget, dynamic_mode="ignore")
        comparison = ScenarioComparison(
            seed=int(seed),
            exact=labels.get((*build.start_index, HEADING_START)),
            reverse_states=int(meta["settled_states"]),
            reverse_seconds=float(meta["seconds"]),
        )
        for mode in modes:
            comparison.runs[mode] = _run_planner(cfg, build, mode)
        out.append(comparison)
        if progress:
            legacy = comparison.gap("legacy_voxel")
            print(f"  seed {seed}: exact {comparison.exact}, "
                  f"legacy gap {'n/a' if legacy is None else f'{legacy:.6%}'}",
                  flush=True)
    return out


def summarise_comparisons(
    comparisons: Iterable[ScenarioComparison],
    modes: Sequence[str] = ("legacy_voxel", "voxel_heading"),
) -> dict[str, Any]:
    """Sub-optimality rate, gap statistics and resource inflation per mode."""
    rows = [c for c in comparisons if c.exact is not None]
    summary: dict[str, Any] = {
        "scenarios": len(rows),
        "comparable": 0,
        "modes": {},
    }
    baseline = None
    for mode in modes:
        gaps, expansions, runtimes, memory = [], [], [], []
        failures = 0
        below_exact = []
        for row in rows:
            run = row.runs.get(mode)
            if run is None:
                continue
            if not run.success:
                failures += 1
                continue
            gap = row.gap(mode)
            if gap is None:
                continue
            gaps.append(gap)
            expansions.append(run.expansions)
            runtimes.append(run.runtime_ms)
            memory.append(run.memory_proxy)
            if run.cost < row.exact - COST_TOLERANCE:
                below_exact.append((row.seed, run.cost, row.exact))
        if not gaps:
            continue
        suboptimal = [g for g in gaps if g > COST_TOLERANCE]
        block = {
            "runs": len(gaps),
            "failures": failures,
            "suboptimal_scenarios": len(suboptimal),
            "suboptimal_rate": len(suboptimal) / len(gaps),
            "mean_gap": float(np.mean(gaps)),
            "max_gap": float(np.max(gaps)),
            "median_gap": float(np.median(gaps)),
            "mean_expansions": float(np.mean(expansions)),
            "median_expansions": float(np.median(expansions)),
            "mean_runtime_ms": float(np.mean(runtimes)),
            "median_runtime_ms": float(np.median(runtimes)),
            "mean_memory_proxy": float(np.mean(memory)),
            # A path CHEAPER than the exact optimum is impossible. If this list is
            # ever non-empty the reference is wrong, not the planner, and Stage 9
            # must not start.
            "cheaper_than_exact": below_exact,
        }
        if baseline is None:
            baseline = block
        else:
            block["expansion_inflation"] = (
                block["mean_expansions"] / baseline["mean_expansions"])
            block["runtime_inflation"] = (
                block["mean_runtime_ms"] / baseline["mean_runtime_ms"])
            block["memory_inflation"] = (
                block["mean_memory_proxy"] / baseline["mean_memory_proxy"])
        summary["modes"][mode] = block
        summary["comparable"] = max(summary["comparable"], len(gaps))
    return summary


# --------------------------------------------------------------------------- #
# section 5: full-state exactness of the reverse search
# --------------------------------------------------------------------------- #
def enumerate_reverse_exactness(
    build: Any,
    reverse_labels: Mapping[tuple[int, int, int, int], float],
    states: Sequence[tuple[int, int, int, int]],
    dynamic_mode: str = "ignore",
) -> dict[str, Any]:
    """Forward Dijkstra from each state, compared to the one reverse field.

    The reverse search computes every state's cost-to-go in a single pass. This
    recomputes a sample of them the slow, obviously-correct way -- a forward
    Dijkstra on `(voxel, heading)` from each state, terminating at the goal -- and
    compares. It exists to prove the reverse implementation is right on a
    DIRECTED graph with a turn cost, where "reverse Dijkstra" is not the trivially
    symmetric thing it is on an undirected one.

    An unreachable state must be unreachable both ways; a reachable one must
    agree within `COST_TOLERANCE`.
    """
    import heapq

    from planner.node import HEADINGS, HEADING_START

    planner = build.planner
    checker = planner.constraints
    if dynamic_mode == "ignore":
        checker.disable_dynamic()
    else:
        checker.prepare_dynamic_mask(0.0)
    model = planner.transition_model(build.mass, build.carrying)
    goal = build.goal_index
    is_flyable = checker.is_flyable_fast
    is_free = checker.is_free_fast
    no_corner_cutting = checker.config.forbid_corner_cutting
    blocked = checker.dynamic_bytes

    def forward(origin: tuple[int, int, int], heading: int) -> float | None:
        # A voxel the UAV may not occupy is not a state, so there is no
        # cost-to-go from it. Without this the forward probe happily starts
        # inside a building and steps out to a flyable neighbour, reporting a
        # finite cost for a state the reverse search correctly never settles --
        # and the two would look like they disagree when they do not.
        if not is_flyable(*origin):
            return None
        start = (*origin, heading)
        best = {start: 0.0}
        heap = [(0.0, start)]
        settled: set[tuple[int, int, int, int]] = set()
        while heap:
            value, state = heapq.heappop(heap)
            if state in settled:
                continue
            settled.add(state)
            if state[:3] == goal:
                return value
            ux, uy, uz, h_in = state
            previous = None if h_in == HEADING_START else HEADINGS[h_in]
            for index, delta in enumerate(HEADINGS):
                if delta not in model.primitives:
                    continue
                vx, vy, vz = ux + delta[0], uy + delta[1], uz + delta[2]
                if not is_flyable(vx, vy, vz):
                    continue
                if no_corner_cutting and model.primitives[delta].diagonal:
                    if delta[0] and not is_free(ux + delta[0], uy, uz):
                        continue
                    if delta[1] and not is_free(ux, uy + delta[1], uz):
                        continue
                    if delta[2] and not is_free(ux, uy, uz + delta[2]):
                        continue
                if blocked is not None and blocked[checker.linear(vx, vy, vz)]:
                    continue
                candidate = value + model.step_cost((ux, uy, uz), (vx, vy, vz),
                                                    previous)
                child = (vx, vy, vz, index)
                if child in settled:
                    continue
                known = best.get(child)
                if known is not None and known <= candidate + 1e-12:
                    continue
                best[child] = candidate
                heapq.heappush(heap, (candidate, child))
        return None

    checked, mismatches, unreachable_both, disagreed_reachability = 0, [], 0, []
    worst = 0.0
    for state in states:
        reverse = reverse_labels.get(tuple(state))
        forward_value = forward(tuple(state[:3]), int(state[3]))
        if reverse is None and forward_value is None:
            unreachable_both += 1
            continue
        if (reverse is None) != (forward_value is None):
            disagreed_reachability.append(
                (tuple(state), reverse, forward_value))
            continue
        checked += 1
        error = abs(reverse - forward_value)
        worst = max(worst, error)
        if error > COST_TOLERANCE:
            mismatches.append((tuple(state), reverse, forward_value, error))
    return {
        "states_probed": len(states),
        "reachable_checked": checked,
        "unreachable_both": unreachable_both,
        "reachability_disagreements": disagreed_reachability,
        "mismatches": mismatches,
        "max_abs_error": worst,
        "tolerance": COST_TOLERANCE,
    }


# --------------------------------------------------------------------------- #
# section 6: is a time-binned key worth it?
# --------------------------------------------------------------------------- #
def time_bin_diagnostic(
    cfg: Mapping[str, Any],
    seeds: Sequence[int],
    bins_s: Sequence[float] = (2.0, 5.0, 10.0),
    departures: Sequence[float] = (0.0, 30.0, 90.0, 180.0),
) -> dict[str, Any]:
    """Does binning arrival time into the key change what the search can find?

    Run under `time_indexed` movers, because that is the only regime where the
    question means anything: with a swept mask or static geometry, feasibility
    does not depend on when you arrive and a time bin can only cost state space.

    Reports per (bin, departure): feasibility, cost, expansions, runtime and the
    state-space blow-up against `voxel_heading`. It recommends nothing on its own
    -- the decision is written down in `docs/STAGE8_5_STATE_CONSISTENCY.md`.
    """
    from planner.astar3d import AStar3D
    from transformer.heuristic_data_generator import Stage8Config, build_scenario
    from uav.uav_state import MissionState

    stage8 = Stage8Config.from_config(cfg)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        build = build_scenario(cfg, int(seed), stage8)
        if build.scenario.obstacles is None or len(build.scenario.obstacles) == 0:
            continue
        voxel_map = build.scenario.voxel_map
        start = voxel_map.index_to_world(build.start_index)
        goal = voxel_map.index_to_world(build.goal_index)

        for t0 in departures:
            for mode, bin_s in (
                [("voxel_heading", None)]
                + [("voxel_heading_timebin", b) for b in bins_s]
            ):
                kwargs: dict[str, Any] = {"state_key_mode": mode}
                if bin_s is not None:
                    kwargs["state_time_bin_s"] = float(bin_s)
                planner = AStar3D.from_config(
                    cfg, voxel_map, obstacles=build.scenario.obstacles, **kwargs)
                started = time.perf_counter()
                result = planner.plan(
                    start, goal, payload_weight=build.payload_kg,
                    mission_state=MissionState.DELIVERY, start_energy_wh=None,
                    snap=False, t0=float(t0), dynamic_mode="time_indexed",
                )
                rows.append({
                    "seed": int(seed),
                    "t0": float(t0),
                    "mode": mode,
                    "bin_s": bin_s,
                    "feasible": bool(result.success),
                    "cost": float(result.cost) if result.success else None,
                    "expansions": int(result.expanded_nodes),
                    "generated": int(result.generated_nodes),
                    "max_open": int(result.max_open_size),
                    "runtime_ms": round((time.perf_counter() - started) * 1000.0, 3),
                })

    def _slice(mode: str, bin_s: float | None) -> list[dict[str, Any]]:
        return [r for r in rows
                if r["mode"] == mode and (bin_s is None or r["bin_s"] == bin_s)]

    baseline = _slice("voxel_heading", None)
    summary: dict[str, Any] = {
        "queries": len(baseline),
        "dynamic_mode": "time_indexed",
        "departures": list(departures),
        "baseline": _aggregate(baseline),
        "bins": {},
    }
    for bin_s in bins_s:
        block = _slice("voxel_heading_timebin", bin_s)
        aggregate = _aggregate(block)
        # Did the extra state dimension find a route the heading-only key missed,
        # or price one more cheaply? Those are the only two ways it can pay.
        rescued, cheaper, dearer = 0, 0, 0
        for base, timed in zip(baseline, block):
            assert (base["seed"], base["t0"]) == (timed["seed"], timed["t0"])
            if timed["feasible"] and not base["feasible"]:
                rescued += 1
            elif timed["feasible"] and base["feasible"]:
                if timed["cost"] < base["cost"] - COST_TOLERANCE:
                    cheaper += 1
                elif timed["cost"] > base["cost"] + COST_TOLERANCE:
                    dearer += 1
        aggregate.update({
            "newly_feasible": rescued,
            "cheaper_than_baseline": cheaper,
            "dearer_than_baseline": dearer,
            "expansion_inflation": (
                aggregate["mean_expansions"] / summary["baseline"]["mean_expansions"]
                if summary["baseline"]["mean_expansions"] else None),
            "state_inflation": (
                aggregate["mean_generated"] / summary["baseline"]["mean_generated"]
                if summary["baseline"]["mean_generated"] else None),
        })
        summary["bins"][str(bin_s)] = aggregate
    summary["rows"] = rows
    return summary


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"queries": 0, "feasible": 0, "mean_expansions": 0.0,
                "mean_generated": 0.0, "mean_runtime_ms": 0.0, "mean_cost": None}
    costs = [r["cost"] for r in rows if r["cost"] is not None]
    return {
        "queries": len(rows),
        "feasible": sum(1 for r in rows if r["feasible"]),
        "mean_expansions": float(np.mean([r["expansions"] for r in rows])),
        "mean_generated": float(np.mean([r["generated"] for r in rows])),
        "mean_runtime_ms": float(np.mean([r["runtime_ms"] for r in rows])),
        "mean_cost": float(np.mean(costs)) if costs else None,
    }
