"""
tests/stage10b2_battery_case.py
-------------------------------
The Stage 10-B2.1 section-16 battery-binding counterexample, as a reusable
deterministic fixture.

Geometry -- one horizontal plane, everything else walled off. Every intended
edge is axis-aligned, so none of them can be killed by `forbid_corner_cutting`,
and the two branch bodies are four rows apart so 26-connectivity cannot splice
them together (that splicing is what invalidated the first attempt).

        A: S -> (2,5) -> (2,4) -> ... -> (14,4) -> (14,5) -\\
                                                            C=(14,6) -> M=(15,6) -> ... -> GOAL
        B: S -> (2,7) -> (2,8) -> ... -> (14,8) -> (14,7) -/
        S = (2,6)

At C the two prefixes arrive with DIFFERENT incoming headings ((0,1,0) against
(0,-1,0)), so C holds two distinct structural states. They then share the single
edge C -> M, so at M they agree on voxel, incoming heading, payload and phase:
one `ResourceStructuralKey`, two resource labels.

Route A flies into a 12 m/s headwind and pays no risk. Route B flies with a
12 m/s tailwind through a risk-2.0 corridor. Both branches are the same length
and have the same turn count, so wind alone sets the ENERGY order and risk alone
sets the COST order -- the two orthogonal mechanisms Stage 10-B2.1 section 4
asks for. The result is `g_A < g_B` together with `E_A < E_B`: neither label
dominates the other.

Every cost, energy and feasibility number comes from the project's own
`TransitionModel`, `ConstraintChecker`, `CostWeights` and `EnergyModel`. There is
no second scoring path here, and no hard-coded objective value.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

Z = 6
S = (2, 6, Z)
C = (14, 6, Z)
M = (15, 6, Z)
GOAL = (20, 6, Z)
A_CONN_IN = [(2, 5, Z), (2, 4, Z)]
B_CONN_IN = [(2, 7, Z), (2, 8, Z)]
A_CONN_OUT = [(14, 5, Z)]
B_CONN_OUT = [(14, 7, Z)]
A_MAIN = [(x, 4, Z) for x in range(3, 15)]
B_MAIN = [(x, 8, Z) for x in range(3, 15)]
SUFFIX = [(x, 6, Z) for x in range(15, 21)]

ROUTE_A = [S] + A_CONN_IN + A_MAIN + A_CONN_OUT + [C]
ROUTE_B = [S] + B_CONN_IN + B_MAIN + B_CONN_OUT + [C]
CARVED = sorted(set(ROUTE_A) | set(ROUTE_B) | set(SUFFIX) | {M})

#: Selected on the FIXED topology (section 12 allows numeric tuning inside one
#: audited geometry). Both branches are 16 steps with equal turn counts.
HEADWIND = 12.0
TAILWIND = 12.0
RISK_B = 2.0

#: The A prefix must arrive at M ABOVE the reserve -- it is only the suffix that
#: it cannot afford. 0.6 Wh is a real margin, not a floating-point knife edge.
RESERVE_WH = 104.0
A_DEFICIT_WH = 0.6

PAYLOAD_KG = 2.0
SEED = 13572468


def scenario_config() -> dict[str, Any]:
    """Default config with the synthetic-corridor overrides.

    Only ENVIRONMENT knobs are touched. `CostWeights` is untouched: the point of
    the counterexample is that the shipped objective already admits this case.
    """
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    cfg["environment"]["map"]["size_x"] = 250.0
    cfg["environment"]["map"]["size_y"] = 250.0
    cfg["environment"]["airspace"]["building_clearance"] = 0.0
    cfg["environment"]["airspace"]["min_agl"] = 0.0
    cfg["environment"]["terrain"]["mode"] = "flat"
    cfg["environment"]["terrain"]["max_relief"] = 0.0
    cfg["environment"]["dynamic_obstacles"]["enabled"] = False
    cfg["environment"]["wind"]["enabled"] = False
    cfg["planner"]["common"]["timeout_s"] = 60.0
    return cfg


def build_voxel_map(cfg: dict[str, Any], headwind: float = HEADWIND,
                    tailwind: float = TAILWIND, risk_b: float = RISK_B):
    """Carve the corridor, then write wind and risk.

    The map MUST be edited before any `ConstraintChecker` is built: the checker
    snapshots `flyable_bytes`, `risk_flat` and the wind flats in `__init__`, so a
    later mutation would never reach the hot loop.
    """
    from environment import CityGenerator

    scenario = CityGenerator.from_config(cfg).generate(seed=SEED)
    vm = scenario.voxel_map
    occupied = np.ones(vm.shape[:3], dtype=vm.occupied.dtype)
    for voxel in CARVED:
        occupied[voxel] = 0
    vm.occupied[...] = occupied
    vm.risk[...] = 0.0
    vm.wind[...] = 0.0
    for voxel in ROUTE_A:
        vm.wind[voxel] = (-headwind, 0.0, 0.0)
    for voxel in ROUTE_B:
        vm.wind[voxel] = (tailwind, 0.0, 0.0)
        vm.risk[voxel] = risk_b
    for voxel in (S, C, *SUFFIX):
        vm.wind[voxel] = (0.0, 0.0, 0.0)
        vm.risk[voxel] = 0.0
    return scenario


def build_planner(cfg: dict[str, Any], voxel_map):
    from planner.astar3d import AStar3D

    return AStar3D.from_config(cfg, voxel_map, obstacles=None,
                               state_key_mode="voxel_heading")


def mass_of(planner) -> float:
    return planner.energy_model.config.empty_mass + PAYLOAD_KG


def neighbours(voxel: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    return [(voxel[0] + dx, voxel[1] + dy, voxel[2] + dz)
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if dx or dy or dz]


def actual_edges(planner) -> tuple[set, set, set]:
    """The graph the planner really sees, corner-cutting rule included.

    Returns (free voxels, admissible directed edges, edges killed by
    `forbid_corner_cutting`). Applying that rule is the whole point: the first
    attempt's audit skipped it and therefore reported intended diagonal edges as
    present when the search could not use them.
    """
    checker = planner.constraints
    free = {v for v in CARVED if checker.is_flyable_fast(*v)}
    edges: set = set()
    corner_blocked: set = set()
    for here in sorted(free):
        for there in neighbours(here):
            if there not in free:
                continue
            delta = tuple(there[i] - here[i] for i in range(3))
            if checker.config.forbid_corner_cutting and sum(map(abs, delta)) > 1:
                if ((delta[0] and not checker.is_free_fast(here[0] + delta[0],
                                                           here[1], here[2]))
                        or (delta[1] and not checker.is_free_fast(
                            here[0], here[1] + delta[1], here[2]))
                        or (delta[2] and not checker.is_free_fast(
                            here[0], here[1], here[2] + delta[2]))):
                    corner_blocked.add((here, there))
                    continue
            edges.add((here, there))
    return free, edges, corner_blocked


def replay_cost(planner, mass: float, path) -> tuple[float, tuple | None]:
    """Authoritative g of a path, plus its final incoming heading."""
    model = planner.transition_model(mass, True)
    total, previous = 0.0, None
    for here, there in zip(path, path[1:]):
        total += model.step_cost(here, there, previous)
        previous = tuple(there[i] - here[i] for i in range(3))
    return total, previous


def decompose(planner, mass: float, path) -> dict[str, float]:
    """Split a path's g into energy / time / risk / turn / distance."""
    model = planner.transition_model(mass, True)
    checker = planner.constraints
    weights = planner.weights
    out = {"energy": 0.0, "time": 0.0, "risk": 0.0, "turn": 0.0, "distance": 0.0}
    previous = None
    for here, there in zip(path, path[1:]):
        delta = model.delta_of(here, there)
        primitive = model.primitives[delta]
        out["energy"] += weights.w_energy * edge_energy(planner, model, here, there)
        out["time"] += weights.w_time * primitive.duration
        out["risk"] += primitive.risk_coeff * checker.risk_fast[checker.linear(*there)]
        out["distance"] += weights.w_distance * primitive.distance
        if previous is not None and primitive.turn_coeff:
            out["turn"] += primitive.turn_coeff * model.turn_table[previous][delta]
        previous = delta
    out["raw_energy_wh"] = out["energy"] / weights.w_energy
    return out


def edge_energy(planner, model, here, there) -> float:
    """Wh for one edge, at airspeed, exactly as the search computes it."""
    checker = planner.constraints
    primitive = model.primitives[model.delta_of(here, there)]
    ha, hb = checker.linear(*here), checker.linear(*there)
    wx = 0.5 * (checker.wind_x_fast[ha] + checker.wind_x_fast[hb])
    wy = 0.5 * (checker.wind_y_fast[ha] + checker.wind_y_fast[hb])
    wz = 0.5 * (checker.wind_z_fast[ha] + checker.wind_z_fast[hb])
    return primitive.energy(math.sqrt((primitive.vx - wx) ** 2
                                      + (primitive.vy - wy) ** 2
                                      + (primitive.vz - wz) ** 2))


def path_energy(planner, mass: float, path) -> float:
    model = planner.transition_model(mass, True)
    return sum(edge_energy(planner, model, a, b) for a, b in zip(path, path[1:]))


def exact_battery_reference(planner, mass: float, start_energy: float,
                            reserve: float):
    """Resource-aware exhaustive label-setting optimum on the ACTUAL graph.

    Independent of `BoundedFocalAStar`: its own Pareto labels over
    `(g, remaining_energy)` at `(voxel, incoming heading)`, its own queue. It
    walks the real corner-cutting-filtered edge set, so a third route -- if the
    carving accidentally admitted one -- would show up here rather than being
    assumed away. Returns `(J*, path)` or None.
    """
    import heapq

    from planner.node import HEADING_START, HEADINGS, heading_index

    model = planner.transition_model(mass, True)
    _, edges, _ = actual_edges(planner)
    outgoing: dict = {}
    for here, there in edges:
        outgoing.setdefault(here, []).append(there)

    best: dict = {(S, HEADING_START): [(0.0, start_energy)]}
    heap = [(0.0, -start_energy, S, HEADING_START, (S,))]
    while heap:
        g_cost, neg_energy, here, heading, path = heapq.heappop(heap)
        energy = -neg_energy
        if here == GOAL:
            return g_cost, path
        previous = None if heading == HEADING_START else HEADINGS[heading]
        for there in outgoing.get(here, ()):
            child_energy = energy - edge_energy(planner, model, here, there)
            if child_energy < reserve - 1e-9:
                continue
            child_g = g_cost + model.step_cost(here, there, previous)
            key = (there, heading_index(model.delta_of(here, there)))
            bucket = best.setdefault(key, [])
            if any(lg <= child_g + 1e-12 and le >= child_energy - 1e-9
                   for lg, le in bucket):
                continue
            best[key] = [(lg, le) for lg, le in bucket
                         if not (child_g <= lg + 1e-12
                                 and child_energy >= le - 1e-9)]
            best[key].append((child_g, child_energy))
            heapq.heappush(heap, (child_g, -child_energy, there,
                                  key[1], path + (there,)))
    return None


class BatteryCase:
    """Everything section 16 needs, measured once and shared by the tests."""

    def __init__(self) -> None:
        self.cfg = scenario_config()
        self.scenario = build_voxel_map(self.cfg)
        self.voxel_map = self.scenario.voxel_map
        self.planner = build_planner(self.cfg, self.voxel_map)
        self.mass = mass_of(self.planner)

        prefix_a, prefix_b = ROUTE_A + [M], ROUTE_B + [M]
        self.g_a, self.heading_a = replay_cost(self.planner, self.mass, prefix_a)
        self.g_b, self.heading_b = replay_cost(self.planner, self.mass, prefix_b)
        self.energy_a = path_energy(self.planner, self.mass, prefix_a)
        self.energy_b = path_energy(self.planner, self.mass, prefix_b)
        self.decomposition = {"A": decompose(self.planner, self.mass, prefix_a),
                              "B": decompose(self.planner, self.mass, prefix_b)}
        self.suffix_energy = path_energy(self.planner, self.mass, [M] + SUFFIX[1:])

        self.reserve = RESERVE_WH
        self.start_energy = (RESERVE_WH + self.energy_a
                             + (self.suffix_energy - A_DEFICIT_WH))
        self.remaining_a = self.start_energy - self.energy_a
        self.remaining_b = self.start_energy - self.energy_b

    def merge_key(self) -> tuple:
        from planner.node import heading_index

        return (*M, 0, heading_index((1, 0, 0)))

    def search(self, resource_dominance: bool, focal_weight: float = 1.0):
        from planner.bounded_focal import BoundedFocalAStar
        from uav.uav_state import MissionState

        planner = BoundedFocalAStar.from_config(
            self.cfg, self.voxel_map, obstacles=None,
            state_key_mode="voxel_heading", heuristic_provider=None,
            focal_weight=focal_weight, resource_dominance=resource_dominance)
        result = planner.plan(
            self.voxel_map.index_to_world(S), self.voxel_map.index_to_world(GOAL),
            payload_weight=PAYLOAD_KG, mission_state=MissionState.DELIVERY,
            start_energy_wh=self.start_energy, reserve_energy_wh=self.reserve,
            snap=False, dynamic_mode="ignore")
        return result, planner

    def reference(self):
        return exact_battery_reference(self.planner, self.mass,
                                       self.start_energy, self.reserve)
