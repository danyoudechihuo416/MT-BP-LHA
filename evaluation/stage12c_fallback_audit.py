"""
evaluation/stage12c_fallback_audit.py
-------------------------------------
Stage 12-C Part B: a genuine real-city `reject -> fallback -> FEASIBLE` case.

What is already evidenced, and what is not
------------------------------------------
* real-city **accept** branch — yes (Stage 12-B smoke, three cities);
* random **reject -> fallback -> infeasible** — yes (Stage 12-B rejection audit,
  60/60, though that grid can only ever be infeasible: `kappa < 1` puts the
  battery below `E_min`);
* synthetic **reject -> fallback -> costlier feasible** — yes (the section-16
  counterexample, `J = 11.973935`);
* **real-city reject -> fallback -> costlier feasible** — MISSING. This module.

The battery is constructed, never chosen
----------------------------------------
Picking a battery after looking at a route would let the diagnostic's outcome be
chosen rather than measured. Instead, for a fixed leg:

    P_obj : the exact relaxed optimum under the normal objective, energy E_obj
    P_E   : the minimum-ENERGY path over the same legal geometry, energy E_min

`P_E` is found by a Dijkstra whose edge weight is `TransitionModel.step_energy` --
the same tabulated energy the search prunes with, not a second model. The two
differ because the objective is not pure energy: `w_energy 1.0` sits alongside
`w_time 0.2`, `w_risk 0.4` and `w_turn 0.05`, so the cheapest-to-fly route and
the cheapest-by-objective route need not coincide.

A case is usable only when `E_obj - E_min > TOLERANCE_WH`. Then

    E_budget = E_min + ALPHA * (E_obj - E_min),      ALPHA = 0.5
    start    = reserve + E_budget

which makes `P_obj` energy-infeasible and leaves `P_E` with room, provided the
other finite-battery predicates hold. **ALPHA is frozen at 0.5 for every city**
and is never tuned per case.

The case is the FIRST in the frozen order that qualifies -- not the one with the
nicest result. If none qualifies, the honest outcome is
`REAL_CITY_FALLBACK_FEASIBLE_BRANCH_NOT_OBSERVED`, the section-16 evidence
stands, and **nothing about the algorithm, the weights, the wind or the risk
field is changed to manufacture one**.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import heapq
import json
import time
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap
from planner.min_energy import minimum_energy_path as _minimum_energy_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12c_fallback"
BLOCK = (46_100, 46_110)

#: FROZEN before any case was scanned.
ALPHA = 0.5
TOLERANCE_WH = 0.05
CITY_ORDER: tuple[str, ...] = ("shenzhen", "chongqing", "shanghai")
RESERVE_WH = 104.0
VOXEL_M = 10.0
MAX_EXPANSIONS = 400_000

__all__ = ["MANIFEST", "manifest_sha256", "minimum_energy_path", "scan",
           "audit_case", "ALPHA", "TOLERANCE_WH"]

MANIFEST: dict[str, Any] = {
    "stage": "12-C Part B: real-city fallback-feasible diagnostic",
    "purpose": ("exercise reject -> Pareto fallback -> FEASIBLE costlier path "
                "on real city data, the one branch Stage 12-B could not reach"),
    "not_method_tuning": ("a correctness diagnostic; it selects no planner, no "
                          "parameter and no operating point"),
    "split": list(BLOCK),
    "alpha": ALPHA,
    "alpha_frozen": ("fixed at 0.5 for every city BEFORE any case was scanned; "
                     "never tuned per city or per route"),
    "tolerance_wh": TOLERANCE_WH,
    "budget_rule": "start_energy = reserve + E_min + alpha * (E_obj - E_min)",
    "why_it_works": ("E_budget < E_obj makes the relaxed objective optimum "
                     "energy-infeasible, while E_budget > E_min leaves the "
                     "minimum-energy route room"),
    "city_order": list(CITY_ORDER),
    "subarea_order": ("the frozen Stage 12-C profiling order: centre, north, "
                      "east, south, west"),
    "route_rule": ("the same validated-lattice terminal pair the profiling "
                   "probes use -- farthest-apart resolvable pair"),
    "case_choice": ("the FIRST case in the frozen order with "
                    "E_obj - E_min > tolerance and valid terminals; never the "
                    "case with the nicest result"),
    "requirements": {
        "A": "relaxed objective solve succeeds exactly",
        "B": "certificate REJECTS the relaxed optimum",
        "C": "Pareto fallback executes",
        "D": "fallback returns a finite-battery FEASIBLE path",
        "E": "authoritative replay validates geometry, battery, reserve, "
             "objective and terminal semantics",
        "F": "J_finite >= J_relaxed, and agreement with an independent exact "
             "finite-battery reference",
    },
    "if_not_observed": {
        "outcome": "REAL_CITY_FALLBACK_FEASIBLE_BRANCH_NOT_OBSERVED",
        "forbidden_remedies": ["alter objective weights", "add artificial risk",
                               "change wind", "manufacture a route",
                               "tune alpha", "promote v2 to force the result"],
        "fallback_evidence": "the section-16 synthetic binding case is retained",
    },
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# minimum-energy path over the same legal geometry
# --------------------------------------------------------------------------- #
# `minimum_energy_path` now lives in `planner/min_energy.py` -- Stage 13-A needs
# the same path as a feasible incumbent INSIDE the search, and a second copy
# would mean the incumbent's cost and the search's optimum came from two
# implementations that could drift by one tie-break. This is a re-export of that
# exact function object, not a wrapper; `test_one_minimum_energy_implementation`
# asserts the identity, so every Stage 12-C number stays attributable.
minimum_energy_path = _minimum_energy_path


# --------------------------------------------------------------------------- #
# the scan
# --------------------------------------------------------------------------- #
def _build(city: str, extent_m: float, subarea: int):
    """Import one subarea exactly as the profiling does."""
    import yaml

    from evaluation.stage12b_gba_build import load_cache
    from evaluation.stage12c_scale_design import subarea_record
    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, TerrainPolicy,
                                       build_frame, build_query, city_record,
                                       fetch_overpass, import_city,
                                       parse_overpass_json, sha256_bytes)
    from environment.real_city.fabdem import FabdemProvider

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    small = subarea_record(city, extent_m, subarea, cfg)
    spec = ImportSpec(city=small, voxel_size=VOXEL_M,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    cache = CityCache(PROJECT_ROOT / "data" / "real_city", city)
    cache.ensure()

    existing = sorted(cache.raw_osm.glob(f"scale_*.json"))
    payload = None
    target_bbox = frame.wgs84_bbox()
    # Reuse the profiling download when one exists for this exact subarea.
    marker = cache.raw_osm / f"c12c_{city}_{int(extent_m)}_{subarea}.json"
    if marker.exists():
        payload = marker.read_bytes()
    if payload is None:
        payload = fetch_overpass(build_query(target_bbox))
        marker.write_bytes(payload)

    gba, _ = load_cache(city, frame)
    features, _ = parse_overpass_json(payload, spec.height_policy,
                                      gba=gba or NullGbaHeights())
    result = import_city(spec, features,
                         FabdemProvider(cache.raw_dem / "fabdem"),
                         cfg=cfg["environment"])
    return cfg, spec, small, frame, result


def _planner_for(result, cfg):
    from planner.path_planner import PathPlanner

    datum = result.datum
    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["environment"]["airspace"]["min_agl"] = datum.min_agl
    run_cfg["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    run_cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(run_cfg, MAX_EXPANSIONS)
    run_cfg["planner"]["common"]["timeout_s"] = 100_000.0
    run_cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    run_cfg.setdefault("execution", {})["resource_dominance"] = True
    run_cfg["execution"]["use_a1_anchor"] = True
    return PathPlanner.from_config(run_cfg, result.voxel_map,
                                   obstacles=result.scenario.obstacles)


def scan(extent_m: float, max_cases: int | None = None) -> dict[str, Any]:
    """Walk the frozen order and take the FIRST qualifying case."""
    import numpy as np

    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_scale_design import SUBAREA_NAMES
    from uav.uav_state import MissionState

    examined: list[dict[str, Any]] = []
    for city in CITY_ORDER:
        for subarea in range(len(SUBAREA_NAMES)):
            entry: dict[str, Any] = {"city": city, "subarea": subarea,
                                     "subarea_name": SUBAREA_NAMES[subarea],
                                     "extent_m": extent_m}
            try:
                cfg, spec, small, frame, result = _build(city, extent_m, subarea)
            except Exception as error:
                entry.update({"usable": False,
                              "reason": f"import failed: {type(error).__name__}"})
                examined.append(entry)
                continue

            planner = _planner_for(result, cfg)
            datum = result.datum
            origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
                planner, small.extent_m, datum)
            if start_voxel is None or goal_voxel is None:
                entry.update({"usable": False,
                              "reason": "no resolvable terminal pair"})
                examined.append(entry)
                continue

            mass = planner.energy_model.config.empty_mass + 2.0
            relaxed = planner.plan_leg(
                origin, target, mass=mass, carrying=True,
                mission_state=MissionState.DELIVERY, payload_weight=2.0,
                start_energy_wh=None, reserve_energy_wh=RESERVE_WH,
                dynamic_mode="swept_mask")
            if not relaxed.success:
                entry.update({"usable": False,
                              "reason": "no relaxed path"})
                examined.append(entry)
                continue

            transition = planner.search.transition_model(mass=mass,
                                                         carrying=True)
            e_obj = sum(transition.step_energy(a, b) for a, b in
                        zip(relaxed.result.path, relaxed.result.path[1:]))
            started = time.perf_counter()
            path_e, e_min, settled = minimum_energy_path(
                planner.search, transition, relaxed.result.path[0],
                relaxed.result.path[-1], dynamic_mode="swept_mask")
            entry.update({
                "e_obj_wh": float(e_obj),
                "e_min_wh": (float(e_min) if path_e else None),
                "gap_wh": (float(e_obj - e_min) if path_e else None),
                "min_energy_settled": int(settled),
                "min_energy_s": time.perf_counter() - started,
                "relaxed_cost": float(relaxed.result.cost),
                "relaxed_expansions": int(relaxed.expanded_nodes),
            })
            if not path_e:
                entry.update({"usable": False,
                              "reason": "minimum-energy search found no path"})
                examined.append(entry)
                continue
            if (e_obj - e_min) <= TOLERANCE_WH:
                entry.update({"usable": False,
                              "reason": (f"gap {e_obj - e_min:.4f} Wh <= "
                                         f"tolerance {TOLERANCE_WH}")})
                examined.append(entry)
                continue

            entry["usable"] = True
            examined.append(entry)
            return {"examined": examined, "selected": entry,
                    "context": (cfg, spec, small, frame, result, planner,
                                origin, target, relaxed, transition, path_e,
                                e_obj, e_min)}
            # (context is returned in-process only; not serialised)
    return {"examined": examined, "selected": None, "context": None}


# --------------------------------------------------------------------------- #
# the audit
# --------------------------------------------------------------------------- #
def audit_case(context, selected: dict[str, Any]) -> dict[str, Any]:
    """Run requirements A-F on the selected case."""
    from evaluation.path_validity import validate_leg_path
    from evaluation.resource_exact_reference import resource_exact_reference
    from planner.resource_certificate import (certified_resource_inactivity_screen,
                                              replay_energy)
    from uav.uav_state import MissionState

    (cfg, spec, small, frame, result, planner, origin, target, relaxed,
     transition, path_e, e_obj, e_min) = context

    mass = planner.energy_model.config.empty_mass + 2.0
    budget = e_min + ALPHA * (e_obj - e_min)
    start_energy = RESERVE_WH + budget

    out: dict[str, Any] = {
        "stage": "12-C real-city fallback diagnostic",
        "manifest_sha256": manifest_sha256(),
        "split": list(BLOCK),
        "case": {k: v for k, v in selected.items()},
        "alpha": ALPHA,
        "tolerance_wh": TOLERANCE_WH,
        "e_obj_wh": float(e_obj),
        "e_min_wh": float(e_min),
        "gap_wh": float(e_obj - e_min),
        "e_budget_wh": float(budget),
        "reserve_wh": RESERVE_WH,
        "start_energy_wh": float(start_energy),
        "budget_rule": MANIFEST["budget_rule"],
    }

    # A -- the relaxed objective solve succeeded exactly.
    out["A_relaxed_solved"] = bool(relaxed.success)
    out["relaxed_cost"] = float(relaxed.result.cost)
    out["relaxed_expansions"] = int(relaxed.expanded_nodes)

    # The construction's own premise, checked rather than assumed.
    probe_obj = replay_energy(
        transition, planner.search.constraints, relaxed.result.path,
        start_energy_wh=start_energy, reserve_energy_wh=RESERVE_WH)
    probe_min = replay_energy(
        transition, planner.search.constraints, path_e,
        start_energy_wh=start_energy, reserve_energy_wh=RESERVE_WH)
    out["relaxed_optimum_infeasible_at_this_budget"] = not probe_obj.feasible
    out["minimum_energy_path_feasible_at_this_budget"] = probe_min.feasible
    out["relaxed_min_slack_wh"] = probe_obj.min_slack_wh
    out["min_energy_min_slack_wh"] = probe_min.min_slack_wh

    # B/C -- run the screen at the constructed budget.
    started = time.perf_counter()
    screen = certified_resource_inactivity_screen(
        planner, origin, target, mass=mass, carrying=True,
        mission_state=MissionState.DELIVERY, payload_weight=2.0,
        start_energy_wh=start_energy, reserve_energy_wh=RESERVE_WH,
        home=None, dynamic_mode="swept_mask")
    out["screen_wall_s"] = time.perf_counter() - started
    out["B_certificate_rejected"] = not screen.accepted
    out["C_fallback_executed"] = bool(screen.fallback_used)
    out["screen"] = screen.as_dict()

    leg = screen.result
    solved = bool(leg is not None and leg.success)
    out["D_fallback_returned_feasible_path"] = solved

    if solved:
        out["fallback_cost"] = float(leg.result.cost)
        out["fallback_energy_wh"] = float(leg.energy_wh)
        out["fallback_expansions"] = int(leg.expanded_nodes)

        # E -- authoritative replay: geometry, battery, reserve, terminals.
        report = validate_leg_path(
            leg.waypoints, planner, origin, target, dynamic_mode="swept_mask",
            start_energy_wh=start_energy, reserve_energy_wh=RESERVE_WH,
            energy_used_wh=float(leg.energy_wh))
        replay = replay_energy(
            transition, planner.search.constraints, leg.result.path,
            start_energy_wh=start_energy, reserve_energy_wh=RESERVE_WH)
        out["E_path_validates"] = bool(report.valid)
        out["E_battery_replay_feasible"] = bool(replay.feasible)
        out["E_min_slack_wh"] = replay.min_slack_wh
        out["E_validation"] = report.as_dict()

        # F -- J_finite >= J_relaxed, and an independent exact reference.
        out["F_cost_not_below_relaxed"] = bool(
            leg.result.cost >= relaxed.result.cost - 1e-9)
        out["F_strictly_costlier"] = bool(
            leg.result.cost > relaxed.result.cost + 1e-9)

        started = time.perf_counter()
        reference = resource_exact_reference(
            planner.search,
            tuple(int(v) for v in relaxed.result.path[0]),
            tuple(int(v) for v in relaxed.result.path[-1]),
            mass=mass, start_energy_wh=start_energy,
            reserve_energy_wh=RESERVE_WH, dynamic_mode="swept_mask",
            max_settled=40_000_000, timeout_s=5_400.0)
        out["reference_runtime_s"] = time.perf_counter() - started
        out["reference_success"] = bool(reference.success)
        out["reference_cost"] = (float(reference.cost) if reference.success
                                 else None)
        out["reference_settled"] = int(reference.settled_labels)
        out["reference_note"] = (
            "one-case audit: no operational 400k cap, extended wall time")
        if reference.success:
            out["F_agrees_with_exact_reference"] = bool(
                abs(leg.result.cost - reference.cost) <= 1e-6)
            out["F_cost_difference"] = float(leg.result.cost - reference.cost)
        else:
            out["F_agrees_with_exact_reference"] = None
            out["F_reference_failure_reason"] = reference.failure_reason

    required = ["A_relaxed_solved", "B_certificate_rejected",
                "C_fallback_executed", "D_fallback_returned_feasible_path",
                "E_path_validates", "E_battery_replay_feasible",
                "F_cost_not_below_relaxed"]
    passed = all(bool(out.get(k)) for k in required)
    agreement = out.get("F_agrees_with_exact_reference")
    out["requirements_passed"] = [k for k in required if bool(out.get(k))]
    out["requirements_failed"] = [k for k in required if not bool(out.get(k))]

    # A fallback that returns nothing is NOT automatically a correctness
    # failure. Stage 10-B1 fixed the vocabulary: `budget_exhausted` is not
    # `infeasible`, and nobody proved no route exists. Here the distinction is
    # sharp, because the minimum-energy path is independently known to be
    # feasible at this budget -- so if the fallback stopped BELOW the cap while
    # reporting no path, that would be a genuine defect, and if it stopped AT
    # the cap it simply could not afford the search.
    exhausted = bool(screen.fallback_expanded >= MAX_EXPANSIONS)
    out["fallback_budget_exhausted"] = exhausted
    out["feasible_path_provably_exists"] = bool(
        out.get("minimum_energy_path_feasible_at_this_budget"))
    if passed and agreement is not False:
        outcome = "REAL_CITY_FALLBACK_FEASIBLE_BRANCH_OBSERVED_AND_CORRECT"
    elif (not out["D_fallback_returned_feasible_path"]) and exhausted:
        outcome = ("REAL_CITY_FALLBACK_FEASIBLE_BRANCH_NOT_DEMONSTRATED_"
                   "BUDGET_EXHAUSTED")
    elif (not out["D_fallback_returned_feasible_path"]
          and out["feasible_path_provably_exists"]):
        outcome = "FALLBACK_CORRECTNESS_FAILURE_NO_PATH_BELOW_THE_CAP"
    else:
        outcome = "REQUIREMENTS_NOT_MET"
    out["outcome"] = outcome
    return out


def run_audit(extent_m: float = 600.0) -> dict[str, Any]:
    """Scan in the frozen order, audit the first qualifying case, write it out."""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    found = scan(extent_m)
    if found["selected"] is None:
        out = {
            "stage": "12-C real-city fallback diagnostic",
            "manifest_sha256": manifest_sha256(),
            "split": list(BLOCK),
            "alpha": ALPHA, "tolerance_wh": TOLERANCE_WH,
            "examined": found["examined"],
            "outcome": "REAL_CITY_FALLBACK_FEASIBLE_BRANCH_NOT_OBSERVED",
            "note": ("no case in the frozen order had E_obj - E_min above "
                     "tolerance. Nothing was altered to manufacture one; the "
                     "section-16 synthetic binding case remains the evidence "
                     "for this branch."),
        }
    else:
        out = audit_case(found["context"], found["selected"])
        out["examined"] = found["examined"]
    path = RESULT_DIR / "stage12c_realcity_fallback_case.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return out
