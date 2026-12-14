"""
evaluation/stage13c_shanghai_west.py
------------------------------------
Stage 13-C: the Shanghai-west binding case, reconstructed under authoritative
FULL-LEG battery semantics.

The Stage 12-C/12-D construction froze its budget on resolved-voxel interior
energy, so the case it produced was full-leg infeasible for every planner --
9.140384 Wh short of even the cheapest possible full leg. This rebuilds the same
case on full-leg quantities:

    E_min_full = E_start_stub + E_min_interior + E_goal_stub
    E_obj_full = E_start_stub + E_obj_interior + E_goal_stub
    gap_full   = E_obj_full - E_min_full          (= gap_interior; stubs cancel)
    budget     = reserve + E_min_full + alpha * gap_full

**alpha stays 0.5**, frozen at Stage 12-C and not tuned here. Because the stubs
cancel in the gap, alpha's meaning is preserved exactly -- it still places the
budget the same fraction of the way between the minimum-energy and
cost-optimal routes. Only the offset moves.

The same map, terminals, objective, A1 anchor, Pareto frontier and the same
unraised 400 000 cap. Stage 13-A's incumbent bound stays OFF so the effect is
attributable to the energy bound alone.

Section 12's pre-flight assertions are hard stops: if the reconstructed case is
not actually binding, the diagnostic does not run at all.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import json
import time
from pathlib import Path
from typing import Any

from evaluation.stage13a_shanghai_west import (ALPHA, CITY, EXTENT_M,
                                               OPERATIONAL_CAP, PAYLOAD_KG,
                                               RESERVE_WH, SUBAREA,
                                               _arm_record)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage13c_full_leg"

TOLERANCE_WH = 0.05          # the Stage 12-C eligibility tolerance, unchanged

__all__ = ["run_diagnostic"]


class CaseNotBinding(RuntimeError):
    """Section 12: a pre-flight assertion failed, so the diagnostic must stop."""


def run_diagnostic() -> dict[str, Any]:
    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_fallback_audit import _build, _planner_for
    from planner.energy_bound import build_reverse_energy
    from planner.min_energy import minimum_energy_path
    from planner.resource_certificate import replay_energy
    from uav.uav_state import MissionState

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "stage": "13-C: Shanghai-west under full-leg battery semantics",
        "city": CITY, "subarea": SUBAREA, "subarea_name": "west",
        "extent_m": EXTENT_M, "alpha": ALPHA,
        "alpha_unchanged": True,
        "operational_cap": OPERATIONAL_CAP, "operational_cap_raised": False,
        "incumbent_bound_enabled": False,
    }

    print("building the case...", flush=True)
    cfg, spec, small, frame, result = _build(CITY, EXTENT_M, SUBAREA)
    planner = _planner_for(result, cfg)
    assert planner.full_leg_battery, "the corrected semantics must be active"
    origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
        planner, small.extent_m, result.datum)

    mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
    common = dict(mass=mass, carrying=True,
                  mission_state=MissionState.DELIVERY,
                  payload_weight=PAYLOAD_KG, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")

    # Interior quantities, exactly as Stage 12-C measured them.
    relaxed = planner.plan_leg(origin, target, start_energy_wh=None, **common)
    transition = planner.search.transition_model(mass=mass, carrying=True)
    e_obj_interior = sum(
        transition.step_energy(a, b)
        for a, b in zip(relaxed.result.path, relaxed.result.path[1:]))
    start_i = tuple(int(v) for v in relaxed.result.path[0])
    goal_i = tuple(int(v) for v in relaxed.result.path[-1])
    path_e, e_min_interior, _ = minimum_energy_path(
        planner.search, transition, start_i, goal_i, dynamic_mode="swept_mask")

    # The terminal terms, from the planner's single definition.
    lift, drop, terminal_extra = planner.terminal_energy_terms(
        origin, target, mass, True, None, None, 0.0)

    e_min_full = lift + e_min_interior + drop
    e_obj_full = lift + e_obj_interior + drop
    gap_full = e_obj_full - e_min_full
    budget = RESERVE_WH + e_min_full + ALPHA * gap_full

    out["construction"] = {
        "e_start_stub_wh": lift, "e_goal_stub_wh": drop,
        "e_min_interior_wh": float(e_min_interior),
        "e_obj_interior_wh": float(e_obj_interior),
        "e_min_full_wh": float(e_min_full),
        "e_obj_full_wh": float(e_obj_full),
        "gap_full_wh": float(gap_full),
        "gap_interior_wh": float(e_obj_interior - e_min_interior),
        "stubs_cancel_in_the_gap": bool(
            abs(gap_full - (e_obj_interior - e_min_interior)) < 1e-12),
        "reserve_wh": RESERVE_WH,
        "battery_wh": float(budget),
        "rule": "budget = reserve + E_min_full + alpha * gap_full",
    }
    print(f"  stubs {lift:.6f} + {drop:.6f}; E_min_full {e_min_full:.6f}; "
          f"gap {gap_full:.6f}; battery {budget:.6f}", flush=True)

    # ---- section 12: pre-flight assertions, hard stops ------------------- #
    checks: dict[str, Any] = {}
    full_min = replay_energy(transition, planner.search.constraints, path_e,
                             start_energy_wh=budget - lift,
                             reserve_energy_wh=RESERVE_WH + drop)
    checks["A_full_minimum_energy_path_feasible"] = bool(full_min.feasible)
    checks["A_min_slack_wh"] = full_min.min_slack_wh

    full_obj = replay_energy(transition, planner.search.constraints,
                             relaxed.result.path,
                             start_energy_wh=budget - lift,
                             reserve_energy_wh=RESERVE_WH + drop)
    checks["B_full_relaxed_objective_path_infeasible"] = bool(
        not full_obj.feasible)
    checks["B_min_slack_wh"] = full_obj.min_slack_wh
    checks["C_gap_beyond_tolerance"] = bool(gap_full > TOLERANCE_WH)
    checks["D_terminal_stubs_included"] = bool(lift > 0.0 and drop > 0.0)
    checks["E_one_predicate"] = bool(planner.full_leg_battery)
    out["preflight"] = checks

    failed = [k for k, v in checks.items()
              if k.split("_")[0] in ("A", "B", "C", "D", "E")
              and isinstance(v, bool) and not v]
    if failed:
        out["outcome"] = "CASE_NOT_BINDING"
        out["failed_assertions"] = failed
        (RESULT_DIR / "shanghai_west_full_leg.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        print("OUTCOME:", out["outcome"], failed, flush=True)
        return out
    print("  preflight: all five assertions hold", flush=True)

    # ---- arm 1: corrected baseline --------------------------------------- #
    print("arm 1: corrected baseline at 400k...", flush=True)
    started = time.perf_counter()
    baseline = planner.plan_leg(origin, target, start_energy_wh=budget,
                                **common)
    out["baseline"] = _arm_record(baseline, time.perf_counter() - started,
                                  planner.search)

    # ---- arm 2: energy-feasibility bound only ---------------------------- #
    print("building the reverse-energy table...", flush=True)
    started = time.perf_counter()
    table = build_reverse_energy(planner.search, transition, goal_i,
                                 mass=mass, dynamic_mode="swept_mask")
    out["table"] = table.as_dict()
    out["table_build_s"] = time.perf_counter() - started

    print("arm 2: energy-feasibility pruning at 400k...", flush=True)
    started = time.perf_counter()
    candidate = planner.plan_leg(origin, target, start_energy_wh=budget,
                                 energy_bound=table, **common)
    out["candidate"] = _arm_record(candidate, time.perf_counter() - started,
                                   planner.search)
    out["candidate"]["energy_bound"] = dict(planner.search._energy_bound_stats)

    if candidate.success:
        out["final_cost"] = float(candidate.result.cost)
        out["full_leg_energy_wh"] = float(candidate.energy_wh)
        out["reserve_margin_wh"] = float(budget - candidate.energy_wh
                                         - RESERVE_WH)
        report = validate_leg_path(
            candidate.waypoints, planner, origin, target,
            dynamic_mode="swept_mask", start_energy_wh=budget,
            reserve_energy_wh=RESERVE_WH,
            energy_used_wh=float(candidate.energy_wh))
        out["path_validity"] = report.as_dict()
        out["solved_within_operational_cap"] = bool(
            candidate.expanded_nodes < OPERATIONAL_CAP)
    else:
        out["final_cost"] = None
        out["solved_within_operational_cap"] = False

    valid = bool((out.get("path_validity") or {}).get("valid"))
    out["outcome"] = (
        "SOLVED_WITHIN_400K_AND_FULL_LEG_VALID"
        if out.get("solved_within_operational_cap") and valid
        else "CANDIDATE_DID_NOT_SOLVE_OR_VALIDATE")
    (RESULT_DIR / "shanghai_west_full_leg.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("OUTCOME:", out["outcome"], flush=True)
    return out
