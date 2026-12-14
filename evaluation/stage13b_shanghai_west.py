"""
evaluation/stage13b_shanghai_west.py
------------------------------------
Stage 13-B section 10: the Shanghai-west diagnostic.

Baseline versus **energy-feasibility pruning only**. Stage 13-A's incumbent
branch-and-bound is explicitly OFF (§12): it pruned 0 labels here, so leaving it
on would add nothing but would make the attribution arguable.

Held fixed: same 900 m map, same terminals, same battery, same A1 anchor, same
Pareto frontier, same objective, and the **same 400 000 operational cap**. The
cap is not raised — the question is whether the case fits the budget the planner
would deploy with.

The case is rebuilt from the frozen construction and asserted against the Stage
12-D record before anything is diagnosed, so a drifted environment stops rather
than being reported under the old name.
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
                                               REBUILD_TOL, RESERVE_WH,
                                               STAGE12D, SUBAREA, _arm_record)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage13b_energy_bound"

__all__ = ["run_diagnostic"]


def run_diagnostic() -> dict[str, Any]:
    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_fallback_audit import _build, _planner_for
    from planner.energy_bound import (build_reverse_energy,
                                      required_terminal_reserve)
    from planner.min_energy import minimum_energy_path
    from planner.resource_certificate import replay_energy
    from uav.uav_state import MissionState

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "stage": "13-B section 10: Shanghai-west, energy-feasibility pruning",
        "city": CITY, "subarea": SUBAREA, "subarea_name": "west",
        "extent_m": EXTENT_M, "alpha": ALPHA,
        "operational_cap": OPERATIONAL_CAP, "operational_cap_raised": False,
        "incumbent_bound_enabled": False,
        "why_incumbent_off": ("Stage 13-A's bound pruned 0 labels on this case; "
                              "leaving it on would add nothing and would make "
                              "the attribution arguable (section 12)"),
        "stage12d_reference": dict(STAGE12D),
    }

    print("rebuilding the Stage 12-D case...", flush=True)
    cfg, spec, small, frame, result = _build(CITY, EXTENT_M, SUBAREA)
    planner = _planner_for(result, cfg)
    origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
        planner, small.extent_m, result.datum)

    mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
    common = dict(mass=mass, carrying=True,
                  mission_state=MissionState.DELIVERY,
                  payload_weight=PAYLOAD_KG, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")

    relaxed = planner.plan_leg(origin, target, start_energy_wh=None, **common)
    transition = planner.search.transition_model(mass=mass, carrying=True)
    e_obj = sum(transition.step_energy(a, b)
                for a, b in zip(relaxed.result.path, relaxed.result.path[1:]))
    start_i = tuple(int(v) for v in relaxed.result.path[0])
    goal_i = tuple(int(v) for v in relaxed.result.path[-1])
    path_e, e_min, _ = minimum_energy_path(
        planner.search, transition, start_i, goal_i,
        dynamic_mode="swept_mask")
    budget = e_min + ALPHA * (e_obj - e_min)
    start_energy = RESERVE_WH + budget

    rebuilt = {"e_min_wh": float(e_min), "e_obj_wh": float(e_obj),
               "start_energy_wh": float(start_energy),
               "relaxed_cost": float(relaxed.result.cost),
               "relaxed_expansions": int(relaxed.expanded_nodes)}
    drift = {k: rebuilt[k] - STAGE12D[k] for k in STAGE12D}
    out["rebuilt"], out["rebuild_drift"] = rebuilt, drift
    out["case_reproduced"] = all(
        abs(v) <= (REBUILD_TOL if k != "relaxed_expansions" else 0)
        for k, v in drift.items())
    if not out["case_reproduced"]:
        out["outcome"] = "CASE_NOT_REBUILT"
        (RESULT_DIR / "shanghai_west_energy_bound.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        print("OUTCOME:", out["outcome"], flush=True)
        return out
    print(f"  reproduced: gap {e_obj - e_min:.6f} Wh, "
          f"start {start_energy:.6f} Wh", flush=True)

    # --- arm 1: baseline, exactly as Stage 12-D ran it -------------------- #
    print("arm 1: baseline at 400k...", flush=True)
    started = time.perf_counter()
    baseline = planner.plan_leg(origin, target,
                                start_energy_wh=start_energy, **common)
    out["baseline"] = _arm_record(baseline, time.perf_counter() - started,
                                  planner.search)

    # --- the reverse-energy table ----------------------------------------- #
    print("building the reverse-energy table...", flush=True)
    started = time.perf_counter()
    table = build_reverse_energy(planner.search, transition, goal_i,
                                 mass=mass, dynamic_mode="swept_mask")
    out["table"] = table.as_dict()
    out["table_build_s"] = time.perf_counter() - started
    terminal = required_terminal_reserve(
        planner.search.constraints, goal_i, reserve_energy_wh=RESERVE_WH,
        home_index=None, return_mass=0.0)
    out["required_terminal_reserve_wh"] = float(terminal)
    out["e_rev_start_wh"] = float(table.lookup(start_i))
    out["slack_at_start_wh"] = float(start_energy - table.lookup(start_i)
                                     - terminal)
    print(f"  E_rev(start) {table.lookup(start_i):.6f} Wh, "
          f"slack {out['slack_at_start_wh']:+.6f} Wh, "
          f"{len(table)} entries in {out['table_build_s']:.1f}s", flush=True)

    # --- arm 2: energy-feasibility pruning only ---------------------------- #
    print("arm 2: energy-feasibility pruning at 400k...", flush=True)
    started = time.perf_counter()
    candidate = planner.plan_leg(origin, target,
                                 start_energy_wh=start_energy,
                                 energy_bound=table, **common)
    out["candidate"] = _arm_record(candidate, time.perf_counter() - started,
                                   planner.search)
    out["candidate"]["energy_bound"] = dict(
        planner.search._energy_bound_stats)

    if candidate.success:
        out["final_cost"] = float(candidate.result.cost)
        report = validate_leg_path(
            candidate.waypoints, planner, origin, target,
            dynamic_mode="swept_mask", start_energy_wh=start_energy,
            reserve_energy_wh=RESERVE_WH,
            energy_used_wh=float(candidate.energy_wh))
        out["path_validity"] = report.as_dict()
        replay = replay_energy(transition, planner.search.constraints,
                               candidate.result.path,
                               start_energy_wh=start_energy,
                               reserve_energy_wh=RESERVE_WH)
        out["reserve_replay"] = replay.as_dict()
        out["reserve_margin_wh"] = replay.min_slack_wh
        out["solved_within_operational_cap"] = bool(
            candidate.expanded_nodes < OPERATIONAL_CAP)
    else:
        out["final_cost"] = None
        out["solved_within_operational_cap"] = False

    out["outcome"] = ("CANDIDATE_SOLVED_WITHIN_400K"
                      if out.get("solved_within_operational_cap")
                      else "CANDIDATE_DID_NOT_SOLVE_WITHIN_400K")
    (RESULT_DIR / "shanghai_west_energy_bound.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("OUTCOME:", out["outcome"], flush=True)
    return out
