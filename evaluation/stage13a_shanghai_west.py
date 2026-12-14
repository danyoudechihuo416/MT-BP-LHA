"""
evaluation/stage13a_shanghai_west.py
------------------------------------
Stage 13-A section 11: the Shanghai-west diagnostic.

The exact same case Stage 12-D could not solve, run two ways:

  * the **existing** exact Pareto fallback -- what shipped, what failed;
  * the **incumbent-bounded candidate** -- same search, same objective, same
    battery, plus Proposition 2.

Everything else is held fixed. Same map (same city, subarea, extent, cached OSM,
cached FABDEM, cached GBA), same terminals from the same frozen lattice rule,
same battery budget from the same frozen alpha, same objective weights, and the
**same 400 000 operational cap**. The cap is NOT raised: the question is whether
the case fits inside the budget the planner would actually deploy with, and
raising it would answer a different question and invalidate every earlier
number's meaning.

Reproducing the case rather than trusting it
--------------------------------------------
The case is rebuilt from the frozen construction, not read back from the 12-D
record, and the rebuilt quantities are asserted against that record. If the
environment or the terminal rule has drifted, this stops rather than quietly
diagnosing a different problem and reporting it under the old name.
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage13a_incumbent"

CITY = "shanghai"
SUBAREA = 4                    # "west"
EXTENT_M = 900.0
RESERVE_WH = 104.0
PAYLOAD_KG = 2.0
ALPHA = 0.5                    # frozen at Stage 12-C, never tuned

#: The operational cap. NOT raised, in either arm.
OPERATIONAL_CAP = 400_000

#: What Stage 12-D measured for this case. The rebuild must reproduce these or
#: the diagnostic is about a different case.
STAGE12D = {
    "e_min_wh": 31.195865111963403,
    "e_obj_wh": 31.268415335884487,
    "start_energy_wh": 135.23214022392395,
    "relaxed_cost": 52.723782576584966,
    "relaxed_expansions": 374835,
}
REBUILD_TOL = 1e-9

__all__ = ["run_diagnostic", "STAGE12D", "OPERATIONAL_CAP"]


def _arm_record(leg: Any, wall: float, search: Any) -> dict[str, Any]:
    """One arm, reduced to the quantities section 11 asks for.

    `leg` is a `LegPlan`; the per-search counters live on its inner
    `PlanResult`, which is None only when the leg failed before a search ran.
    """
    frontier = getattr(search, "last_frontier", None)
    stats = frontier.as_dict() if frontier is not None else {}
    inner = leg.result
    return {
        "solved": bool(leg.success),
        "cost": (float(inner.cost) if leg.success and inner is not None
                 else None),
        "energy_wh": float(leg.energy_wh) if leg.success else None,
        "expansions": int(leg.expanded_nodes),
        "generated_labels": (int(inner.generated_nodes)
                             if inner is not None else 0),
        "labels_admitted": int(stats.get("labels_admitted", 0)),
        "labels_dominance_pruned": int(stats.get("labels_dominance_pruned", 0)),
        "labels_per_state_mean": float(stats.get("labels_per_state_mean", 0.0)),
        "labels_per_state_max": int(stats.get("labels_per_state_max", 0)),
        "structural_states_visited": int(
            stats.get("structural_states_visited", 0)),
        "peak_open": (int(getattr(inner, "max_open_size", 0) or 0)
                      if inner is not None else 0),
        "wall_s": wall,
        "failure_reason": str(leg.failure_reason),
        "bound": dict(getattr(search, "_bound_stats", {"bound_active": False})),
    }


def run_diagnostic() -> dict[str, Any]:
    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_fallback_audit import _build, _planner_for
    from planner.incumbent_bound import build_min_energy_incumbent
    from planner.min_energy import minimum_energy_path
    from planner.resource_certificate import (
        certified_resource_inactivity_screen, replay_energy)
    from uav.uav_state import MissionState

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "stage": "13-A section 11: Shanghai-west diagnostic",
        "timing_caveat": (
            "this ran concurrently with the section-10 exact audit, so both "
            "arms' WALL CLOCK is contended. Expansions, generated and admitted "
            "labels, pruning counts and costs are deterministic and unaffected; "
            "the runtime comparison between the two arms is internally valid "
            "because they shared the same contention, but runtimes should not "
            "be compared against the uncontended Stage 12-D figures."),
        "city": CITY, "subarea": SUBAREA, "subarea_name": "west",
        "extent_m": EXTENT_M, "alpha": ALPHA,
        "operational_cap": OPERATIONAL_CAP, "operational_cap_raised": False,
        "stage12d_reference": dict(STAGE12D),
    }

    print("rebuilding the Stage 12-D case...", flush=True)
    cfg, spec, small, frame, result = _build(CITY, EXTENT_M, SUBAREA)
    planner = _planner_for(result, cfg)
    origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
        planner, small.extent_m, result.datum)
    if start_voxel is None or goal_voxel is None:
        out["outcome"] = "CASE_NOT_REBUILT"
        out["reason"] = "terminals did not resolve"
        (RESULT_DIR / "shanghai_west_diagnostic.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        return out

    mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
    common = dict(mass=mass, carrying=True,
                  mission_state=MissionState.DELIVERY,
                  payload_weight=PAYLOAD_KG, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")

    relaxed = planner.plan_leg(origin, target, start_energy_wh=None, **common)
    if not relaxed.success:
        out["outcome"] = "CASE_NOT_REBUILT"
        out["reason"] = "the relaxed solve no longer succeeds"
        (RESULT_DIR / "shanghai_west_diagnostic.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        return out

    transition = planner.search.transition_model(mass=mass, carrying=True)
    e_obj = sum(transition.step_energy(a, b)
                for a, b in zip(relaxed.result.path, relaxed.result.path[1:]))
    path_e, e_min, settled = minimum_energy_path(
        planner.search, transition, relaxed.result.path[0],
        relaxed.result.path[-1], dynamic_mode="swept_mask")
    budget = e_min + ALPHA * (e_obj - e_min)
    start_energy = RESERVE_WH + budget

    rebuilt = {"e_min_wh": float(e_min), "e_obj_wh": float(e_obj),
               "start_energy_wh": float(start_energy),
               "relaxed_cost": float(relaxed.result.cost),
               "relaxed_expansions": int(relaxed.expanded_nodes)}
    out["rebuilt"] = rebuilt
    drift = {k: rebuilt[k] - STAGE12D[k] for k in STAGE12D}
    out["rebuild_drift"] = drift
    out["case_reproduced"] = all(
        abs(v) <= (REBUILD_TOL if k != "relaxed_expansions" else 0)
        for k, v in drift.items())
    if not out["case_reproduced"]:
        out["outcome"] = "CASE_NOT_REBUILT"
        out["reason"] = ("the rebuilt case differs from the Stage 12-D record; "
                         "diagnosing it under the old name would be reporting a "
                         "different problem")
        (RESULT_DIR / "shanghai_west_diagnostic.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        print("OUTCOME:", out["outcome"], flush=True)
        return out
    print(f"  reproduced: gap {e_obj - e_min:.6f} Wh, "
          f"start {start_energy:.6f} Wh", flush=True)

    # The certificate still rejects -- the premise of the whole branch.
    probe = replay_energy(transition, planner.search.constraints,
                          relaxed.result.path,
                          start_energy_wh=start_energy,
                          reserve_energy_wh=RESERVE_WH)
    out["certificate_rejects"] = not probe.feasible
    out["relaxed_min_slack_wh"] = probe.min_slack_wh

    # --- arm 1: the existing fallback, exactly as Stage 12-D ran it ------- #
    print("arm 1: existing Pareto fallback at 400k...", flush=True)
    started = time.perf_counter()
    baseline = planner.plan_leg(origin, target,
                                start_energy_wh=start_energy, **common)
    out["existing_fallback"] = _arm_record(
        baseline, time.perf_counter() - started, planner.search)

    # --- the incumbent ----------------------------------------------------- #
    started = time.perf_counter()
    incumbent, info = build_min_energy_incumbent(
        planner.search, transition,
        tuple(int(v) for v in relaxed.result.path[0]),
        tuple(int(v) for v in relaxed.result.path[-1]),
        start_energy_wh=start_energy, reserve_energy_wh=RESERVE_WH,
        dynamic_mode="swept_mask")
    out["incumbent_build_s"] = time.perf_counter() - started
    out["incumbent_info"] = info
    out["initial_incumbent_cost"] = (None if incumbent is None
                                     else float(incumbent.cost))
    if incumbent is None:
        out["outcome"] = "NO_FEASIBLE_INCUMBENT"
        out["reason"] = info.get("reason", "")
        (RESULT_DIR / "shanghai_west_diagnostic.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        print("OUTCOME:", out["outcome"], flush=True)
        return out
    print(f"  incumbent J_inc = {incumbent.cost:.6f}, "
          f"slack {incumbent.min_slack_wh:+.6f} Wh", flush=True)

    # --- arm 2: the candidate, SAME cap ------------------------------------ #
    print("arm 2: incumbent-bounded candidate at 400k...", flush=True)
    started = time.perf_counter()
    candidate = planner.plan_leg(origin, target,
                                 start_energy_wh=start_energy,
                                 incumbent=incumbent, **common)
    out["candidate"] = _arm_record(
        candidate, time.perf_counter() - started, planner.search)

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
    (RESULT_DIR / "shanghai_west_diagnostic.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("OUTCOME:", out["outcome"], flush=True)
    return out
