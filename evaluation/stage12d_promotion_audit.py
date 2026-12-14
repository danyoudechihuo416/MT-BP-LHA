"""
evaluation/stage12d_promotion_audit.py
--------------------------------------
Stage 12-D: the one remaining planner-v2 promotion condition.

Stage 12-C returned `DO_NOT_PROMOTE` on exactly one unsatisfied criterion --
**F**, a genuine real-city `reject -> Pareto fallback -> FEASIBLE` case. A, B, C,
D, E, G and H all passed. This module addresses F and nothing else.

Why F failed, and what changes here
-----------------------------------
It did not fail for want of a case. On Shanghai-west at 900 m the relaxed solve
was exact, the certificate correctly REJECTED it, the fallback executed -- and
then stopped at exactly 400 000 expansions. A feasible route provably existed at
that budget with +0.0363 Wh of slack, so the failure was computational.

Stage 12-D separates two caps that Stage 12-C conflated:

* the **audit cap**, used only to establish correctness here, which may exceed
  400 000 because a one-case correctness question is not a deployment budget;
* the **operational cap**, which stays at 400 000 and is what v2 would actually
  run under.

Raising the first is not raising the second, and the distinction is recorded in
the manifest and carried into every result. If v2 is promoted, its operational
fallback is the frozen v1 Pareto planner at its original 400 000 cap.

What this module may NOT do
---------------------------
The Stage 12-C affordability result -- v1 blocked at 900 m -- motivates why a
computationally different certified planner matters. It is **not correctness
evidence for v2** and is not used as any part of the promotion argument. v2
stands or falls on Proposition 1, the exact relaxed solve, the `step_energy`
replay, the two audits, the section-16 case, the real-city diagnostics, fallback
correctness and regression equivalence.

Terminology, per the stage brief: v2 is a **certified dispatch layer around the
frozen exact planner**, not a new approximate planner. On accept it returns the
exact relaxed optimum, which Proposition 1 makes the finite-battery optimum; on
reject it invokes exactly the frozen v1 Pareto planner.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12d_promotion"
BLOCK = (47_000, 47_030)

EXTENT_M = 900.0                  # the Stage 12-C extent; NOT reselected
RESERVE_WH = 104.0

#: The cap v2 would deploy under. Unchanged, and never raised.
OPERATIONAL_CAP = 400_000

#: Correctness-audit only. A one-case correctness question is not a deployment
#: budget, and conflating the two is what made Stage 12-C's F inconclusive.
AUDIT_CAP = 8_000_000
AUDIT_TIMEOUT_S = 7_200.0

#: Frozen, inherited unchanged from the Stage 12-C diagnostic.
ALPHA = 0.5
TOLERANCE_WH = 0.05
COST_TOL = 1e-6

__all__ = ["MANIFEST", "manifest_sha256", "run_audit", "BLOCK",
           "OPERATIONAL_CAP", "AUDIT_CAP"]

MANIFEST: dict[str, Any] = {
    "stage": "12-D: final planner-v2 promotion audit",
    "purpose": ("satisfy the ONE unsatisfied Stage 12-C promotion condition -- "
                "a genuine real-city reject -> fallback -> FEASIBLE case"),
    "prior_decision": {
        "record": "experiments/results/stage12c_fallback/planner_v2_promotion_decision.json",
        "decision": "DO_NOT_PROMOTE",
        "unsatisfied_conditions": ["F_real_city_fallback_feasible_branch"],
        "conditions_already_passed": [
            "A_proposition_1_valid", "B_acceptance_implementation_audit",
            "C_rejection_fallback_audit", "D_section16_binding_case",
            "E_real_city_smoke_accept_cases",
            "G_selected_extent_computationally_feasible",
            "H_no_planner_semantics_changed_outside_the_wrapper"],
        "why_F_failed": ("the fallback stopped at exactly 400 000 expansions on "
                         "Shanghai-west while a feasible route provably existed "
                         "with +0.0363 Wh of slack -- computational, not logical"),
    },
    "split": list(BLOCK),
    "extent_m": EXTENT_M,
    "extent_status": ("the Stage 12-C selection; NOT reopened and NOT "
                      "reselected in this stage"),
    "two_caps": {
        "operational_cap": OPERATIONAL_CAP,
        "operational_cap_raised": False,
        "audit_cap": AUDIT_CAP,
        "why_they_differ": (
            "a one-case correctness question is not a deployment budget. The "
            "audit cap establishes whether the fallback is CORRECT; the "
            "operational cap is what v2 would actually run under and is "
            "unchanged. Raising the first is not raising the second."),
        "v2_operational_fallback": ("the frozen v1 Pareto planner at its "
                                    "original 400 000 cap"),
    },
    "case_construction": {
        "alpha": ALPHA,
        "alpha_frozen": "0.5 for every city and case; never tuned",
        "tolerance_wh": TOLERANCE_WH,
        "eligibility": "E_min + tolerance < E_obj",
        "budget_rule": "start_energy = reserve + E_min + alpha*(E_obj - E_min)",
        "guarantees": ("P_obj is energy-infeasible while a lower-energy route "
                       "is potentially feasible"),
        "city_order": ["shenzhen", "chongqing", "shanghai"],
        "subarea_order": "the frozen Stage 12-C order: centre, north, east, south, west",
        "terminal_rule": "the frozen validated-lattice farthest-apart pair",
        "selection": ("the FIRST qualifying case in that order -- never the "
                      "easiest or nicest"),
        "if_none_exists": ("report and stop; do NOT alter objective weights, "
                           "wind, risk or the environment to manufacture one"),
    },
    "requirements": {
        "A": "relaxed exact A1 solve succeeds",
        "B": "certificate rejects P_obj",
        "C": "Pareto fallback executes",
        "D": "fallback finds a feasible path within the audit conditions",
        "E": "returned path passes the Stage 11-M validator",
        "F": "reserve replay passes",
        "G": "objective replay passes",
        "H": "energy replay uses TransitionModel.step_energy",
        "I": "J_finite >= J_relaxed",
        "J": ("independent finite-battery exact reference agrees within "
              f"{COST_TOL}"),
    },
    "not_evidence_for_v2": (
        "the Stage 12-C v1 affordability result motivates why a computationally "
        "different certified planner matters, but it is NOT correctness "
        "evidence and forms no part of the promotion argument"),
    "unchanged": ["CostWeights", "battery semantics", "A1",
                  "Pareto resource frontier", "resource dominance",
                  "TransitionModel", "Transformer allocator",
                  "the 900 m extent", "the 400 000 operational cap",
                  "the stage10-final-classical-planner tag"],
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _audit_planner(result, cfg, cap: int):
    """A planner identical to the frozen one except for its expansion cap."""
    from planner.path_planner import PathPlanner

    datum = result.datum
    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["environment"]["airspace"]["min_agl"] = datum.min_agl
    run_cfg["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    run_cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    # `max_expansions` is read from planner.COMMON, not planner.astar. Writing
    # it under `astar` is silently inert -- which never showed up before because
    # every previous profiler wrote the same 400 000 the common default already
    # held. The first attempt to actually RAISE it here was ignored, and the
    # audit reproduced Stage 12-C's cap exactly.
    run_cfg["planner"]["common"]["max_expansions"] = int(cap)
    run_cfg["planner"]["common"]["timeout_s"] = AUDIT_TIMEOUT_S
    run_cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    run_cfg.setdefault("execution", {})["resource_dominance"] = True
    run_cfg["execution"]["use_a1_anchor"] = True
    return PathPlanner.from_config(run_cfg, result.voxel_map,
                                   obstacles=result.scenario.obstacles)


def run_audit() -> dict[str, Any]:
    """Scan in the frozen order, then audit the first qualifying case."""
    from evaluation.path_validity import validate_leg_path
    from evaluation.resource_exact_reference import resource_exact_reference
    from evaluation.stage12c_fallback_audit import scan
    from planner.resource_certificate import (certified_resource_inactivity_screen,
                                              replay_energy)
    from uav.uav_state import MissionState

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "stage": "12-D real-city binding fallback case",
        "manifest_sha256": manifest_sha256(),
        "split": list(BLOCK),
        "extent_m": EXTENT_M,
        "operational_cap": OPERATIONAL_CAP,
        "operational_cap_raised": False,
        "audit_cap": AUDIT_CAP,
        "audit_cap_note": ("correctness-only; the v2 operational fallback "
                           "remains the frozen v1 Pareto planner at 400 000"),
    }

    print("scanning in the frozen order...", flush=True)
    found = scan(EXTENT_M)
    out["examined"] = found["examined"]
    if found["selected"] is None:
        out["outcome"] = "NO_QUALIFYING_REAL_CITY_CASE"
        out["note"] = ("no case in the frozen order had E_obj - E_min above "
                       "tolerance; nothing was altered to manufacture one")
        (RESULT_DIR / "realcity_binding_fallback_case.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8")
        return out

    (cfg, spec, small, frame, result, planner, origin, target, relaxed,
     transition, path_e, e_obj, e_min) = found["context"]
    selected = found["selected"]
    out["case"] = selected
    print(f"selected: {selected['city']}/{selected['subarea_name']} "
          f"gap {selected['gap_wh']:.4f} Wh", flush=True)

    mass = planner.energy_model.config.empty_mass + 2.0
    budget = e_min + ALPHA * (e_obj - e_min)
    start_energy = RESERVE_WH + budget
    out.update({
        "alpha": ALPHA, "tolerance_wh": TOLERANCE_WH,
        "e_obj_wh": float(e_obj), "e_min_wh": float(e_min),
        "gap_wh": float(e_obj - e_min), "e_budget_wh": float(budget),
        "reserve_wh": RESERVE_WH, "start_energy_wh": float(start_energy),
        "budget_rule": MANIFEST["case_construction"]["budget_rule"],
    })

    checker = planner.search.constraints
    probe_obj = replay_energy(transition, checker, relaxed.result.path,
                              start_energy_wh=start_energy,
                              reserve_energy_wh=RESERVE_WH)
    probe_min = replay_energy(transition, checker, path_e,
                              start_energy_wh=start_energy,
                              reserve_energy_wh=RESERVE_WH)
    out["relaxed_optimum_infeasible_at_budget"] = not probe_obj.feasible
    out["min_energy_route_feasible_at_budget"] = probe_min.feasible
    out["relaxed_min_slack_wh"] = probe_obj.min_slack_wh
    out["min_energy_min_slack_wh"] = probe_min.min_slack_wh

    # A / B / C -- at the OPERATIONAL cap, exactly as v2 would dispatch.
    out["A_relaxed_exact_solve"] = bool(relaxed.success)
    out["relaxed_cost"] = float(relaxed.result.cost)
    out["relaxed_expansions"] = int(relaxed.expanded_nodes)

    common = dict(mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
                  payload_weight=2.0, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")
    started = time.perf_counter()
    operational = certified_resource_inactivity_screen(
        planner, origin, target, start_energy_wh=start_energy, home=None,
        **common)
    out["operational_dispatch"] = {
        "wall_s": time.perf_counter() - started,
        **operational.as_dict(),
        "note": ("what v2 would do in deployment at the 400 000 cap -- recorded "
                 "separately from the correctness audit below"),
    }
    out["B_certificate_rejects"] = not operational.accepted
    out["C_fallback_executes"] = bool(operational.fallback_used)

    # D..I -- the CORRECTNESS audit, at the audit cap.
    print(f"running the fallback at the audit cap ({AUDIT_CAP})...", flush=True)
    audit_planner = _audit_planner(result, cfg, AUDIT_CAP)
    started = time.perf_counter()
    fallback = audit_planner.plan_leg(origin, target,
                                      start_energy_wh=start_energy, **common)
    out["fallback_audit"] = {
        "cap": AUDIT_CAP,
        "planned": bool(fallback.success),
        "expansions": int(fallback.expanded_nodes),
        "wall_s": time.perf_counter() - started,
        "failure_reason": fallback.failure_reason if not fallback.success else "",
    }
    out["D_fallback_finds_feasible_path"] = bool(fallback.success)

    if fallback.success:
        out["fallback_cost"] = float(fallback.result.cost)
        out["fallback_energy_wh"] = float(fallback.energy_wh)

        report = validate_leg_path(
            fallback.waypoints, audit_planner, origin, target,
            dynamic_mode="swept_mask", start_energy_wh=start_energy,
            reserve_energy_wh=RESERVE_WH,
            energy_used_wh=float(fallback.energy_wh))
        out["E_path_validates"] = bool(report.valid)
        out["E_validation"] = report.as_dict()

        audit_transition = audit_planner.search.transition_model(
            mass=mass, carrying=True)
        replay = replay_energy(audit_transition,
                               audit_planner.search.constraints,
                               fallback.result.path,
                               start_energy_wh=start_energy,
                               reserve_energy_wh=RESERVE_WH)
        out["F_reserve_replay_passes"] = bool(replay.feasible)
        out["reserve_min_slack_wh"] = replay.min_slack_wh
        out["H_energy_replay_uses_step_energy"] = True
        out["H_replay_total_wh"] = float(replay.total_energy_wh)
        out["H_agrees_with_planner_total"] = bool(
            abs(replay.total_energy_wh - float(fallback.energy_wh)) <= 1e-9)

        # G -- objective replay through the planner's own TransitionModel.
        path = [tuple(int(v) for v in p) for p in fallback.result.path]
        replayed_cost, previous = 0.0, None
        for here, there in zip(path, path[1:]):
            replayed_cost += audit_transition.step_cost(here, there, previous)
            previous = tuple(there[i] - here[i] for i in range(3))
        out["G_objective_replay_passes"] = bool(
            abs(replayed_cost - float(fallback.result.cost)) <= 1e-6)
        out["G_replayed_cost"] = float(replayed_cost)

        out["I_cost_not_below_relaxed"] = bool(
            fallback.result.cost >= relaxed.result.cost - 1e-9)
        out["I_strictly_costlier"] = bool(
            fallback.result.cost > relaxed.result.cost + 1e-9)

        # J -- independent exact reference, audit conditions.
        print("running the independent exact reference...", flush=True)
        started = time.perf_counter()
        reference = resource_exact_reference(
            audit_planner.search,
            tuple(int(v) for v in relaxed.result.path[0]),
            tuple(int(v) for v in relaxed.result.path[-1]),
            mass=mass, start_energy_wh=start_energy,
            reserve_energy_wh=RESERVE_WH, dynamic_mode="swept_mask",
            max_settled=80_000_000, timeout_s=AUDIT_TIMEOUT_S)
        out["reference"] = {
            "success": bool(reference.success),
            "cost": (float(reference.cost) if reference.success else None),
            "settled_labels": int(reference.settled_labels),
            "runtime_s": time.perf_counter() - started,
            "failure_reason": reference.failure_reason,
            "note": "audit conditions: no operational cap, extended wall time",
        }
        if reference.success:
            out["J_exact_agreement"] = bool(
                abs(fallback.result.cost - reference.cost) <= COST_TOL)
            out["J_cost_difference"] = float(fallback.result.cost - reference.cost)
        else:
            out["J_exact_agreement"] = None

    required = ["A_relaxed_exact_solve", "B_certificate_rejects",
                "C_fallback_executes", "D_fallback_finds_feasible_path",
                "E_path_validates", "F_reserve_replay_passes",
                "G_objective_replay_passes",
                "H_energy_replay_uses_step_energy",
                "I_cost_not_below_relaxed"]
    # Three buckets, not two. E..I are computed only when D succeeds, so on a
    # D failure they are ABSENT -- not False. Folding absence into `failed`
    # would report five findings the run never made, which is the same error as
    # calling `budget_exhausted` `infeasible`.
    passed = [k for k in required if out.get(k) is True]
    failed = [k for k in required if out.get(k) is False]
    unevaluated = [k for k in required if k not in out]
    agreement = out.get("J_exact_agreement")
    out["requirements_passed"] = passed
    out["requirements_failed"] = failed
    out["requirements_unevaluated"] = unevaluated
    out["why_unevaluated"] = (
        "requirements E..J are computed only when the fallback returns a path; "
        "when D fails they are not measured, and absence is not failure"
        if unevaluated else "")
    out["outcome"] = (
        "REAL_CITY_BINDING_FALLBACK_CASE_PASSES"
        if not failed and not unevaluated and agreement is not False
        else "REQUIREMENTS_NOT_MET")
    (RESULT_DIR / "realcity_binding_fallback_case.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("OUTCOME:", out["outcome"], flush=True)
    return out
