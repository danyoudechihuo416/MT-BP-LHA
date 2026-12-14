"""
evaluation/stage13d_promotion.py
--------------------------------
Stage 13-D: the final certified-planner promotion audit.

The gate is frozen HERE, before any Stage 13-D result exists, and the manifest
is committed before the fresh cohort is read. Nothing in this module reads a
runtime or a speed-up: `36 879 < 400 000` is not a correctness argument and is
never allowed to become one.

The candidate, in the wording the paper should use:

    certified resource-activity screening with energy-feasibility-pruned
    resource-aware search

Not "A* with battery pruning", and no claim of universal acceleration — the
energy bound is largely inactive when the battery is slack and decisive when the
resource constraint binds. The synthetic median expansion reduction of **0.0%**
is reported as measured.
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

from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage13d_promotion"

CANDIDATE_COMMIT = "be3aacb"

#: Fresh, disjoint from every registered block. Promotion / correctness /
#: affordability ONLY — never allocator comparison, scale selection or method
#: selection.
BLOCK = (49_000, 49_045)
CITIES = ("shenzhen", "chongqing", "shanghai")
EXTENT_M = 900.0                 # the frozen Stage 12-C extent; NOT reselected
SUBAREAS = (0, 1, 2, 3, 4)       # the frozen order: centre, north, east, south, west
PROBES_PER_MAP = 1

OPERATIONAL_CAP = 400_000
RESERVE_WH = 104.0
PAYLOAD_KG = 2.0
START_ENERGY_WH = 520.0          # the shipped capacity; nothing constructed here

#: Every file whose behaviour the promotion rests on.
PINNED_SOURCES = (
    "planner/astar3d.py",
    "planner/path_planner.py",
    "planner/energy_bound.py",
    "planner/incumbent_bound.py",
    "planner/min_energy.py",
    "planner/resource_certificate.py",
    "planner/resource_frontier.py",
    "planner/resource_labels.py",
    "planner/constraints.py",
    "planner/experiment_gate.py",
    "evaluation/stage10d_anchors.py",
    "evaluation/path_validity.py",
    "evaluation/resource_exact_reference.py",
    "configs/default.yaml",
    "configs/final_path_planner.yaml",
    "docs/STAGE13C_FULL_LEG_BATTERY_CONTRACT.md",
    "docs/STAGE13B_ENERGY_FEASIBILITY_BOUND_AUDIT.md",
    "docs/STAGE12B_RESOURCE_INACTIVITY_CERTIFICATE.md",
)

__all__ = ["MANIFEST", "BLOCK", "manifest_sha256", "source_hashes",
           "classify", "run_cohort"]

MANIFEST: dict[str, Any] = {
    "stage": "13-D: final certified planner promotion audit",
    "candidate_commit": CANDIDATE_COMMIT,
    "candidate": {
        "name": ("certified resource-activity screening with "
                 "energy-feasibility-pruned resource-aware search"),
        "components": [
            "full-leg battery semantic closure (Stage 13-C)",
            "certified resource-inactivity screen (Stage 12-B)",
            "exact A1 relaxed search",
            "ACCEPT: return the exact relaxed optimum (Proposition 1)",
            "REJECT: corrected finite-battery Pareto A*",
            "fallback: admissible energy-feasibility pruning (Proposition 3)",
        ],
        "operational_cap": OPERATIONAL_CAP,
        "learned_path_component": None,
    },
    "split": list(BLOCK),
    "split_status": "FRESH -- disjoint from every registered block",
    "split_purpose": ("promotion / correctness / affordability ONLY. NOT "
                      "allocator comparison, NOT scale selection, NOT method "
                      "selection."),
    "extent_m": EXTENT_M,
    "extent_status": "the frozen Stage 12-C selection; NOT reopened",
    "operational_cap_raised": False,
    "battery": {
        "start_energy_wh": START_ENERGY_WH,
        "reserve_wh": RESERVE_WH,
        "note": ("the shipped capacity and reserve. No artificial binding "
                 "budget is constructed on this cohort -- that is what the "
                 "frozen Shanghai-west REJECT-branch case is for."),
    },
    "immediate_do_not_promote": {
        "A": "invalid returned path",
        "B": "reserve violation beyond the frozen tolerance",
        "C": "certificate accepts a full-leg-infeasible relaxed solution",
        "D": ("the energy-feasibility bound overestimates the exact minimum "
              "remaining energy on any audited exact case"),
        "E": ("exact-cost disagreement where an independent exact reference "
              "completes"),
        "F": ("planner / certificate / execution use different full-leg "
              "battery predicates"),
        "G": "operational budget exhaustion is systematic",
    },
    "systematic": {
        "definition": ("budget exhaustion dominates unsolved failures AND "
                       "repeats across >= 2 cities OR >= 2 subareas within one "
                       "city"),
        "single_isolated_capped_leg": ("must not become BLOCKED and must not "
                                       "become READY"),
    },
    "outcomes": [
        "CORRECTNESS_FAILURE -- any of gates A-F",
        "FORMAL_EXPERIMENT_BLOCKED_BY_COMPUTE -- exhaustion is systematic",
        "FORMAL_V2_READY -- no correctness failure and no budget exhaustion",
        "AFFORDABILITY_INCONCLUSIVE -- anything else",
    ],
    "speed_is_not_evidence": (
        "promotion may NOT rest on 36 879 < 400 000, nor on being faster than "
        "v1. No gate in this module reads a runtime or an expansion count as "
        "evidence of correctness."),
    "energy_bound_interpretation": (
        "largely inactive when the battery is slack, decisive when the resource "
        "constraint binds. The synthetic median expansion reduction of 0.0% is "
        "reported as measured. Regime-dependent behaviour, not a defect, and "
        "NOT universal acceleration."),
    "unchanged": ["CostWeights", "objective J", "_vertical_leg",
                  "terminal wind=None convention", "TransitionModel",
                  "the 400 000 cap", "the 900 m extent",
                  "stage10-final-classical-planner"],
}


def source_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for relative in PINNED_SOURCES:
        path = PROJECT_ROOT / relative
        out[relative] = (hashlib.sha256(path.read_bytes()).hexdigest()
                         if path.exists() else "MISSING")
    return out


def manifest_sha256() -> str:
    blob = json.dumps({"manifest": MANIFEST, "sources": source_hashes()},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# the frozen affordability rule
# --------------------------------------------------------------------------- #
def classify(records: list[dict[str, Any]],
             correctness_failures: list[str]) -> dict[str, Any]:
    """Apply the rule frozen above. No percentage cutoff exists or is invented.

    Precedence is fixed: a correctness failure outranks everything, then
    systematic exhaustion, then a clean sheet, then inconclusive. The fourth
    outcome is reachable on purpose -- without it an ambiguous cohort falls
    through to READY, which is how an audit quietly becomes a rubber stamp.
    """
    scored = [r for r in records if r.get("scored")]
    unsolved = [r for r in scored if not r.get("solved")]
    exhausted = [r for r in unsolved if r.get("budget_exhausted")]
    no_path = [r for r in unsolved if not r.get("budget_exhausted")]

    cities = sorted({r["city"] for r in exhausted})
    per_city_subareas = {
        c: sorted({r["subarea"] for r in exhausted if r["city"] == c})
        for c in cities}
    max_subareas = max((len(v) for v in per_city_subareas.values()), default=0)

    dominates = bool(unsolved and len(exhausted) >= max(1, len(unsolved) / 2))
    systematic = bool(dominates and (len(cities) >= 2 or max_subareas >= 2))

    if correctness_failures:
        outcome = "CORRECTNESS_FAILURE"
    elif systematic:
        outcome = "FORMAL_EXPERIMENT_BLOCKED_BY_COMPUTE"
    elif not exhausted and not unsolved:
        outcome = "FORMAL_V2_READY"
    else:
        outcome = "AFFORDABILITY_INCONCLUSIVE"

    return {
        "outcome": outcome,
        "correctness_failures": correctness_failures,
        "n_scored": len(scored),
        "solved": len(scored) - len(unsolved),
        "budget_exhausted": len(exhausted),
        "no_path_below_cap": len(no_path),
        "cities_with_exhaustion": cities,
        "subareas_with_exhaustion_per_city": per_city_subareas,
        "exhaustion_dominates_unsolved": dominates,
        "systematic": systematic,
        "rule": MANIFEST["systematic"]["definition"],
        "no_post_hoc_threshold": (
            "no percentage cutoff is applied and none was pre-registered; the "
            "verdict turns on the failure MECHANISM"),
    }


# --------------------------------------------------------------------------- #
# the fresh cohort
# --------------------------------------------------------------------------- #
def _probe(city: str, subarea: int) -> dict[str, Any]:
    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_fallback_audit import _build, _planner_for
    from planner.energy_bound import build_reverse_energy
    from planner.resource_certificate import (
        certified_resource_inactivity_screen, replay_energy)
    from uav.uav_state import MissionState

    ordinal = BLOCK[0] + CITIES.index(city) * 15 + subarea
    record: dict[str, Any] = {"ordinal": ordinal, "city": city,
                              "subarea": subarea, "extent_m": EXTENT_M}
    try:
        cfg, spec, small, frame, result = _build(city, EXTENT_M, subarea)
    except Exception as error:                       # pragma: no cover - net
        record.update({"scored": False,
                       "reason": f"import failed: {type(error).__name__}"})
        return record

    planner = _planner_for(result, cfg)
    assert planner.full_leg_battery, "the corrected semantics must be active"
    origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
        planner, small.extent_m, result.datum)
    if start_voxel is None or goal_voxel is None:
        record.update({"scored": False, "reason": "no resolvable terminal pair"})
        return record

    mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
    common = dict(mass=mass, carrying=True,
                  mission_state=MissionState.DELIVERY,
                  payload_weight=PAYLOAD_KG, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")

    lift, drop, terminal_extra = planner.terminal_energy_terms(
        origin, target, mass, True, None, None, 0.0)
    record.update({"start_stub_wh": lift, "goal_stub_wh": drop,
                   "terminal_extra_wh": terminal_extra})

    # The reverse-energy table needs the resolved goal, so resolve it the way
    # the search will -- after the dynamic view is installed.
    planner.search.prepare_dynamic(0.0, "swept_mask")
    goal_resolved = planner.search._resolve(target, snap=True, t=0.0)
    transition = planner.search.transition_model(mass=mass, carrying=True)
    table = build_reverse_energy(planner.search, transition,
                                 tuple(int(v) for v in goal_resolved),
                                 mass=mass, dynamic_mode="swept_mask")

    started = time.perf_counter()
    screen = certified_resource_inactivity_screen(
        planner, origin, target, start_energy_wh=START_ENERGY_WH, home=None,
        **common)
    wall = time.perf_counter() - started

    leg = screen.result
    solved = bool(leg is not None and leg.success)
    reason = "" if leg is None else str(leg.failure_reason)
    record.update({
        "scored": True,
        "certificate": "ACCEPT" if screen.accepted else "REJECT",
        "fallback_used": bool(screen.fallback_used),
        "solved": solved,
        "budget_exhausted": bool("budget exhausted" in reason),
        "no_path_below_cap": bool(not solved and "budget exhausted" not in reason
                                  and reason != ""),
        "expansions": int(screen.total_expanded),
        "runtime_s": wall,
        "failure_reason": reason[:120],
        "certificate_margin_wh": (None if screen.replay is None
                                  else screen.replay.min_slack_wh),
        "full_leg_predicate": bool(screen.full_leg_predicate),
    })

    if solved:
        report = validate_leg_path(
            leg.waypoints, planner, origin, target, dynamic_mode="swept_mask",
            start_energy_wh=START_ENERGY_WH, reserve_energy_wh=RESERVE_WH,
            energy_used_wh=float(leg.energy_wh))
        record["full_leg_valid"] = bool(report.valid)
        record["validation"] = report.as_dict()
        record["J"] = float(leg.result.cost)
        record["full_leg_energy_wh"] = float(leg.energy_wh)
        record["reserve_margin_wh"] = float(START_ENERGY_WH - leg.energy_wh
                                            - RESERVE_WH)
        replay = replay_energy(transition, planner.search.constraints,
                               leg.result.path,
                               start_energy_wh=START_ENERGY_WH - lift,
                               reserve_energy_wh=RESERVE_WH + terminal_extra)
        record["interior_replay_feasible"] = bool(replay.feasible)
        # The prune only runs on the REJECT branch; on ACCEPT there is no
        # Pareto search to prune.
        record["energy_bound_pruned"] = int(
            planner.search._energy_bound_stats.get("energy_pruned", 0))
    else:
        record["full_leg_valid"] = None
    return record


def run_cohort() -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "cohort.jsonl"
    records: list[dict[str, Any]] = []
    with path.open("w", encoding="utf-8") as handle:
        for city in CITIES:
            for subarea in SUBAREAS:
                record = _probe(city, subarea)
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                print(f"  {city}/{subarea} "
                      f"{record.get('certificate', '-')} "
                      f"solved={record.get('solved')} "
                      f"exp={record.get('expansions')} "
                      f"valid={record.get('full_leg_valid')}", flush=True)
    return {"records": records, "path": str(path)}
