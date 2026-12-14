"""
evaluation/stage15_amendment_audit.py
-------------------------------------
Stage 15 pre-generation amendment: the observability audit (section 3) and the
expert partial-infeasibility audit (sections 4 and 5), run on the 11 scenarios
the halted generation refused.

Both are read-only. Nothing here changes a weight, a feature, a split or a
count; the amendment's only code change is retiring one admission rule.

**The question section 3 asks.** The labels for these scenarios are shaped by a
swept-mask blockage. If no causal input the model receives can observe that
blockage, the model would be trained to reproduce a decision it has no way to
explain -- a hidden environmental variable. The requirement is not that a
feature equal the planner's view, only that the information be present at all.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import bisect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_amendment"
HALTED = (PROJECT_ROOT / "experiments" / "results" / "stage15_dataset"
          / "halted_run_refusals.jsonl")

__all__ = ["halted_scenarios", "audit_scenario", "run_audit", "classify"]


def halted_scenarios() -> list[dict[str, Any]]:
    return [json.loads(line) for line in
            HALTED.read_text(encoding="utf-8").splitlines() if line.strip()]


def _auc(positive: list[float], negative: list[float]) -> float | None:
    """P(a random positive exceeds a random negative), ties at 0.5."""
    if not positive or not negative:
        return None
    ordered = sorted(negative)
    total = 0.0
    for value in positive:
        lo = bisect.bisect_left(ordered, value)
        hi = bisect.bisect_right(ordered, value)
        total += lo + 0.5 * (hi - lo)
    return total / (len(positive) * len(negative))


def audit_scenario(ordinal: int, city: str, subarea: int,
                   cached: Any) -> dict[str, Any]:
    """Per-pair reachability, the geometry view, and the expert's behaviour."""
    from evaluation.stage14_real_city_allocator import _scenario
    from evaluation.stage15_dataset import TeacherEnergyModel
    from evaluation.stage15_proxy_audit import _context
    from evaluation.stage15_teacher import ReverseEnergyCache
    from task_planning.expert_solver import ExpertConfig, ExpertSolver
    from task_planning.geometry_features import (FEATURE_NAMES_V2,
                                                 pair_features_v2)

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    planner, ctx = _context(run, result, fleet, tasks)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))
    cache = ReverseEnergyCache(planner)
    checker = planner.search.constraints

    # ---- per-pair reachability under the SAME view the teacher uses ------ #
    pairs: list[dict[str, Any]] = []
    for uav in uavs:
        start = cache.resolve(uav.position)
        for task in ordered:
            mass = float(uav.empty_mass) + float(task.payload_weight)
            goal = cache.resolve(task.location)
            value = math.inf
            if goal is not None and start is not None:
                value = float(cache.table(goal, mass).lookup(start))
            phi = pair_features_v2(ctx, uav, task)
            pairs.append({
                "uav_id": int(uav.uav_id), "task_id": int(task.task_id),
                "reachable": bool(math.isfinite(value)),
                "e_rev_wh": (None if math.isinf(value) else value),
                "phi": {n: float(v) for n, v in zip(FEATURE_NAMES_V2, phi)},
            })

    blocked = [p for p in pairs if not p["reachable"]]
    servable = [p for p in pairs if p["reachable"]]
    usable_uavs = sorted({p["uav_id"] for p in servable})
    tasks_with_no_uav = sorted(
        {p["task_id"] for p in pairs}
        - {p["task_id"] for p in servable})

    # ---- section 3: can any causal input SEE the blockage? --------------- #
    separation = {
        name: _auc([p["phi"][name] for p in blocked],
                   [p["phi"][name] for p in servable])
        for name in FEATURE_NAMES_V2}
    # the swept mask as the planner holds it, for the record
    masked_voxels = (0 if checker.dynamic_bytes is None
                     else sum(1 for b in checker.dynamic_bytes if b))

    # ---- sections 4/5: the expert on a partially infeasible scenario ----- #
    voxel_map = result.voxel_map

    def wind_at(position):
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    teacher = TeacherEnergyModel(planner.energy_model, cache,
                                 float(uavs[0].empty_mass))
    solver = ExpertSolver(run, teacher, ExpertConfig.from_config(run),
                          wind=wind_at)
    solution = solver.solve(fleet, list(ordered), seed=ordinal)

    assigned: list[tuple[int, int]] = []
    for uid, queue in solution.assignments.items():
        for task_id in queue:
            assigned.append((int(uid), int(task_id)))
    lookup = {(p["uav_id"], p["task_id"]): p["reachable"] for p in pairs}
    illegal = [pair for pair in assigned if not lookup.get(pair, False)]
    terms = {k: float(v) for k, v in solution.terms.items()}

    return {
        "ordinal": ordinal, "city": city, "subarea": subarea,
        "n_uav": len(uavs), "n_task": len(ordered),
        "n_pairs": len(pairs),
        "unreachable_pairs": len(blocked),
        "usable_uavs": usable_uavs,
        "n_usable_uavs": len(usable_uavs),
        "idle_uavs": sorted({int(u.uav_id) for u in uavs} - set(usable_uavs)),
        "tasks_with_no_reachable_uav": tasks_with_no_uav,
        "complete_assignment_possible": not tasks_with_no_uav,
        "expert": {
            "assigned_count": len(assigned),
            "complete": len(assigned) == len(ordered),
            "objective": float(solution.objective),
            "objective_finite": bool(np.isfinite(solution.objective)),
            "terms": terms,
            "terms_finite": {k: bool(np.isfinite(v)) for k, v in terms.items()},
            "feasible_flag": bool(solution.feasible),
            "illegal_assignments": illegal,
            "tasks_per_uav": {
                int(uid): len(queue)
                for uid, queue in solution.assignments.items()},
        },
        "teacher_calls": {
            "distinct_legs": int(teacher.calls),
            "unreachable_in_relaxation": int(teacher.unreachable),
            "terminal_unresolvable": int(teacher.unresolvable),
            "budget_exhausted": 0,
        },
        "observability": {
            "feature_auc_blocked_vs_servable": separation,
            "swept_masked_voxels": int(masked_voxels),
        },
    }


def _group(args) -> list[dict[str, Any]]:
    from evaluation.stage14_real_city_allocator import _build_city

    city, subarea, ordinals = args
    try:
        cached = _build_city(city, subarea)
    except Exception as error:
        return [{"ordinal": o, "city": city, "subarea": subarea,
                 "error": f"{type(error).__name__}: {error}"} for o in ordinals]
    out = []
    for ordinal in ordinals:
        try:
            out.append(audit_scenario(ordinal, city, subarea, cached))
        except Exception as error:
            out.append({"ordinal": ordinal, "city": city, "subarea": subarea,
                        "error": f"{type(error).__name__}: {error}"})
    return out


def run_audit(workers: int = 11) -> list[dict[str, Any]]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    work = [(r["city"], r["subarea"], [r["ordinal"]])
            for r in halted_scenarios()]
    rows: list[dict[str, Any]] = []
    path = RESULT_DIR / "halted_scenario_audit.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_group, item): item[2][0] for item in work}
            for future in as_completed(futures):
                for row in future.result():
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                os.fsync(handle.fileno())
                print(f"  ordinal {futures[future]} done "
                      f"({len(rows)}/{len(work)})", flush=True)
    return sorted(rows, key=lambda r: r["ordinal"])


# --------------------------------------------------------------------------- #
# the sound test: intervene on the obstacles and see whether the inputs move
# --------------------------------------------------------------------------- #
def intervention_probe(ordinal: int, city: str, subarea: int,
                       cached: Any) -> dict[str, Any]:
    """Rebuild the same scenario WITHOUT dynamic obstacles and diff the inputs.

    This is the test that decides section 3, and the AUC in `audit_scenario`
    is NOT. In these scenarios the blocked pairs are exactly the three UAVs
    standing at the sealed depot, so blocked-vs-servable is the same partition
    as depot-A-vs-depot-B: any feature that depends on a UAV's position
    separates the two perfectly while carrying nothing whatever about the
    swept mask. Removing the obstacles breaks that confound -- an input that
    is bit-identical with and without them provably cannot observe them.
    """
    from evaluation.stage14_real_city_allocator import _scenario
    from planner.path_planner import PathPlanner
    from task_planning.dataset_generator import environment_summary
    from task_planning.geometry_features import (FEATURE_NAMES_V2,
                                                 GeometryContext,
                                                 batch_features_v2)

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))
    airspace = run["environment"]["airspace"]
    uav_cfg = run["uav"]
    deadlines = [float(min(t.deadline, 1e9)) for t in ordered] or [1.0]

    def build(obstacles):
        planner = PathPlanner.from_config(run, result.voxel_map,
                                          obstacles=obstacles)
        planner.search.prepare_dynamic(0.0, "swept_mask")
        ctx = GeometryContext(
            voxel_map=result.voxel_map, checker=planner.search.constraints,
            energy_model=planner.energy_model,
            min_agl=float(airspace["min_agl"]),
            max_altitude=float(airspace["max_altitude"]),
            battery_capacity_wh=float(uav_cfg["battery"]["capacity_wh"]),
            reserve_wh=104.0,
            cruise_speed=float(uav_cfg["kinematics"]["cruise_speed"]),
            deadline_horizon_s=float(max(deadlines)),
            payload_capacity_kg=float(uav_cfg["payload"]["capacity"]),
            wind_reference_speed=float(
                run["environment"]["wind"].get("reference_speed", 20.0)))
        masked = planner.search.constraints.dynamic_bytes
        return ctx, (0 if masked is None else sum(1 for b in masked if b))

    ctx_with, masked_with = build(result.scenario.obstacles)
    ctx_without, masked_without = build([])
    phi_with = batch_features_v2(ctx_with, uavs, ordered)
    phi_without = batch_features_v2(ctx_without, uavs, ordered)
    env = environment_summary(result.scenario, float(airspace["min_agl"]),
                              float(airspace["max_altitude"]))

    return {
        "ordinal": ordinal, "city": city, "subarea": subarea,
        "n_obstacles": len(result.scenario.obstacles),
        "swept_masked_voxels_with": int(masked_with),
        "swept_masked_voxels_without": int(masked_without),
        "intervention_changes_the_planner_view":
            bool(masked_with != masked_without),
        "phi_identical_under_intervention":
            bool(np.array_equal(phi_with, phi_without)),
        "max_abs_delta_by_feature": {
            name: float(np.max(np.abs(phi_with[:, :, i] - phi_without[:, :, i])))
            for i, name in enumerate(FEATURE_NAMES_V2)},
        "env_dynamic_obstacle_density": float(env[11]),
        "env_dynamic_channel_note": (
            "environment_summary()[11] is "
            "min(1.0, len(scenario.obstacles) / (20 * area_km2)) -- a "
            "scenario-level COUNT with no location, and it is CLIPPED AT 1.0 "
            "here, so it does not even vary across these scenarios"),
    }


def classify(rows: list[dict[str, Any]],
             probes: list[dict[str, Any]] | None = None,
             separation_floor: float = 0.70) -> dict[str, Any]:
    """`OBSERVABILITY_SUPPORTED` only if some causal input sees the blockage.

    Decided by the INTERVENTION, not by the AUC. The AUC is reported as a
    diagnostic together with the reason it cannot decide anything.
    """
    from task_planning.geometry_features import FEATURE_NAMES_V2

    good = [r for r in rows if "error" not in r]
    best: dict[str, float] = {}
    for name in FEATURE_NAMES_V2:
        values = [abs(r["observability"]["feature_auc_blocked_vs_servable"][name]
                      - 0.5)
                  for r in good
                  if r["observability"]["feature_auc_blocked_vs_servable"][name]
                  is not None]
        best[name] = (max(values) + 0.5) if values else 0.5

    verdict = "OBSERVABILITY_INCONCLUSIVE"
    intervention: dict[str, Any] = {"status": "NOT RUN"}
    if probes:
        moved = [p for p in probes if p["intervention_changes_the_planner_view"]]
        blind = [p for p in probes if p["phi_identical_under_intervention"]]
        intervention = {
            "probes": len(probes),
            "probes_where_the_planner_view_moved": len(moved),
            "probes_where_phi_did_not_move": len(blind),
            "phi_observes_dynamic_obstacles": bool(
                moved and len(blind) < len(moved)),
            "env_density_varies": len(
                {round(p["env_dynamic_obstacle_density"], 9) for p in probes}) > 1,
        }
        if not moved:
            verdict = "OBSERVABILITY_INCONCLUSIVE"
        elif intervention["phi_observes_dynamic_obstacles"]:
            verdict = "OBSERVABILITY_SUPPORTED"
        else:
            verdict = "OBSERVABILITY_NOT_SUPPORTED"

    return {
        "verdict": verdict,
        "decided_by": "intervention_probe",
        "intervention": intervention,
        "auc_diagnostic": {
            "status": "CONFOUNDED -- REPORTED, NEVER DECISIVE",
            "why": ("the blocked pairs are exactly the UAVs at the sealed "
                    "depot, so blocked-vs-servable IS depot-A-vs-depot-B; any "
                    "position-dependent feature separates them while carrying "
                    "nothing about the swept mask"),
            "separation_floor": separation_floor,
            "best_abs_auc_by_feature": best,
            "would_have_reported": sorted(
                n for n, v in best.items() if v >= separation_floor),
        },
        "scenarios_audited": len(good),
        "errors": [r for r in rows if "error" in r],
    }
