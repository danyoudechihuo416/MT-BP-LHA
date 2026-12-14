"""
evaluation/stage15_offline_teacher.py
-------------------------------------
Stage 15 section 11: are A1 and `E_rev` worth their offline cost as LABEL
TEACHERS, given that section 4 already ruled them out as online inputs?

Section 4 measured A1 at 7 124.5 ms per goal and `E_rev` at 4 449.4 ms per goal
against a 0.771 ms straight-line proxy for all 120 pairs of a scenario, and
classified both `TOO_EXPENSIVE_FOR_ONLINE_INPUT`. That verdict is about
inference. It says nothing about whether paying the cost ONCE, offline, buys a
better training signal than the cheap proxy does -- which is the only remaining
reason to build them at all.

So this asks one question: **does either teacher rank the frozen planner's own
leg outcomes better than the cheap proxy already does?** If it does not, there
is no offline teacher either, and geometry-aware labels must come from the
planner directly or from the proxy.

Training cities ONLY. Guangzhou is validation-only; Beijing and Chengdu are
sealed. Nothing here reads an outcome from any of the three.

Every threshold below is frozen in this file BEFORE any result is computed.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_offline_teacher"

TRAINING_CITIES = ("shenzhen", "chongqing", "shanghai")
BLOCK = (52_100, 52_112)          # fresh, disjoint from the section-9 block
SCENARIOS_PER_CITY = 4
UAVS_SAMPLED = 2
TASKS_SAMPLED = 4                 # -> 8 pairs/scenario, 32/city, 96 total
RESERVE_WH = 104.0

#: The proxy feature that stands in for each planner quantity. Declared here,
#: before any result, so the proxy cannot be given its best-fitting predictor
#: after the fact. `energy_proxy_ratio` is the choice for BOTH because Stage
#: 12-C measured `w_energy 1.0` dominating `w_time 0.2`, `w_risk 0.4` and
#: `w_turn 0.05`, so energy is the leading term of J as well as of E.
PROXY_PREDICTOR = "energy_proxy_ratio"
SECONDARY_PREDICTOR = "euclidean_distance_norm"   # reported, never decisive

#: ---- FROZEN DECISION RULE -- written before any aggregate result ---------- #
CRITERIA: dict[str, Any] = {
    "frozen_before_results": True,
    "material_gain": 0.10,
    "tolerated_loss": 0.05,
    "cities_required": 2,
    "OFFLINE_TEACHER_USEFUL": {
        "rule": ("a teacher beats its proxy counterpart by >= 0.10 Spearman in "
                 "at least 2 of the 3 training cities on its OWN quantity "
                 "(A1 against J, E_rev against leg energy), and is not worse "
                 "by more than 0.05 in any city"),
    },
    "OFFLINE_TEACHER_UNNECESSARY": {
        "rule": ("neither teacher reaches a >= 0.10 gain in 2 or more cities; "
                 "the cheap proxy already carries the ordering the expensive "
                 "bound would have taught"),
    },
    "OFFLINE_TEACHER_INCONCLUSIVE": {
        "rule": ("anything else -- for example a large gain in one city and a "
                 "large loss in another. Reachable on purpose, so an ambiguous "
                 "measurement cannot fall through to either verdict"),
    },
    "rationale": ("ordinal, and per-quantity. A teacher is only credited on the "
                  "quantity it is constructed to bound; crediting A1 for "
                  "predicting energy, or E_rev for predicting J, would measure "
                  "a correlation between the two planner outputs rather than "
                  "the teacher."),
    "unreachable_states": ("an `inf` lookup is EXCLUDED from the correlation "
                           "and counted separately. It is a scenario fact, not "
                           "a teacher failure, and substituting a large "
                           "constant is forbidden (the Stage 8 rule)."),
}

__all__ = ["MANIFEST", "CRITERIA", "manifest_sha256", "classify", "run_audit"]

MANIFEST: dict[str, Any] = {
    "stage": "15 section 11: offline teacher usefulness",
    "question": ("do A1 or E_rev rank the frozen planner's leg outcomes better "
                 "than the cheap 14-feature proxy already does?"),
    "not_this_question": ("whether they are affordable ONLINE -- section 4 "
                          "already measured that and answered no"),
    "feature_schema_sha": "330b155dd5b2115f",
    "training_cities_only": list(TRAINING_CITIES),
    "not_inspected": ["guangzhou", "beijing", "chengdu"],
    "split": list(BLOCK),
    "split_status": "FRESH -- disjoint from [52000,52090) and every earlier block",
    "scenarios_per_city": SCENARIOS_PER_CITY,
    "pairs_per_scenario": UAVS_SAMPLED * TASKS_SAMPLED,
    "teachers": {
        "A1": "evaluation.stage10d_anchors.build_a1, bounds the objective J",
        "E_rev": "planner.energy_bound.build_reverse_energy, bounds leg energy",
    },
    "proxy_predictor": PROXY_PREDICTOR,
    "secondary_predictor_reported_only": SECONDARY_PREDICTOR,
    "planner": "frozen common planner at be3aacb; cap 400 000 unraised",
    "vocabulary": {"never": "budget_exhausted -> infeasible"},
    "criteria": CRITERIA,
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
def classify(per_city: dict[str, Any]) -> dict[str, Any]:
    """Apply the frozen rule. No threshold is chosen here."""
    gain = CRITERIA["material_gain"]
    loss = CRITERIA["tolerated_loss"]
    need = CRITERIA["cities_required"]
    verdicts: dict[str, Any] = {}
    for teacher, key in (("A1", "objective"), ("E_rev", "energy")):
        deltas = {}
        for city, block in per_city.items():
            entry = block[key]
            t, p = entry["teacher_spearman"], entry["proxy_spearman"]
            deltas[city] = (None if t is None or p is None else t - p)
        material = [c for c, d in deltas.items() if d is not None and d >= gain]
        harmed = [c for c, d in deltas.items() if d is not None and d < -loss]
        if len(material) >= need and not harmed:
            label = "USEFUL"
        elif len([d for d in deltas.values() if d is not None and d >= gain]) < need:
            label = "UNNECESSARY"
        else:
            label = "INCONCLUSIVE"
        verdicts[teacher] = {"quantity": key, "delta_spearman": deltas,
                             "cities_with_material_gain": material,
                             "cities_harmed": harmed, "label": label}

    labels = {v["label"] for v in verdicts.values()}
    if "USEFUL" in labels:
        overall = "OFFLINE_TEACHER_USEFUL"
    elif labels == {"UNNECESSARY"}:
        overall = "OFFLINE_TEACHER_UNNECESSARY"
    else:
        overall = "OFFLINE_TEACHER_INCONCLUSIVE"
    return {"verdict": overall, "per_teacher": verdicts, "criteria": CRITERIA}


# --------------------------------------------------------------------------- #
def _audit_scenario(ordinal: int, city: str, subarea: int, cached) -> list[dict]:
    from evaluation.stage14_real_city_allocator import _scenario
    from evaluation.stage10d_anchors import build_a1
    from evaluation.stage15_proxy_audit import _context
    from planner.energy_bound import build_reverse_energy
    from task_planning.geometry_features import FEATURE_NAMES, pair_features
    from uav.uav_state import MissionState

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    pp, ctx = _context(run, result, fleet, tasks)

    uavs = [fleet.uavs[uid] for uid in fleet.ids][:UAVS_SAMPLED]
    chosen = sorted(tasks, key=lambda t: int(t.task_id))[:TASKS_SAMPLED]

    rows: list[dict] = []
    for uav in uavs:
        for task in chosen:
            phi = pair_features(ctx, uav, task)
            mass = float(uav.empty_mass) + float(task.payload_weight)

            # Resolve the goal exactly as the search will, under the search's
            # own dynamic view -- the Stage 11-C1R ordering rule. An anchor for
            # a different voxel is not a bound on this leg.
            pp.search.prepare_dynamic(0.0, "swept_mask")
            resolved = pp.search._resolve(task.location, snap=True, t=0.0)
            goal = (tuple(int(v) for v in resolved)
                    if resolved is not None else None)
            start = pp.search._resolve(uav.position, snap=True, t=0.0)
            start_index = (tuple(int(v) for v in start)
                           if start is not None else None)

            a1_h = erev_h = None
            a1_s = erev_s = None
            if goal is not None and start_index is not None:
                class _Build:                  # the minimal surface build_a1 needs
                    planner = pp.search
                    carrying = True
                _Build.mass = mass
                t0 = time.perf_counter()
                # build_a1 disables the dynamic view, so it runs FIRST and the
                # view is re-installed by build_reverse_energy below.
                table = build_a1(_Build, goal)
                a1_s = time.perf_counter() - t0
                a1_h = float(table.lookup(start_index))

                t0 = time.perf_counter()
                erev = build_reverse_energy(
                    pp.search, pp.search.transition_model(mass, True), goal,
                    mass=mass, dynamic_mode="swept_mask", t0=0.0)
                erev_s = time.perf_counter() - t0
                erev_h = float(erev.lookup(start_index))

            started = time.perf_counter()
            leg = pp.plan_leg(
                uav.position, task.location, mass=mass, carrying=True,
                mission_state=MissionState.DELIVERY,
                payload_weight=float(task.payload_weight),
                start_energy_wh=float(uav.remaining_energy),
                reserve_energy_wh=RESERVE_WH, dynamic_mode="swept_mask")
            reason = str(leg.failure_reason)
            outcome = ("solved" if leg.success
                       else "budget_exhausted" if "budget exhausted" in reason
                       else "no_path")
            rows.append({
                "ordinal": ordinal, "city": city, "subarea": subarea,
                "uav_id": int(uav.uav_id), "task_id": int(task.task_id),
                "outcome": outcome,
                "planner_energy_wh": (float(leg.energy_wh) if leg.success
                                      else None),
                "planner_cost_J": (float(leg.result.cost)
                                   if leg.success and leg.result else None),
                "planner_wall_s": time.perf_counter() - started,
                "a1_h": (None if a1_h is None or math.isinf(a1_h) else a1_h),
                "a1_unreachable": bool(a1_h is not None and math.isinf(a1_h)),
                "a1_build_s": a1_s,
                "erev_h": (None if erev_h is None or math.isinf(erev_h)
                           else erev_h),
                "erev_unreachable": bool(erev_h is not None
                                         and math.isinf(erev_h)),
                "erev_build_s": erev_s,
                "goal_resolved": goal is not None,
                "proxy": {n: float(v) for n, v in zip(FEATURE_NAMES, phi)},
            })
    return rows


def _group(args) -> list[dict]:
    from evaluation.stage14_real_city_allocator import _build_city

    city, subarea, ordinals = args
    try:
        cached = _build_city(city, subarea)
    except Exception as error:
        return [{"city": city, "subarea": subarea, "ordinal": o,
                 "error": f"{type(error).__name__}: {error}"} for o in ordinals]
    out: list[dict] = []
    for ordinal in ordinals:
        try:
            out.extend(_audit_scenario(ordinal, city, subarea, cached))
        except Exception as error:
            out.append({"city": city, "subarea": subarea, "ordinal": ordinal,
                        "error": f"{type(error).__name__}: {error}"})
    return out


def run_audit(workers: int = 6) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "pairs.jsonl"
    work: list[tuple[str, int, list[int]]] = []
    ordinal = BLOCK[0]
    for city in TRAINING_CITIES:
        for sub in range(SCENARIOS_PER_CITY):
            work.append((city, sub, [ordinal]))
            ordinal += 1

    rows: list[dict] = []
    with path.open("w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_group, item): item[:2] for item in work}
            done = 0
            for future in as_completed(futures):
                for row in future.result():
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                os.fsync(handle.fileno())
                done += 1
                print(f"  group {futures[future]} done ({done}/{len(work)})",
                      flush=True)
    return {"rows": rows, "path": str(path)}
