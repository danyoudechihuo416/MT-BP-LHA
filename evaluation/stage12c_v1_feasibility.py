"""
evaluation/stage12c_v1_feasibility.py
-------------------------------------
Can the FROZEN v1 planner actually run the formal experiment at 900 m?

Stage 12-C selected 900 m by profiling the Stage 12-B **screen**. But planner v2
was not promoted, so the formal city experiment will use frozen v1 --
`stage10-final-classical-planner`, resource-aware Pareto A* with the A1 anchor
and no certificate. Nothing has measured v1 at that extent, and Stage 12-B's
attribution already showed v1 exhausting the 400 000 cap on two of three cities
at the smaller 600 m extent. Committing a formal budget without this number would
be committing to a planner that may not finish.

This is a diagnostic re-measurement of the SAME maps
(`stage12c_realcity_scale_profiling` [46000, 46045), already read), with the
planner wrapper as the only difference: cached OSM, cached FABDEM, cached GBA,
same terminals, same battery, same **unraised** 400 000 cap. It consumes no new
split, constructs no allocator, and selects nothing.

The scale selection is NOT revisited on this result. The extent was chosen under
a rule frozen before that split was read, and re-opening it now with a different
planner would be choosing the extent after seeing which planner it favours --
precisely what the frozen rule exists to prevent. What this measurement can do is
say whether the formal run is affordable with v1, and that is a separate question
from how big the map should be.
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
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12c_scale"
DATA_ROOT = PROJECT_ROOT / "data" / "real_city"

EXTENT_M = 900.0                 # the selected formal extent
START_ENERGY_WH = 520.0
RESERVE_WH = 104.0
MAX_EXPANSIONS = 400_000         # NOT raised

__all__ = ["profile_v1_one", "run_v1_profile", "summarise",
           "classify"]


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[str(record["ordinal"])] = record
    return out


def profile_v1_one(city: str, subarea: int) -> dict[str, Any]:
    """One subarea at 900 m, planned by the FROZEN v1 planner (no screen)."""
    import yaml

    from evaluation.path_validity import validate_leg_path
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12b_gba_build import load_cache
    from evaluation.stage12c_scale_design import (SUBAREA_NAMES, ordinal_for,
                                                  subarea_record)
    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, TerrainPolicy,
                                       build_frame, import_city,
                                       parse_overpass_json)
    from environment.real_city.fabdem import FabdemProvider
    from planner.path_planner import PathPlanner
    from uav.uav_state import MissionState

    ordinal = ordinal_for(city, EXTENT_M, subarea)
    record: dict[str, Any] = {
        "ordinal": ordinal, "city": city, "extent_m": EXTENT_M,
        "subarea": subarea, "subarea_name": SUBAREA_NAMES[subarea],
        "planner": "frozen v1 (resource-aware Pareto A* + A1, no screen)",
    }

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    small = subarea_record(city, EXTENT_M, subarea, cfg)
    spec = ImportSpec(city=small, voxel_size=10.0,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    cache = CityCache(DATA_ROOT, city)

    # Reuse the profile's own download: identical map, so the only difference
    # between this and the screen profile is the planner wrapper.
    cached = sorted(cache.raw_osm.glob(f"scale_{ordinal}_*.json"))
    if not cached:
        record.update({"imported": False,
                       "reason": "no cached OSM payload for this ordinal"})
        return record
    payload = cached[0].read_bytes()

    gba, _ = load_cache(city, frame)
    features, _ = parse_overpass_json(payload, spec.height_policy,
                                      gba=gba or NullGbaHeights())
    result = import_city(spec, features,
                         FabdemProvider(cache.raw_dem / "fabdem"),
                         cfg=cfg["environment"])
    record["imported"] = True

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

    planner = PathPlanner.from_config(run_cfg, result.voxel_map,
                                      obstacles=result.scenario.obstacles)
    origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
        planner, small.extent_m, datum)
    if start_voxel is None or goal_voxel is None:
        record.update({"terminals_available": 0, "probes": []})
        return record
    record["terminals_available"] = 2

    mass = planner.energy_model.config.empty_mass + 2.0
    common = dict(mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
                  payload_weight=2.0, reserve_energy_wh=RESERVE_WH,
                  dynamic_mode="swept_mask")

    probes: list[dict[str, Any]] = []
    for index, (a, b) in enumerate([(origin, target), (target, origin),
                                    (origin, target)]):
        started = time.perf_counter()
        leg = planner.plan_leg(a, b, start_energy_wh=START_ENERGY_WH, **common)
        wall = time.perf_counter() - started
        entry = {
            "probe": index,
            "planned": bool(leg.success),
            "expansions": int(leg.expanded_nodes),
            "within_400k": bool(leg.expanded_nodes < MAX_EXPANSIONS),
            "budget_exhausted": bool((not leg.success)
                                     and leg.expanded_nodes >= MAX_EXPANSIONS),
            "wall_s": wall,
            "failure_reason": leg.failure_reason if not leg.success else "",
        }
        if leg.success:
            report = validate_leg_path(
                leg.waypoints, planner, a, b, dynamic_mode="swept_mask",
                start_energy_wh=START_ENERGY_WH, reserve_energy_wh=RESERVE_WH,
                energy_used_wh=float(leg.energy_wh))
            entry["path_valid"] = bool(report.valid)
            entry["cost"] = float(leg.result.cost)
            entry["energy_wh"] = float(leg.energy_wh)
        probes.append(entry)
    record["probes"] = probes
    return record


def run_v1_profile(cities: tuple[str, ...] = ("shenzhen", "chongqing",
                                              "shanghai")) -> list[dict[str, Any]]:
    from evaluation.stage12c_scale_design import SUBAREA_NAMES, ordinal_for

    path = RESULT_DIR / "v1_feasibility_900m.jsonl"
    done = _load(path)
    todo = [(c, s) for c in cities for s in range(len(SUBAREA_NAMES))
            if str(ordinal_for(c, EXTENT_M, s)) not in done]
    print(f"v1 feasibility at {EXTENT_M:.0f} m: {len(done)} done, "
          f"{len(todo)} to run", flush=True)
    for index, (city, subarea) in enumerate(todo, 1):
        started = time.perf_counter()
        record = profile_v1_one(city, subarea)
        _append(path, record)
        probes = record.get("probes", [])
        ok = sum(1 for p in probes if p.get("within_400k"))
        planned = sum(1 for p in probes if p.get("planned"))
        print(f"  [{index}/{len(todo)}] {city:10s} {record['subarea_name']:7s} "
              f"planned={planned}/{len(probes)} within400k={ok}/{len(probes)} "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    return list(_load(path).values())


def _block(probes: list[dict[str, Any]]) -> dict[str, Any]:
    """Solved / exhausted counts plus median and p95 of expansions and runtime."""
    import numpy as np

    if not probes:
        return {"probes": 0}
    expansions = np.array([p["expansions"] for p in probes], dtype=float)
    walls = np.array([p["wall_s"] for p in probes], dtype=float)
    returned = [p for p in probes if p.get("planned")]
    # A returned path that fails validation, or a leg that reports no path
    # BELOW the cap, are different things and are counted separately.
    invalid = [p for p in returned if p.get("path_valid") is False]
    no_path_below_cap = [p for p in probes
                         if not p.get("planned")
                         and not p.get("budget_exhausted")]
    return {
        "probes": len(probes),
        "solved_count": len(returned),
        "budget_exhausted_count": sum(1 for p in probes
                                      if p.get("budget_exhausted")),
        "no_path_below_cap_count": len(no_path_below_cap),
        "median_expansions": float(np.median(expansions)),
        "p95_expansions": float(np.percentile(expansions, 95)),
        "max_expansions": float(expansions.max()),
        "median_runtime_s": float(np.median(walls)),
        "p95_runtime_s": float(np.percentile(walls, 95)),
        "max_runtime_s": float(walls.max()),
        "path_validation_rate": (
            sum(1 for p in returned if p.get("path_valid")) / len(returned)
            if returned else None),
        "correctness_failures": len(invalid),
    }


def summarise(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Descriptive affordability audit against the criteria frozen beforehand.

    No percentage cutoff is applied. None was pre-registered for this audit, and
    inventing one now -- by borrowing the scale rule's 0.90/0.95, which governed
    EXTENT ELIGIBILITY under the screen -- would be choosing the bar after seeing
    the data. The verdict turns on the failure MECHANISM: whether cap exhaustion
    is systematic, and whether anything actually went wrong.

    There are THREE outcomes, not two. A result that neither shows v1 clearly
    affording the extent nor shows exhaustion to be systematic is
    `AFFORDABILITY_INCONCLUSIVE`, and the answer to that is a fresh validation
    with a gate frozen in advance -- never a re-selection of the extent, which
    is a different question.
    """
    records = records if records is not None else list(
        _load(RESULT_DIR / "v1_feasibility_900m.jsonl").values())
    imported = [r for r in records if r.get("imported")]
    probes = [p for r in imported for p in r.get("probes", [])]

    overall = _block(probes)
    by_city = {}
    for city in sorted({r["city"] for r in imported}):
        subset = [p for r in imported if r["city"] == city
                  for p in r.get("probes", [])]
        by_city[city] = _block(subset)
        by_city[city]["maps"] = sum(1 for r in imported if r["city"] == city)
        by_city[city]["subareas_with_any_exhaustion"] = sorted(
            r["subarea_name"] for r in imported if r["city"] == city
            and any(p.get("budget_exhausted") for p in r.get("probes", [])))

    cities_hit = [c for c, b in by_city.items()
                  if b.get("budget_exhausted_count", 0) > 0]
    correctness = overall.get("correctness_failures", 0)
    validation = overall.get("path_validation_rate")

    return {
        "stage": "12-C follow-up: frozen v1 affordability at the selected extent",
        "classification": "DESCRIPTIVE AFFORDABILITY AUDIT",
        "criteria_record": "v1_affordability_criteria.json (frozen before the run)",
        "no_percentage_cutoff_applied": (
            "none was pre-registered for this audit; the scale rule's 0.90/0.95 "
            "governed extent eligibility under the SCREEN and is not a v1 pass "
            "mark"),
        "planner": "frozen v1 (stage10-final-classical-planner), no screen",
        "extent_m": EXTENT_M,
        "cap": MAX_EXPANSIONS,
        "cap_raised": False,
        "cohort": "the same 15 maps of [46000,46045); only the wrapper differs",
        "maps": len(imported),
        "overall": overall,
        "by_city": by_city,
        "cities_with_budget_exhaustion": cities_hit,
        "screen_reference": {
            "role": "COMPUTATIONAL-PATH REFERENCE ONLY, not a threshold",
            "screen_completion_on_this_cohort": 0.911,
            "use": ("explains where the computational path diverges; it does "
                    "NOT define whether v1 is adequate, and v1 is not reduced "
                    "to a single ratio against it"),
        },
        "scale_selection_unchanged": (
            "900 m stands; it was selected under a rule frozen before that "
            "split was read and is not revisited on this result"),
        "correctness_failures": correctness,
        "path_validation_rate": validation,
    }


def classify(summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply the frozen rule. Mechanism, not cutoff."""
    summary = summary if summary is not None else summarise()
    overall = summary["overall"]
    by_city = summary["by_city"]

    validation_ok = (overall.get("path_validation_rate") == 1.0
                     if overall.get("solved_count") else None)
    correctness_ok = overall.get("correctness_failures", 0) == 0
    exhausted = overall.get("budget_exhausted_count", 0)
    unsolved = overall["probes"] - overall.get("solved_count", 0)
    # "Primary failure mechanism" = cap exhaustion accounts for most of the
    # failures AND is not confined to a single isolated subarea.
    exhaustion_dominates = bool(unsolved and exhausted >= max(1, unsolved / 2))
    city_spread = len(summary["cities_with_budget_exhaustion"])
    subarea_spread = sum(len(b.get("subareas_with_any_exhaustion", []))
                         for b in by_city.values())
    # "Systematic" means the mechanism repeats -- across cities, or across
    # subareas within one. A single isolated capped leg is not a pattern.
    systematic = bool(exhaustion_dominates
                      and (city_spread >= 2 or subarea_spread >= 2))
    clearly_affordable = bool(exhausted == 0 and unsolved == 0)

    if not correctness_ok or validation_ok is False:
        outcome = "CORRECTNESS_FAILURE"
    elif systematic:
        outcome = "FORMAL_EXPERIMENT_BLOCKED_BY_V1_COMPUTE"
    elif clearly_affordable:
        outcome = "FORMAL_V1_READY"
    else:
        # Present but not systematic. No numeric gate was pre-registered, so
        # there is nothing legitimate to decide this against -- inventing one
        # now would make the verdict a function of the data it is judging.
        outcome = "AFFORDABILITY_INCONCLUSIVE"
    return {
        "outcome": outcome,
        "clearly_affordable": clearly_affordable,
        "city_spread": city_spread,
        "subarea_spread": subarea_spread,
        "next_step_if_inconclusive": (
            "register a FRESH v1 affordability validation with a pre-frozen "
            "numeric gate on its own split; do NOT re-select the 900 m extent"),
        "path_validity_100pct": validation_ok,
        "correctness_failures": overall.get("correctness_failures", 0),
        "unsolved_probes": unsolved,
        "budget_exhausted_probes": exhausted,
        "cap_exhaustion_dominates_failures": exhaustion_dominates,
        "cities_affected": summary["cities_with_budget_exhaustion"],
        "systematic": systematic,
        "rule": ("formal-v1-ready requires 100% validity of returned paths, no "
                 "correctness or watchdog failure, and cap exhaustion not being "
                 "the primary failure mechanism"),
        "no_post_hoc_threshold": (
            "no percentage cutoff is applied; none was pre-registered for this "
            "audit and the scale rule's 0.90/0.95 governed extent eligibility "
            "under the SCREEN, not v1 adequacy"),
    }
