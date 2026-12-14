"""
evaluation/stage12b_attribution.py
----------------------------------
Stage 12-B: which change actually moved Shanghai?

At Stage 12-A Shanghai exhausted the 400 000-expansion cap. At Stage 12-B it
completes. **Two** things changed between those runs, not one:

* the terrain source (surface-model AWS tiles -> bare-earth FABDEM), which
  changes the environment substantially -- Shanghai's reported relief fell from
  74.0 m to 3.9 m -- and later the building heights (fallback -> GBA);
* the planner wrapper (frozen Pareto search -> certified resource-inactivity
  screen).

Attributing the whole improvement to the certificate would be wrong. This module
separates them by running, on the SAME hardened FABDEM + GBA environment:

    arm A   ordinary finite-battery planner   (the frozen P1, no screen)
    arm B   certified resource-inactivity screen

Both use the same terminals, the same battery, the same 400 000 cap and the same
proved dynamic scope, so the only difference is the wrapper.

Diagnostic attribution only. No formal split is touched, and nothing here selects
a method: `SCREEN_SUPPORTED` and the adoption decision rest on the proof and the
two audits, not on these three numbers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12b_smoke"

#: Measured at Stage 12-A: surface-model terrain + fallback heights + the
#: ordinary finite-battery planner. Quoted for context only.
STAGE12A_BASELINE = {
    "shenzhen": {"total_expansions": 5095, "planned": True},
    "chongqing": {"total_expansions": 200690, "planned": True},
    "shanghai": {"total_expansions": 400000, "planned": False,
                 "note": "budget exhausted under a finite battery"},
}

__all__ = ["attribute_city", "run_all", "STAGE12A_BASELINE"]


def attribute_city(city: str) -> dict[str, Any]:
    """Ordinary finite-battery planner vs the screen, same environment."""
    import numpy as np
    import yaml

    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12b_gba_build import load_cache
    from evaluation.stage12b_smoke import SMOKE_EXTENT_M, SMOKE_VOXEL_M
    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, TerrainPolicy,
                                       build_frame, city_record, import_city,
                                       parse_overpass_json)
    from environment.real_city.fabdem import FabdemProvider
    from planner.path_planner import PathPlanner
    from planner.resource_certificate import certified_resource_inactivity_screen
    from uav.uav_state import MissionState

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    record = city_record(city, cfg)
    small = type(record)(key=record.key, display_name=record.display_name,
                         center_lat=record.center_lat,
                         center_lon=record.center_lon,
                         extent_m=float(SMOKE_EXTENT_M),
                         morphology_note=record.morphology_note)
    spec = ImportSpec(city=small, voxel_size=SMOKE_VOXEL_M,
                      height_policy=HeightPolicy.from_config(cfg),
                      terrain_policy=TerrainPolicy.from_config(cfg))
    frame = build_frame(small, spec.epsg)
    cache = CityCache(PROJECT_ROOT / "data" / "real_city", city)

    raw = sorted(cache.raw_osm.glob("smoke12b_*.json"))
    if not raw:
        raise FileNotFoundError(f"no cached Stage 12-B OSM payload for {city}")
    gba, _ = load_cache(city, frame)
    features, _ = parse_overpass_json(raw[0].read_bytes(), spec.height_policy,
                                      gba=gba or NullGbaHeights())
    result = import_city(spec, features,
                         FabdemProvider(cache.raw_dem / "fabdem"),
                         cfg=cfg["environment"])

    datum = result.datum
    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["environment"]["airspace"]["min_agl"] = datum.min_agl
    run_cfg["environment"]["airspace"]["max_altitude"] = datum.max_altitude
    run_cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(run_cfg, 400_000)          # NOT raised
    run_cfg["planner"]["common"]["timeout_s"] = 100_000.0
    run_cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    run_cfg.setdefault("execution", {})["resource_dominance"] = True
    run_cfg["execution"]["use_a1_anchor"] = True

    planner = PathPlanner.from_config(run_cfg, result.voxel_map,
                                      obstacles=result.scenario.obstacles)
    origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
        planner, small.extent_m, datum)
    if start_voxel is None or goal_voxel is None:
        return {"city": city, "skipped": True,
                "reason": "no resolvable terminal pair"}

    mass = planner.energy_model.config.empty_mass + 2.0
    common = dict(mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
                  payload_weight=2.0, reserve_energy_wh=104.0,
                  dynamic_mode="swept_mask")

    # Arm A -- the ordinary finite-battery planner, no screen.
    started = time.perf_counter()
    plain = planner.plan_leg(origin, target, start_energy_wh=520.0, **common)
    plain_s = time.perf_counter() - started

    # Arm B -- the certified screen, same everything else.
    started = time.perf_counter()
    screen = certified_resource_inactivity_screen(
        planner, origin, target, start_energy_wh=520.0, home=None, **common)
    screen_s = time.perf_counter() - started

    return {
        "city": city,
        "environment": "FABDEM terrain + GBA-enriched OSM heights",
        "stage12a_baseline": STAGE12A_BASELINE.get(city),
        "arm_A_ordinary_finite_battery": {
            "planned": bool(plain.success),
            "expansions": int(plain.expanded_nodes),
            "runtime_s": plain_s,
            "budget_exhausted": bool(not plain.success
                                     and plain.expanded_nodes >= 400_000),
            "cost": (float(plain.result.cost) if plain.success else None),
        },
        "arm_B_certified_screen": {
            "planned": bool(screen.result is not None and screen.result.success),
            "expansions": int(screen.total_expanded),
            "runtime_s": screen_s,
            "certificate_accepted": bool(screen.accepted),
            "fallback_used": bool(screen.fallback_used),
            "cost": (float(screen.result.result.cost)
                     if screen.result is not None and screen.result.success
                     else None),
        },
    }


def run_all(cities: tuple[str, ...] = ("shenzhen", "chongqing", "shanghai")
            ) -> dict[str, Any]:
    out: dict[str, Any] = {
        "stage": "12-B attribution",
        "question": ("how much of the Stage 12-A -> 12-B change is the terrain "
                     "and height correction, and how much is the screen?"),
        "not_method_selection": ("diagnostic attribution only; adoption rests on "
                                 "the proof and the two audits"),
        "cities": {},
    }
    for city in cities:
        print(f"=== {city} ===", flush=True)
        try:
            entry = attribute_city(city)
            out["cities"][city] = entry
            a, b = (entry.get("arm_A_ordinary_finite_battery", {}),
                    entry.get("arm_B_certified_screen", {}))
            print(f"  A ordinary: planned={a.get('planned')} "
                  f"exp={a.get('expansions')} | B screen: "
                  f"planned={b.get('planned')} exp={b.get('expansions')} "
                  f"certified={b.get('certificate_accepted')}", flush=True)
        except Exception as error:
            out["cities"][city] = {"city": city, "failed": True,
                                   "error": f"{type(error).__name__}: {error}"}
            print(f"  FAILED {type(error).__name__}: {error}", flush=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "stage12b_attribution.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return out
