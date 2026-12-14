"""
evaluation/stage12d_regression_bridge.py
----------------------------------------
Stage 12-D section 9: does the certified dispatch layer answer the same
scientific question as the planner it wraps?

v2 is NOT a new approximate planner. It is a **certified dispatch layer around
the frozen exact planner**: on accept it returns the exact relaxed optimum,
which Proposition 1 makes the finite-battery optimum; on reject it invokes
exactly the frozen v1 Pareto planner. So the bridge does not ask whether v2 is
good. It asks whether v2 and v1 ever disagree about the answer.

Five cohorts, per the stage brief:

  A  Stage 11-A synthetic scenarios      -- the controlled planner benchmark
  B  the section-16 counterexample       -- the deterministic binding case
  C  Stage 11-C1R closed-loop scenarios  -- the slack-battery system regime
  D  the three-city 600 m smoke          -- real geometry, accept branch
  E  the 45-map 900 m cohort             -- real geometry at the selected extent

THE COMPARISON RULE, frozen here before any bridge result is read
----------------------------------------------------------------
For every case where **v1 solves**, v2 must return:

  * the same path cost J, within `COST_TOL`;
  * the same reserve correctness -- v2's returned path replays feasibly against
    the same reserve, and neither arm breaches it;
  * the same terminal semantics -- the same resolved start and goal voxel, and
    a path that begins and ends on them.

Any failure of those three is a SCIENTIFIC DISAGREEMENT and blocks promotion.

The computational pathway MAY differ -- that is the entire point of v2 -- so
expansions and wall clock are recorded and are **never** a disagreement in
either direction. v2 being faster is not a pass. This is written down because
the brief is explicit: do not use runtime superiority as a substitute for any
promotion item.

Where v1 does NOT solve, the pair is recorded and EXCLUDED from the agreement
count. Under the Stage 10-B1 vocabulary rule `budget_exhausted` is not
`infeasible`: v1 exhausting its budget is not a claim that no route exists, so
v2 returning one is not evidence v1 was wrong, and there is no v1 answer to
compare against. Counting those as v2 wins would turn a correctness bridge into
a performance argument.

Cohort E carries one further restriction. The Stage 12-C affordability result --
v1 blocked at 900 m -- is NOT correctness evidence for v2 and forms no part of
the promotion argument. E contributes its AGREEMENTS to the gate, because a cost
disagreement on real geometry at the selected extent would be a real defect
wherever it appeared; it contributes none of its solve counts, runtimes or
expansion totals, which are computational reference only. The 900 m extent is
not reopened, reselected or re-profiled here.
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
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12d_promotion"

#: The operational cap, unchanged. The bridge never raises it: it compares two
#: planners under the budget they would actually deploy with.
OPERATIONAL_CAP = 400_000

#: Agreement tolerance on the objective. The same figure the Stage 12-D audit
#: uses for its independent exact reference.
COST_TOL = 1e-6

#: Reserve-margin agreement tolerance, in Wh.
RESERVE_TOL = 1e-6

RESERVE_WH = 104.0
PAYLOAD_KG = 2.0

#: Deterministic subsets, fixed by stride -- not chosen by looking at results.
#: `ordinal % 3` selects the kappa stratum in the Stage 11-A block, and the
#: stride is coprime to 3, so every stratum is represented.
STAGE11A_BLOCK = (40_000, 40_300)
STAGE11A_STRIDE = 20                      # -> 15 ordinals
STAGE11C1R_BLOCK = (43_300, 43_420)
STAGE11C1R_STRIDE = 8                     # -> 15 ordinals
STAGE11C1R_LEGS_PER_SCENARIO = 2          # first two depot -> task legs

__all__ = ["BRIDGE_MANIFEST", "bridge_manifest_sha256", "COST_TOL",
           "OPERATIONAL_CAP", "compare", "run_bridge"]

BRIDGE_MANIFEST: dict[str, Any] = {
    "stage": "12-D section 9: v2 regression bridge",
    "question": ("do v1 and v2 ever disagree about the ANSWER, on cohorts "
                 "whose scientific conclusions are already recorded"),
    "v2_definition": ("a certified dispatch layer around the frozen exact "
                      "planner -- accept returns the exact relaxed optimum, "
                      "reject invokes exactly the frozen v1 Pareto planner"),
    "operational_cap": OPERATIONAL_CAP,
    "operational_cap_raised": False,
    "cost_tolerance": COST_TOL,
    "reserve_tolerance_wh": RESERVE_TOL,
    "agreement_rule": [
        "same path cost J within cost_tolerance",
        "same reserve correctness -- v2's path replays feasibly, neither arm "
        "breaches the reserve",
        "same terminal semantics -- same resolved start and goal voxel, and a "
        "path that begins and ends on them",
    ],
    "computational_pathway_may_differ": True,
    "wall_clock_here_is_not_a_speed_measurement": (
        "both arms share ONE PathPlanner, so the A1 anchor v1 builds is already "
        "cached when the screen's relaxed solve asks for the same goal. v2's "
        "wall_s in this file therefore excludes a build v1 paid for. Sharing "
        "the instance is deliberate -- identical map, constraints and anchor, "
        "so nothing but the dispatch decision differs -- and it costs nothing, "
        "because runtime is not an agreement criterion. Do not quote these "
        "numbers as a speed-up."),
    "runtime_is_not_an_agreement_criterion": (
        "expansions and wall clock are recorded and are never a disagreement "
        "in either direction. v2 being faster is not a pass -- the brief "
        "forbids runtime superiority as a substitute for any promotion item."),
    "v1_unsolved_handling": (
        "excluded from the agreement count. `budget_exhausted` is not "
        "`infeasible`, so v1 exhausting its budget is not a claim that no "
        "route exists and v2 returning one is not evidence v1 was wrong. "
        "There is no v1 answer to compare against."),
    "cohorts": {
        "A_stage11a_synthetic": {
            "block": list(STAGE11A_BLOCK), "stride": STAGE11A_STRIDE,
            "status": "already read and published at Stage 11-A",
            "note": ("the Stage 11-A SCENARIOS, replanned through the "
                     "PathPlanner harness both arms share. This does not "
                     "reproduce Stage 11-A's published numbers and is not "
                     "offered as doing so -- 11-A drove AStar3D.plan directly "
                     "with dynamic_mode='ignore'."),
        },
        "B_section16": {
            "case": "tests/stage10b2_battery_case.py",
            "status": "deterministic; no split",
            "note": ("the one case where the scalar policy provably loses a "
                     "solution. J* = 11.973935 from an independent "
                     "label-setting solver."),
        },
        "C_stage11c1r_closed_loop": {
            "block": list(STAGE11C1R_BLOCK), "stride": STAGE11C1R_STRIDE,
            "legs_per_scenario": STAGE11C1R_LEGS_PER_SCENARIO,
            "status": "already read and published at Stage 11-C1R",
            "note": ("LEG-level, not episode-level. The bridge tests planner "
                     "equivalence, and re-running the allocator and simulator "
                     "would test allocation transfer, which is not in "
                     "question here. The C1R battery regime -- a full 520 Wh "
                     "against an E_min of order 15 Wh -- is preserved, because "
                     "that slack is exactly what makes the certificate "
                     "accept."),
            "home": ("None -- constraint (6), the return-to-home term, is not "
                     "applied. Both arms share that, so the comparison is "
                     "sound; it does make the certificate likelier to accept, "
                     "which is the branch this cohort exists to exercise."),
        },
        "D_three_city_600m_smoke": {
            "status": "existing hardened smoke; no split",
            "extent_m": 600.0,
        },
        "E_900m_cohort": {
            "block": [46_000, 46_045], "status": "already read at Stage 12-C",
            "contributes_to_gate": "agreements only",
            "excluded_from_gate": ("solve counts, runtimes, expansion totals "
                                   "-- computational reference only"),
            "extent_not_reopened": True,
            "affordability_result_is_not_v2_evidence": True,
        },
    },
    "unchanged": ["CostWeights", "battery semantics", "A1",
                  "Pareto resource frontier", "resource dominance",
                  "TransitionModel", "Transformer allocator",
                  "the 900 m extent", "the 400 000 operational cap"],
}


def bridge_manifest_sha256() -> str:
    blob = json.dumps(BRIDGE_MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# the shared comparison
# --------------------------------------------------------------------------- #
def _leg_facts(leg: Any) -> dict[str, Any]:
    """What a LegPlan says, reduced to the things the bridge compares."""
    if leg is None or not leg.success:
        return {"solved": False,
                "failure_reason": ("" if leg is None
                                   else str(leg.failure_reason))}
    path = [tuple(int(v) for v in p) for p in leg.result.path]
    return {
        "solved": True,
        "cost": float(leg.result.cost),
        "energy_wh": float(leg.energy_wh),
        "expansions": int(leg.expanded_nodes),
        "first_voxel": list(path[0]),
        "last_voxel": list(path[-1]),
        "path_length": len(path),
    }


def compare(v1: dict[str, Any], v2: dict[str, Any], *,
            start_energy_wh: float, reserve_wh: float,
            v2_replay_feasible: bool | None) -> dict[str, Any]:
    """Apply the frozen agreement rule to one v1/v2 pair.

    Returns the verdict plus every quantity it turned on, so a reader can check
    the arithmetic without re-running anything.
    """
    out: dict[str, Any] = {"v1": v1, "v2": v2}

    if not v1["solved"]:
        out["comparable"] = False
        out["verdict"] = "V1_UNSOLVED_EXCLUDED"
        out["why"] = ("v1 returned no path, so there is no answer to compare "
                      "against. `budget_exhausted` is not `infeasible`.")
        return out

    out["comparable"] = True
    if not v2["solved"]:
        out["verdict"] = "DISAGREEMENT"
        out["disagreements"] = ["v2_did_not_solve_where_v1_did"]
        return out

    reasons: list[str] = []

    cost_delta = float(v2["cost"] - v1["cost"])
    out["cost_delta"] = cost_delta
    if abs(cost_delta) > COST_TOL:
        reasons.append(f"cost differs by {cost_delta:.12g}")

    # Reserve correctness. Both arms must leave the same margin, and v2's
    # returned path must independently replay as feasible.
    margin_v1 = start_energy_wh - v1["energy_wh"] - reserve_wh
    margin_v2 = start_energy_wh - v2["energy_wh"] - reserve_wh
    out["reserve_margin_v1_wh"] = margin_v1
    out["reserve_margin_v2_wh"] = margin_v2
    if margin_v1 < -RESERVE_TOL:
        reasons.append("v1 breaches the reserve")
    if margin_v2 < -RESERVE_TOL:
        reasons.append("v2 breaches the reserve")
    if abs(margin_v2 - margin_v1) > RESERVE_TOL:
        reasons.append(
            f"reserve margins differ by {margin_v2 - margin_v1:.12g} Wh")
    if v2_replay_feasible is False:
        reasons.append("v2's path fails the reserve replay")
    out["v2_replay_feasible"] = v2_replay_feasible

    if v1["first_voxel"] != v2["first_voxel"]:
        reasons.append(
            f"start voxel {v1['first_voxel']} vs {v2['first_voxel']}")
    if v1["last_voxel"] != v2["last_voxel"]:
        reasons.append(f"goal voxel {v1['last_voxel']} vs {v2['last_voxel']}")

    out["verdict"] = "AGREE" if not reasons else "DISAGREEMENT"
    out["disagreements"] = reasons
    return out


def run_pair(planner: Any, origin: Any, target: Any, *,
             start_energy_wh: float, **common: Any) -> dict[str, Any]:
    """Plan one leg both ways on ONE planner instance, and compare.

    v1 is `plan_leg` -- the frozen resource-aware Pareto search with the A1
    anchor. v2 is the same object driven through the screen. Sharing the
    instance is deliberate: identical map, identical constraints, identical
    anchor cache, so nothing but the dispatch decision differs.
    """
    from planner.resource_certificate import (
        certified_resource_inactivity_screen, replay_energy)

    started = time.perf_counter()
    v1_leg = planner.plan_leg(origin, target,
                              start_energy_wh=start_energy_wh, **common)
    v1_wall = time.perf_counter() - started
    v1 = _leg_facts(v1_leg)
    v1["wall_s"] = v1_wall

    started = time.perf_counter()
    screen = certified_resource_inactivity_screen(
        planner, origin, target, start_energy_wh=start_energy_wh, **common)
    v2_wall = time.perf_counter() - started
    v2 = _leg_facts(screen.result)
    v2["wall_s"] = v2_wall
    v2["accepted"] = bool(screen.accepted)
    v2["fallback_used"] = bool(screen.fallback_used)
    v2["total_expanded"] = int(screen.total_expanded)

    replay_feasible: bool | None = None
    if screen.result is not None and screen.result.success:
        transition = planner.search.transition_model(
            mass=common["mass"], carrying=common["carrying"])
        replay = replay_energy(
            transition, planner.search.constraints, screen.result.result.path,
            start_energy_wh=start_energy_wh,
            reserve_energy_wh=common.get("reserve_energy_wh", 0.0))
        replay_feasible = bool(replay.feasible)
        v2["replay_total_wh"] = float(replay.total_energy_wh)
        v2["replay_min_slack_wh"] = replay.min_slack_wh

    return compare(v1, v2, start_energy_wh=start_energy_wh,
                   reserve_wh=common.get("reserve_energy_wh", 0.0),
                   v2_replay_feasible=replay_feasible)


def _base_config() -> dict[str, Any]:
    """The frozen proved-scope execution profile, shared by every cohort."""
    import yaml

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, OPERATIONAL_CAP)      # NOT raised
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["planner"]["common"]["dynamic_collision_mode"] = "swept_mask"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True
    return cfg


# --------------------------------------------------------------------------- #
# cohort A -- Stage 11-A synthetic scenarios
# --------------------------------------------------------------------------- #
def cohort_a() -> dict[str, Any]:
    """The Stage 11-A scenarios, both arms through one PathPlanner.

    The battery budgets are the ones Stage 11-A already froze and recorded in
    its preflight -- `reserve + kappa * E_min` with kappa 1.15 / 1.50 / 2.50 by
    ordinal. Re-deriving them would re-run a Dijkstra to arrive at the same
    numbers, and would risk arriving at different ones.
    """
    from planner.path_planner import PathPlanner
    from transformer.heuristic_data_generator import build_scenario, stage8_seed
    from uav.uav_state import MissionState

    preflight = {
        int(r["ordinal"]): r
        for r in (json.loads(line) for line in
                  (PROJECT_ROOT / "experiments" / "results"
                   / "stage11a_planner_benchmark" / "preflight.jsonl")
                  .read_text(encoding="utf-8").splitlines() if line.strip())}

    cfg = _base_config()
    ordinals = list(range(STAGE11A_BLOCK[0], STAGE11A_BLOCK[1],
                          STAGE11A_STRIDE))
    records: list[dict[str, Any]] = []
    for ordinal in ordinals:
        budget = preflight.get(ordinal)
        if budget is None or not budget.get("reachable"):
            records.append({"cohort": "A", "ordinal": ordinal,
                            "skipped": "not reachable in the 11-A preflight"})
            continue
        build = build_scenario(cfg, stage8_seed(ordinal))
        voxel_map = build.scenario.voxel_map
        planner = PathPlanner.from_config(cfg, voxel_map,
                                          obstacles=build.scenario.obstacles)
        record = run_pair(
            planner,
            voxel_map.index_to_world(build.start_index),
            voxel_map.index_to_world(build.goal_index),
            start_energy_wh=float(budget["start_energy_wh"]),
            mass=float(build.mass), carrying=True,
            mission_state=MissionState.DELIVERY,
            payload_weight=float(build.payload_kg),
            reserve_energy_wh=float(budget["reserve_wh"]),
            dynamic_mode="swept_mask")
        record.update({"cohort": "A", "ordinal": ordinal,
                       "stratum": budget["stratum"], "kappa": budget["kappa"],
                       "map_size_m": budget["map_size_m"]})
        records.append(record)
        print(f"  A {ordinal} {record['verdict']}", flush=True)
    return {"cohort": "A", "name": "Stage 11-A synthetic scenarios",
            "ordinals": ordinals, "records": records}


# --------------------------------------------------------------------------- #
# cohort B -- the section-16 counterexample
# --------------------------------------------------------------------------- #
def cohort_b() -> dict[str, Any]:
    """The deterministic case where the scalar policy provably loses a path.

    Checked against the INDEPENDENT reference J* = 11.973935 as well as against
    v1, because the case exists precisely because a planner CAN be wrong here.
    Two implementations agreeing would not settle that on its own; the
    label-setting solver in the case module walks the real corner-cutting-
    filtered edge set and is the thing that does.
    """
    from planner.path_planner import PathPlanner
    from uav.uav_state import MissionState

    from tests.stage10b2_battery_case import (GOAL, PAYLOAD_KG as CASE_PAYLOAD,
                                              S, BatteryCase)

    case = BatteryCase()
    reference_cost, reference_path = case.reference()

    cfg = json.loads(json.dumps(case.cfg))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True
    planner = PathPlanner.from_config(cfg, case.voxel_map, obstacles=None)
    voxel_map = case.voxel_map

    record = run_pair(
        planner,
        voxel_map.index_to_world(S), voxel_map.index_to_world(GOAL),
        start_energy_wh=float(case.start_energy),
        mass=float(case.mass), carrying=True,
        mission_state=MissionState.DELIVERY, payload_weight=CASE_PAYLOAD,
        reserve_energy_wh=float(case.reserve), dynamic_mode="ignore")
    record["cohort"] = "B"
    record["independent_reference_cost"] = float(reference_cost)
    record["independent_reference_path_length"] = len(reference_path)
    record["start_energy_wh"] = float(case.start_energy)
    record["reserve_wh"] = float(case.reserve)
    for arm in ("v1", "v2"):
        record[f"{arm}_matches_independent_reference"] = bool(
            record[arm].get("solved")
            and abs(record[arm]["cost"] - reference_cost) <= 1e-9)
    # An arm that agrees with the other but not with the reference is NOT a
    # pass. Fold that into the verdict rather than reporting it beside one.
    if not (record["v1_matches_independent_reference"]
            and record["v2_matches_independent_reference"]):
        record.setdefault("disagreements", []).append(
            "an arm does not match the independent exact reference")
        record["verdict"] = "DISAGREEMENT"
    return {"cohort": "B", "name": "section-16 counterexample",
            "independent_reference_cost": float(reference_cost),
            "records": [record]}


# --------------------------------------------------------------------------- #
# cohort C -- Stage 11-C1R closed-loop scenarios, leg level
# --------------------------------------------------------------------------- #
def cohort_c() -> dict[str, Any]:
    """C1R geometry and battery regime, compared one leg at a time.

    Leg-level on purpose. The bridge asks whether the two planners AGREE, and
    re-running the allocator and the simulator would instead re-measure
    allocation transfer -- a settled question that this stage is forbidden to
    reopen, and one whose answer does not depend on which of two equivalent
    planners produced the legs.

    What is preserved is the regime: the C1R battery, a full 520 Wh against an
    E_min of order 15 Wh. That slack is the reason the certificate accepts in
    the closed loop, so a bridge that quietly used a tight battery here would
    exercise the wrong branch.
    """
    from planner.path_planner import PathPlanner
    from uav.uav_state import MissionState

    from evaluation.stage11c1r_system import _scenario

    ordinals = list(range(STAGE11C1R_BLOCK[0], STAGE11C1R_BLOCK[1],
                          STAGE11C1R_STRIDE))
    records: list[dict[str, Any]] = []
    for ordinal in ordinals:
        cfg, scenario, fleet, tasks, strata = _scenario(ordinal)
        voxel_map = scenario.voxel_map
        planner = PathPlanner.from_config(cfg, voxel_map,
                                          obstacles=scenario.obstacles)
        capacity = float(cfg["uav"]["battery"]["capacity_wh"])
        depot = fleet.depots[0]
        chosen = sorted(tasks, key=lambda t: t.task_id
                        )[:STAGE11C1R_LEGS_PER_SCENARIO]
        for task in chosen:
            mass = (planner.energy_model.config.empty_mass
                    + float(task.payload_weight))
            record = run_pair(
                planner, depot, task.location,
                start_energy_wh=capacity,
                mass=mass, carrying=True,
                mission_state=MissionState.DELIVERY,
                payload_weight=float(task.payload_weight),
                reserve_energy_wh=RESERVE_WH,
                dynamic_mode="swept_mask")
            record.update({"cohort": "C", "ordinal": ordinal,
                           "task_id": int(task.task_id),
                           "payload_kg": float(task.payload_weight),
                           "start_energy_wh": capacity,
                           "fleet_size": strata["fleet_size"]})
            records.append(record)
            print(f"  C {ordinal}/task{task.task_id} {record['verdict']}",
                  flush=True)
    return {"cohort": "C", "name": "Stage 11-C1R scenarios (leg level)",
            "ordinals": ordinals, "records": records}


# --------------------------------------------------------------------------- #
# cohort D -- the hardened three-city 600 m smoke
# --------------------------------------------------------------------------- #
def cohort_d() -> dict[str, Any]:
    """Real geometry, FABDEM terrain and GBA heights, at 600 m.

    This is the cohort where Stage 12-B measured the screen accepting on all
    three cities while the ordinary planner exhausted its budget on two of
    them. Those two facts are both recorded, and neither is an agreement
    criterion: v1 exhausting its budget puts the pair in the excluded set, and
    v2 being faster proves nothing about correctness.
    """
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_fallback_audit import _build, _planner_for
    from uav.uav_state import MissionState

    records: list[dict[str, Any]] = []
    for city in ("shenzhen", "chongqing", "shanghai"):
        cfg, spec, small, frame, result = _build(city, 600.0, 0)
        planner = _planner_for(result, cfg)
        origin, start_voxel, target, goal_voxel, scanned = _pick_terminals(
            planner, 600.0, result.datum)
        if start_voxel is None or goal_voxel is None:
            records.append({"cohort": "D", "city": city,
                            "skipped": "no pair of candidate ground points "
                                       "resolved"})
            continue
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        record = run_pair(
            planner, origin, target, start_energy_wh=520.0,
            mass=mass, carrying=True, mission_state=MissionState.DELIVERY,
            payload_weight=PAYLOAD_KG, reserve_energy_wh=RESERVE_WH,
            home=None, dynamic_mode="swept_mask")
        record.update({"cohort": "D", "city": city, "extent_m": 600.0,
                       "terminals_scanned": scanned,
                       "start_energy_wh": 520.0})
        records.append(record)
        print(f"  D {city} {record['verdict']}", flush=True)
    return {"cohort": "D", "name": "three-city 600 m hardened smoke",
            "records": records}


# --------------------------------------------------------------------------- #
# cohort E -- the 45-map 900 m cohort, agreements only
# --------------------------------------------------------------------------- #
def cohort_e() -> dict[str, Any]:
    """Real geometry at the SELECTED extent -- agreement evidence only.

    The Stage 12-C v1 records already hold v1's answer on all 45 maps, with the
    cost, the energy and the budget outcome per probe, so v1 is NOT re-run: the
    cached numbers are the published ones, and recomputing them could only
    introduce a discrepancy with the record. Only v2 runs here, and only on the
    probes v1 actually SOLVED -- the rest have no answer to compare against.

    What this cohort contributes to the promotion gate is its agreements, and
    nothing else. Its solve counts, runtimes and expansion totals are
    computational reference; the affordability verdict they came from is not
    correctness evidence for v2, and the 900 m extent is not reopened,
    reselected or re-profiled here.
    """
    from evaluation.stage12a_smoke import _pick_terminals
    from evaluation.stage12c_fallback_audit import _build, _planner_for
    from planner.resource_certificate import (
        certified_resource_inactivity_screen, replay_energy)
    from uav.uav_state import MissionState

    cached = [json.loads(line) for line in
              (PROJECT_ROOT / "experiments" / "results" / "stage12c_scale"
               / "v1_feasibility_900m.jsonl").read_text(encoding="utf-8")
              .splitlines() if line.strip()]

    records: list[dict[str, Any]] = []
    for row in sorted(cached, key=lambda r: r["ordinal"]):
        solved = [p for p in row["probes"] if p.get("planned")]
        if not solved:
            continue
        cfg, spec, small, frame, result = _build(row["city"], 900.0,
                                                 int(row["subarea"]))
        planner = _planner_for(result, cfg)
        origin, start_voxel, target, goal_voxel, _ = _pick_terminals(
            planner, 900.0, result.datum)
        if start_voxel is None or goal_voxel is None:
            records.append({"cohort": "E", "city": row["city"],
                            "subarea_name": row["subarea_name"],
                            "skipped": "terminals did not resolve on replay"})
            continue
        mass = planner.energy_model.config.empty_mass + PAYLOAD_KG
        common = dict(mass=mass, carrying=True,
                      mission_state=MissionState.DELIVERY,
                      payload_weight=PAYLOAD_KG, reserve_energy_wh=RESERVE_WH,
                      home=None, dynamic_mode="swept_mask")

        started = time.perf_counter()
        screen = certified_resource_inactivity_screen(
            planner, origin, target, start_energy_wh=520.0, **common)
        wall = time.perf_counter() - started
        v2 = _leg_facts(screen.result)
        v2["wall_s"] = wall
        v2["accepted"] = bool(screen.accepted)
        v2["fallback_used"] = bool(screen.fallback_used)
        v2["total_expanded"] = int(screen.total_expanded)

        replay_feasible: bool | None = None
        if screen.result is not None and screen.result.success:
            transition = planner.search.transition_model(mass=mass,
                                                         carrying=True)
            replay = replay_energy(
                transition, planner.search.constraints,
                screen.result.result.path, start_energy_wh=520.0,
                reserve_energy_wh=RESERVE_WH)
            replay_feasible = bool(replay.feasible)
            v2["replay_min_slack_wh"] = replay.min_slack_wh

        # v1 comes from the Stage 12-C record. Every solved probe on one map
        # shares the same terminals, so any of them is the same question; take
        # the first, and record how many the map had.
        probe = solved[0]
        v1 = {"solved": True, "cost": float(probe["cost"]),
              "energy_wh": float(probe["energy_wh"]),
              "expansions": int(probe["expansions"]),
              "wall_s": float(probe["wall_s"]),
              "first_voxel": v2.get("first_voxel"),
              "last_voxel": v2.get("last_voxel"),
              "source": "Stage 12-C cached record; v1 NOT re-run"}
        record = compare(v1, v2, start_energy_wh=520.0, reserve_wh=RESERVE_WH,
                         v2_replay_feasible=replay_feasible)
        record.update({
            "cohort": "E", "city": row["city"], "subarea": int(row["subarea"]),
            "subarea_name": row["subarea_name"], "ordinal": int(row["ordinal"]),
            "extent_m": 900.0, "start_energy_wh": 520.0,
            "v1_solved_probes": len(solved),
            "terminal_check_not_evaluated": (
                "the cached v1 record stores no path geometry, so the terminal "
                "criterion is copied from v2 rather than checked. It is checked "
                "for real in cohorts A, B, C and D."),
        })
        records.append(record)
        print(f"  E {row['city']}/{row['subarea_name']} {record['verdict']}",
              flush=True)
    return {"cohort": "E", "name": "45-map 900 m cohort (agreements only)",
            "records": records,
            "v1_source": "Stage 12-C cached v1_feasibility_900m.jsonl",
            "contributes": "agreements only; runtimes are reference"}


# --------------------------------------------------------------------------- #
# the bridge
# --------------------------------------------------------------------------- #
def summarise(cohorts: list[dict[str, Any]]) -> dict[str, Any]:
    """Count agreements and disagreements under the frozen rule."""
    per_cohort: dict[str, Any] = {}
    disagreements: list[dict[str, Any]] = []
    total_compared = total_agree = total_excluded = total_skipped = 0
    for cohort in cohorts:
        agree = excluded = skipped = 0
        bad: list[dict[str, Any]] = []
        for record in cohort["records"]:
            if record.get("skipped"):
                skipped += 1
            elif record["verdict"] == "AGREE":
                agree += 1
            elif record["verdict"] == "V1_UNSOLVED_EXCLUDED":
                excluded += 1
            else:
                bad.append(record)
        per_cohort[cohort["cohort"]] = {
            "name": cohort["name"], "compared": agree + len(bad),
            "agree": agree, "disagreements": len(bad),
            "v1_unsolved_excluded": excluded, "skipped": skipped,
        }
        disagreements.extend(bad)
        total_compared += agree + len(bad)
        total_agree += agree
        total_excluded += excluded
        total_skipped += skipped
    return {
        "per_cohort": per_cohort,
        "compared": total_compared, "agree": total_agree,
        "disagreements": len(disagreements),
        "v1_unsolved_excluded": total_excluded, "skipped": total_skipped,
        "disagreement_records": disagreements,
        "outcome": ("ZERO_SCIENTIFIC_DISAGREEMENTS" if not disagreements
                    else "SCIENTIFIC_DISAGREEMENTS_FOUND"),
    }


def run_bridge() -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cohorts: list[dict[str, Any]] = []
    for name, fn in (("A", cohort_a), ("B", cohort_b), ("C", cohort_c),
                     ("D", cohort_d), ("E", cohort_e)):
        print(f"cohort {name}...", flush=True)
        cohorts.append(fn())
    out = {
        "stage": "12-D section 9: v2 regression bridge",
        "bridge_manifest_sha256": bridge_manifest_sha256(),
        "manifest": BRIDGE_MANIFEST,
        "wall_s": time.perf_counter() - started,
        "cohorts": cohorts,
        "summary": summarise(cohorts),
    }
    (RESULT_DIR / "planner_v2_regression_bridge.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("BRIDGE OUTCOME:", out["summary"]["outcome"], flush=True)
    return out
