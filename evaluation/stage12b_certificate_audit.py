"""
evaluation/stage12b_certificate_audit.py
----------------------------------------
Stage 12-B: independent equality audit of the resource-inactivity screen.

For each scenario the screen's answer is compared against
`resource_exact_reference` -- a separate resource-aware label-setting solver that
shares no code path with the search. Three things must hold on every record:

* **0 incorrect acceptances** -- a certificate is only issued for a path that the
  reference also finds feasible and optimal;
* **0 below-reference costs** -- nothing may come back cheaper than the exact
  optimum, which would mean a constraint was dropped;
* **0 final-cost disagreements** beyond tolerance, accepted or fallen back.

It also checks assumption A3 directly: the relaxed solve must be exact. That is
the assumption that would otherwise turn a certificate into a quiet
approximation.

**Profiling only.** Registered as `stage12b_certificate_audit` [44000, 44040)
before first read, and NOT a method-selection cohort: nothing here chooses a
planner, a parameter or an operating point.

DEGENERATE BY CONSTRUCTION FOR REJECTION COVERAGE
-------------------------------------------------
This cohort cannot exercise the rejection branch, and its acceptance rate is
therefore **not an empirical finding**. With `home=None` only constraint (4)
applies, and the battery is set to `start = reserve + kappa * E_min` where
`E_min` is the relaxed optimum's own energy, so the relaxed path ends holding

    reserve + (kappa - 1) * E_min  >=  reserve   for every kappa >= 1

and the frozen grid is `(1.05, 1.25, 3.00)`. Acceptance is a THEOREM about the
grid, not a measurement of how often the battery is inactive.

What the cohort DOES evidence, on every record:

* implementation consistency between the screen and an independent exact solver;
* **no false rejection** -- nothing feasible was sent to the fallback;
* **no below-reference cost** -- no constraint was silently dropped;
* **equality when accepted** -- a certificate really does return `J*_finite`;
* assumption A3 -- the relaxed solve is exact.

The rejection and fallback branch is evidenced separately, on its own
preregistered disjoint split, by `evaluation/stage12b_rejection_audit.py`.

One deliberate detail: the reference enforces the plain reserve (4) and has no
`home` argument, so it does not model the return-reserve constraint (6). The
audit therefore runs the screen with `home=None`, so both sides enforce exactly
the same predicate. Comparing a two-constraint screen against a one-constraint
reference would manufacture disagreements that mean nothing.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12b_certificate_audit"
BLOCK = (44_000, 44_040)
WORKERS = 8

#: Costs are Wh-equivalent sums of tabulated values; the two solvers add them in
#: different orders, so exact equality is not expected, but anything above
#: float noise is a real disagreement.
COST_TOL = 1e-6

#: Battery levels per scenario. `kappa` multiplies the relaxed optimum's energy:
#: `start = reserve + kappa * e_min`. Frozen before the split was read.
KAPPA_GRID = (1.05, 1.25, 3.00)

__all__ = ["run_audit", "summarise", "AuditFailure", "COVERAGE_CLASS"]

#: What this cohort can and cannot evidence. Stated as a constant so it
#: travels with the summary and cannot be quietly dropped in a write-up.
COVERAGE_CLASS = "DEGENERATE_BY_CONSTRUCTION_FOR_REJECTION_COVERAGE"


class AuditFailure(RuntimeError):
    """A correctness failure. Halts the audit; never downgraded."""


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
        out[f"{record['ordinal']}|{record['kappa']}"] = record
    return out


def _scenario(ordinal: int):
    """A small synthetic city. Deliberately modest: the reference is exponential."""
    import numpy as np
    import yaml

    from environment import CityGenerator
    from transformer.heuristic_data_generator import stage8_seed

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    set_expansion_cap(cfg, 400_000)
    cfg["planner"]["common"]["timeout_s"] = 100_000.0
    cfg["planner"]["common"]["dynamic_collision_mode"] = "ignore"
    cfg.setdefault("execution", {})["resource_dominance"] = True
    cfg["execution"]["use_a1_anchor"] = True
    index = int(ordinal) - BLOCK[0]
    cfg["environment"]["map"]["size_x"] = 300.0
    cfg["environment"]["map"]["size_y"] = 300.0
    cfg["environment"]["buildings"]["fill_ratio"] = (0.25, 0.40)[index % 2]
    scenario = CityGenerator.from_config(cfg).generate(seed=stage8_seed(ordinal))
    return cfg, scenario


def _terminals(planner, voxel_map):
    """Two flyable, well-separated voxels, chosen by the planner's own rule."""
    import numpy as np

    from environment.real_city import resolve_terminal

    extent = float(voxel_map.shape[0]) * voxel_map.voxel_size
    origin_z = float(voxel_map.spec.origin[2])
    picks = []
    for fx, fy in ((0.15, 0.15), (0.85, 0.85), (0.15, 0.85), (0.85, 0.15)):
        point = np.array([extent * fx, extent * fy, origin_z], dtype=np.float64)
        voxel = resolve_terminal(planner.search, point, dynamic_mode="ignore")
        if voxel is not None:
            picks.append((point, voxel))
    if len(picks) < 2:
        return None, None
    return picks[0][0], picks[1][0]


def _audit_one(payload: tuple[int, float]) -> dict[str, Any]:
    """One scenario at one battery level: screen vs independent exact reference."""
    import numpy as np

    from evaluation.resource_exact_reference import resource_exact_reference
    from planner.path_planner import PathPlanner
    from planner.resource_certificate import (certified_resource_inactivity_screen,
                                              certify_relaxed_path)
    from uav.uav_state import MissionState

    ordinal, kappa = payload
    cfg, scenario = _scenario(ordinal)
    voxel_map = scenario.voxel_map
    planner = PathPlanner.from_config(cfg, voxel_map)
    mass = planner.energy_model.config.empty_mass + 2.0
    reserve = 104.0

    origin, target = _terminals(planner, voxel_map)
    if origin is None:
        return {"ordinal": int(ordinal), "kappa": float(kappa),
                "skipped": True,
                "reason": "fewer than two resolvable terminals"}

    # E_min: the relaxed optimum's energy, which lower-bounds any feasible
    # path's energy. kappa scales it into a battery level.
    relaxed = planner.plan_leg(
        origin, target, mass=mass, carrying=True,
        mission_state=MissionState.DELIVERY, payload_weight=2.0,
        start_energy_wh=None, reserve_energy_wh=reserve, dynamic_mode="ignore")
    if not relaxed.success:
        return {"ordinal": int(ordinal), "kappa": float(kappa),
                "skipped": True, "reason": "no path even without a battery"}
    probe = certify_relaxed_path(planner.search, relaxed.result, mass=mass,
                                 carrying=True, start_energy_wh=1e12,
                                 reserve_energy_wh=0.0)
    e_min = float(probe.total_energy_wh)
    start_energy = reserve + kappa * e_min

    started = time.perf_counter()
    screen = certified_resource_inactivity_screen(
        planner, origin, target, mass=mass, carrying=True,
        mission_state=MissionState.DELIVERY, payload_weight=2.0,
        start_energy_wh=start_energy, reserve_energy_wh=reserve,
        home=None, dynamic_mode="ignore")
    screen_s = time.perf_counter() - started

    start_index = planner.search._resolve(origin, snap=True, t=0.0)
    goal_index = planner.search._resolve(target, snap=True, t=0.0)
    reference = resource_exact_reference(
        planner.search, tuple(int(v) for v in start_index),
        tuple(int(v) for v in goal_index), mass=mass,
        start_energy_wh=start_energy, reserve_energy_wh=reserve,
        dynamic_mode="ignore")

    # A3: is the relaxed solve itself exact? Compare it against the reference
    # run with an unbounded battery, which is the same solver with the resource
    # dimension degenerate.
    relaxed_reference = resource_exact_reference(
        planner.search, tuple(int(v) for v in start_index),
        tuple(int(v) for v in goal_index), mass=mass,
        start_energy_wh=None, reserve_energy_wh=reserve, dynamic_mode="ignore")

    screen_cost = (float(screen.result.result.cost)
                   if screen.result is not None and screen.result.success
                   else float("inf"))
    return {
        "ordinal": int(ordinal), "kappa": float(kappa), "skipped": False,
        "e_min_wh": e_min, "start_energy_wh": start_energy,
        "accepted": bool(screen.accepted),
        "fallback_used": bool(screen.fallback_used),
        "screen_success": bool(screen.result is not None
                               and screen.result.success),
        "screen_cost": screen_cost,
        "screen_expanded": int(screen.total_expanded),
        "screen_runtime_s": screen_s,
        "relaxed_cost": screen.relaxed_cost,
        "relaxed_expanded": int(screen.relaxed_expanded),
        "fallback_expanded": int(screen.fallback_expanded),
        "reference_success": bool(reference.success),
        "reference_cost": (float(reference.cost) if reference.success
                           else float("inf")),
        "reference_settled": int(reference.settled_labels),
        "reference_runtime_s": float(reference.runtime_s),
        "relaxed_reference_cost": (float(relaxed_reference.cost)
                                   if relaxed_reference.success
                                   else float("inf")),
        "min_slack_wh": (None if screen.replay is None
                         else screen.replay.min_slack_wh),
    }


def _check(record: dict[str, Any]) -> list[str]:
    """The three required properties, plus A3. Returns the violations found."""
    import math

    if record.get("skipped"):
        return []
    problems: list[str] = []
    screen, reference = record["screen_cost"], record["reference_cost"]

    if record["screen_success"] != record["reference_success"]:
        problems.append(
            f"solvability disagrees: screen {record['screen_success']} vs "
            f"reference {record['reference_success']}")
    if math.isfinite(screen) and math.isfinite(reference):
        if screen < reference - COST_TOL:
            problems.append(
                f"BELOW REFERENCE: screen {screen!r} < exact {reference!r}; a "
                "constraint was dropped")
        if abs(screen - reference) > COST_TOL:
            problems.append(
                f"final cost disagreement {abs(screen - reference):.3e} > "
                f"{COST_TOL}")
    if record["accepted"]:
        if not record["screen_success"]:
            problems.append("accepted a certificate for a failed plan")
        if math.isfinite(reference) and math.isfinite(screen) and \
                abs(screen - reference) > COST_TOL:
            problems.append("INCORRECT ACCEPTANCE: certified a non-optimal path")

    # A3: the relaxed solve must be exact, or an accepted certificate is only
    # approximately optimal while claiming exactness.
    relaxed, relaxed_reference = record["relaxed_cost"], record["relaxed_reference_cost"]
    if relaxed is not None and math.isfinite(relaxed) and \
            math.isfinite(relaxed_reference):
        if abs(relaxed - relaxed_reference) > COST_TOL:
            problems.append(
                f"A3 VIOLATED: the relaxed solve is not exact "
                f"({relaxed!r} vs {relaxed_reference!r})")
    return problems


def run_audit() -> list[dict[str, Any]]:
    path = RESULT_DIR / "audit.jsonl"
    done = _load(path)
    todo = [(o, k) for o in range(*BLOCK) for k in KAPPA_GRID
            if f"{o}|{float(k)}" not in done]
    print(f"audit: {len(done)} complete, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(_audit_one, item): item for item in todo}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                problems = _check(record)
                if problems:
                    raise AuditFailure(
                        f"ordinal {record['ordinal']} kappa {record['kappa']}: "
                        + "; ".join(problems))
                _append(path, record)
                if index % 20 == 0 or index == len(todo):
                    print(f"  {index}/{len(todo)}", flush=True)
    return list(_load(path).values())


def summarise(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    import numpy as np

    records = records if records is not None else list(
        _load(RESULT_DIR / "audit.jsonl").values())
    scored = [r for r in records if not r.get("skipped")]
    violations = [p for r in scored for p in _check(r)]
    accepted = [r for r in scored if r["accepted"]]
    fell_back = [r for r in scored if r["fallback_used"]]

    per_kappa = {}
    for kappa in sorted({r["kappa"] for r in scored}):
        subset = [r for r in scored if r["kappa"] == kappa]
        taken = [r for r in subset if r["accepted"]]
        per_kappa[str(kappa)] = {
            "n": len(subset),
            "acceptance_rate": len(taken) / len(subset) if subset else 0.0,
            "median_screen_expanded": float(np.median(
                [r["screen_expanded"] for r in subset])) if subset else 0.0,
            "median_reference_settled": float(np.median(
                [r["reference_settled"] for r in subset])) if subset else 0.0,
        }

    return {
        "stage": "12-B certificate audit",
        "split": list(BLOCK),
        "kappa_grid": list(KAPPA_GRID),
        "n_records": len(records),
        "n_scored": len(scored),
        "n_skipped": len(records) - len(scored),
        "incorrect_acceptances": sum(
            1 for r in accepted for p in _check(r) if "INCORRECT" in p),
        "below_reference": sum(
            1 for r in scored for p in _check(r) if "BELOW REFERENCE" in p),
        "cost_disagreements": sum(
            1 for r in scored for p in _check(r) if "disagreement" in p),
        "a3_violations": sum(
            1 for r in scored for p in _check(r) if "A3 VIOLATED" in p),
        "total_violations": len(violations),
        "accepted": len(accepted),
        "fell_back": len(fell_back),
        "acceptance_rate": len(accepted) / len(scored) if scored else 0.0,
        "per_kappa": per_kappa,
        "coverage_class": COVERAGE_CLASS,
        "acceptance_rate_is_not_a_finding": (
            "with home=None and start = reserve + kappa*E_min, every kappa >= 1 "
            "is feasible BY CONSTRUCTION, so this cohort cannot reject. Its "
            "acceptance rate is a property of the grid, not a measurement."),
        "rejection_branch_exercised_here": len(fell_back) > 0,
        "rejection_evidence_lives_in": "evaluation/stage12b_rejection_audit.py",
        "verdict": ("SCREEN MATCHES THE EXACT REFERENCE" if not violations
                    else "VIOLATIONS FOUND"),
        "not_for_selection": ("profiling cohort; it verifies correctness and "
                              "must not be used to choose a planner"),
    }
