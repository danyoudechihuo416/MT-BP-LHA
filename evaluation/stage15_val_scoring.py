"""
evaluation/stage15_val_scoring.py
---------------------------------
Stage 15: `val_total_cost` on the real-city Guangzhou validation split.

**There is still exactly one scoring path.** This module supplies a
`ScenarioBank`-shaped object -- `.get(ordinal) -> (uavs, tasks, solver)` -- so
that `evaluation.stage73_diagnostics.score_plan` can be called verbatim, with
its own `validate_plan` and its own queue construction. No objective, weight or
term is recomputed here; the J that comes back is `ExpertSolver.evaluate`'s, the
same function that produced the training labels.

**Why a bundle rather than a live rebuild.** Scoring 200 real-city scenarios per
validation epoch would mean rebuilding 200 city maps and 4 400 `E_rev` tables
every time -- hours per epoch. Instead each scenario's teacher energies are
computed ONCE, with the frozen teacher, and served from a lookup afterwards.
That is a cache in front of the existing path, not a second path: the battery
formula, the deadline test, the objective weights and the local-search-free
`evaluate()` walk are all untouched.

**A cache miss RAISES.** If `evaluate()` ever asks for an energy the bundle does
not hold, that means the key enumeration below is incomplete, and returning a
straight-line number instead would silently score a different plan -- the exact
failure `score_plan` was rewritten to make impossible.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import json
import math
import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = PROJECT_ROOT / "data" / "stage15" / "validation_bundles"

__all__ = ["LookupEnergyModel", "RealCityScenarioBank", "build_bundle",
           "precompute"]


def _key(p_from: Sequence[float], p_to: Sequence[float],
         mass: float) -> tuple:
    return (tuple(np.asarray(p_from, dtype=np.float64).reshape(3).tolist()),
            tuple(np.asarray(p_to, dtype=np.float64).reshape(3).tolist()),
            round(float(mass), 9))


class LookupEnergyModel:
    """`EnergyModel` whose `edge_energy` serves precomputed teacher energies.

    Everything else delegates, so hover energy, the power model and every other
    caller see the unmodified model. Duration and distance still come from the
    real straight-line call, exactly as the frozen teacher protocol specifies --
    only the ENERGY is the `E_rev` full-leg value.
    """

    def __init__(self, base: Any, table: dict[tuple, float]) -> None:
        self._base = base
        self._table = table
        self.hits = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def edge_energy(self, p_from: Sequence[float], p_to: Sequence[float],
                    mass: float, wind: Any = None) -> Any:
        import dataclasses

        straight = self._base.edge_energy(p_from, p_to, mass, wind)
        key = _key(p_from, p_to, mass)
        if key not in self._table:
            raise KeyError(
                "the validation bundle has no teacher energy for "
                f"{key!r}. Falling back to the straight-line value would score "
                "a plan the teacher never priced; the key enumeration in "
                "build_bundle() is what needs fixing.")
        self.hits += 1
        value = self._table[key]
        return dataclasses.replace(
            straight, energy_wh=(math.inf if value is None else float(value)))


# --------------------------------------------------------------------------- #
def build_bundle(ordinal: int, city: str, subarea: int,
                 cached: Any) -> dict[str, Any]:
    """Everything `score_plan` needs for one scenario, with no map attached.

    The enumerated keys are exactly the two `edge_energy` calls
    `check_task_feasibility` makes -- outbound from the UAV's origin to the
    task at delivery mass, and the return from the task to home at return mass
    -- taken over every origin the expert can pass (`uav.position` for the
    rule-based initialiser, `uav.home_base` for the queue walk).
    """
    from evaluation.stage14_real_city_allocator import _scenario
    from evaluation.stage15_proxy_audit import _context
    from evaluation.stage15_teacher import ReverseEnergyCache, teacher_leg_energy

    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)
    planner, _ctx = _context(run, result, fleet, tasks)
    uavs = [fleet.uavs[u] for u in fleet.ids]
    ordered = sorted(tasks, key=lambda t: int(t.task_id))
    cache = ReverseEnergyCache(planner)
    empty_mass = float(uavs[0].empty_mass)

    table: dict[tuple, float | None] = {}

    def add(p_from, p_to, mass, carrying):
        key = _key(p_from, p_to, mass)
        if key in table:
            return
        record = teacher_leg_energy(cache, p_from, p_to, mass=float(mass),
                                    carrying=carrying, home=None,
                                    empty_mass=empty_mass)
        table[key] = (float(record["energy_wh"])
                      if record["status"] == "reachable" else None)

    for uav in uavs:
        for task in ordered:
            mass = empty_mass + float(task.payload_weight)
            for origin in (uav.position, uav.home_base):
                add(origin, task.location, mass, True)
            add(task.location, uav.home_base, float(uav.return_mass), False)

    return {
        "ordinal": int(ordinal), "city": city, "subarea": int(subarea),
        "uavs": {int(u.uav_id): u for u in uavs},
        "tasks": {int(t.task_id): t for t in ordered},
        "run": run,
        "table": table,
        "unreachable_keys": sum(1 for v in table.values() if v is None),
        "tables_built": int(cache.builds),
    }


class RealCityScenarioBank:
    """`ScenarioBank`-shaped, so `score_plan` works on it unchanged."""

    def __init__(self, bundle_dir: Path | str = BUNDLE_DIR) -> None:
        self.dir = Path(bundle_dir)
        self._cache: dict[int, tuple[Any, Any, Any]] = {}

    def available(self) -> list[int]:
        return sorted(int(p.stem) for p in self.dir.glob("*.pkl"))

    def get(self, seed: int) -> tuple[Any, Any, Any]:
        key = int(seed)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        from task_planning.expert_solver import ExpertConfig, ExpertSolver
        from uav.energy_model import EnergyModel

        path = self.dir / f"{key}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"no validation bundle for ordinal {key}; run "
                "evaluation.stage15_val_scoring.precompute() first")
        payload = pickle.loads(path.read_bytes())
        run = payload["run"]
        energy = LookupEnergyModel(EnergyModel.from_config(run),
                                   payload["table"])
        # `wind=None`: the lookup ignores wind by construction, and the frozen
        # teacher energies already carry the real wind through `E_rev`.
        solver = ExpertSolver(run, energy, ExpertConfig.from_config(run),
                              wind=None)
        built = (payload["uavs"], payload["tasks"], solver)
        self._cache[key] = built
        return built


# --------------------------------------------------------------------------- #
def _job(args) -> dict[str, Any]:
    from evaluation.stage14_real_city_allocator import _build_city

    ordinal, city, subarea = args
    try:
        cached = _build_city(city, subarea)
        bundle = build_bundle(ordinal, city, subarea, cached)
    except Exception as error:
        return {"ordinal": ordinal, "error": f"{type(error).__name__}: {error}"}
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    (BUNDLE_DIR / f"{ordinal}.pkl").write_bytes(pickle.dumps(bundle))
    return {"ordinal": ordinal, "keys": len(bundle["table"]),
            "unreachable_keys": bundle["unreachable_keys"],
            "tables_built": bundle["tables_built"]}


def precompute(workers: int = 12) -> dict[str, Any]:
    """One bundle per Guangzhou validation scenario, from its own metadata."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from evaluation.stage15_dataset import RESULT_DIR as DATASET_RESULTS

    meta = [json.loads(line) for line in
            (DATASET_RESULTS / "validation_scenarios.jsonl")
            .read_text(encoding="utf-8").splitlines() if line.strip()]
    work = [(m["ordinal"], m["city"], m["subarea"]) for m in meta]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_job, item): item[0] for item in work}
        for n, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if n % 25 == 0 or n == len(work):
                print(f"  bundles {n}/{len(work)}", flush=True)
    errors = [r for r in rows if "error" in r]
    return {"bundles": len(rows) - len(errors), "errors": errors,
            "unreachable_keys": sum(r.get("unreachable_keys", 0) for r in rows),
            "keys_total": sum(r.get("keys", 0) for r in rows)}
