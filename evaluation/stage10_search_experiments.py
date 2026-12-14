"""
evaluation/stage10_search_experiments.py
----------------------------------------
Stage 10-A: search operating-point selection on the corrected static-v2 heuristic.

Stage      : 10-A
Status     : IMPLEMENTED.

Every method runs on the same scenario, through the same `TransitionModel`, the
same `ConstraintChecker` and the same `CostWeights`, with
`state_key_mode='voxel_heading'`. Only `h` differs.

The exact optimum is computed **once** for all 200 scenarios and shared by every
method. Corrected A* with an admissible heuristic and `epsilon=1` IS that
optimum -- Stage 8.5 verified it against an independent reverse Dijkstra on
100/100 scenarios -- so its gap is 0 by construction, and that is stated rather
than presented as a result.

Execution model (rewritten after a crash)
-----------------------------------------
The first attempt ran 24 workers over the whole method grid and died with
`OpenBLAS ... Memory allocation still failed` -> `BrokenProcessPool`, losing
everything because results were only written after `pool.map` returned. Three
changes, none of which touch what is measured:

  * **10 workers**, fixed. The systems profiling ran 10 without trouble; 24 was
    the only difference.
  * **BLAS threads pinned to 1 before numpy is imported.** `os.environ.setdefault`
    in the worker was useless -- numpy was already loaded by then, so OpenBLAS
    had already sized its thread pool. The driver must force the variables at
    its very first line so spawned children inherit them.
  * **One candidate per pool, one checkpoint per worker.** A worker holding five
    v2 checkpoints multiplies resident memory for no reason.
  * **Incremental JSONL with flush + fsync per record**, so a crash costs the
    scenario in flight and nothing else.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

__all__ = [
    "CHECKPOINTS",
    "HYBRID_CHECKPOINTS",
    "QUALITY_GUARDRAIL",
    "WEIGHTED_EPSILONS",
    "BETAS",
    "WORKERS",
    "Candidate",
    "candidate_grid",
    "record_identity",
    "load_complete_records",
    "run_candidate",
    "summarise",
    "apply_guardrail",
    "pin_blas_threads",
]

#: Fixed after the crash. Not a tuning knob and not raised dynamically.
WORKERS = 10

#: The five frozen Stage 9-A' checkpoints. v1 is deliberately absent: it is a
#: different, deployment-OOD model and may not enter a formal ranking.
CHECKPOINTS: dict[float, str] = {
    0.0: "stage9a_prime_lambda00_static_v2_heuristic_best.pt",
    0.25: "stage9a_prime_lambda025_static_v2_heuristic_best.pt",
    0.5: "stage9a_prime_lambda05_static_v2_heuristic_best.pt",
    1.0: "stage9a_prime_lambda10_static_v2_heuristic_best.pt",
    2.0: "stage9a_prime_lambda20_static_v2_heuristic_best.pt",
}

#: Fixed BEFORE any Direct result was seen. Each covers a pre-argued regime:
#:   0.25 -- lowest Stage 9-A' validation MAE   (accuracy-oriented)
#:   0.5  -- Stage 9-A' guardrail winner        (balanced)
#:   2.0  -- lowest over-estimate rate          (conservative endpoint)
HYBRID_CHECKPOINTS: tuple[float, ...] = (0.25, 0.5, 2.0)

WEIGHTED_EPSILONS: tuple[float, ...] = (1.05, 1.10, 1.25, 1.50)
BETAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

#: Pre-registered at Stage 10-A's first attempt, unused then, unchanged now.
QUALITY_GUARDRAIL: dict[str, float] = {
    "feasibility": 1.0,
    "mean_gap_pct": 0.10,
    "p95_gap_pct": 0.50,
    "max_gap_pct": 1.00,
}

_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def pin_blas_threads() -> dict[str, str]:
    """Force every BLAS thread count to 1. Call BEFORE importing numpy.

    Forced assignment, not `setdefault`: an inherited value of 24 from a parent
    shell is exactly the case that has to be overridden, and `setdefault` would
    keep it.
    """
    for name in _BLAS_VARS:
        os.environ[name] = "1"
    return {name: os.environ[name] for name in _BLAS_VARS}


# --------------------------------------------------------------------------- #
# candidates
# --------------------------------------------------------------------------- #
class Candidate:
    """One method to evaluate on all 200 scenarios, with its full provenance."""

    __slots__ = ("method_id", "kind", "lambda_over", "epsilon", "beta",
                 "checkpoint", "checkpoint_sha256")

    def __init__(self, method_id: str, kind: str, lambda_over: float | None = None,
                 epsilon: float | None = None, beta: float | None = None,
                 checkpoint: str | None = None,
                 checkpoint_sha256: str | None = None) -> None:
        self.method_id = method_id
        self.kind = kind
        self.lambda_over = lambda_over
        self.epsilon = epsilon
        self.beta = beta
        self.checkpoint = checkpoint
        self.checkpoint_sha256 = checkpoint_sha256

    def as_dict(self) -> dict[str, Any]:
        return {"method_id": self.method_id, "kind": self.kind,
                "lambda_over": self.lambda_over, "epsilon": self.epsilon,
                "beta": self.beta, "checkpoint": self.checkpoint,
                "checkpoint_sha256": self.checkpoint_sha256}

    def __repr__(self) -> str:
        return f"Candidate({self.method_id})"


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_grid(root: Path, phases: Sequence[str]) -> list[Candidate]:
    """The pre-registered candidate list, in execution order."""
    checkpoints = root / "experiments" / "checkpoints"
    out: list[Candidate] = []
    if "exact" in phases:
        out.append(Candidate("exact_reference", "analytic"))
    if "classical" in phases:
        out.append(Candidate("dijkstra", "dijkstra"))
        for epsilon in WEIGHTED_EPSILONS:
            out.append(Candidate(f"weighted_{epsilon}", "weighted",
                                 epsilon=epsilon))
    if "direct" in phases:
        for lam, name in CHECKPOINTS.items():
            out.append(Candidate(f"direct_{lam}", "direct", lambda_over=lam,
                                 checkpoint=name,
                                 checkpoint_sha256=_sha256(checkpoints / name)))
    if "hybrid" in phases:
        for lam in HYBRID_CHECKPOINTS:
            name = CHECKPOINTS[lam]
            digest = _sha256(checkpoints / name)
            for beta in BETAS:
                out.append(Candidate(f"hybrid_{lam}_{beta}", "hybrid",
                                     lambda_over=lam, beta=beta,
                                     checkpoint=name, checkpoint_sha256=digest))
    if "minclip" in phases:
        name = CHECKPOINTS[0.5]
        out.append(Candidate("minclip_0.5", "minclip", lambda_over=0.5,
                             checkpoint=name,
                             checkpoint_sha256=_sha256(checkpoints / name)))
    return out


def record_identity(record: Mapping[str, Any]) -> tuple:
    """The resume key: seed plus EVERY field that changes what was measured.

    Two records with the same seed but a different checkpoint, beta, cache size
    or device are different measurements and must never be treated as one.
    """
    return (
        int(record["seed"]),
        str(record["method_id"]),
        str(record.get("checkpoint_sha256") or ""),
        repr(record.get("lambda_over")),
        repr(record.get("epsilon")),
        repr(record.get("beta")),
        str(record["feature_schema"]),
        str(record["state_key_mode"]),
        int(record["cache_size"]),
        str(record["device"]),
    )


def load_complete_records(path: Path) -> tuple[dict[tuple, dict[str, Any]], int]:
    """Parse a JSONL, keeping only COMPLETE lines. Returns (by identity, dropped).

    A truncated final line -- the signature of a crash mid-write -- is skipped,
    not repaired and not allowed to enter statistics. The file is never
    rewritten here: recovery reads, it does not mutate.
    """
    if not path.is_file():
        return {}, 0
    complete: dict[tuple, dict[str, Any]] = {}
    dropped = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1
                continue
            if not record.get("complete"):
                dropped += 1
                continue
            try:
                identity = record_identity(record)
            except (KeyError, TypeError, ValueError):
                dropped += 1
                continue
            complete[identity] = record
    return complete, dropped


# --------------------------------------------------------------------------- #
# the worker
# --------------------------------------------------------------------------- #
_WORKER: dict[str, Any] = {}


def _init_worker(cfg: Mapping[str, Any], candidate_blob: Mapping[str, Any],
                 cache_size: int, device: str, project_root: str) -> None:
    """One checkpoint per worker, loaded once for the whole candidate."""
    for name in _BLAS_VARS:
        os.environ[name] = "1"
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass                       # already set in this process; harmless
    _WORKER.update({"cfg": cfg, "candidate": candidate_blob,
                    "cache_size": int(cache_size), "device": str(device),
                    "root": Path(project_root)})


def _run_one(seed: int) -> dict[str, Any]:
    """Run ONE (scenario, method). Module level so it can be pickled."""
    cfg = _WORKER["cfg"]
    candidate = _WORKER["candidate"]
    cache_size = _WORKER["cache_size"]
    device = _WORKER["device"]
    root = _WORKER["root"]

    from planner.astar3d import AStar3D, Dijkstra3D, WeightedAStar3D
    from planner.heuristic_provider import (
        AnalyticHeuristicProvider, HybridHeuristicProvider,
        LearnedHeuristicProvider, MinClipHeuristicProvider)
    from transformer.feature_schema import FEATURE_SCHEMA_V2
    from transformer.heuristic_data_generator import Stage8Config, build_scenario
    from uav.uav_state import MissionState

    stage8 = Stage8Config.from_config(cfg)
    build = build_scenario(cfg, int(seed), stage8)
    voxel_map = build.scenario.voxel_map
    kind = candidate["kind"]

    helper = AStar3D.from_config(cfg, voxel_map,
                                 obstacles=build.scenario.obstacles,
                                 state_key_mode="voxel_heading")
    provider = None
    planner_cls = AStar3D
    kwargs: dict[str, Any] = {}

    def learned():                                          # noqa: ANN202
        cached = _WORKER.get("learned")
        if cached is None:
            cached = LearnedHeuristicProvider(
                root / "experiments" / "checkpoints" / candidate["checkpoint"],
                device=device, cache_size=cache_size)
            _WORKER["learned"] = cached
        cached.bind_scenario(build)
        return cached

    if kind == "analytic":
        provider = AnalyticHeuristicProvider(helper)
    elif kind == "dijkstra":
        planner_cls = Dijkstra3D
    elif kind == "weighted":
        provider = AnalyticHeuristicProvider(helper)
        planner_cls = WeightedAStar3D
        kwargs["epsilon"] = float(candidate["epsilon"])
    elif kind == "direct":
        provider = learned()
    elif kind == "hybrid":
        provider = HybridHeuristicProvider(
            AnalyticHeuristicProvider(helper), learned(),
            float(candidate["beta"]))
    elif kind == "minclip":
        provider = MinClipHeuristicProvider(
            AnalyticHeuristicProvider(helper), learned())
    else:
        raise ValueError(kind)

    planner = planner_cls.from_config(
        cfg, voxel_map, obstacles=build.scenario.obstacles,
        state_key_mode="voxel_heading", heuristic_provider=provider, **kwargs)
    started = time.perf_counter()
    result = planner.plan(
        voxel_map.index_to_world(build.start_index),
        voxel_map.index_to_world(build.goal_index),
        payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
        start_energy_wh=None, snap=False, dynamic_mode="ignore")
    seconds = time.perf_counter() - started

    record: dict[str, Any] = {
        "seed": int(seed),
        "method_id": candidate["method_id"],
        "kind": kind,
        "checkpoint": candidate.get("checkpoint"),
        "checkpoint_sha256": candidate.get("checkpoint_sha256"),
        "lambda_over": candidate.get("lambda_over"),
        "epsilon": candidate.get("epsilon"),
        "beta": candidate.get("beta"),
        "feature_schema": FEATURE_SCHEMA_V2.version,
        "state_key_mode": "voxel_heading",
        "cache_size": int(cache_size),
        "device": str(device),
        "map_shape": [int(v) for v in voxel_map.shape[:3]],
        "parameters": build.parameters,
        "success": bool(result.success),
        "cost": float(result.cost) if result.success else None,
        "expansions": int(result.expanded_nodes),
        "generated": int(result.generated_nodes),
        "peak_open": int(result.max_open_size),
        "memory_proxy": int(result.max_open_size + result.generated_nodes),
        "seconds": seconds,
        "path_energy_wh": float(result.energy_wh),
        "path_duration_s": float(result.duration_s),
        "path_risk": float(result.risk_accum),
        "waypoints": len(result.path),
        "failure_reason": result.failure_reason,
        "complete": True,
    }
    if provider is not None:
        record.update(provider.stats.as_dict())
        inner = getattr(provider, "learned", None)
        if inner is not None:
            record["learned_stats"] = inner.stats.as_dict()
    return record


def run_candidate(
    cfg: Mapping[str, Any],
    candidate: Candidate,
    seeds: Sequence[int],
    path: Path,
    cache_size: int,
    device: str,
    project_root: Path,
    workers: int = WORKERS,
    progress: bool = True,
) -> dict[str, Any]:
    """Run one candidate over `seeds`, appending each record as it completes.

    Already-complete records with matching provenance are skipped; nothing
    complete is ever recomputed, and nothing is overwritten.
    """
    from concurrent.futures import ProcessPoolExecutor

    blob = candidate.as_dict()
    existing, dropped = load_complete_records(path)

    def identity_for(seed: int) -> tuple:
        return record_identity({**blob, "seed": seed,
                                "feature_schema": "v2_static",
                                "state_key_mode": "voxel_heading",
                                "cache_size": cache_size, "device": device})

    todo = [int(s) for s in seeds if identity_for(int(s)) not in existing]
    skipped = len(seeds) - len(todo)
    if progress:
        print(f"  [{candidate.method_id}] {len(todo)} to run, {skipped} already "
              f"complete{f', {dropped} incomplete lines ignored' if dropped else ''}",
              flush=True)
    if not todo:
        return {"method_id": candidate.method_id, "ran": 0, "skipped": skipped,
                "dropped_lines": dropped}

    started = time.perf_counter()
    written = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        with ProcessPoolExecutor(
            max_workers=int(workers), initializer=_init_worker,
            initargs=(cfg, blob, int(cache_size), str(device),
                      str(project_root)),
        ) as pool:
            for record in pool.map(_run_one, todo, chunksize=1):
                handle.write(json.dumps(record, default=float) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                written += 1
                if progress and written % 25 == 0:
                    print(f"    {written}/{len(todo)} "
                          f"({time.perf_counter() - started:.0f}s)", flush=True)
    return {"method_id": candidate.method_id, "ran": written, "skipped": skipped,
            "dropped_lines": dropped,
            "seconds": round(time.perf_counter() - started, 1)}


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def summarise(records: Iterable[Mapping[str, Any]],
              exact: Mapping[int, float]) -> dict[str, Any]:
    """Per-method aggregates against the ONE shared exact reference."""
    by_method: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        by_method.setdefault(record["method_id"], []).append(record)

    out: dict[str, Any] = {"methods": {}}
    for name, blocks in by_method.items():
        gaps, runtimes, expansions = [], [], []
        below = []
        for block in blocks:
            runtimes.append(block["seconds"])
            expansions.append(block["expansions"])
            reference = exact.get(int(block["seed"]))
            if block["success"] and reference:
                gap = (block["cost"] - reference) / reference * 100.0
                gaps.append(gap)
                if gap < -1e-9:
                    below.append((block["seed"], gap))
        gaps_array = np.asarray(gaps)
        entry = {
            "runs": len(blocks),
            "feasibility": float(np.mean([b["success"] for b in blocks])),
            "median_runtime_s": float(np.median(runtimes)),
            "mean_runtime_s": float(np.mean(runtimes)),
            "mean_expansions": float(np.mean(expansions)),
            "median_expansions": float(np.median(expansions)),
            "mean_generated": float(np.mean([b["generated"] for b in blocks])),
            "mean_peak_open": float(np.mean([b["peak_open"] for b in blocks])),
            "mean_memory_proxy": float(np.mean([b["memory_proxy"] for b in blocks])),
            "mean_gap_pct": float(gaps_array.mean()) if gaps_array.size else None,
            "p95_gap_pct": (float(np.percentile(gaps_array, 95))
                            if gaps_array.size else None),
            "max_gap_pct": float(gaps_array.max()) if gaps_array.size else None,
            "below_exact": below,
        }
        for key in ("heuristic_seconds", "feature_seconds", "network_seconds",
                    "cache_hit_rate", "batch_mean", "batch_max", "forward_calls",
                    "states_requested", "states_predicted"):
            values = [b[key] for b in blocks if key in b]
            if values:
                entry[f"mean_{key}"] = float(np.mean(values))
        out["methods"][name] = entry
    return out


def apply_guardrail(summary: Mapping[str, Any], candidates: Sequence[str],
                    required_runs: int) -> dict[str, Any]:
    """The pre-registered rule, applied exactly as written.

    A candidate with fewer than `required_runs` complete records is EXCLUDED,
    not partially scored: a resumable sweep must not turn into a sweep that
    selects on whatever happened to finish.
    """
    passing, incomplete = [], []
    for name in candidates:
        block = summary["methods"].get(name)
        if block is None or block["runs"] < required_runs:
            incomplete.append(name)
            continue
        if block["mean_gap_pct"] is None:
            continue
        if (block["feasibility"] >= QUALITY_GUARDRAIL["feasibility"]
                and block["mean_gap_pct"] <= QUALITY_GUARDRAIL["mean_gap_pct"]
                and block["p95_gap_pct"] <= QUALITY_GUARDRAIL["p95_gap_pct"]
                and block["max_gap_pct"] <= QUALITY_GUARDRAIL["max_gap_pct"]):
            passing.append(name)

    if incomplete:
        return {"passed": [], "winner": None, "incomplete": incomplete,
                "verdict": "REFUSED -- candidates incomplete; partial sweeps may "
                           "not select a method"}
    if not passing:
        return {"passed": [], "winner": None, "incomplete": [],
                "verdict": "NO OPERATING POINT SATISFIED THE PREREGISTERED "
                           "QUALITY GUARDRAIL"}

    best = min(summary["methods"][n]["median_runtime_s"] for n in passing)
    close = [n for n in passing
             if summary["methods"][n]["median_runtime_s"] <= best * 1.03]

    def beta_of(name: str) -> float:
        return float(name.split("_")[2]) if name.startswith("hybrid_") else 1.0

    def over_of(name: str) -> float:
        return summary["methods"][name].get("mean_overestimate_rate", 0.0)

    winner = min(close, key=lambda n: (summary["methods"][n]["mean_gap_pct"],
                                       summary["methods"][n]["p95_gap_pct"],
                                       over_of(n), beta_of(n)))
    return {"passed": sorted(passing), "within_3pct": sorted(close),
            "winner": winner, "incomplete": [],
            "verdict": "guardrail satisfied",
            "guardrail": dict(QUALITY_GUARDRAIL)}
