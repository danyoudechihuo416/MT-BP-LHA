"""
evaluation/stage10b_candidate_sweep.py
--------------------------------------
The Stage 10-B2 formal finite-battery candidate sweep.

Stage      : 10-B2 fresh validation.
Status     : IMPLEMENTED. Bound to the frozen manifest and the frozen reference.

25 candidates x 200 scenarios, run one candidate pool at a time, against the
canonical exact reference frozen at
`231071f336a3aa90313748433da4c379da1b811aa7431fa5e987fc1731bb3541`.

Three things here are not negotiable at runtime.

**One instance.** The reference phase showed that two overlapping drivers happily
recompute the same scenarios. For the reference that was merely wasteful -- the
numbers agreed. For candidates it would be a measurement error, because wall
clock is the primary metric and two pools sharing ten cores do not produce the
runtime either of them would have produced alone. So the sweep takes an atomic
lock and REFUSES to start rather than racing.

**Fixed concurrency.** Ten planner workers, one candidate at a time, BLAS pinned
to 1 before numpy or torch is imported. A candidate measured at a different
concurrency is not comparable with the others, so on a real OOM the sweep stops
and reports instead of quietly continuing at a lower worker count.

**Watchdogs that stop, not warn.** Any solved result cheaper than the exact
optimum, any invalid returned path, and any Bounded-Focal result outside
`w * J_exact` halt the whole sweep. Those are software correctness failures, and
carrying on would mean selecting an operating point using numbers already known
to be wrong. Budget exhaustion at 400 000 expansions is NOT such a failure and is
recorded normally.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"          # forced, before numpy/torch anywhere

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from planner.experiment_gate import set_expansion_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "experiments" / "logs" / "stage10b_candidate_sweep.lock"
RESULT_DIR = PROJECT_ROOT / "experiments" / "logs" / "stage10b_candidates"
CANONICAL_REFERENCE_SHA256 = (
    "231071f336a3aa90313748433da4c379da1b811aa7431fa5e987fc1731bb3541")

__all__ = ["SweepLock", "run_sweep", "CorrectnessFailure"]

_WORKER: dict[str, Any] = {}


class CorrectnessFailure(RuntimeError):
    """A software correctness failure. Halts the sweep; never downgraded."""


# --------------------------------------------------------------------------- #
# 1. single-instance lock
# --------------------------------------------------------------------------- #
class SweepLock:
    """Atomic single-instance guard. Execution protection only.

    `O_CREAT | O_EXCL` is atomic on Windows and POSIX alike, so two drivers
    cannot both believe they own the sweep. A stale lock is never removed
    automatically: it is only safe to clear once the recorded PID is confirmed
    dead, and that is a decision for a person, not for a retry loop.
    """

    def __init__(self, path: Path = LOCK_PATH) -> None:
        self.path = path
        self.acquired = False

    def _payload(self) -> dict[str, Any]:
        import subprocess

        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=PROJECT_ROOT, capture_output=True,
                              text=True).stdout.strip()
        from evaluation.stage10b_validation_manifest import manifest_sha256

        return {
            "pid": os.getpid(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "execution_commit": head,
            "manifest_sha256": manifest_sha256(),
            "canonical_reference_sha256": CANONICAL_REFERENCE_SHA256,
        }

    @staticmethod
    def pid_alive(pid: int) -> bool:
        """True when a process with that PID exists."""
        import subprocess

        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                                 capture_output=True, text=True).stdout
            return str(pid) in out
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def acquire(self) -> "SweepLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = self._read_owner()
            alive = (self.pid_alive(owner["pid"])
                     if owner and "pid" in owner else True)
            raise RuntimeError(
                f"a sweep already owns {self.path.name}: {owner}. "
                + ("That PID is still alive -- REFUSING to start a second "
                   "driver. Wait for it, or stop it deliberately."
                   if alive else
                   "That PID is NOT alive, so the lock is stale. Remove it "
                   "manually after confirming no sweep is running; this driver "
                   "will not delete another run's lock on its own.")
            )
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(self._payload(), stream, indent=1)
        self.acquired = True
        return self

    def _read_owner(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def release(self) -> None:
        if self.acquired and self.path.exists():
            self.path.unlink()
            self.acquired = False

    def __enter__(self) -> "SweepLock":
        return self.acquire()

    def __exit__(self, *_exc: Any) -> None:
        self.release()


# --------------------------------------------------------------------------- #
# shared plumbing
# --------------------------------------------------------------------------- #
def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_complete(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue                      # truncated final write
        out[record["ordinal"]] = record
    return out


def _identity(candidate, budget: dict[str, Any], checkpoint_sha: str | None
              ) -> dict[str, Any]:
    """The full resume identity. A record whose identity differs is not reused."""
    from evaluation.stage10b_validation_manifest import (EXECUTION,
                                                         MAX_EXPANSIONS,
                                                         manifest_sha256)

    return {
        "method_id": candidate.method_id,
        "kind": candidate.kind,
        "lambda_over": candidate.lam,
        "epsilon": candidate.epsilon,
        "focal_weight": candidate.weight,
        "beta": candidate.beta,
        "checkpoint": candidate.checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "feature_schema": "v2_static",
        "state_key_mode": EXECUTION["state_key_mode"],
        "resource_dominance": True,
        "battery_protocol_version": EXECUTION["battery_protocol"],
        "stratum": budget["stratum"],
        "kappa": budget["kappa"],
        "energy_min_wh": budget["energy_min_wh"],
        "start_energy_wh": budget["start_energy_wh"],
        "reserve_wh": budget["reserve_wh"],
        "max_expansions": MAX_EXPANSIONS,
        "cache_size": EXECUTION["cache_size"],
        "device": EXECUTION["device"],
        "algorithm_semantics_sha": "a8a5945",
        "validation_manifest_sha256": manifest_sha256(),
        "canonical_reference_sha256": CANONICAL_REFERENCE_SHA256,
    }


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def _worker_init(candidate_dict: dict[str, Any], budgets: dict[int, Any],
                 checkpoint_sha: str | None) -> None:
    import yaml

    from evaluation.stage10b_validation_manifest import (EXECUTION,
                                                         MAX_EXPANSIONS,
                                                         Candidate)

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml")
                         .read_text(encoding="utf-8"))
    cfg["planner"]["astar"]["state_key_mode"] = EXECUTION["state_key_mode"]
    set_expansion_cap(cfg, MAX_EXPANSIONS)
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = \
        EXECUTION["diversity_sweep"]
    cfg["planner"]["common"]["timeout_s"] = 100_000.0   # the cap is expansions
    _WORKER.update({"cfg": cfg, "candidate": Candidate(**candidate_dict),
                    "budgets": budgets, "checkpoint_sha": checkpoint_sha})


def _run_one(ordinal: int) -> dict[str, Any]:
    from planner.astar3d import AStar3D
    from planner.bounded_focal import BoundedFocalAStar
    from planner.heuristic_provider import (AnalyticHeuristicProvider,
                                            HybridHeuristicProvider,
                                            LearnedHeuristicProvider)
    from transformer.heuristic_data_generator import build_scenario, stage8_seed
    from uav.uav_state import MissionState

    from evaluation.stage10b_validation_manifest import EXECUTION

    cfg = _WORKER["cfg"]
    candidate = _WORKER["candidate"]
    budget = _WORKER["budgets"][ordinal]
    seed = stage8_seed(ordinal)
    build = build_scenario(cfg, seed)
    voxel_map = build.scenario.voxel_map
    obstacles = build.scenario.obstacles

    def learned():
        cached = _WORKER.get("learned")
        if cached is None:
            cached = LearnedHeuristicProvider(
                PROJECT_ROOT / "experiments" / "checkpoints" / candidate.checkpoint,
                device=EXECUTION["device"], cache_size=EXECUTION["cache_size"])
            _WORKER["learned"] = cached
        cached.bind_scenario(build)
        return cached

    helper = AStar3D.from_config(cfg, voxel_map, obstacles=obstacles,
                                 state_key_mode="voxel_heading")
    provider = None
    focal_weight = None
    if candidate.kind == "learned":
        provider = learned()
    elif candidate.kind == "hybrid":
        provider = HybridHeuristicProvider(AnalyticHeuristicProvider(helper),
                                           learned(), candidate.beta)
    elif candidate.kind == "bounded_focal":
        provider = learned()
        focal_weight = candidate.weight

    if candidate.kind == "bounded_focal":
        planner = BoundedFocalAStar.from_config(
            cfg, voxel_map, obstacles=obstacles,
            state_key_mode="voxel_heading", heuristic_provider=provider,
            focal_weight=focal_weight, resource_dominance=True)
    else:
        planner = AStar3D.from_config(
            cfg, voxel_map, obstacles=obstacles,
            state_key_mode="voxel_heading", heuristic_provider=provider)
        if candidate.epsilon is not None:
            planner.epsilon = candidate.epsilon

    kwargs: dict[str, Any] = dict(
        payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
        start_energy_wh=budget["start_energy_wh"],
        reserve_energy_wh=budget["reserve_wh"], snap=False,
        dynamic_mode="ignore")
    if candidate.kind != "bounded_focal":
        kwargs["resource_dominance"] = True

    started = time.perf_counter()
    result = planner.plan(voxel_map.index_to_world(build.start_index),
                          voxel_map.index_to_world(build.goal_index), **kwargs)
    wall = time.perf_counter() - started

    frontier = getattr(planner, "frontier", None) or getattr(
        planner, "last_frontier", None)
    record: dict[str, Any] = {
        "ordinal": int(ordinal), "seed": int(seed),
        **_identity(candidate, budget, _WORKER["checkpoint_sha"]),
        "success": bool(result.success),
        "cost": float(result.cost),
        "energy_wh": float(result.energy_wh),
        "distance_m": float(result.distance_m),
        "expanded": int(result.expanded_nodes),
        "generated": int(result.generated_nodes),
        "wall_s": wall,
        "failure_reason": str(result.failure_reason),
        "path": [list(map(int, v)) for v in result.path] if result.success else [],
        "map_size_m": float(voxel_map.shape[0] * voxel_map.voxel_size),
    }
    if frontier is not None:
        record["frontier"] = frontier.as_dict()
    if provider is not None and hasattr(provider, "stats"):
        stats = provider.stats
        record["provider"] = (stats.as_dict() if hasattr(stats, "as_dict")
                              else dict(stats))
    focal_stats = getattr(planner, "stats", None)
    if focal_stats is not None and hasattr(focal_stats, "as_dict"):
        record["focal"] = focal_stats.as_dict()
    # Geometry validation happens HERE, not in the parent: it needs the
    # scenario's own ConstraintChecker, and shipping one back per record would
    # cost more than the search. A failure raises out of the worker and stops
    # the sweep, which is the intended behaviour.
    validate_path(record, build, 1e-9)
    record["path_validated"] = True
    return record


# --------------------------------------------------------------------------- #
# watchdogs
# --------------------------------------------------------------------------- #
def check_record(record: dict[str, Any], j_exact: float, tolerance: float,
                 checker_cache: dict[int, Any] | None = None) -> None:
    """Halt the sweep on a software correctness failure.

    Budget exhaustion is not one: it is a legitimate outcome of a 400 000
    expansion cap and is recorded like any other result.
    """
    if not record["success"]:
        return
    if record["cost"] < j_exact - tolerance:
        raise CorrectnessFailure(
            f"LOWER_THAN_EXACT_CORRECTNESS_FAILURE: {record['method_id']} on "
            f"ordinal {record['ordinal']} returned {record['cost']!r} against an "
            f"exact optimum of {j_exact!r} (deficit "
            f"{j_exact - record['cost']:.3e}). No method may beat the optimum.")
    remaining = record["start_energy_wh"] - record["energy_wh"]
    if remaining < record["reserve_wh"] - tolerance:
        raise CorrectnessFailure(
            f"PATH_CORRECTNESS_FAILURE: {record['method_id']} on ordinal "
            f"{record['ordinal']} ends {record['reserve_wh'] - remaining:.6f} Wh "
            "below the reserve.")
    weight = record.get("focal_weight")
    if weight is not None:
        bound = weight * j_exact + tolerance
        if record["cost"] > bound:
            raise CorrectnessFailure(
                f"BOUNDEDNESS_CORRECTNESS_FAILURE: {record['method_id']} on "
                f"ordinal {record['ordinal']} returned {record['cost']!r} above "
                f"w*J_exact = {bound!r}.")
        if weight == 1.0 and abs(record["cost"] - j_exact) > tolerance:
            raise CorrectnessFailure(
                f"BOUNDEDNESS_CORRECTNESS_FAILURE: {record['method_id']} at "
                f"w = 1 on ordinal {record['ordinal']} returned "
                f"{record['cost']!r}, not the exact {j_exact!r}.")


def validate_path(record: dict[str, Any], build: Any, tolerance: float) -> None:
    """Replay a returned path through the authoritative constraint checker."""
    if not record["success"]:
        return
    checker = build.planner.constraints
    path = [tuple(v) for v in record["path"]]
    if not path:
        raise CorrectnessFailure(
            f"PATH_CORRECTNESS_FAILURE: {record['method_id']} ordinal "
            f"{record['ordinal']} reported success with an empty path.")
    if path[0] != tuple(build.start_index) or path[-1] != tuple(build.goal_index):
        raise CorrectnessFailure(
            f"PATH_CORRECTNESS_FAILURE: {record['method_id']} ordinal "
            f"{record['ordinal']} path does not run start -> goal.")
    for voxel in path:
        if not checker.is_flyable_fast(*voxel):
            raise CorrectnessFailure(
                f"PATH_CORRECTNESS_FAILURE: {record['method_id']} ordinal "
                f"{record['ordinal']} passes through unflyable voxel {voxel}.")
    for here, there in zip(path, path[1:]):
        delta = tuple(there[i] - here[i] for i in range(3))
        if max(abs(d) for d in delta) != 1:
            raise CorrectnessFailure(
                f"PATH_CORRECTNESS_FAILURE: {record['method_id']} ordinal "
                f"{record['ordinal']} takes a non-adjacent step {here}->{there}.")
        if checker.config.forbid_corner_cutting and sum(map(abs, delta)) > 1:
            for axis in range(3):
                if delta[axis]:
                    probe = list(here)
                    probe[axis] += delta[axis]
                    if not checker.is_free_fast(*probe):
                        raise CorrectnessFailure(
                            f"PATH_CORRECTNESS_FAILURE: {record['method_id']} "
                            f"ordinal {record['ordinal']} cuts a corner at "
                            f"{here}->{there}.")


# --------------------------------------------------------------------------- #
# candidate loop
# --------------------------------------------------------------------------- #
def _checkpoint_sha(name: str | None) -> str | None:
    import hashlib

    if name is None:
        return None
    path = PROJECT_ROOT / "experiments" / "checkpoints" / name
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_reference() -> dict[int, float]:
    """`J*_battery` by ordinal, from the CANONICAL snapshot only."""
    from evaluation.stage10b_reference_canonical import (canonical_sha256,
                                                         parse_complete_records)

    path = (PROJECT_ROOT / "experiments" / "results"
            / "stage10b_validation_reference_canonical.jsonl")
    text = path.read_text(encoding="utf-8")
    actual = canonical_sha256(text)
    if actual != CANONICAL_REFERENCE_SHA256:
        raise CorrectnessFailure(
            f"canonical reference hash mismatch: expected "
            f"{CANONICAL_REFERENCE_SHA256}, found {actual}. The frozen reference "
            "has changed; refusing to score anything against it.")
    records, _ = parse_complete_records(path)
    return {r["ordinal"]: float(r["j_star_battery"]) for r in records}


def run_candidate(candidate, budgets, reference, tolerance, workers):
    """One candidate, one pool, 200 scenarios. Returns its complete records."""
    from evaluation.stage10b_validation_manifest import VALIDATION_BLOCK

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"{candidate.method_id}.jsonl"
    ordinals = list(range(*VALIDATION_BLOCK))
    checkpoint_sha = _checkpoint_sha(candidate.checkpoint)
    expected = _identity(candidate, budgets[ordinals[0]], checkpoint_sha)

    done = load_complete(path)
    # A record whose frozen identity differs is not reused.
    reusable = {}
    for ordinal, record in done.items():
        want = _identity(candidate, budgets[ordinal], checkpoint_sha)
        if all(record.get(k) == v for k, v in want.items()):
            reusable[ordinal] = record
    todo = [o for o in ordinals if o not in reusable]
    print(f"\n=== {candidate.method_id} === {len(reusable)} reusable, "
          f"{len(todo)} to run", flush=True)

    if todo:
        with ProcessPoolExecutor(
                max_workers=workers, initializer=_worker_init,
                initargs=(candidate.as_dict(), budgets, checkpoint_sha)) as pool:
            futures = {pool.submit(_run_one, o): o for o in todo}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                check_record(record, reference[record["ordinal"]], tolerance)
                _append(path, record)
                reusable[record["ordinal"]] = record
                if index % 25 == 0 or index == len(todo):
                    print(f"    {index}/{len(todo)}", flush=True)

    # per-candidate completion gate
    ords = sorted(reusable)
    if ords != ordinals:
        raise CorrectnessFailure(
            f"{candidate.method_id} incomplete: {len(ords)}/200 records")
    solved = [r for r in reusable.values() if r["success"]]
    print(f"    COMPLETE: {len(ords)}/{len(ordinals)}, solved {len(solved)}, "
          f"budget_exhausted {len(ords) - len(solved)}", flush=True)
    return reusable


def run_sweep(workers: int | None = None) -> dict[str, Any]:
    """The whole sweep, under a single-instance lock."""
    from evaluation.stage10b_validation_manifest import (CANDIDATES, EXECUTION,
                                                         TOLERANCE)
    from evaluation.stage10b_validation_run import load_complete as load_pre

    workers = workers or EXECUTION["workers"]
    reference = _load_reference()
    budgets = load_pre(PROJECT_ROOT / "experiments" / "logs"
                       / "stage10b_validation_preflight.jsonl", "ordinal")
    budgets = {int(k): v for k, v in budgets.items()}
    print(f"reference: {len(reference)} scenarios, SHA verified")
    print(f"candidates: {len(CANDIDATES)}, workers {workers}, "
          f"tolerance {TOLERANCE}")

    results = {}
    with SweepLock():
        for position, candidate in enumerate(CANDIDATES, 1):
            print(f"\n[{position}/{len(CANDIDATES)}]", flush=True)
            results[candidate.method_id] = run_candidate(
                candidate, budgets, reference, TOLERANCE, workers)
    return results
