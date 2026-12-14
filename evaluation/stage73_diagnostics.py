"""Stage 7.3-A: why the Stage-7.2-B allocator lost to the rule baseline.

Read-only diagnosis. Nothing here trains, changes a weight, or touches the
dataset; it loads the delivered checkpoint and measures.

Every objective number comes from `ExpertSolver.evaluate()` — the function that
scored the Stage-6 labels — so "model", "rule" and "expert" are compared on
identical scenarios, identical UAV and Task objects, and identical weights.

The one thing this module does NOT inherit from the training code is the queue
order: `_ScenarioCache.score()` built queues in ascending task-index order and
ignored `task_order` entirely, which is the defect this stage found. `score_plan`
below takes an explicit order and is the authority used throughout.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "ScenarioBank",
    "hungarian_match_accuracy",
    "load_aware_decode",
    "optimise_order_locally",
    "score_plan",
]


# --------------------------------------------------------------------------- #
# scenario access -- one rebuild per seed, shared by every comparison
# --------------------------------------------------------------------------- #
class ScenarioBank:
    """Rebuilds (uavs, tasks, solver) from a stored sample seed, and caches it."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        from task_planning.dataset_generator import GenerationConfig

        self.cfg = cfg
        self.generation = GenerationConfig.from_config(cfg)
        self._cache: dict[int, tuple[Any, Any, Any]] = {}

    def get(self, seed: int) -> tuple[Any, Any, Any]:
        hit = self._cache.get(int(seed))
        if hit is not None:
            return hit
        from environment import CityGenerator
        from task_planning.dataset_generator import _scenario_config
        from task_planning.expert_solver import ExpertConfig, ExpertSolver
        from task_planning.multi_uav_manager import MultiUAVManager
        from task_planning.task_manager import TaskManager
        from uav.energy_model import EnergyModel

        scenario_cfg = _scenario_config(self.cfg, int(seed), self.generation)
        scenario = CityGenerator.from_config(scenario_cfg).generate(seed=int(seed))
        voxel_map = scenario.voxel_map
        model = EnergyModel.from_config(scenario_cfg)
        fleet = MultiUAVManager.from_config(scenario_cfg)
        tasks = TaskManager.generate(
            scenario_cfg, voxel_map, fleet.depots,
            rng=np.random.default_rng(int(seed) + 1_000_003),
        )

        def wind_at(position: np.ndarray) -> np.ndarray:
            return voxel_map.wind_at(voxel_map.world_to_index(position))

        solver = ExpertSolver(scenario_cfg, model,
                              ExpertConfig.from_config(scenario_cfg), wind=wind_at)
        built = ({int(u.uav_id): u for u in fleet},
                 {int(t.task_id): t for t in tasks}, solver)
        self._cache[int(seed)] = built
        return built


def validate_plan(
    assignment: np.ndarray, task_order: np.ndarray, n_uav: int, n_task: int
) -> None:
    """Reject a malformed plan loudly rather than score something meaningless.

    Every one of these was reachable: the Stage-7.2 metric quietly accepted a
    plan with no order at all and invented one. Silence is the failure mode being
    designed out here.
    """
    a = np.asarray(assignment)
    o = np.asarray(task_order)
    if a.ndim != 2:
        raise ValueError(f"assignment must be 2-D (uav, task), got {a.shape}")
    if o.ndim != 1 or o.shape[0] != a.shape[1]:
        raise ValueError(
            f"task_order must be ({a.shape[1]},) to match assignment {a.shape}, "
            f"got {o.shape}"
        )
    if n_uav > a.shape[0] or n_task > a.shape[1]:
        raise ValueError(
            f"n_uav/n_task ({n_uav}, {n_task}) exceed assignment {a.shape}")
    if a[n_uav:, :].any() or a[:, n_task:].any():
        raise ValueError("padding rows/columns of assignment carry an assignment")
    if (o[n_task:] != -1).any():
        raise ValueError("padded task slots must have task_order == -1")

    owners = a[:n_uav, :n_task].sum(axis=0)
    if (owners > 1).any():
        raise ValueError("a task is assigned to more than one UAV")
    assigned = owners == 1
    if (o[:n_task][assigned] < 0).any():
        raise ValueError("an assigned task has a negative task_order")
    if (o[:n_task][~assigned] != -1).any():
        raise ValueError("an unassigned task carries a task_order")
    for u in range(n_uav):
        cols = np.flatnonzero(a[u, :n_task])
        if not len(cols):
            continue
        ranks = np.sort(o[cols])
        if not np.array_equal(ranks, np.arange(len(cols))):
            raise ValueError(
                f"UAV {u}: task_order must be a 0..{len(cols)-1} permutation, "
                f"got {ranks.tolist()}"
            )


def _score_queues(bank: ScenarioBank, seed: int, queues_by_row: Mapping[int, list[int]],
                  ) -> tuple[float, dict[str, float]]:
    uavs, tasks, solver = bank.get(seed)
    uav_ids, task_ids = sorted(uavs), sorted(tasks)
    queues = {uid: [] for uid in uav_ids}
    for u, cols in queues_by_row.items():
        queues[uav_ids[u]] = [task_ids[int(j)] for j in cols]
    solver._uav_cache.clear()
    solution = solver.evaluate(queues, uavs, tasks)
    return float(solution.objective), {k: float(v) for k, v in solution.terms.items()}


def score_plan(
    bank: ScenarioBank,
    seed: int,
    assignment: np.ndarray,
    task_order: np.ndarray,
    n_uav: int,
    n_task: int,
) -> tuple[float, dict[str, float]]:
    """J and its terms for one plan. THE scoring path — there is no other.

    `task_order` is required and validated. It used to be optional, and the
    fallback ("queue by ascending task index") was taken for every model plan in
    Stage 7.1 through 7.2-B without anyone noticing, which is why it is now
    impossible to reach by accident.
    """
    validate_plan(assignment, task_order, n_uav, n_task)
    o = np.asarray(task_order)
    rows = {}
    for u in range(n_uav):
        cols = np.flatnonzero(np.asarray(assignment)[u, :n_task])
        if len(cols):
            cols = cols[np.argsort(o[cols], kind="stable")]
        rows[u] = list(cols)
    return _score_queues(bank, seed, rows)


def score_plan_index_order(
    bank: ScenarioBank, seed: int, assignment: np.ndarray, n_uav: int, n_task: int
) -> tuple[float, dict[str, float]]:
    """The pre-7.3-B behaviour: queue by ascending task index, ignoring order.

    Kept ONLY to quantify the bug in before/after comparisons. It is a separate,
    explicitly-named function so it can never be reached by omitting an argument.
    """
    rows = {u: list(np.flatnonzero(np.asarray(assignment)[u, :n_task]))
            for u in range(n_uav)}
    return _score_queues(bank, seed, rows)


def recompute_objective(terms: Mapping[str, float], cfg: Mapping[str, Any]) -> float:
    """J from the term breakdown and the configured weights, independently."""
    w = dict(cfg["task_planning"]["expert"]["objective"])
    return (
        w["w_energy"] * terms["total_energy_wh"]
        + w["w_time"] * terms["completion_time_s"]
        + w["w_balance"] * terms["workload_imbalance"]
        + w["w_risk"] * terms["battery_risk"]
        + w["w_deadline_penalty"] * terms["deadline_violations"]
        + w["w_infeasible_penalty"] * terms["unassigned"]
    )


# --------------------------------------------------------------------------- #
# label permutation ambiguity
# --------------------------------------------------------------------------- #
def hungarian_match_accuracy(
    pred: np.ndarray, truth: np.ndarray, n_uav: int, n_task: int
) -> tuple[float, float, list[int]]:
    """Assignment accuracy before and after the best UAV re-labelling.

    UAV indices carry no meaning of their own: swapping "UAV 0" and "UAV 1"
    throughout describes the same plan. A fixed-index cross-entropy punishes that
    relabelling as if it were a mistake. Matching predicted queues to expert
    queues by maximum overlap first tells us how much of the apparent error is
    only bookkeeping.
    """
    from scipy.optimize import linear_sum_assignment

    overlap = np.zeros((n_uav, n_uav), dtype=np.int64)
    for i in range(n_uav):
        for j in range(n_uav):
            overlap[i, j] = int(np.sum(pred[i, :n_task] & truth[j, :n_task]))
    rows, cols = linear_sum_assignment(-overlap)
    perm = [0] * n_uav
    for r, c in zip(rows, cols):
        perm[int(r)] = int(c)

    assigned = truth[:n_uav, :n_task].sum(axis=0) > 0
    total = int(assigned.sum())
    if total == 0:
        return 1.0, 1.0, perm
    raw = int(np.sum(pred[:n_uav, :n_task] & truth[:n_uav, :n_task]))
    matched = int(overlap[rows, cols].sum())
    return raw / total, matched / total, perm


# --------------------------------------------------------------------------- #
# order improvement under a FIXED assignment
# --------------------------------------------------------------------------- #
def optimise_order_locally(
    bank: ScenarioBank, seed: int, assignment: np.ndarray,
    n_uav: int, n_task: int, candidates: Sequence[np.ndarray],
) -> tuple[float, dict[str, float], str]:
    """Best J reachable by reordering queues only -- never moving a task.

    Deliberately NOT the hybrid expert's search: it tries a handful of fixed
    orderings plus one pass of best-improving adjacent swaps. That is enough to
    bound how much headroom the order head is leaving on the table without
    borrowing the expert's optimiser.
    """
    uavs, tasks, _ = bank.get(seed)
    task_ids = sorted(tasks)

    named: list[tuple[str, np.ndarray]] = [("index", np.arange(n_task))]
    for tag, cand in zip(("model", "edf", "far_first"), candidates):
        named.append((tag, np.asarray(cand)))

    best = (float("inf"), {}, "")
    for tag, order in named:
        cost, terms = score_plan(bank, seed, assignment, order, n_uav, n_task)
        if cost < best[0]:
            best = (cost, terms, tag)

    # one pass of adjacent swaps within each queue, keeping any improvement
    order = np.asarray(named[[t for t, _ in named].index(best[2])][1]).copy()
    improved = True
    passes = 0
    while improved and passes < 2:
        improved = False
        passes += 1
        for u in range(n_uav):
            cols = np.flatnonzero(assignment[u, :n_task])
            if len(cols) < 2:
                continue
            seq = list(cols[np.argsort(order[cols], kind="stable")])
            for k in range(len(seq) - 1):
                trial = list(seq)
                trial[k], trial[k + 1] = trial[k + 1], trial[k]
                probe = order.copy()
                for rank, j in enumerate(trial):
                    probe[j] = rank
                cost, terms = score_plan(bank, seed, assignment, probe, n_uav, n_task)
                if cost < best[0] - 1e-9:
                    best = (cost, terms, best[2] + "+swap")
                    order = probe
                    seq = trial
                    improved = True
    del uavs, task_ids
    return best


# --------------------------------------------------------------------------- #
# load-aware decoding (diagnostic only -- the model is not touched)
# --------------------------------------------------------------------------- #
def load_aware_decode(
    logits: np.ndarray, uav_mask: np.ndarray, task_mask: np.ndarray,
    n_uav: int, n_task: int, alpha: float,
) -> np.ndarray:
    """Greedy decode with a running load penalty.

    `score(uav, task) = pointer_logit - alpha * queue_length_so_far`.

    alpha = 0 reproduces independent argmax exactly, so the sweep is anchored on
    the current behaviour. Only the pointer logits, the masks and the number of
    tasks already given to each UAV are used -- no search, no re-planning.
    """
    assignment = np.zeros(logits.shape[:1] + (0,), dtype=np.uint8) if False else \
        np.zeros((uav_mask.shape[0], n_task), dtype=np.uint8)
    load = np.zeros(n_uav, dtype=np.float64)
    for j in range(n_task):
        if not task_mask[j]:
            continue
        scores = logits[j, :n_uav].astype(np.float64) - alpha * load
        scores = np.where(uav_mask[:n_uav], scores, -np.inf)
        u = int(np.argmax(scores))
        assignment[u, j] = 1
        load[u] += 1.0
    return assignment


@dataclass
class Bucket:
    """Fleet-size bucket for the collapse statistics."""

    name: str
    lo: int
    hi: int
    rows: list[dict[str, float]] = field(default_factory=list)

    def add(self, n_uav: int, row: dict[str, float]) -> bool:
        if self.lo <= n_uav <= self.hi:
            self.rows.append(row)
            return True
        return False

    def mean(self, key: str) -> float:
        return float(np.mean([r[key] for r in self.rows])) if self.rows else float("nan")


def fleet_buckets() -> list[Bucket]:
    return [Bucket("3 UAV", 3, 3), Bucket("4 UAV", 4, 4),
            Bucket("5-6 UAV", 5, 6), Bucket("7-8 UAV", 7, 8)]
