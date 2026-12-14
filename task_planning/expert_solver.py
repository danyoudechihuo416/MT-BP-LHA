"""
task_planning/expert_solver.py
------------------------------
Hybrid expert that produces the labels the Stage-7 Transformer learns from.

Stage      : 6
Status     : IMPLEMENTED. Still no learning of any kind.

    rule-based initialisation  ->  local search improvement  ->  expert assignment

Why not a pure rule expert
--------------------------
If the labels were the greedy rule's own output, the Transformer could at best
reproduce the rule, and the Stage-12 line "Transformer beats Rule-based" would be
self-refuting. The local-search stage is what makes the label strictly better than
the baseline it is compared against, so there is something real to learn.

The objective
-------------
    J = w_energy   * total energy            [Wh]
      + w_time     * completion time         [s]
      + w_balance  * workload imbalance      [std of per-UAV task counts]
      + w_risk     * battery risk            [mean fraction of the usable budget]
      + w_deadline * deadline violations
      + w_infeasible * unassigned tasks

Every term is scaled into Wh-equivalent by its weight, so J is one number with one
meaning (see `task_planning.expert.objective` in the config for the values and the
reasoning behind their magnitudes).

Battery risk is new in Stage 6 and deliberately distinct from the *path* risk in
`planner.common.cost.w_risk`: it measures how much of its usable budget each sortie
consumes, i.e. how little headroom is left if anything goes wrong. A plan that
finishes every sortie at 3 % margin scores worse than one that finishes at 40 %,
even when both are formally feasible.

Evaluation cost
---------------
Local search needs hundreds of evaluations per sample, and a real 3D A* leg costs
seconds, so the search runs on the straight-line `EnergyModel` surrogate -- exactly
the estimator the Stage-3 baseline uses, which keeps the comparison fair. The
winning assignment can then optionally be re-scored with the real `PathPlanner`
(`evaluation: planned_final`), and the surrogate-vs-planned gap is recorded in the
dataset so that the approximation is visible rather than hidden.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from uav.energy_model import EnergyModel
from uav.uav_state import UAVState

from .assignment import AssignmentConfig, build_assigner, check_task_feasibility
from .task import Task

__all__ = [
    "ExpertConfig",
    "ExpertObjective",
    "ExpertSolution",
    "ExpertSolver",
    "TripLedger",
]

NEIGHBOURHOODS = ("swap", "relocate", "sequence")


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExpertObjective:
    """Weights of J. All in Wh-equivalent per unit of the quantity they multiply."""

    w_energy: float = 1.0            # Wh per Wh
    w_time: float = 0.05             # Wh per second of makespan
    w_balance: float = 25.0          # Wh per unit std of the per-UAV task count
    w_risk: float = 50.0             # Wh per unit of mean budget fraction consumed
    w_deadline_penalty: float = 200.0    # Wh per late task
    w_infeasible_penalty: float = 1000.0  # Wh per task nobody can take

    def __post_init__(self) -> None:
        for name in (
            "w_energy", "w_time", "w_balance", "w_risk",
            "w_deadline_penalty", "w_infeasible_penalty",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >= 0")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "ExpertObjective":
        section = dict(
            cfg.get("task_planning", {}).get("expert", {}).get("objective", {}) or {}
        )
        return cls(
            w_energy=float(section.get("w_energy", 1.0)),
            w_time=float(section.get("w_time", 0.05)),
            w_balance=float(section.get("w_balance", 25.0)),
            w_risk=float(section.get("w_risk", 50.0)),
            w_deadline_penalty=float(section.get("w_deadline_penalty", 200.0)),
            w_infeasible_penalty=float(section.get("w_infeasible_penalty", 1000.0)),
        )

    def total(self, terms: Mapping[str, float]) -> float:
        return (
            self.w_energy * float(terms["total_energy_wh"])
            + self.w_time * float(terms["completion_time_s"])
            + self.w_balance * float(terms["workload_imbalance"])
            + self.w_risk * float(terms["battery_risk"])
            + self.w_deadline_penalty * float(terms["deadline_violations"])
            + self.w_infeasible_penalty * float(terms["unassigned"])
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "w_energy": self.w_energy,
            "w_time": self.w_time,
            "w_balance": self.w_balance,
            "w_risk": self.w_risk,
            "w_deadline_penalty": self.w_deadline_penalty,
            "w_infeasible_penalty": self.w_infeasible_penalty,
        }


@dataclass(frozen=True)
class ExpertConfig:
    """Parameters of the hybrid expert (`task_planning.expert` in the config)."""

    init_strategy: str = "greedy_nearest"
    neighbourhoods: tuple[str, ...] = NEIGHBOURHOODS
    max_iterations: int = 400
    time_budget_s: float = 2.0
    no_improve_patience: int = 3
    sequence_passes: int = 2
    evaluation: str = "straight_line"
    objective: ExpertObjective = field(default_factory=ExpertObjective)
    seed: int = 0

    def __post_init__(self) -> None:
        unknown = set(self.neighbourhoods) - set(NEIGHBOURHOODS)
        if unknown:
            raise ValueError(f"unknown neighbourhoods: {sorted(unknown)}")
        if not self.neighbourhoods:
            raise ValueError("at least one neighbourhood is required")
        if self.max_iterations < 0 or self.time_budget_s < 0.0:
            raise ValueError("max_iterations and time_budget_s must be >= 0")
        if self.evaluation not in ("straight_line", "planned_final"):
            raise ValueError(
                f"evaluation must be straight_line | planned_final, got {self.evaluation!r}"
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "ExpertConfig":
        section = dict(cfg.get("task_planning", {}).get("expert", {}) or {})
        local = dict(section.get("local_search", {}) or {})
        return cls(
            init_strategy=str(section.get("init_strategy", "greedy_nearest")),
            neighbourhoods=tuple(local.get("neighbourhoods", NEIGHBOURHOODS)),
            max_iterations=int(local.get("max_iterations", 400)),
            time_budget_s=float(local.get("time_budget_s", 2.0)),
            no_improve_patience=int(local.get("no_improve_patience", 3)),
            sequence_passes=int(local.get("sequence_passes", 2)),
            evaluation=str(section.get("evaluation", "straight_line")),
            objective=ExpertObjective.from_config(cfg),
            seed=int(cfg.get("runtime", {}).get("seed", 0)),
        )


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@dataclass
class TripLedger:
    """Virtual state of one UAV while an assignment is being evaluated."""

    uav: UAVState
    ready_at: float = 0.0
    energy_wh: float = 0.0
    spent_wh: float = 0.0
    trips: int = 0


@dataclass(frozen=True)
class _UAVResult:
    """Aggregate of one UAV working through one queue.

    Every quantity here depends ONLY on that UAV and the order of its own queue --
    a sortie starts and ends at the depot and the battery is topped up there, so no
    term couples two UAVs. That is what makes the memoisation below exact rather
    than an approximation.
    """

    energy_wh: float
    ready_at: float
    late: int
    risk_sum: float
    trips: int
    infeasible: int
    rejections: tuple[tuple[int, str], ...] = ()
    per_task: tuple[tuple[int, dict[str, float]], ...] = ()


@dataclass
class ExpertSolution:
    """One evaluated assignment."""

    assignments: dict[int, list[int]]
    objective: float
    terms: dict[str, float]
    feasible: bool
    unassigned: list[int] = field(default_factory=list)
    rejections: dict[int, str] = field(default_factory=dict)
    per_task: dict[int, dict[str, float]] = field(default_factory=dict)
    # provenance
    initial_objective: float = 0.0
    iterations: int = 0
    accepted_moves: int = 0
    moves_by_type: dict[str, int] = field(default_factory=dict)
    search_seconds: float = 0.0
    planned_objective: float | None = None
    planned_terms: dict[str, float] = field(default_factory=dict)

    @property
    def assigned_count(self) -> int:
        return sum(len(v) for v in self.assignments.values())

    @property
    def improvement(self) -> float:
        """How much local search gained over the rule-based start, in Wh-equivalent."""
        return self.initial_objective - self.objective

    @property
    def improvement_ratio(self) -> float:
        if self.initial_objective <= 0.0:
            return 0.0
        return self.improvement / self.initial_objective

    def copy_assignments(self) -> dict[int, list[int]]:
        return {uid: list(ids) for uid, ids in self.assignments.items()}

    def as_dict(self) -> dict[str, Any]:
        return {
            "assignments": {int(k): list(v) for k, v in self.assignments.items()},
            "unassigned": list(self.unassigned),
            "objective": round(self.objective, 4),
            "initial_objective": round(self.initial_objective, 4),
            "improvement": round(self.improvement, 4),
            "improvement_ratio": round(self.improvement_ratio, 6),
            "feasible": self.feasible,
            "terms": {k: round(float(v), 4) for k, v in self.terms.items()},
            "iterations": self.iterations,
            "accepted_moves": self.accepted_moves,
            "moves_by_type": dict(self.moves_by_type),
            "search_seconds": round(self.search_seconds, 4),
            "planned_objective": (
                None if self.planned_objective is None
                else round(self.planned_objective, 4)
            ),
            "planned_terms": {k: round(float(v), 4) for k, v in self.planned_terms.items()},
        }

    def __repr__(self) -> str:
        return (
            f"ExpertSolution(J={self.objective:.1f} "
            f"(from {self.initial_objective:.1f}, -{self.improvement_ratio:.1%}), "
            f"{self.assigned_count} assigned, feasible={self.feasible})"
        )


class ExpertSolver:
    """Rule-based initialisation followed by local-search improvement."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        energy_model: EnergyModel,
        config: ExpertConfig | None = None,
        wind: Any = None,
        path_planner: Any = None,
    ) -> None:
        self.cfg = cfg
        self.energy_model = energy_model
        self.config = config or ExpertConfig.from_config(cfg)
        self.wind = wind
        self.path_planner = path_planner
        self.assignment_config = AssignmentConfig.from_config(
            cfg, strategy=self.config.init_strategy
        )
        # (uav_id, queue, detail) -> aggregate. Cleared per `solve()`, because the key
        # is only valid for one fleet.
        self._uav_cache: dict[tuple[int, tuple[int, ...], bool], _UAVResult] = {}

    # ------------------------------------------------------------------ #
    # public entry point
    # ------------------------------------------------------------------ #
    def solve(
        self,
        fleet: Any,
        tasks: Sequence[Task],
        seed: int | None = None,
    ) -> ExpertSolution:
        """Produce the expert assignment for one scenario."""
        started = time.perf_counter()
        uavs = {int(u.uav_id): u for u in fleet}
        task_map = {int(t.task_id): t for t in tasks}
        rng = random.Random(self.config.seed if seed is None else int(seed))
        self._uav_cache.clear()

        # ---- Step 1: rule-based initialisation ------------------------ #
        initial = build_assigner(
            self.cfg, self.energy_model, wind=self.wind,
            strategy=self.config.init_strategy,
        ).assign(fleet, list(tasks))
        current = {int(uid): list(ids) for uid, ids in initial.assignments.items()}
        for uid in uavs:
            current.setdefault(uid, [])

        evaluated = self.evaluate(current, uavs, task_map)
        evaluated.initial_objective = evaluated.objective
        best = evaluated

        # ---- Step 2: local search ------------------------------------ #
        best = self._local_search(best, uavs, task_map, rng)
        # Re-score the winner with the per-task detail the search does not need.
        detailed = self.evaluate(best.assignments, uavs, task_map, detail=True)
        detailed.iterations = best.iterations
        detailed.accepted_moves = best.accepted_moves
        detailed.moves_by_type = best.moves_by_type
        best = detailed
        best.initial_objective = evaluated.initial_objective
        best.search_seconds = time.perf_counter() - started

        # ---- optional: re-score the winner with real planned paths ---- #
        if self.config.evaluation == "planned_final" and self.path_planner is not None:
            planned = self._evaluate_planned(best.assignments, uavs, task_map)
            if planned is not None:
                best.planned_objective = planned[0]
                best.planned_terms = planned[1]
        return best

    # ------------------------------------------------------------------ #
    # objective
    # ------------------------------------------------------------------ #
    def _evaluate_uav(
        self,
        uav: UAVState,
        queue: tuple[int, ...],
        tasks: Mapping[int, Task],
        detail: bool = False,
    ) -> _UAVResult:
        """Walk one UAV through one queue. Memoised on (uav_id, queue).

        Local search changes at most two queues per move, and neighbouring candidates
        share every other queue, so caching per UAV turns an O(all tasks) evaluation
        into O(tasks on the changed UAVs). Measured on the pilot: ~115 -> ~750
        evaluations inside the same 2 s budget.
        """
        cache_key = (int(uav.uav_id), queue, detail)
        cached = self._uav_cache.get(cache_key)
        if cached is not None:
            return cached

        config = self.assignment_config
        ready_at = 0.0
        energy_available = uav.remaining_energy
        spent = 0.0
        trips = 0
        late = 0
        infeasible = 0
        risk_sum = 0.0
        rejections: list[tuple[int, str]] = []
        per_task: list[tuple[int, dict[str, float]]] = []

        for task_id in queue:
            task = tasks[int(task_id)]
            depart = max(ready_at, task.release_time)
            check = check_task_feasibility(
                uav=uav,
                task=task,
                energy_model=self.energy_model,
                wind=self.wind,
                extra_reserve_wh=config.extra_reserve_wh,
                unload_time=config.unload_time,
                origin=uav.home_base,
                available_energy_wh=energy_available,
                available_at=depart,
                respect_capacity=config.respect_capacity,
                respect_battery=config.respect_battery,
            )
            if not check.feasible:
                infeasible += 1
                rejections.append((int(task_id), check.reason))
                continue

            arrive = depart + check.duration_out_s
            home = depart + check.duration_total_s
            if arrive > task.deadline:
                late += 1
            usable = max(1e-9, uav.battery.usable_energy(include_reserve=False))
            risk_sum += min(1.0, check.energy_total_wh / usable)
            spent += check.energy_total_wh
            trips += 1
            if detail:
                per_task.append(
                    (
                        int(task_id),
                        {
                            "uav": float(uav.uav_id),
                            "depart": depart,
                            "arrive": arrive,
                            "home": home,
                            "energy_wh": check.energy_total_wh,
                            "distance_out_m": check.distance_out_m,
                            "margin_wh": check.energy_margin_wh,
                        },
                    )
                )
            ready_at = home + self._turnaround(check.energy_total_wh)
            energy_available = (
                uav.battery.capacity_wh
                if config.recharge_at_depot
                else max(0.0, energy_available - check.energy_total_wh)
            )

        result = _UAVResult(
            energy_wh=spent,
            ready_at=ready_at,
            late=late,
            risk_sum=risk_sum,
            trips=trips,
            infeasible=infeasible,
            rejections=tuple(rejections),
            per_task=tuple(per_task),
        )
        self._uav_cache[cache_key] = result
        return result

    def evaluate(
        self,
        assignments: Mapping[int, Sequence[int]],
        uavs: Mapping[int, UAVState],
        tasks: Mapping[int, Task],
        detail: bool = False,
    ) -> ExpertSolution:
        """Score a complete assignment with the straight-line surrogate.

        Walks the same out-and-back trip model the Stage-3 baseline uses, through the
        same `check_task_feasibility()`, so a solution that scores well here is
        feasible under exactly the rules the baseline is held to.
        """
        assigned_ids: set[int] = set()
        results: dict[int, _UAVResult] = {}
        for uid in sorted(assignments):
            if uid not in uavs:
                raise KeyError(f"assignment names UAV {uid}, which is not in the fleet")
            queue = tuple(int(t) for t in assignments[uid])
            assigned_ids.update(queue)
            results[uid] = self._evaluate_uav(uavs[uid], queue, tasks, detail=detail)

        unassigned = sorted(set(tasks) - assigned_ids)
        counts = [len(list(assignments.get(uid, ()))) for uid in sorted(uavs)]
        trips = sum(r.trips for r in results.values())
        infeasible = sum(r.infeasible for r in results.values())
        terms = {
            "total_energy_wh": float(sum(r.energy_wh for r in results.values())),
            "completion_time_s": float(max((r.ready_at for r in results.values()),
                                           default=0.0)),
            "workload_imbalance": float(np.std(counts)) if len(counts) > 1 else 0.0,
            "battery_risk": (
                float(sum(r.risk_sum for r in results.values()) / trips)
                if trips else 0.0
            ),
            "deadline_violations": float(sum(r.late for r in results.values())),
            "unassigned": float(len(unassigned) + infeasible),
            "trips": float(trips),
        }
        objective = self.config.objective.total(terms)
        return ExpertSolution(
            assignments={uid: list(ids) for uid, ids in assignments.items()},
            objective=objective,
            terms=terms,
            feasible=not unassigned and infeasible == 0,
            unassigned=unassigned,
            rejections={
                task_id: reason
                for result in results.values()
                for task_id, reason in result.rejections
            },
            per_task={
                task_id: detail_dict
                for result in results.values()
                for task_id, detail_dict in result.per_task
            },
        )

    def _turnaround(self, energy_spent_wh: float) -> float:
        config = self.assignment_config
        seconds = config.reload_time
        if config.recharge_at_depot and config.recharge_power_w > 0.0:
            seconds += energy_spent_wh * 3600.0 / config.recharge_power_w
        return seconds

    # ------------------------------------------------------------------ #
    # local search
    # ------------------------------------------------------------------ #
    def _local_search(
        self,
        start: ExpertSolution,
        uavs: Mapping[int, UAVState],
        tasks: Mapping[int, Task],
        rng: random.Random,
    ) -> ExpertSolution:
        """First-improvement hill climbing over the three neighbourhoods."""
        config = self.config
        best = start
        deadline = time.perf_counter() + config.time_budget_s
        iterations = 0
        accepted = 0
        moves_by_type: dict[str, int] = {name: 0 for name in config.neighbourhoods}
        stale_rounds = 0

        while (
            iterations < config.max_iterations
            and time.perf_counter() < deadline
            and stale_rounds < max(1, config.no_improve_patience)
        ):
            improved_this_round = False
            for kind in config.neighbourhoods:
                for candidate in self._neighbours(kind, best.assignments, uavs, rng):
                    iterations += 1
                    if iterations >= config.max_iterations or time.perf_counter() >= deadline:
                        break
                    trial = self.evaluate(candidate, uavs, tasks)
                    if trial.objective < best.objective - 1e-9:
                        best = trial
                        accepted += 1
                        moves_by_type[kind] += 1
                        improved_this_round = True
                        break          # first improvement: restart the neighbourhood
                if time.perf_counter() >= deadline:
                    break
            stale_rounds = 0 if improved_this_round else stale_rounds + 1

        best.iterations = iterations
        best.accepted_moves = accepted
        best.moves_by_type = moves_by_type
        return best

    def _neighbours(
        self,
        kind: str,
        assignments: Mapping[int, Sequence[int]],
        uavs: Mapping[int, UAVState],
        rng: random.Random,
    ):
        """Yield candidate assignments of one neighbourhood type, in random order."""
        uav_ids = sorted(uavs)
        if kind == "relocate":
            yield from self._relocations(assignments, uav_ids, rng)
        elif kind == "swap":
            yield from self._swaps(assignments, uav_ids, rng)
        else:
            yield from self._sequences(assignments, uav_ids, rng)

    @staticmethod
    def _clone(assignments: Mapping[int, Sequence[int]]) -> dict[int, list[int]]:
        return {int(uid): list(ids) for uid, ids in assignments.items()}

    def _relocations(self, assignments, uav_ids, rng):
        """Move one task from one UAV to another (at every insertion position)."""
        moves: list[tuple[int, int, int, int]] = []
        for source in uav_ids:
            for position, _ in enumerate(assignments.get(source, ())):
                for target in uav_ids:
                    if target == source:
                        continue
                    length = len(assignments.get(target, ()))
                    for insert_at in range(length + 1):
                        moves.append((source, position, target, insert_at))
        rng.shuffle(moves)
        for source, position, target, insert_at in moves:
            candidate = self._clone(assignments)
            if position >= len(candidate[source]):
                continue
            task_id = candidate[source].pop(position)
            candidate.setdefault(target, []).insert(insert_at, task_id)
            yield candidate

    def _swaps(self, assignments, uav_ids, rng):
        """Exchange one task between two different UAVs."""
        moves: list[tuple[int, int, int, int]] = []
        for i, first in enumerate(uav_ids):
            for second in uav_ids[i + 1:]:
                for a in range(len(assignments.get(first, ()))):
                    for b in range(len(assignments.get(second, ()))):
                        moves.append((first, a, second, b))
        rng.shuffle(moves)
        for first, a, second, b in moves:
            candidate = self._clone(assignments)
            if a >= len(candidate[first]) or b >= len(candidate[second]):
                continue
            candidate[first][a], candidate[second][b] = (
                candidate[second][b], candidate[first][a]
            )
            yield candidate

    def _sequences(self, assignments, uav_ids, rng):
        """Reorder one UAV's own queue (adjacent and random transpositions)."""
        moves: list[tuple[int, int, int]] = []
        for uid in uav_ids:
            queue = list(assignments.get(uid, ()))
            for a in range(len(queue)):
                for b in range(a + 1, len(queue)):
                    moves.append((uid, a, b))
        rng.shuffle(moves)
        for uid, a, b in moves:
            candidate = self._clone(assignments)
            queue = candidate[uid]
            if b >= len(queue):
                continue
            queue[a], queue[b] = queue[b], queue[a]
            yield candidate

    # ------------------------------------------------------------------ #
    # optional: re-score with real planned paths
    # ------------------------------------------------------------------ #
    def _evaluate_planned(
        self,
        assignments: Mapping[int, Sequence[int]],
        uavs: Mapping[int, UAVState],
        tasks: Mapping[int, Task],
    ) -> tuple[float, dict[str, float]] | None:
        """Re-score the winning assignment with the Stage-4 `PathPlanner`.

        Deliberately run ONCE, on the winner only: a planned evaluation costs seconds
        per task, so using it inside the search would make the dataset unbuildable.
        Recording it alongside the surrogate score is what makes the size of the
        approximation measurable.
        """
        planner = self.path_planner
        if planner is None:
            return None
        config = self.assignment_config
        energies: list[float] = []
        risk_samples: list[float] = []
        finish = 0.0
        late = 0
        failures = 0

        for uid in sorted(assignments):
            uav = uavs[uid]
            clock = 0.0
            for task_id in assignments[uid]:
                task = tasks[int(task_id)]
                plan = planner.plan(uav, task, start_energy_wh=uav.battery.capacity_wh)
                if not plan.feasible:
                    failures += 1
                    continue
                depart = max(clock, task.release_time)
                arrive = depart + plan.duration_out_s
                clock = depart + plan.duration_total_s + self._turnaround(
                    plan.energy_total_wh
                )
                energies.append(plan.energy_total_wh)
                usable = max(1e-9, uav.battery.usable_energy(include_reserve=False))
                risk_samples.append(min(1.0, plan.energy_total_wh / usable))
                if arrive > task.deadline:
                    late += 1
                finish = max(finish, clock)
                if not config.recharge_at_depot:
                    break      # a single-charge chain is not modelled in this pass

        counts = [len(list(assignments.get(uid, ()))) for uid in sorted(uavs)]
        terms = {
            "total_energy_wh": float(sum(energies)),
            "completion_time_s": float(finish),
            "workload_imbalance": float(np.std(counts)) if len(counts) > 1 else 0.0,
            "battery_risk": float(np.mean(risk_samples)) if risk_samples else 0.0,
            "deadline_violations": float(late),
            "unassigned": float(failures),
        }
        return self.config.objective.total(terms), terms

    def __repr__(self) -> str:
        return (
            f"ExpertSolver(init={self.config.init_strategy}, "
            f"neighbourhoods={list(self.config.neighbourhoods)}, "
            f"budget={self.config.time_budget_s:g}s, eval={self.config.evaluation})"
        )
