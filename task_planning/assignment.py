"""
task_planning/assignment.py
---------------------------
Rule-based multi-UAV task assignment -- the Stage-3 baseline.

Stage      : 3  (rule baseline)  /  12  (the `rule_based` comparison arm)
Status     : IMPLEMENTED. Contains NO learning of any kind, by design.

Three things live here:

  1. `check_task_feasibility()` -- the connection to Stage 2. For one (UAV, task)
     pair it runs both hard checks and returns the full explanation:
        payload capacity   task weight fits the bay
        battery            E_out + E_hover + E_return + E_reserve <= E_available
     plus the soft deadline check. Every strategy uses this same function, so the
     rule baseline and the Stage-7 Transformer are judged under identical rules.

  2. `BaseAssignment` -- the abstract interface, and the shared greedy loop. A
     strategy only decides *which task to place next* and *which UAV gets it*;
     the bookkeeping (sequential trip simulation, rejection reasons) is shared.

  3. Three concrete strategies, selected by `task_planning.rule_based.strategy`:
        greedy_nearest    urgency order, nearest feasible UAV      <- default
        greedy_priority   priority order, earliest-available UAV
        round_robin       id order, next UAV in rotation

Trip model
----------
Stage 3 has no path planner yet, so distances and energies are straight-line
estimates from `EnergyModel`, and every task is one out-and-back trip from the
UAV's home depot:

    depot -> drop  (m = m_u + w)   hover/unload   drop -> depot  (m = m_u)

With `execution.recharge_at_depot` the battery is topped up between trips, so
battery feasibility is a per-trip test while the accumulated quantity across a
UAV's task list is *time*. That is what makes deadlines and makespan the binding
constraints here, and it is deliberately the pessimistic-distance case: Stage 4
replaces the straight lines with real paths, which can only make legs longer.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from uav.battery import Battery
from uav.energy_model import EnergyModel
from uav.uav_state import UAVState

from .task import Task

__all__ = [
    "Allocation",
    "AssignmentConfig",
    "BaseAssignment",
    "FeasibilityCheck",
    "GreedyNearestAssignment",
    "GreedyPriorityAssignment",
    "RoundRobinAssignment",
    "TripPlan",
    "build_assigner",
    "check_task_feasibility",
    "score_allocation",
]

STRATEGIES = ("greedy_nearest", "greedy_priority", "round_robin")
TIE_BREAKERS = ("lowest_load", "earliest_ready", "lowest_id")


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AssignmentConfig:
    """Parameters of the rule baseline (`task_planning.rule_based` + a few others)."""

    strategy: str = "greedy_nearest"
    respect_capacity: bool = True
    respect_battery: bool = True
    respect_deadline: bool = False
    tie_breaker: str = "lowest_load"
    unload_time: float = 20.0
    reload_time: float = 60.0
    recharge_at_depot: bool = True
    recharge_power_w: float = 1500.0
    extra_reserve_wh: float = 0.0
    allow_multi_trip: bool = True

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"unknown strategy {self.strategy!r}, expected one of {STRATEGIES}"
            )
        if self.tie_breaker not in TIE_BREAKERS:
            raise ValueError(
                f"unknown tie_breaker {self.tie_breaker!r}, expected one of {TIE_BREAKERS}"
            )
        if self.unload_time < 0.0 or self.reload_time < 0.0:
            raise ValueError("unload_time / reload_time must be >= 0")
        if self.extra_reserve_wh < 0.0:
            raise ValueError("extra_reserve_wh must be >= 0")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], strategy: str | None = None) -> "AssignmentConfig":
        """Build from the whole config, pulling the pieces from their own sections."""
        rule = dict(cfg.get("task_planning", {}).get("rule_based", {}) or {})
        payload = dict(cfg.get("uav", {}).get("payload", {}) or {})
        battery = dict(cfg.get("uav", {}).get("battery", {}) or {})
        execution = dict(cfg.get("execution", {}) or {})
        constraint = dict(
            cfg.get("planner", {}).get("battery_constraint", {}) or {}
        )
        return cls(
            strategy=str(strategy or rule.get("strategy", "greedy_nearest")),
            respect_capacity=bool(rule.get("respect_capacity", True)),
            respect_battery=bool(rule.get("respect_battery", True)),
            respect_deadline=bool(rule.get("respect_deadline", False)),
            tie_breaker=str(rule.get("tie_breaker", "lowest_load")),
            unload_time=float(payload.get("unload_time", 20.0)),
            reload_time=float(payload.get("reload_time", 60.0)),
            recharge_at_depot=bool(execution.get("recharge_at_depot", True)),
            recharge_power_w=float(battery.get("recharge_power_w", 1500.0)),
            extra_reserve_wh=float(constraint.get("extra_reserve_wh", 0.0)),
            allow_multi_trip=bool(execution.get("allow_multi_trip", True)),
        )


# --------------------------------------------------------------------------- #
# the Stage-2 connection
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeasibilityCheck:
    """Whether one UAV may take one task, and why not if it may not."""

    uav_id: int
    task_id: int
    capacity_ok: bool
    battery_ok: bool
    deadline_ok: bool
    energy_out_wh: float
    energy_hover_wh: float
    energy_return_wh: float
    energy_margin_wh: float
    distance_out_m: float
    duration_out_s: float
    duration_total_s: float
    arrival_time: float
    reason: str

    @property
    def feasible(self) -> bool:
        """Hard constraints only. The deadline is reported but never hard-blocks."""
        return self.capacity_ok and self.battery_ok

    def __bool__(self) -> bool:
        return self.feasible

    @property
    def energy_total_wh(self) -> float:
        return self.energy_out_wh + self.energy_hover_wh + self.energy_return_wh

    def as_dict(self) -> dict[str, Any]:
        return {
            "uav_id": self.uav_id,
            "task_id": self.task_id,
            "feasible": self.feasible,
            "capacity_ok": self.capacity_ok,
            "battery_ok": self.battery_ok,
            "deadline_ok": self.deadline_ok,
            "energy_out_wh": round(self.energy_out_wh, 3),
            "energy_hover_wh": round(self.energy_hover_wh, 3),
            "energy_return_wh": round(self.energy_return_wh, 3),
            "energy_total_wh": round(self.energy_total_wh, 3),
            "energy_margin_wh": round(self.energy_margin_wh, 3),
            "distance_out_m": round(self.distance_out_m, 2),
            "arrival_time_s": round(self.arrival_time, 2),
            "reason": self.reason,
        }


def check_task_feasibility(
    uav: UAVState,
    task: Task,
    energy_model: EnergyModel,
    wind: Any = None,
    extra_reserve_wh: float = 0.0,
    unload_time: float | None = None,
    origin: Sequence[float] | None = None,
    available_energy_wh: float | None = None,
    available_at: float = 0.0,
    respect_capacity: bool = True,
    respect_battery: bool = True,
) -> FeasibilityCheck:
    """Run the payload-capacity and battery-return checks for one (UAV, task) pair.

    `origin` defaults to the UAV's current position and `available_energy_wh` to
    its current charge, so the plain call answers "can this UAV, as it stands
    right now, do this task". A sequential planner passes both explicitly to ask
    about a future trip.
    """
    start = uav.position if origin is None else np.asarray(origin, dtype=np.float64)
    hover_seconds = uav.payload.unload_time if unload_time is None else float(unload_time)

    capacity_ok = (not respect_capacity) or uav.can_carry(task.payload_weight)

    delivery_mass = uav.delivery_mass(task.payload_weight)
    out = energy_model.edge_energy(start, task.location, delivery_mass, wind)
    hover_wh = energy_model.hover_energy(delivery_mass, hover_seconds, carrying_payload=True)
    back = energy_model.edge_energy(task.location, uav.home_base, uav.return_mass, wind)

    if available_energy_wh is None:
        battery = uav.battery
    else:
        # A read-only view of the battery at a hypothetical charge level, so the
        # feasibility formula lives in exactly one place.
        battery = Battery(
            capacity_wh=uav.battery.capacity_wh,
            energy_wh=float(np.clip(available_energy_wh, 0.0, uav.battery.capacity_wh)),
            reserve_soc=uav.battery.reserve_soc,
            min_landing_soc=uav.battery.min_landing_soc,
            recharge_power_w=uav.battery.recharge_power_w,
        )
    report = battery.check_feasible(
        out.energy_wh + hover_wh, back.energy_wh, extra_reserve_wh
    )
    battery_ok = (not respect_battery) or bool(report)

    arrival = float(available_at) + out.duration_s
    deadline_ok = arrival <= task.deadline
    duration_total = out.duration_s + hover_seconds + back.duration_s

    if not capacity_ok:
        reason = (
            f"payload {task.payload_weight:.2f} kg exceeds the free capacity "
            f"{uav.payload.remaining_capacity:.2f} kg"
        )
    elif not battery_ok:
        reason = f"battery: {report.reason} (margin {report.margin_wh:.1f} Wh)"
    elif not deadline_ok:
        reason = f"feasible but arrives {arrival - task.deadline:.0f} s late"
    else:
        reason = "ok"

    return FeasibilityCheck(
        uav_id=uav.uav_id,
        task_id=task.task_id,
        capacity_ok=capacity_ok,
        battery_ok=battery_ok,
        deadline_ok=deadline_ok,
        energy_out_wh=out.energy_wh,
        energy_hover_wh=hover_wh,
        energy_return_wh=back.energy_wh,
        energy_margin_wh=report.margin_wh,
        distance_out_m=out.distance_m,
        duration_out_s=out.duration_s,
        duration_total_s=duration_total,
        arrival_time=arrival,
        reason=reason,
    )


# --------------------------------------------------------------------------- #
# result types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TripPlan:
    """One planned out-and-back trip."""

    task_id: int
    uav_id: int
    depart_at: float
    arrive_at: float
    return_at: float
    energy_out_wh: float
    energy_hover_wh: float
    energy_return_wh: float
    distance_out_m: float
    payload_weight: float
    meets_deadline: bool

    @property
    def energy_total_wh(self) -> float:
        return self.energy_out_wh + self.energy_hover_wh + self.energy_return_wh

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "uav_id": self.uav_id,
            "depart_at_s": round(self.depart_at, 1),
            "arrive_at_s": round(self.arrive_at, 1),
            "return_at_s": round(self.return_at, 1),
            "energy_total_wh": round(self.energy_total_wh, 2),
            "distance_out_m": round(self.distance_out_m, 1),
            "payload_weight_kg": round(self.payload_weight, 2),
            "meets_deadline": self.meets_deadline,
        }


@dataclass
class Allocation:
    """The assignment result: pi = {uav_id -> ordered task ids}."""

    assignments: dict[int, list[int]] = field(default_factory=dict)
    unassigned: list[int] = field(default_factory=list)
    rejections: dict[int, str] = field(default_factory=dict)
    trips: list[TripPlan] = field(default_factory=list)
    strategy: str = "greedy_nearest"

    # ------------------------------------------------------------------ #
    @property
    def assigned_count(self) -> int:
        return sum(len(v) for v in self.assignments.values())

    @property
    def task_count(self) -> int:
        return self.assigned_count + len(self.unassigned)

    @property
    def assignment_rate(self) -> float:
        return self.assigned_count / self.task_count if self.task_count else 0.0

    def uav_of(self, task_id: int) -> int | None:
        for uav_id, tasks in self.assignments.items():
            if task_id in tasks:
                return uav_id
        return None

    def trips_of(self, uav_id: int) -> list[TripPlan]:
        return [t for t in self.trips if t.uav_id == uav_id]

    def trip_for(self, task_id: int) -> TripPlan | None:
        for trip in self.trips:
            if trip.task_id == task_id:
                return trip
        return None

    @property
    def total_energy_wh(self) -> float:
        return float(sum(t.energy_total_wh for t in self.trips))

    @property
    def makespan(self) -> float:
        return max((t.return_at for t in self.trips), default=0.0)

    @property
    def deadline_violations(self) -> int:
        return sum(1 for t in self.trips if not t.meets_deadline)

    def workload(self) -> dict[int, int]:
        return {uav_id: len(tasks) for uav_id, tasks in self.assignments.items()}

    def workload_imbalance(self) -> float:
        counts = list(self.workload().values())
        if len(counts) < 2:
            return 0.0
        return float(np.std(counts))

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "assignments": {int(k): list(v) for k, v in self.assignments.items()},
            "unassigned": list(self.unassigned),
            "rejections": {int(k): v for k, v in self.rejections.items()},
            "assigned_count": self.assigned_count,
            "assignment_rate": round(self.assignment_rate, 4),
            "total_energy_wh": round(self.total_energy_wh, 2),
            "makespan_s": round(self.makespan, 1),
            "deadline_violations": self.deadline_violations,
            "workload": self.workload(),
            "workload_imbalance": round(self.workload_imbalance(), 4),
            "trips": [t.as_dict() for t in self.trips],
        }

    def format_table(self) -> str:
        """Human-readable assignment plan, used by `main.py allocate`."""
        lines: list[str] = []
        lines.append(f"strategy = {self.strategy}   "
                     f"assigned {self.assigned_count}/{self.task_count}   "
                     f"energy {self.total_energy_wh:.1f} Wh   "
                     f"makespan {self.makespan / 60:.1f} min")
        lines.append("")
        for uav_id in sorted(self.assignments):
            tasks = self.assignments[uav_id]
            if not tasks:
                lines.append(f"  UAV {uav_id}: (idle)")
                continue
            chain = " -> ".join(f"Task{t}" for t in tasks)
            energy = sum(t.energy_total_wh for t in self.trips_of(uav_id))
            busy = max((t.return_at for t in self.trips_of(uav_id)), default=0.0)
            lines.append(f"  UAV {uav_id}: {chain}")
            lines.append(f"          {len(tasks)} task(s), {energy:.1f} Wh, "
                         f"busy until {busy / 60:.1f} min")
        if self.unassigned:
            lines.append("")
            lines.append("  unassigned:")
            for task_id in self.unassigned:
                lines.append(f"    Task{task_id}: {self.rejections.get(task_id, 'no reason')}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Allocation({self.strategy}, {self.assigned_count}/{self.task_count} "
            f"assigned, {self.total_energy_wh:.0f} Wh)"
        )


# --------------------------------------------------------------------------- #
# strategies
# --------------------------------------------------------------------------- #
@dataclass
class _UAVLedger:
    """Virtual state of one UAV while the assignment is being built."""

    uav: UAVState
    ready_at: float = 0.0
    energy_wh: float = 0.0
    task_count: int = 0

    @property
    def position(self) -> np.ndarray:
        # Every trip starts and ends at the depot in the Stage-3 trip model.
        return self.uav.home_base


class BaseAssignment(abc.ABC):
    """Interface every assignment strategy implements, plus the shared loop."""

    name: str = "base"

    def __init__(
        self,
        config: AssignmentConfig,
        energy_model: EnergyModel,
        wind: Any = None,
    ) -> None:
        self.config = config
        self.energy_model = energy_model
        self.wind = wind

    # -- strategy hooks -------------------------------------------------- #
    @abc.abstractmethod
    def order_tasks(self, tasks: Sequence[Task]) -> list[Task]:
        """The order in which tasks are placed."""

    @abc.abstractmethod
    def select(
        self,
        task: Task,
        candidates: Sequence[tuple[_UAVLedger, FeasibilityCheck]],
    ) -> tuple[_UAVLedger, FeasibilityCheck]:
        """Pick the winning UAV among the feasible candidates."""

    # -- shared machinery ------------------------------------------------ #
    def assign(
        self,
        fleet: Any,
        tasks: Sequence[Task],
        now: float = 0.0,
    ) -> Allocation:
        """Build an allocation. `fleet` is a MultiUAVManager or a UAVState sequence."""
        uavs = list(fleet)
        ledgers = {
            uav.uav_id: _UAVLedger(uav=uav, ready_at=max(now, uav.mission_time),
                                   energy_wh=uav.remaining_energy)
            for uav in uavs
        }
        allocation = Allocation(
            assignments={uav.uav_id: [] for uav in uavs},
            strategy=self.config.strategy,
        )

        for task in self.order_tasks(tasks):
            candidates: list[tuple[_UAVLedger, FeasibilityCheck]] = []
            best_rejection: FeasibilityCheck | None = None

            for ledger in ledgers.values():
                if ledger.task_count >= 1 and not self.config.allow_multi_trip:
                    continue
                depart = max(ledger.ready_at, task.release_time)
                check = check_task_feasibility(
                    uav=ledger.uav,
                    task=task,
                    energy_model=self.energy_model,
                    wind=self.wind,
                    extra_reserve_wh=self.config.extra_reserve_wh,
                    unload_time=self.config.unload_time,
                    origin=ledger.position,
                    available_energy_wh=ledger.energy_wh,
                    available_at=depart,
                    respect_capacity=self.config.respect_capacity,
                    respect_battery=self.config.respect_battery,
                )
                if check.feasible and (check.deadline_ok or not self.config.respect_deadline):
                    candidates.append((ledger, check))
                elif best_rejection is None or (
                    # Prefer the most informative rejection: one where the cargo
                    # fitted, so the reason names the real blocker.
                    check.capacity_ok and not best_rejection.capacity_ok
                ):
                    best_rejection = check

            if not candidates:
                allocation.unassigned.append(task.task_id)
                allocation.rejections[task.task_id] = (
                    best_rejection.reason if best_rejection else "no UAV available"
                )
                continue

            ledger, check = self.select(task, candidates)
            allocation.assignments[ledger.uav.uav_id].append(task.task_id)

            depart = max(ledger.ready_at, task.release_time)
            arrive = depart + check.duration_out_s
            back = depart + check.duration_total_s
            allocation.trips.append(
                TripPlan(
                    task_id=task.task_id,
                    uav_id=ledger.uav.uav_id,
                    depart_at=depart,
                    arrive_at=arrive,
                    return_at=back,
                    energy_out_wh=check.energy_out_wh,
                    energy_hover_wh=check.energy_hover_wh,
                    energy_return_wh=check.energy_return_wh,
                    distance_out_m=check.distance_out_m,
                    payload_weight=task.payload_weight,
                    meets_deadline=arrive <= task.deadline,
                )
            )
            ledger.task_count += 1
            ledger.ready_at = back + self._turnaround_seconds(check.energy_total_wh)
            ledger.energy_wh = (
                ledger.uav.battery.capacity_wh
                if self.config.recharge_at_depot
                else max(0.0, ledger.energy_wh - check.energy_total_wh)
            )
        return allocation

    def _turnaround_seconds(self, energy_spent_wh: float) -> float:
        """Depot turnaround: reload, plus recharging the energy just spent."""
        turnaround = self.config.reload_time
        if self.config.recharge_at_depot and self.config.recharge_power_w > 0.0:
            turnaround += energy_spent_wh * 3600.0 / self.config.recharge_power_w
        return turnaround

    def _tie_key(self, item: tuple[_UAVLedger, FeasibilityCheck]) -> tuple[float, ...]:
        ledger, check = item
        if self.config.tie_breaker == "lowest_load":
            return (float(ledger.task_count), ledger.ready_at, float(ledger.uav.uav_id))
        if self.config.tie_breaker == "earliest_ready":
            return (ledger.ready_at, float(ledger.task_count), float(ledger.uav.uav_id))
        return (float(ledger.uav.uav_id),)


class GreedyNearestAssignment(BaseAssignment):
    """Urgent tasks first, each to the NEAREST feasible UAV."""

    name = "greedy_nearest"

    def order_tasks(self, tasks: Sequence[Task]) -> list[Task]:
        return sorted(tasks, key=lambda t: (-t.priority, t.deadline, t.task_id))

    def select(
        self,
        task: Task,
        candidates: Sequence[tuple[_UAVLedger, FeasibilityCheck]],
    ) -> tuple[_UAVLedger, FeasibilityCheck]:
        # Distance first -- that is what "nearest UAV" means -- then the tie-breaker.
        return min(
            candidates,
            key=lambda item: (round(item[1].distance_out_m, 3), *self._tie_key(item)),
        )


class GreedyPriorityAssignment(BaseAssignment):
    """Heaviest, highest-priority tasks first, each to the earliest-available UAV."""

    name = "greedy_priority"

    def order_tasks(self, tasks: Sequence[Task]) -> list[Task]:
        return sorted(tasks, key=lambda t: (-t.priority, -t.payload_weight, t.task_id))

    def select(
        self,
        task: Task,
        candidates: Sequence[tuple[_UAVLedger, FeasibilityCheck]],
    ) -> tuple[_UAVLedger, FeasibilityCheck]:
        return min(
            candidates,
            key=lambda item: (item[0].ready_at, item[1].distance_out_m,
                              float(item[0].uav.uav_id)),
        )


class RoundRobinAssignment(BaseAssignment):
    """Tasks in id order, UAVs in rotation -- the fairness reference point."""

    name = "round_robin"

    def __init__(self, config: AssignmentConfig, energy_model: EnergyModel,
                 wind: Any = None) -> None:
        super().__init__(config, energy_model, wind)
        self._cursor = 0

    def order_tasks(self, tasks: Sequence[Task]) -> list[Task]:
        return sorted(tasks, key=lambda t: t.task_id)

    def select(
        self,
        task: Task,
        candidates: Sequence[tuple[_UAVLedger, FeasibilityCheck]],
    ) -> tuple[_UAVLedger, FeasibilityCheck]:
        ordered = sorted(candidates, key=lambda item: item[0].uav.uav_id)
        chosen = ordered[self._cursor % len(ordered)]
        self._cursor += 1
        return chosen


_ASSIGNERS: dict[str, type[BaseAssignment]] = {
    "greedy_nearest": GreedyNearestAssignment,
    "greedy_priority": GreedyPriorityAssignment,
    "round_robin": RoundRobinAssignment,
}


def build_assigner(
    cfg: Mapping[str, Any],
    energy_model: EnergyModel | None = None,
    wind: Any = None,
    strategy: str | None = None,
) -> BaseAssignment:
    """Factory: config (+ optional strategy override) -> assigner instance."""
    config = AssignmentConfig.from_config(cfg, strategy=strategy)
    model = EnergyModel.from_config(cfg) if energy_model is None else energy_model
    return _ASSIGNERS[config.strategy](config, model, wind)


# --------------------------------------------------------------------------- #
# objective
# --------------------------------------------------------------------------- #
def score_allocation(
    allocation: Allocation,
    cfg: Mapping[str, Any],
    task_count: int | None = None,
) -> dict[str, float]:
    """Weighted multi-objective score from `task_planning.objective`.

    Lower is better. `risk` is reported as 0.0 in Stage 3: risk is a property of
    the flown path, and there are no paths until Stage 4 -- it is kept in the
    breakdown so the weight is visible and the term does not appear from nowhere
    later.
    """
    weights = dict(cfg.get("task_planning", {}).get("objective", {}) or {})
    total_tasks = allocation.task_count if task_count is None else int(task_count)

    energy = allocation.total_energy_wh
    makespan = allocation.makespan
    mean_delivery = (
        float(np.mean([t.arrive_at for t in allocation.trips])) if allocation.trips else 0.0
    )
    unbalance = allocation.workload_imbalance()
    missed = allocation.deadline_violations
    unassigned = len(allocation.unassigned)

    terms = {
        "energy_wh": energy,
        "makespan_s": makespan,
        "mean_delivery_time_s": mean_delivery,
        "risk": 0.0,
        "workload_imbalance": unbalance,
        "deadline_violations": float(missed),
        "unassigned": float(unassigned),
    }
    weighted = (
        float(weights.get("w_energy", 1.0)) * energy
        + float(weights.get("w_time", 0.6)) * makespan
        + float(weights.get("w_risk", 0.3)) * 0.0
        + float(weights.get("w_unbalance", 0.2)) * unbalance
        + float(weights.get("w_deadline_penalty", 2.0)) * missed
        + float(weights.get("w_infeasible_penalty", 10.0)) * unassigned
    )
    terms["weighted_total"] = weighted
    terms["assignment_rate"] = (
        allocation.assigned_count / total_tasks if total_tasks else 0.0
    )
    return {k: round(float(v), 4) for k, v in terms.items()}
