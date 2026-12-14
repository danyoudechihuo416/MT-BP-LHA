"""
task_planning/multi_uav_manager.py
----------------------------------
Fleet-level view over many `UAVState` objects.

Stage      : 3
Status     : IMPLEMENTED.

`MultiUAVManager` is the counterpart of `TaskManager`: one owner for the fleet, one
place that answers "which UAVs could take this task" and "how balanced is the
workload". It holds no assignment policy either -- `assignment.py` asks it for
candidates and hands back an `Allocation`.

This is also where the Stage-2 connection lives in aggregate form:
`feasible_for()` runs both hard checks (payload capacity, battery return
feasibility) for every UAV against one task and returns the full explanation, not
just a boolean, so that an unassignable task can be reported with a reason.
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from uav.energy_model import EnergyModel
from uav.uav_state import MissionState, UAVState

__all__ = ["MultiUAVManager"]

FloatArray = NDArray[np.float64]


class MultiUAVManager:
    """Container and aggregate view for the whole UAV fleet."""

    def __init__(self, uavs: Sequence[UAVState]) -> None:
        self.uavs: dict[int, UAVState] = {}
        for uav in uavs:
            if uav.uav_id in self.uavs:
                raise ValueError(f"duplicate uav_id {uav.uav_id}")
            self.uavs[uav.uav_id] = uav

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "MultiUAVManager":
        return cls(UAVState.fleet_from_config(cfg))

    # ------------------------------------------------------------------ #
    # container behaviour
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.uavs)

    def __iter__(self) -> Iterator[UAVState]:
        return iter(self.uavs.values())

    def __getitem__(self, uav_id: int) -> UAVState:
        return self.uavs[uav_id]

    def __contains__(self, uav_id: object) -> bool:
        return uav_id in self.uavs

    def get(self, uav_id: int) -> UAVState:
        if uav_id not in self.uavs:
            raise KeyError(f"unknown UAV {uav_id}")
        return self.uavs[uav_id]

    @property
    def fleet_size(self) -> int:
        return len(self.uavs)

    @property
    def ids(self) -> list[int]:
        return sorted(self.uavs)

    # ------------------------------------------------------------------ #
    # views
    # ------------------------------------------------------------------ #
    @property
    def available(self) -> list[UAVState]:
        """UAVs that may receive a new task (idle or charging at a depot)."""
        return [u for u in self.uavs.values() if u.is_available]

    @property
    def busy(self) -> list[UAVState]:
        return [u for u in self.uavs.values() if not u.is_available]

    def by_state(self, state: MissionState) -> list[UAVState]:
        return [u for u in self.uavs.values() if u.mission_state is state]

    @property
    def depots(self) -> list[FloatArray]:
        """Unique home bases in the fleet."""
        seen: list[FloatArray] = []
        for uav in self.uavs.values():
            if not any(np.allclose(uav.home_base, base) for base in seen):
                seen.append(uav.home_base.copy())
        return seen

    def nearest_to(self, position: Sequence[float],
                   candidates: Sequence[UAVState] | None = None) -> UAVState | None:
        """The UAV whose current position is closest to `position`."""
        pool = list(self.uavs.values() if candidates is None else candidates)
        if not pool:
            return None
        target = np.asarray(position, dtype=np.float64)
        return min(pool, key=lambda u: float(np.linalg.norm(u.position - target)))

    # ------------------------------------------------------------------ #
    # the Stage-2 connection, fleet-wide
    # ------------------------------------------------------------------ #
    def feasible_for(
        self,
        task: Any,
        energy_model: EnergyModel,
        wind: Any = None,
        extra_reserve_wh: float = 0.0,
        unload_time: float | None = None,
        candidates: Sequence[UAVState] | None = None,
    ) -> list[Any]:
        """Run the capacity + battery checks for every candidate UAV on one task.

        Returns one `FeasibilityCheck` per candidate (feasible or not), so callers
        can both pick a winner and explain the losers.
        """
        from .assignment import check_task_feasibility

        pool = list(self.available if candidates is None else candidates)
        return [
            check_task_feasibility(
                uav, task, energy_model,
                wind=wind,
                extra_reserve_wh=extra_reserve_wh,
                unload_time=unload_time,
            )
            for uav in pool
        ]

    # ------------------------------------------------------------------ #
    # fleet operations
    # ------------------------------------------------------------------ #
    def assign(self, allocation: Any) -> None:
        """Push an `Allocation`'s task lists onto the UAV states."""
        for uav in self.uavs.values():
            uav.assign(allocation.assignments.get(uav.uav_id, []))

    def recharge_all(self) -> None:
        for uav in self.uavs.values():
            uav.battery.recharge(to_full=True)

    def reset(self) -> None:
        """Send everyone home, full battery, empty bay, cleared telemetry."""
        for uav in self.uavs.values():
            uav.position = uav.home_base.copy()
            uav.velocity = np.zeros(3, dtype=np.float64)
            uav.payload.parcels.clear()
            uav.battery.reset(1.0)
            uav.mission_state = MissionState.IDLE
            uav.assigned_tasks = []
            uav.current_task = None
            uav.mission_time = 0.0
            uav.distance_flown = 0.0
            uav.energy_used_wh = 0.0
            uav.completed_deliveries = 0
            uav.battery_violations = 0

    # ------------------------------------------------------------------ #
    # aggregate metrics
    # ------------------------------------------------------------------ #
    @property
    def total_energy_used(self) -> float:
        return float(sum(u.energy_used_wh for u in self.uavs.values()))

    @property
    def total_distance_flown(self) -> float:
        return float(sum(u.distance_flown for u in self.uavs.values()))

    @property
    def total_deliveries(self) -> int:
        return int(sum(u.completed_deliveries for u in self.uavs.values()))

    @property
    def battery_violations(self) -> int:
        return int(sum(u.battery_violations for u in self.uavs.values()))

    @property
    def makespan(self) -> float:
        """Longest individual mission time, s -- the fleet finishes when it does."""
        if not self.uavs:
            return 0.0
        return max(u.mission_time for u in self.uavs.values())

    @property
    def mean_soc(self) -> float:
        if not self.uavs:
            return 0.0
        return float(np.mean([u.soc for u in self.uavs.values()]))

    def workload(self) -> dict[int, int]:
        """Assigned task count per UAV."""
        return {uid: len(u.assigned_tasks) for uid, u in self.uavs.items()}

    def workload_imbalance(self) -> float:
        """Population std-dev of the per-UAV task count. 0 = perfectly balanced."""
        counts = list(self.workload().values())
        if len(counts) < 2:
            return 0.0
        return float(np.std(counts))

    def to_tokens(self) -> FloatArray:
        """Stacked UAV tokens, shape (fleet_size, uav_feature_dim)."""
        if not self.uavs:
            return np.zeros((0, 9), dtype=np.float64)
        return np.stack([self.uavs[uid].to_token() for uid in self.ids], axis=0)

    def summary(self) -> dict[str, Any]:
        return {
            "fleet_size": self.fleet_size,
            "available": len(self.available),
            "depots": [[round(float(v), 2) for v in base] for base in self.depots],
            "workload": self.workload(),
            "workload_imbalance": round(self.workload_imbalance(), 4),
            "mean_soc": round(self.mean_soc, 4),
            "total_energy_used_wh": round(self.total_energy_used, 3),
            "total_distance_flown_m": round(self.total_distance_flown, 2),
            "total_deliveries": self.total_deliveries,
            "battery_violations": self.battery_violations,
            "makespan_s": round(self.makespan, 2),
        }

    def __repr__(self) -> str:
        return (
            f"MultiUAVManager({self.fleet_size} UAVs, "
            f"{len(self.available)} available, mean soc={self.mean_soc:.1%})"
        )
