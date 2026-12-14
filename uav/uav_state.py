"""
uav/uav_state.py
----------------
State of a single UAV: U_i = (position, battery, payload_capacity, ...).

Stage      : 2
Status     : IMPLEMENTED.

`UAVState` owns a `Battery` and a `Payload` and adds the pose, the mission phase
and the telemetry that Stage 12 reports on. It performs no planning: it only
answers "what am I, where am I, what can I still do" and applies the effect of a
leg that someone else decided to fly.

Mission phases
--------------
    IDLE       at a depot, nothing assigned
    DELIVERY   outbound with cargo   -> mass = empty_mass + payload_mass
    UNLOADING  hovering over the drop point
    RETURN     inbound, empty        -> mass = empty_mass
    CHARGING   at a depot, recharging

`current_mass` is always `empty_mass + payload.mass`, so the delivery/return mass
difference is not a special case in the code: unloading the cargo is what makes
the return leg lighter. `mass_mode` maps the phase onto the `loaded` / `empty`
labels used by `planner.common.mass_modes`, which keeps the Stage-4 search-state
discretisation consistent with this model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .battery import Battery, FeasibilityReport
from .payload import Payload

__all__ = ["MissionState", "UAVState", "UAV_TOKEN_FEATURES"]

FloatArray = NDArray[np.float64]

#: Feature order of `UAVState.to_token()`. Must match
#: `task_planning.allocator.uav_feature_dim` in the config.
UAV_TOKEN_FEATURES: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "soc",
    "payload_utilisation",
    "remaining_capacity_kg",
    "assigned_task_count",
    "mission_state_code",
    "distance_to_home_m",
)


class MissionState(Enum):
    """Phase of the delivery cycle. DELIVERY and RETURN are the mass-relevant ones."""

    IDLE = "idle"
    DELIVERY = "delivery"
    UNLOADING = "unloading"
    RETURN = "return"
    CHARGING = "charging"

    @property
    def code(self) -> int:
        """Stable integer encoding for the Transformer token."""
        return list(MissionState).index(self)

    @property
    def carries_cargo(self) -> bool:
        """Whether cargo is expected on board during this phase."""
        return self in (MissionState.DELIVERY, MissionState.UNLOADING)


@dataclass
class UAVState:
    """Full state of one UAV."""

    uav_id: int
    position: FloatArray
    home_base: FloatArray
    empty_mass: float
    battery: Battery
    payload: Payload
    velocity: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    mission_state: MissionState = MissionState.IDLE
    assigned_tasks: list[int] = field(default_factory=list)
    current_task: int | None = None
    # telemetry, accumulated by `apply_leg()`
    mission_time: float = 0.0
    distance_flown: float = 0.0
    energy_used_wh: float = 0.0
    completed_deliveries: int = 0
    battery_violations: int = 0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.home_base = np.asarray(self.home_base, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        if self.empty_mass <= 0.0:
            raise ValueError(f"empty_mass must be positive, got {self.empty_mass}")

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        uav_id: int = 0,
        home_base: Sequence[float] | None = None,
        position: Sequence[float] | None = None,
    ) -> "UAVState":
        """Build one UAV from the config. Accepts the whole config or its `uav` section."""
        uav_cfg = cfg["uav"] if "uav" in cfg else cfg
        depots = uav_cfg.get("depots", {})
        positions = list(depots.get("positions", [[0.0, 0.0, 0.0]]))
        pad_altitude = float(depots.get("pad_altitude", 0.0))

        if home_base is None:
            base = list(positions[uav_id % len(positions)])
            base[2] = float(base[2]) + pad_altitude
        else:
            base = list(home_base)

        return cls(
            uav_id=int(uav_id),
            position=np.asarray(position if position is not None else base,
                                dtype=np.float64),
            home_base=np.asarray(base, dtype=np.float64),
            empty_mass=float(uav_cfg["airframe"]["empty_mass"]),
            battery=Battery.from_config(uav_cfg["battery"]),
            payload=Payload.from_config(uav_cfg["payload"]),
        )

    @classmethod
    def fleet_from_config(cls, cfg: Mapping[str, Any]) -> list["UAVState"]:
        """Build the whole fleet, round-robin over the configured depots."""
        uav_cfg = cfg["uav"] if "uav" in cfg else cfg
        count = int(uav_cfg["fleet_size"])
        return [cls.from_config(uav_cfg, uav_id=i) for i in range(count)]

    # ------------------------------------------------------------------ #
    # the quantities the rest of the system asks for
    # ------------------------------------------------------------------ #
    @property
    def battery_capacity(self) -> float:
        """Nameplate battery capacity, Wh."""
        return self.battery.capacity_wh

    @property
    def remaining_energy(self) -> float:
        """Energy on board, Wh."""
        return self.battery.remaining_energy

    @property
    def soc(self) -> float:
        return self.battery.soc

    @property
    def payload_weight(self) -> float:
        """Cargo mass currently on board, kg."""
        return self.payload.mass

    @property
    def maximum_payload(self) -> float:
        """Platform payload capacity, kg."""
        return self.payload.capacity

    @property
    def current_mass(self) -> float:
        """Physical total mass now: m = empty_mass + payload_mass."""
        return self.empty_mass + self.payload.mass

    @property
    def return_mass(self) -> float:
        """Mass on the return leg: the cargo is gone, so m = empty_mass."""
        return self.empty_mass

    def delivery_mass(self, cargo_weight: float | None = None) -> float:
        """Mass on a delivery leg carrying `cargo_weight` (default: what is on board)."""
        if cargo_weight is None:
            return self.current_mass
        if cargo_weight < 0.0:
            raise ValueError(f"cargo_weight must be >= 0, got {cargo_weight}")
        return self.empty_mass + float(cargo_weight)

    @property
    def mass_mode(self) -> str:
        """`loaded` / `empty`, matching `planner.common.mass_modes`."""
        return "loaded" if self.payload.mass > 1e-9 else "empty"

    @property
    def is_carrying_payload(self) -> bool:
        return self.payload.mass > 1e-9

    @property
    def distance_to_home(self) -> float:
        return float(np.linalg.norm(self.position - self.home_base))

    @property
    def is_at_home(self) -> bool:
        return self.distance_to_home < 1.0

    @property
    def is_available(self) -> bool:
        """Idle or charging at a depot, so a new task may be assigned."""
        return self.mission_state in (MissionState.IDLE, MissionState.CHARGING)

    # ------------------------------------------------------------------ #
    # capability checks (no planning, just feasibility)
    # ------------------------------------------------------------------ #
    def can_carry(self, weight: float) -> bool:
        return self.payload.can_carry(weight)

    def check_energy_feasible(
        self,
        energy_out_wh: float,
        energy_return_wh: float,
        extra_reserve_wh: float = 0.0,
    ) -> FeasibilityReport:
        """Delegate the E_out + E_return + E_reserve <= E_available test."""
        return self.battery.check_feasible(
            energy_out_wh, energy_return_wh, extra_reserve_wh
        )

    # ------------------------------------------------------------------ #
    # mission-phase transitions
    # ------------------------------------------------------------------ #
    def assign(self, task_ids: Sequence[int]) -> None:
        self.assigned_tasks = [int(t) for t in task_ids]

    def begin_delivery(self, task_id: int | None = None) -> None:
        if not self.is_carrying_payload:
            raise ValueError(
                f"UAV {self.uav_id}: cannot start a delivery leg with an empty bay"
            )
        self.current_task = None if task_id is None else int(task_id)
        self.mission_state = MissionState.DELIVERY

    def begin_unload(self) -> None:
        self.mission_state = MissionState.UNLOADING

    def unload(self, parcel_id: int | None = None) -> float:
        """Release cargo. This is what makes the following return leg lighter."""
        released = self.payload.unload(parcel_id)
        if released > 0.0:
            self.completed_deliveries += 1
        if self.current_task is not None and self.current_task in self.assigned_tasks:
            self.assigned_tasks.remove(self.current_task)
        self.current_task = None
        return released

    def begin_return(self) -> None:
        self.mission_state = MissionState.RETURN

    def arrive_home(self) -> None:
        self.position = self.home_base.copy()
        self.velocity = np.zeros(3, dtype=np.float64)
        if self.battery.below_landing_threshold:
            self.battery_violations += 1
        self.mission_state = MissionState.IDLE

    def start_charging(self) -> None:
        self.mission_state = MissionState.CHARGING

    def finish_charging(self) -> None:
        self.battery.recharge(to_full=True)
        self.mission_state = MissionState.IDLE

    # ------------------------------------------------------------------ #
    # applying a flown leg
    # ------------------------------------------------------------------ #
    def apply_leg(
        self,
        destination: Sequence[float],
        energy_wh: float,
        duration_s: float,
        distance_m: float | None = None,
    ) -> None:
        """Move to `destination`, draw the energy, accumulate the telemetry.

        The caller (Stage 4/5) decides the path and its cost; this method only
        records the consequences.
        """
        target = np.asarray(destination, dtype=np.float64).reshape(3)
        travelled = (
            float(np.linalg.norm(target - self.position))
            if distance_m is None
            else float(distance_m)
        )
        draw = self.battery.consume_energy(energy_wh)
        if draw.shortfall_wh > 1e-9:
            self.battery_violations += 1
        self.position = target
        self.velocity = np.zeros(3, dtype=np.float64)
        self.mission_time += float(duration_s)
        self.distance_flown += travelled
        self.energy_used_wh += draw.consumed_wh

    def hover(self, duration_s: float, energy_wh: float) -> None:
        """Spend time on station (unloading) without moving."""
        draw = self.battery.consume_energy(energy_wh)
        if draw.shortfall_wh > 1e-9:
            self.battery_violations += 1
        self.mission_time += float(duration_s)
        self.energy_used_wh += draw.consumed_wh

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_token(self) -> FloatArray:
        """Feature vector for the task-planning Transformer (Stage 7).

        Order is `UAV_TOKEN_FEATURES`; raw units, normalisation belongs to the
        dataset so that the same state yields the same token everywhere.
        """
        return np.array(
            [
                self.position[0],
                self.position[1],
                self.position[2],
                self.soc,
                self.payload.utilisation,
                self.payload.remaining_capacity,
                float(len(self.assigned_tasks)),
                float(self.mission_state.code),
                self.distance_to_home,
            ],
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "uav_id": self.uav_id,
            "position": [round(float(v), 2) for v in self.position],
            "home_base": [round(float(v), 2) for v in self.home_base],
            "mission_state": self.mission_state.value,
            "mass_mode": self.mass_mode,
            "empty_mass": round(self.empty_mass, 3),
            "current_mass": round(self.current_mass, 3),
            "payload": self.payload.as_dict(),
            "battery": self.battery.as_dict(),
            "assigned_tasks": list(self.assigned_tasks),
            "telemetry": {
                "mission_time_s": round(self.mission_time, 2),
                "distance_flown_m": round(self.distance_flown, 2),
                "energy_used_wh": round(self.energy_used_wh, 3),
                "completed_deliveries": self.completed_deliveries,
                "battery_violations": self.battery_violations,
            },
        }

    def __repr__(self) -> str:
        return (
            f"UAVState(#{self.uav_id}, {self.mission_state.value}, "
            f"m={self.current_mass:.2f} kg, soc={self.soc:.1%})"
        )
