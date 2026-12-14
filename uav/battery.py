"""
uav/battery.py
--------------
Battery model and the hard return-feasibility constraint.

Stage      : 2
Status     : IMPLEMENTED.

The constraint this file exists for is

    E_out + E_return + E_reserve  <=  E_available

`E_available` is the energy actually on board *now*, which equals the nameplate
capacity only at full charge -- checking against the nameplate capacity would
declare a half-empty battery feasible, so `check_feasible()` uses the remaining
energy and exposes `against="capacity"` only for planning a fully charged sortie.

Two thresholds, deliberately distinct:

  reserve_soc        planning margin. No mission may be *planned* to dip into it.
  min_landing_soc    violation threshold. Landing below it is recorded as a
                     battery violation in the Stage-12 metrics.

`consume_energy()` never raises for an ordinary over-draw: the simulator needs to
observe and score a violation rather than crash. It returns a report and raises
only for physically meaningless input (negative energy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "Battery",
    "BatteryConfig",
    "EnergyDraw",
    "FeasibilityReport",
]

_EPSILON = 1e-9


@dataclass(frozen=True)
class BatteryConfig:
    """Parameters of the battery (`uav.battery` in YAML)."""

    capacity_wh: float = 520.0
    initial_soc: float = 1.0
    reserve_soc: float = 0.20
    min_landing_soc: float = 0.10
    recharge_power_w: float = 1500.0
    voltage_nominal: float = 44.4

    def __post_init__(self) -> None:
        if self.capacity_wh <= 0.0:
            raise ValueError(f"capacity_wh must be positive, got {self.capacity_wh}")
        for name in ("initial_soc", "reserve_soc", "min_landing_soc"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")
        if self.min_landing_soc > self.reserve_soc + _EPSILON:
            raise ValueError(
                f"min_landing_soc ({self.min_landing_soc}) must not exceed "
                f"reserve_soc ({self.reserve_soc}): the planning margin has to sit "
                "above the violation threshold"
            )
        if self.recharge_power_w < 0.0:
            raise ValueError("recharge_power_w must be >= 0")

    @classmethod
    def from_config(cls, battery_cfg: Mapping[str, Any]) -> "BatteryConfig":
        return cls(
            capacity_wh=float(battery_cfg["capacity_wh"]),
            initial_soc=float(battery_cfg.get("initial_soc", 1.0)),
            reserve_soc=float(battery_cfg.get("reserve_soc", 0.20)),
            min_landing_soc=float(battery_cfg.get("min_landing_soc", 0.10)),
            recharge_power_w=float(battery_cfg.get("recharge_power_w", 1500.0)),
            voltage_nominal=float(battery_cfg.get("voltage_nominal", 44.4)),
        )


@dataclass(frozen=True)
class FeasibilityReport:
    """Result of a battery feasibility check. Truthy when the mission is allowed."""

    feasible: bool
    energy_out_wh: float
    energy_return_wh: float
    reserve_wh: float
    required_wh: float
    available_wh: float
    margin_wh: float
    reason: str

    def __bool__(self) -> bool:
        return self.feasible

    def as_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "energy_out_wh": round(self.energy_out_wh, 3),
            "energy_return_wh": round(self.energy_return_wh, 3),
            "reserve_wh": round(self.reserve_wh, 3),
            "required_wh": round(self.required_wh, 3),
            "available_wh": round(self.available_wh, 3),
            "margin_wh": round(self.margin_wh, 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class EnergyDraw:
    """Outcome of one `consume_energy()` call."""

    requested_wh: float
    consumed_wh: float
    shortfall_wh: float
    soc_after: float
    reserve_breached: bool
    depleted: bool

    @property
    def ok(self) -> bool:
        """True when the draw was served in full without touching the reserve."""
        return self.shortfall_wh <= _EPSILON and not self.reserve_breached


class Battery:
    """Energy store with a planning reserve and a landing-violation threshold."""

    def __init__(
        self,
        capacity_wh: float,
        energy_wh: float | None = None,
        reserve_soc: float = 0.20,
        min_landing_soc: float = 0.10,
        recharge_power_w: float = 1500.0,
    ) -> None:
        if capacity_wh <= 0.0:
            raise ValueError(f"capacity_wh must be positive, got {capacity_wh}")
        if not 0.0 <= reserve_soc <= 1.0:
            raise ValueError(f"reserve_soc must lie in [0, 1], got {reserve_soc}")
        if not 0.0 <= min_landing_soc <= 1.0:
            raise ValueError(f"min_landing_soc must lie in [0, 1], got {min_landing_soc}")
        self.capacity_wh = float(capacity_wh)
        self.reserve_soc = float(reserve_soc)
        self.min_landing_soc = float(min_landing_soc)
        self.recharge_power_w = float(recharge_power_w)
        self.energy_wh = float(capacity_wh if energy_wh is None else energy_wh)
        if not -_EPSILON <= self.energy_wh <= self.capacity_wh + _EPSILON:
            raise ValueError(
                f"energy_wh {self.energy_wh} outside [0, {self.capacity_wh}]"
            )
        self.energy_wh = min(max(self.energy_wh, 0.0), self.capacity_wh)
        self.total_consumed_wh = 0.0

    @classmethod
    def from_config(cls, battery_cfg: Mapping[str, Any]) -> "Battery":
        config = BatteryConfig.from_config(battery_cfg)
        return cls(
            capacity_wh=config.capacity_wh,
            energy_wh=config.capacity_wh * config.initial_soc,
            reserve_soc=config.reserve_soc,
            min_landing_soc=config.min_landing_soc,
            recharge_power_w=config.recharge_power_w,
        )

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def soc(self) -> float:
        """State of charge, [0, 1]."""
        return self.energy_wh / self.capacity_wh

    @property
    def remaining_energy(self) -> float:
        """Energy on board, Wh (including the reserve)."""
        return self.energy_wh

    @property
    def reserve_energy(self) -> float:
        """The planning margin, Wh. Missions may never be planned into this."""
        return self.capacity_wh * self.reserve_soc

    @property
    def landing_threshold_energy(self) -> float:
        return self.capacity_wh * self.min_landing_soc

    @property
    def is_depleted(self) -> bool:
        return self.energy_wh <= _EPSILON

    @property
    def below_landing_threshold(self) -> bool:
        """True when landing right now would count as a battery violation."""
        return self.energy_wh < self.landing_threshold_energy - _EPSILON

    def usable_energy(self, include_reserve: bool = False) -> float:
        """Energy available for planning: remaining minus the reserve by default."""
        if include_reserve:
            return self.energy_wh
        return max(0.0, self.energy_wh - self.reserve_energy)

    # ------------------------------------------------------------------ #
    # the constraint
    # ------------------------------------------------------------------ #
    def check_feasible(
        self,
        energy_out_wh: float,
        energy_return_wh: float,
        extra_reserve_wh: float = 0.0,
        against: str = "remaining",
    ) -> FeasibilityReport:
        """Enforce  E_out + E_return + E_reserve <= E_available.

        `against="remaining"` (default) checks the energy actually on board, which
        is the only correct test mid-mission. `against="capacity"` checks the
        nameplate capacity and is meaningful only when planning a sortie that will
        start from a full battery.
        """
        for name, value in (("energy_out_wh", energy_out_wh),
                            ("energy_return_wh", energy_return_wh),
                            ("extra_reserve_wh", extra_reserve_wh)):
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if against not in ("remaining", "capacity"):
            raise ValueError(f"against must be 'remaining' or 'capacity', got {against!r}")

        reserve = self.reserve_energy + float(extra_reserve_wh)
        required = float(energy_out_wh) + float(energy_return_wh) + reserve
        available = self.energy_wh if against == "remaining" else self.capacity_wh
        margin = available - required
        feasible = margin >= -_EPSILON

        if feasible:
            reason = "ok"
        elif energy_out_wh + reserve > available:
            reason = "cannot even reach the delivery point with the reserve intact"
        else:
            reason = "delivery is reachable but the return leg would breach the reserve"

        return FeasibilityReport(
            feasible=feasible,
            energy_out_wh=float(energy_out_wh),
            energy_return_wh=float(energy_return_wh),
            reserve_wh=reserve,
            required_wh=required,
            available_wh=available,
            margin_wh=margin,
            reason=reason,
        )

    def can_afford(
        self,
        energy_out_wh: float,
        energy_return_wh: float,
        extra_reserve_wh: float = 0.0,
    ) -> bool:
        """Boolean shorthand for `check_feasible()`."""
        return bool(self.check_feasible(energy_out_wh, energy_return_wh, extra_reserve_wh))

    # ------------------------------------------------------------------ #
    # operations
    # ------------------------------------------------------------------ #
    def consume_energy(self, energy_wh: float) -> EnergyDraw:
        """Draw energy. Clamps at empty and reports what happened.

        Never raises on over-draw: the execution layer has to be able to observe
        a violation and score it, not crash on it.
        """
        if energy_wh < 0.0:
            raise ValueError(f"energy_wh must be >= 0, got {energy_wh}")
        requested = float(energy_wh)
        consumed = min(requested, self.energy_wh)
        self.energy_wh -= consumed
        self.total_consumed_wh += consumed
        if self.energy_wh < _EPSILON:
            self.energy_wh = 0.0
        return EnergyDraw(
            requested_wh=requested,
            consumed_wh=consumed,
            shortfall_wh=requested - consumed,
            soc_after=self.soc,
            reserve_breached=self.energy_wh < self.reserve_energy - _EPSILON,
            depleted=self.is_depleted,
        )

    def recharge(self, duration_s: float | None = None, to_full: bool = False) -> float:
        """Charge for `duration_s` (or fully). Returns the energy added, Wh."""
        before = self.energy_wh
        if to_full or duration_s is None:
            self.energy_wh = self.capacity_wh
        else:
            if duration_s < 0.0:
                raise ValueError(f"duration_s must be >= 0, got {duration_s}")
            added = self.recharge_power_w * float(duration_s) / 3600.0
            self.energy_wh = min(self.capacity_wh, self.energy_wh + added)
        return self.energy_wh - before

    def time_to_full(self) -> float:
        """Seconds of charging needed to reach 100 % SoC."""
        if self.recharge_power_w <= 0.0:
            return float("inf")
        return (self.capacity_wh - self.energy_wh) * 3600.0 / self.recharge_power_w

    def reset(self, soc: float = 1.0) -> None:
        if not 0.0 <= soc <= 1.0:
            raise ValueError(f"soc must lie in [0, 1], got {soc}")
        self.energy_wh = self.capacity_wh * float(soc)
        self.total_consumed_wh = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "capacity_wh": round(self.capacity_wh, 3),
            "remaining_wh": round(self.energy_wh, 3),
            "soc": round(self.soc, 4),
            "reserve_wh": round(self.reserve_energy, 3),
            "usable_wh": round(self.usable_energy(), 3),
            "total_consumed_wh": round(self.total_consumed_wh, 3),
        }

    def __repr__(self) -> str:
        return (
            f"Battery({self.energy_wh:.1f}/{self.capacity_wh:.1f} Wh, "
            f"soc={self.soc:.1%}, reserve={self.reserve_soc:.0%})"
        )
