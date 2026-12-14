"""
uav/payload.py
--------------
Payload / cargo model and the load-capacity constraint.

Stage      : 2
Status     : IMPLEMENTED.

A `Payload` is the cargo bay of one UAV. It tracks individual parcels rather than
a single lumped mass, because from Stage 3 on a UAV may carry several parcels on
a multi-drop route and must be able to release exactly one of them at each
delivery point. `mass` is always the sum of what is still on board, which is what
the energy model consumes:

    delivery leg : m = empty_mass + payload.mass
    return leg   : m = empty_mass          (payload.mass is 0 after unloading)

The phase distinction therefore needs no special case anywhere: unloading the
cargo *is* what makes the return leg lighter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = ["Payload", "PayloadConfig", "PayloadCapacityError"]


class PayloadCapacityError(ValueError):
    """Raised when a load would exceed the platform's maximum payload."""


@dataclass(frozen=True)
class PayloadConfig:
    """Parameters of the cargo bay (`uav.payload` in YAML)."""

    capacity: float = 5.0
    unload_time: float = 20.0
    reload_time: float = 60.0

    def __post_init__(self) -> None:
        if self.capacity <= 0.0:
            raise ValueError(f"payload capacity must be positive, got {self.capacity}")
        if self.unload_time < 0.0 or self.reload_time < 0.0:
            raise ValueError("unload_time / reload_time must be >= 0")

    @classmethod
    def from_config(cls, payload_cfg: Mapping[str, Any]) -> "PayloadConfig":
        return cls(
            capacity=float(payload_cfg["capacity"]),
            unload_time=float(payload_cfg.get("unload_time", 20.0)),
            reload_time=float(payload_cfg.get("reload_time", 60.0)),
        )


@dataclass
class Payload:
    """Cargo bay holding zero or more parcels, bounded by `capacity` kg."""

    capacity: float
    unload_time: float = 20.0
    reload_time: float = 60.0
    parcels: dict[int, float] = field(default_factory=dict)
    _next_anonymous_id: int = -1

    def __post_init__(self) -> None:
        if self.capacity <= 0.0:
            raise ValueError(f"payload capacity must be positive, got {self.capacity}")
        if self.mass > self.capacity + 1e-9:
            raise PayloadCapacityError(
                f"initial parcels weigh {self.mass:.3f} kg > capacity {self.capacity:.3f} kg"
            )

    @classmethod
    def from_config(cls, payload_cfg: Mapping[str, Any]) -> "Payload":
        config = PayloadConfig.from_config(payload_cfg)
        return cls(
            capacity=config.capacity,
            unload_time=config.unload_time,
            reload_time=config.reload_time,
        )

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def mass(self) -> float:
        """Total mass currently on board, kg."""
        return float(sum(self.parcels.values()))

    @property
    def remaining_capacity(self) -> float:
        return max(0.0, self.capacity - self.mass)

    @property
    def utilisation(self) -> float:
        """Fraction of the capacity in use, [0, 1]."""
        return self.mass / self.capacity

    @property
    def is_empty(self) -> bool:
        return not self.parcels

    @property
    def parcel_count(self) -> int:
        return len(self.parcels)

    def __len__(self) -> int:
        return len(self.parcels)

    def __contains__(self, parcel_id: object) -> bool:
        return parcel_id in self.parcels

    # ------------------------------------------------------------------ #
    # operations
    # ------------------------------------------------------------------ #
    def can_carry(self, weight: float) -> bool:
        """Whether `weight` kg still fits on top of the current load."""
        if weight < 0.0:
            raise ValueError(f"weight must be >= 0, got {weight}")
        return self.mass + weight <= self.capacity + 1e-9

    def load(self, weight: float, parcel_id: int | None = None) -> int:
        """Load one parcel and return its id. Raises if capacity is exceeded."""
        if weight < 0.0:
            raise ValueError(f"weight must be >= 0, got {weight}")
        if not self.can_carry(weight):
            raise PayloadCapacityError(
                f"cannot load {weight:.3f} kg: {self.mass:.3f}/{self.capacity:.3f} kg "
                f"already on board (remaining {self.remaining_capacity:.3f} kg)"
            )
        if parcel_id is None:
            parcel_id = self._next_anonymous_id
            self._next_anonymous_id -= 1
        elif parcel_id in self.parcels:
            raise ValueError(f"parcel {parcel_id} is already on board")
        self.parcels[parcel_id] = float(weight)
        return int(parcel_id)

    def unload(self, parcel_id: int | None = None) -> float:
        """Release one parcel (or the whole bay when `parcel_id` is None).

        Returns the mass released, which is exactly the mass by which the next
        flight leg becomes lighter.
        """
        if parcel_id is None:
            released = self.mass
            self.parcels.clear()
            return released
        if parcel_id not in self.parcels:
            raise KeyError(f"parcel {parcel_id} is not on board")
        return float(self.parcels.pop(parcel_id))

    def weight_of(self, parcel_id: int) -> float:
        if parcel_id not in self.parcels:
            raise KeyError(f"parcel {parcel_id} is not on board")
        return float(self.parcels[parcel_id])

    def as_dict(self) -> dict[str, Any]:
        return {
            "capacity": round(self.capacity, 3),
            "mass": round(self.mass, 3),
            "utilisation": round(self.utilisation, 4),
            "parcels": {int(k): round(v, 3) for k, v in self.parcels.items()},
        }

    def __repr__(self) -> str:
        return (
            f"Payload({self.mass:.2f}/{self.capacity:.2f} kg, "
            f"{self.parcel_count} parcels)"
        )
