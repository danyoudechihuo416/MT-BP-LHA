"""
uav -- UAV platform models (Stage 2).

State, battery with return-energy reserve, cargo bay, and the payload- and
wind-sensitive energy model.

Typical use::

    from uav import EnergyModel, UAVState

    model = EnergyModel.from_config(cfg)
    fleet = UAVState.fleet_from_config(cfg)

    out = model.edge_energy(depot, drop, mass=uav.delivery_mass(2.5), wind=w)
    back = model.edge_energy(drop, depot, mass=uav.return_mass, wind=w)
    report = uav.check_energy_feasible(out.energy_wh, back.energy_wh)

numpy only -- no torch, no scipy, so the physics stays cheap to test.
"""

from __future__ import annotations

from .battery import Battery, BatteryConfig, EnergyDraw, FeasibilityReport
from .energy_model import EnergyModel, EnergyModelConfig, SegmentCost
from .payload import Payload, PayloadCapacityError, PayloadConfig
from .uav_state import UAV_TOKEN_FEATURES, MissionState, UAVState

__all__ = [
    "UAV_TOKEN_FEATURES",
    "Battery",
    "BatteryConfig",
    "EnergyDraw",
    "EnergyModel",
    "EnergyModelConfig",
    "FeasibilityReport",
    "MissionState",
    "Payload",
    "PayloadCapacityError",
    "PayloadConfig",
    "SegmentCost",
    "UAVState",
]
