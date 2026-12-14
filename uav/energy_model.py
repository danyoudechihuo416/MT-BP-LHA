"""
uav/energy_model.py
-------------------
Payload- and wind-sensitive power / energy model for a multirotor UAV.

Stage      : 2
Status     : IMPLEMENTED.

Instantaneous electrical power is the sum of five terms:

    P = P_induced(m, V) + P_profile(V) + P_parasite(V) + P_climb(m, w) + P_overhead

  P_induced   momentum-theory induced power. Depends on thrust T = m g, so this
              is where the payload hurts most, and it *falls* with airspeed
              (translational lift), which is why hover is expensive.
                  v_h = sqrt(T / (2 rho A))
                  v_i = v_h * sqrt( sqrt(1 + x^2) - x ),   x = (V / 2 v_h)^2
                  P_induced = k * T * v_i / eta
  P_profile   blade profile drag, independent of mass, rising with V^2:
                  P0 = (delta * sigma / 8) * rho * A * v_tip^3
                  P_profile = P0 * (1 + 3 V^2 / v_tip^2) / eta
  P_parasite  airframe drag:  0.5 * rho * CdA * V^3 / eta
  P_climb     m g w / eta_climb  when climbing; a partial recovery
              -recovery * m g |w|  when descending
  P_overhead  avionics, plus payload electronics while cargo is on board

V is the AIRSPEED, i.e. |v_ground - wind|, so a headwind costs energy and a
tailwind saves it. That is the whole point of carrying a wind field around.

Energy over a path is the discrete integral E = sum(P * dt) with the step from
`uav.energy_model.integration_dt`, sampling the wind at each sub-step so that
wind variation along an edge is captured rather than averaged away.

Mass convention (the "payload-sensitive" half of BP-LHA*):

    delivery leg : m = empty_mass + payload_mass
    return leg   : m = empty_mass

Units in: m [kg], speeds [m/s], distances [m], power [W]. Energy OUT is [Wh],
matching the battery, because mixing J and Wh is how sign errors hide.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["EnergyModel", "EnergyModelConfig", "SegmentCost"]

FloatArray = NDArray[np.float64]
WindLookup = Callable[[FloatArray], Sequence[float]]

_JOULES_PER_WH = 3600.0


@dataclass(frozen=True)
class EnergyModelConfig:
    """Everything the power model needs, from `uav.airframe` + `uav.energy_model`."""

    # airframe
    empty_mass: float = 7.0
    rotor_count: int = 4
    rotor_radius: float = 0.28
    rotor_solidity: float = 0.10
    tip_speed: float = 110.0
    figure_of_merit: float = 0.72
    drag_area: float = 0.12
    # kinematics
    cruise_speed: float = 15.0
    max_speed: float = 20.0
    max_climb_rate: float = 5.0
    max_descent_rate: float = 3.0
    # environment / physics
    air_density: float = 1.225
    gravity: float = 9.80665
    # power model
    induced_power_factor: float = 1.15
    blade_drag_coefficient: float = 0.012
    climb_efficiency: float = 0.75
    descent_recovery: float = 0.15
    avionics_power: float = 25.0
    payload_electronics_power: float = 5.0
    wind_penalty_mode: str = "airspeed"
    integration_dt: float = 0.5

    def __post_init__(self) -> None:
        positive = (
            "empty_mass", "rotor_radius", "tip_speed", "cruise_speed", "max_speed",
            "max_climb_rate", "max_descent_rate", "air_density", "gravity",
            "integration_dt", "rotor_solidity", "blade_drag_coefficient",
        )
        for name in positive:
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.max_speed < self.cruise_speed:
            raise ValueError("max_speed must be >= cruise_speed")
        if self.rotor_count < 1:
            raise ValueError(f"rotor_count must be >= 1, got {self.rotor_count}")
        if not 0.0 < self.figure_of_merit <= 1.0:
            raise ValueError(f"figure_of_merit must lie in (0, 1], got {self.figure_of_merit}")
        if not 0.0 < self.climb_efficiency <= 1.0:
            raise ValueError("climb_efficiency must lie in (0, 1]")
        if not 0.0 <= self.descent_recovery < 1.0:
            raise ValueError("descent_recovery must lie in [0, 1)")
        if self.induced_power_factor < 1.0:
            raise ValueError("induced_power_factor must be >= 1")
        if self.drag_area < 0.0 or self.avionics_power < 0.0:
            raise ValueError("drag_area and avionics_power must be >= 0")
        if self.wind_penalty_mode not in ("airspeed", "headwind_only"):
            raise ValueError(f"unknown wind_penalty_mode {self.wind_penalty_mode!r}")

    @classmethod
    def from_config(cls, uav_cfg: Mapping[str, Any]) -> "EnergyModelConfig":
        """Build from the whole `uav:` section (airframe + kinematics + energy_model)."""
        airframe = uav_cfg["airframe"]
        kinematics = uav_cfg["kinematics"]
        energy = uav_cfg["energy_model"]
        return cls(
            empty_mass=float(airframe["empty_mass"]),
            rotor_count=int(airframe.get("rotor_count", 4)),
            rotor_radius=float(airframe["rotor_radius"]),
            rotor_solidity=float(airframe.get("rotor_solidity", 0.10)),
            tip_speed=float(airframe.get("tip_speed", 110.0)),
            figure_of_merit=float(airframe.get("figure_of_merit", 0.72)),
            drag_area=float(airframe.get("drag_area", 0.12)),
            cruise_speed=float(kinematics["cruise_speed"]),
            max_speed=float(kinematics.get("max_speed", kinematics["cruise_speed"])),
            max_climb_rate=float(kinematics.get("max_climb_rate", 5.0)),
            max_descent_rate=float(kinematics.get("max_descent_rate", 3.0)),
            air_density=float(energy.get("air_density", 1.225)),
            gravity=float(energy.get("gravity", 9.80665)),
            induced_power_factor=float(energy.get("induced_power_factor", 1.15)),
            blade_drag_coefficient=float(energy.get("blade_drag_coefficient", 0.012)),
            climb_efficiency=float(energy.get("climb_efficiency", 0.75)),
            descent_recovery=float(energy.get("descent_recovery", 0.15)),
            avionics_power=float(energy.get("avionics_power", 25.0)),
            payload_electronics_power=float(energy.get("payload_electronics_power", 5.0)),
            wind_penalty_mode=str(energy.get("wind_penalty_mode", "airspeed")),
            integration_dt=float(energy.get("integration_dt", 0.5)),
        )


@dataclass(frozen=True)
class SegmentCost:
    """Cost of flying one straight segment."""

    distance_m: float
    duration_s: float
    energy_wh: float
    mean_power_w: float
    ground_speed: float
    mean_airspeed: float
    climb_rate: float

    def as_dict(self) -> dict[str, float]:
        return {
            "distance_m": round(self.distance_m, 3),
            "duration_s": round(self.duration_s, 3),
            "energy_wh": round(self.energy_wh, 4),
            "mean_power_w": round(self.mean_power_w, 2),
            "ground_speed": round(self.ground_speed, 3),
            "mean_airspeed": round(self.mean_airspeed, 3),
            "climb_rate": round(self.climb_rate, 3),
        }


class EnergyModel:
    """P = f(m, v, wind, dh) and E = sum(P * dt) for a multirotor UAV."""

    def __init__(self, config: EnergyModelConfig) -> None:
        self.config = config
        self.disc_area = config.rotor_count * math.pi * config.rotor_radius ** 2
        # Blade profile power at hover, P0 = (delta * sigma / 8) rho A v_tip^3.
        self._profile_power_hover = (
            config.blade_drag_coefficient
            * config.rotor_solidity
            / 8.0
            * config.air_density
            * self.disc_area
            * config.tip_speed ** 3
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "EnergyModel":
        """Accepts either the whole config or just its `uav` section."""
        uav_cfg = cfg["uav"] if "uav" in cfg else cfg
        return cls(EnergyModelConfig.from_config(uav_cfg))

    # ------------------------------------------------------------------ #
    # power terms
    # ------------------------------------------------------------------ #
    def hover_induced_velocity(self, mass: float) -> float:
        """v_h = sqrt(T / (2 rho A)), the induced velocity in hover, m/s."""
        thrust = mass * self.config.gravity
        return math.sqrt(thrust / (2.0 * self.config.air_density * self.disc_area))

    def induced_power(self, mass: float, airspeed: float) -> float:
        """Momentum-theory induced power, W. Falls with airspeed (translational lift)."""
        cfg = self.config
        thrust = mass * cfg.gravity
        v_h = self.hover_induced_velocity(mass)
        x = (max(airspeed, 0.0) / (2.0 * v_h)) ** 2
        v_i = v_h * math.sqrt(math.sqrt(1.0 + x * x) - x)
        return cfg.induced_power_factor * thrust * v_i / cfg.figure_of_merit

    def profile_power(self, airspeed: float) -> float:
        """Blade profile drag power, W. Independent of mass, grows with V^2."""
        cfg = self.config
        ratio = (max(airspeed, 0.0) / cfg.tip_speed) ** 2
        return self._profile_power_hover * (1.0 + 3.0 * ratio) / cfg.figure_of_merit

    def parasite_power(self, airspeed: float) -> float:
        """Airframe drag power, W: 0.5 rho CdA V^3."""
        cfg = self.config
        return (
            0.5 * cfg.air_density * cfg.drag_area * max(airspeed, 0.0) ** 3
            / cfg.figure_of_merit
        )

    def climb_power(self, mass: float, climb_rate: float) -> float:
        """Power to change altitude, W. Negative while descending (partial recovery)."""
        cfg = self.config
        weight = mass * cfg.gravity
        if climb_rate >= 0.0:
            return weight * climb_rate / cfg.climb_efficiency
        return -cfg.descent_recovery * weight * abs(climb_rate)

    def overhead_power(self, carrying_payload: bool) -> float:
        cfg = self.config
        return cfg.avionics_power + (cfg.payload_electronics_power if carrying_payload else 0.0)

    def power(
        self,
        mass: float,
        airspeed: float,
        climb_rate: float = 0.0,
        carrying_payload: bool = False,
    ) -> float:
        """Total electrical power, W. Floored at the avionics draw."""
        if mass <= 0.0:
            raise ValueError(f"mass must be positive, got {mass}")
        if airspeed < 0.0:
            raise ValueError(f"airspeed must be >= 0, got {airspeed}")
        total = (
            self.induced_power(mass, airspeed)
            + self.profile_power(airspeed)
            + self.parasite_power(airspeed)
            + self.climb_power(mass, climb_rate)
            + self.overhead_power(carrying_payload)
        )
        # A steep descent can only ever recover down to the avionics floor.
        return max(total, self.config.avionics_power)

    def hover_power(self, mass: float, carrying_payload: bool = False) -> float:
        return self.power(mass, airspeed=0.0, climb_rate=0.0,
                          carrying_payload=carrying_payload)

    # ------------------------------------------------------------------ #
    # airspeed bookkeeping
    # ------------------------------------------------------------------ #
    def airspeed(
        self,
        velocity: Sequence[float],
        wind: Sequence[float] | None = None,
    ) -> float:
        """Airspeed |v_ground - wind| (or the head-wind-only variant)."""
        ground = np.asarray(velocity, dtype=np.float64)
        if wind is None:
            return float(np.linalg.norm(ground))
        air = ground - np.asarray(wind, dtype=np.float64)
        if self.config.wind_penalty_mode == "airspeed":
            return float(np.linalg.norm(air))
        # headwind_only: ignore cross-wind, and never credit a tailwind.
        speed = float(np.linalg.norm(ground))
        if speed < 1e-9:
            return 0.0
        heading = ground / speed
        headwind = -float(np.dot(np.asarray(wind, dtype=np.float64), heading))
        return speed + max(0.0, headwind)

    def power_from_velocity(
        self,
        mass: float,
        velocity: Sequence[float],
        wind: Sequence[float] | None = None,
        carrying_payload: bool = False,
    ) -> float:
        """Power for a ground-velocity vector in a wind field, W."""
        ground = np.asarray(velocity, dtype=np.float64)
        return self.power(
            mass=mass,
            airspeed=self.airspeed(ground, wind),
            climb_rate=float(ground[2]),
            carrying_payload=carrying_payload,
        )

    # ------------------------------------------------------------------ #
    # kinematics of one segment
    # ------------------------------------------------------------------ #
    def segment_velocity(
        self,
        p_from: Sequence[float],
        p_to: Sequence[float],
        cruise_speed: float | None = None,
    ) -> tuple[FloatArray, float, float]:
        """Ground velocity along a segment, respecting the climb/descent limits.

        Returns (velocity, distance, duration). Flying a steep diagonal at full
        cruise speed would exceed the vertical rate limits, so the along-path
        speed is scaled down until the vertical component is legal.
        """
        cfg = self.config
        start = np.asarray(p_from, dtype=np.float64)
        end = np.asarray(p_to, dtype=np.float64)
        delta = end - start
        distance = float(np.linalg.norm(delta))
        if distance < 1e-12:
            return np.zeros(3, dtype=np.float64), 0.0, 0.0

        speed = float(cfg.cruise_speed if cruise_speed is None else cruise_speed)
        if speed <= 0.0:
            raise ValueError(f"cruise_speed must be positive, got {speed}")
        direction = delta / distance
        vertical = speed * float(direction[2])
        limit = cfg.max_climb_rate if vertical >= 0.0 else cfg.max_descent_rate
        if abs(vertical) > limit:
            speed *= limit / abs(vertical)
        return direction * speed, distance, distance / speed

    # ------------------------------------------------------------------ #
    # energy over segments and paths
    # ------------------------------------------------------------------ #
    def edge_energy(
        self,
        p_from: Sequence[float],
        p_to: Sequence[float],
        mass: float,
        wind: Sequence[float] | WindLookup | None = None,
        cruise_speed: float | None = None,
        carrying_payload: bool | None = None,
    ) -> SegmentCost:
        """Energy and time to fly one straight segment.

        `wind` may be a constant vector or a callable `position -> wind vector`,
        which is how the voxel wind field gets sampled along the edge.
        `carrying_payload` defaults to `mass > empty_mass`.
        """
        cfg = self.config
        if carrying_payload is None:
            carrying_payload = mass > cfg.empty_mass + 1e-9

        velocity, distance, duration = self.segment_velocity(p_from, p_to, cruise_speed)
        if duration <= 0.0:
            return SegmentCost(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        start = np.asarray(p_from, dtype=np.float64)
        # Sub-stepping only buys accuracy when the wind varies along the edge. For a
        # constant (or absent) wind the power is constant, so E = sum(P*dt) collapses
        # to P*t exactly -- and this fast path matters: the planner evaluates
        # straight-line return-energy estimates hundreds of metres long, where naive
        # sub-stepping cost more than the entire graph search.
        if callable(wind):
            steps = max(1, int(math.ceil(duration / cfg.integration_dt)))
        else:
            steps = 1
        dt = duration / steps

        energy_joules = 0.0
        airspeed_sum = 0.0
        for step in range(steps):
            # Mid-point of the sub-step: E = sum(P * dt).
            position = start + velocity * (dt * (step + 0.5))
            local_wind = wind(position) if callable(wind) else wind
            airspeed = self.airspeed(velocity, local_wind)
            power = self.power(
                mass=mass,
                airspeed=airspeed,
                climb_rate=float(velocity[2]),
                carrying_payload=carrying_payload,
            )
            energy_joules += power * dt
            airspeed_sum += airspeed

        return SegmentCost(
            distance_m=distance,
            duration_s=duration,
            energy_wh=energy_joules / _JOULES_PER_WH,
            mean_power_w=energy_joules / duration,
            ground_speed=float(np.linalg.norm(velocity)),
            mean_airspeed=airspeed_sum / steps,
            climb_rate=float(velocity[2]),
        )

    def path_energy(
        self,
        path: Sequence[Sequence[float]],
        mass: float,
        wind: Sequence[float] | WindLookup | None = None,
        cruise_speed: float | None = None,
        carrying_payload: bool | None = None,
    ) -> SegmentCost:
        """Total cost of a polyline, aggregated the same way as one segment."""
        if len(path) < 2:
            return SegmentCost(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        distance = duration = energy = airspeed_weighted = 0.0
        for start, end in zip(path[:-1], path[1:]):
            leg = self.edge_energy(start, end, mass, wind, cruise_speed, carrying_payload)
            distance += leg.distance_m
            duration += leg.duration_s
            energy += leg.energy_wh
            airspeed_weighted += leg.mean_airspeed * leg.duration_s

        return SegmentCost(
            distance_m=distance,
            duration_s=duration,
            energy_wh=energy,
            mean_power_w=(energy * _JOULES_PER_WH / duration) if duration > 0.0 else 0.0,
            ground_speed=(distance / duration) if duration > 0.0 else 0.0,
            mean_airspeed=(airspeed_weighted / duration) if duration > 0.0 else 0.0,
            climb_rate=0.0,
        )

    def straight_line_energy(
        self,
        p_from: Sequence[float],
        p_to: Sequence[float],
        mass: float,
        wind: Sequence[float] | None = None,
    ) -> float:
        """Energy of the direct line between two points, Wh.

        This is the cheap lower-bound estimate the battery constraint uses for the
        return leg before an actual path exists (`return_estimate: straight_line`).
        """
        return self.edge_energy(p_from, p_to, mass, wind).energy_wh

    def hover_energy(
        self,
        mass: float,
        duration_s: float,
        carrying_payload: bool = False,
    ) -> float:
        """Energy to hover for `duration_s`, Wh (used while unloading)."""
        if duration_s < 0.0:
            raise ValueError(f"duration_s must be >= 0, got {duration_s}")
        return self.hover_power(mass, carrying_payload) * duration_s / _JOULES_PER_WH

    # ------------------------------------------------------------------ #
    # diagnostics
    # ------------------------------------------------------------------ #
    def power_breakdown(
        self,
        mass: float,
        airspeed: float,
        climb_rate: float = 0.0,
        carrying_payload: bool = False,
    ) -> dict[str, float]:
        """Per-term power split, for `main.py demo-uav` and for sanity checks."""
        terms = {
            "induced": self.induced_power(mass, airspeed),
            "profile": self.profile_power(airspeed),
            "parasite": self.parasite_power(airspeed),
            "climb": self.climb_power(mass, climb_rate),
            "overhead": self.overhead_power(carrying_payload),
        }
        terms["total"] = self.power(mass, airspeed, climb_rate, carrying_payload)
        return {k: round(v, 2) for k, v in terms.items()}

    def endurance_hover(self, mass: float, usable_energy_wh: float) -> float:
        """Hover endurance for a given usable energy, seconds."""
        return usable_energy_wh * _JOULES_PER_WH / self.hover_power(mass)

    def energy_per_km(
        self,
        mass: float,
        wind: Sequence[float] | None = None,
        cruise_speed: float | None = None,
    ) -> float:
        """Level-cruise energy intensity, Wh/km -- the headline payload metric."""
        return self.edge_energy((0.0, 0.0, 100.0), (1000.0, 0.0, 100.0),
                                mass, wind, cruise_speed).energy_wh

    def __repr__(self) -> str:
        return (
            f"EnergyModel(A={self.disc_area:.3f} m^2, "
            f"hover@{self.config.empty_mass:g}kg={self.hover_power(self.config.empty_mass):.0f} W)"
        )
