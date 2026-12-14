"""
execution/delivery_manager.py
-----------------------------
One delivery sortie, end to end.

Stage      : 5
Status     : IMPLEMENTED.

`DeliveryManager.execute(uav, task)` runs the seven steps of a single delivery and
returns the `Mission` record:

    1  check payload capacity and battery feasibility (Stage 3's judge)
    2  plan  depot -> delivery point   with the Stage-4 planner, at m_u + w
    3  fly it: update position, battery, telemetry
    4  unload: payload -> 0, so the mass drops
    5  RE-PLAN  delivery point -> depot, now at m_u
    6  fly the return leg
    7  land, recharge if the depot allows it, close the mission

Step 5 is a genuine second search, not a reversal of step 2. Two reasons: the
return leg is flown at a different mass, so the cheapest route can differ; and by
the time the UAV is over the customer the battery, the clock and (later) the
obstacle picture have all moved on. Reversing the outbound path would quietly
assume none of that matters.

Nothing here decides *who* flies *what* -- that is `scheduler.py` acting on the
Stage-3 allocation. This module only executes one (UAV, task) pair faithfully.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from planner.astar3d import BLOCKED_BY_MOVER
from planner.constraints import DYNAMIC_MODES
from planner.path_planner import PathPlanner
from task_planning.assignment import check_task_feasibility
from task_planning.task import Task
from uav.energy_model import EnergyModel
from uav.uav_state import MissionState, UAVState

from .mission import Mission, MissionStatus

__all__ = ["DeliveryConfig", "DeliveryManager"]

_ON_INFEASIBLE = ("abort_task_return_home", "abort_episode")
_ON_NO_PATH = ("skip_task", "abort_episode")
_ON_DEADLINE = ("continue", "drop")

#: Why a return leg could not be flown. `no feasible path exists` used to cover
#: all of these, which hid a transient mover behind a message that blamed the
#: buildings. Step 5 reports exactly one of them.
RETURN_START_TEMPORARILY_BLOCKED = "return_start_temporarily_blocked"
RETURN_START_IN_COLLISION = "return_start_in_collision"
RETURN_DYNAMIC_PATH_BLOCKED = "return_dynamic_path_blocked"
RETURN_WAIT_ENERGY_INSUFFICIENT = "return_wait_energy_insufficient"
RETURN_WAIT_TIMEOUT = "return_wait_timeout"
RETURN_NO_GEOMETRIC_PATH = "return_no_geometric_path"

#: Why a sortie was refused before take-off.
PREFLIGHT_ROUND_TRIP_INFEASIBLE = "preflight_round_trip_energy_infeasible"
PREFLIGHT_NO_RETURN_PATH = "preflight_no_return_path"


@dataclass(frozen=True)
class DeliveryConfig:
    """Execution parameters (`execution:` plus a few UAV settings)."""

    unload_time: float = 20.0
    reload_time: float = 60.0
    recharge_at_depot: bool = True
    extra_reserve_wh: float = 0.0
    on_battery_infeasible: str = "abort_task_return_home"
    on_no_path: str = "skip_task"
    on_deadline_missed: str = "continue"
    max_episode_time: float = 14_400.0
    return_estimate: str = "straight_line"
    return_dynamic_mode: str = "time_indexed"
    retry_interval_s: float = 2.0
    max_wait_s: float = 30.0

    def __post_init__(self) -> None:
        if self.unload_time < 0.0 or self.reload_time < 0.0:
            raise ValueError("unload_time / reload_time must be >= 0")
        if self.return_estimate not in ("straight_line", "planned"):
            raise ValueError(f"unknown return_estimate {self.return_estimate!r}")
        if self.return_dynamic_mode not in DYNAMIC_MODES:
            raise ValueError(
                f"return_dynamic_mode must be one of {DYNAMIC_MODES}, "
                f"got {self.return_dynamic_mode!r}"
            )
        if self.retry_interval_s <= 0.0:
            raise ValueError("retry_interval_s must be > 0")
        if self.max_wait_s < 0.0:
            raise ValueError("max_wait_s must be >= 0")
        if self.on_battery_infeasible not in _ON_INFEASIBLE:
            raise ValueError(
                f"on_battery_infeasible must be one of {_ON_INFEASIBLE}, "
                f"got {self.on_battery_infeasible!r}"
            )
        if self.on_no_path not in _ON_NO_PATH:
            raise ValueError(f"on_no_path must be one of {_ON_NO_PATH}")
        if self.on_deadline_missed not in _ON_DEADLINE:
            raise ValueError(f"on_deadline_missed must be one of {_ON_DEADLINE}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "DeliveryConfig":
        execution = dict(cfg.get("execution", {}) or {})
        policy = dict(execution.get("failure_policy", {}) or {})
        payload = dict(cfg.get("uav", {}).get("payload", {}) or {})
        constraint = dict(cfg.get("planner", {}).get("battery_constraint", {}) or {})
        replan = dict(execution.get("return_replan", {}) or {})
        return cls(
            unload_time=float(payload.get("unload_time", 20.0)),
            reload_time=float(payload.get("reload_time", 60.0)),
            recharge_at_depot=bool(execution.get("recharge_at_depot", True)),
            extra_reserve_wh=float(constraint.get("extra_reserve_wh", 0.0)),
            on_battery_infeasible=str(
                policy.get("on_battery_infeasible", "abort_task_return_home")
            ),
            on_no_path=str(policy.get("on_no_path", "skip_task")),
            on_deadline_missed=str(policy.get("on_deadline_missed", "continue")),
            max_episode_time=float(execution.get("max_episode_time", 14_400.0)),
            return_estimate=str(constraint.get("return_estimate", "straight_line")),
            # HISTORICAL DEFAULT, unchanged: Stage 5 / 6.6 re-plan the return
            # leg under `time_indexed` so a mover that merely crosses the drop
            # point later in the horizon cannot strand a delivered UAV. That mode
            # is valid execution functionality but lies OUTSIDE the proved
            # finite-battery resource-dominance scope, so Stage 11-C overrides it
            # to `swept_mask` for its own runs only -- it does not change here.
            return_dynamic_mode=str(replan.get("dynamic_mode", "time_indexed")),
            retry_interval_s=float(replan.get("retry_interval_s", 2.0)),
            max_wait_s=float(replan.get("max_wait_s", 30.0)),
        )


class DeliveryManager:
    """Executes one delivery sortie against a real UAV state."""

    def __init__(
        self,
        environment: Any,
        energy_model: EnergyModel,
        path_planner: PathPlanner,
        config: DeliveryConfig | None = None,
    ) -> None:
        self.environment = environment
        self.map = getattr(environment, "voxel_map", environment)
        self.energy_model = energy_model
        self.planner = path_planner
        self.config = config or DeliveryConfig()

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        environment: Any,
        energy_model: EnergyModel | None = None,
        path_planner: PathPlanner | None = None,
        variant: str = "astar",
    ) -> "DeliveryManager":
        voxel_map = getattr(environment, "voxel_map", environment)
        model = EnergyModel.from_config(cfg) if energy_model is None else energy_model
        planner = path_planner or PathPlanner.from_config(
            cfg, voxel_map, model,
            obstacles=getattr(environment, "obstacles", None),
            variant=variant,
        )
        return cls(environment, model, planner, DeliveryConfig.from_config(cfg))

    # ------------------------------------------------------------------ #
    def execute(self, uav: UAVState, task: Task, now: float | None = None) -> Mission:
        """Run the seven steps. Mutates `uav`; returns the mission record."""
        config = self.config
        clock = max(uav.mission_time if now is None else float(now), task.release_time)
        reserve = uav.battery.reserve_energy + config.extra_reserve_wh

        mission = Mission(
            task_id=int(task.task_id),
            assigned_uav=int(uav.uav_id),
            payload_weight=float(task.payload_weight),
            priority=int(task.priority),
            deadline=float(task.deadline),
            release_time=float(task.release_time),
            soc_at_start=uav.soc,
            reserve_wh=reserve,
        )
        mission.transitions.append((clock, MissionStatus.PENDING.value))

        # ---- Step 1: capacity + battery feasibility ------------------- #
        verdict = check_task_feasibility(
            uav, task, self.energy_model,
            wind=self._wind_lookup(),
            extra_reserve_wh=config.extra_reserve_wh,
            unload_time=config.unload_time,
            available_at=clock,
        )
        mission.advance(MissionStatus.ASSIGNED, clock)
        if not verdict.feasible:
            mission.fail(verdict.reason, "step1_feasibility", clock)
            mission.margin_wh = verdict.energy_margin_wh
            return mission

        # ---- Step 2: plan depot -> delivery point --------------------- #
        delivery_mass = uav.delivery_mass(task.payload_weight)
        outbound = self.planner.plan_leg(
            uav.position, task.location,
            mass=delivery_mass,
            carrying=True,
            mission_state=MissionState.DELIVERY,
            payload_weight=float(task.payload_weight),
            start_energy_wh=uav.remaining_energy,
            reserve_energy_wh=reserve,
            home=uav.home_base,
            empty_mass=uav.empty_mass,
            t0=clock,
        )
        mission.expanded_nodes += outbound.expanded_nodes
        mission.planning_ms += outbound.runtime_ms
        if not outbound.success:
            mission.fail(f"outbound: {outbound.failure_reason}", "step2_plan_outbound",
                         clock)
            return mission

        # Pre-flight round-trip check against the PLANNED outbound leg.
        #
        # `return_estimate` decides how the return half is costed, and the two
        # options are genuinely different promises:
        #   straight_line : a cheap optimistic LOWER BOUND (one straight segment,
        #                   no wind, no detour). It under-reads the real return by
        #                   2-3x, so a sortie that is marginally short still flies
        #                   and only discovers the shortfall after delivering.
        #   planned       : actually search the return leg and use what it costs.
        #                   Nothing else can answer "can this UAV get home?" without
        #                   guessing. The config already asked for this; step 2 was
        #                   simply not honouring it.
        hover_wh = self.energy_model.hover_energy(
            delivery_mass, config.unload_time, carrying_payload=True
        )
        straight_line_bound = self.energy_model.edge_energy(
            task.location, uav.home_base, uav.return_mass, wind=None
        ).energy_wh
        return_bound = straight_line_bound
        if config.return_estimate == "planned":
            # The return is flown empty, and it starts after the outbound leg and
            # the unload hover -- so both the mass and the clock must be the ones
            # the aircraft will really have.
            #
            # Moving obstacles are deliberately ignored here. The return starts
            # minutes from now, far beyond `prediction_horizon`, so any claim about
            # where a mover will be is invention rather than prediction -- and
            # refusing take-off over an invented blockage grounds sorties that would
            # have flown perfectly well. What this search IS authoritative about is
            # the return's ENERGY and whether the drop point is reachable at all
            # through static geometry. The real dynamic situation is handled in
            # step 5, which re-plans against it and can hold position.
            preview = self.planner.plan_leg(
                task.location, uav.home_base,
                mass=uav.return_mass,
                carrying=False,
                mission_state=MissionState.RETURN,
                payload_weight=0.0,
                start_energy_wh=uav.remaining_energy - outbound.energy_wh - hover_wh,
                reserve_energy_wh=reserve,
                home=uav.home_base,
                empty_mass=uav.empty_mass,
                t0=clock + outbound.duration_s + config.unload_time,
                dynamic_mode="ignore",
            )
            mission.expanded_nodes += preview.expanded_nodes
            mission.planning_ms += preview.runtime_ms
            if not preview.success:
                mission.fail(
                    f"{PREFLIGHT_NO_RETURN_PATH}: {preview.failure_reason}",
                    "step2_preflight", clock,
                )
                return mission
            return_bound = preview.energy_wh

        preflight = uav.battery.check_feasible(
            outbound.energy_wh + hover_wh, return_bound, config.extra_reserve_wh
        )
        if not preflight.feasible:
            mission.margin_wh = preflight.margin_wh
            mission.fail(
                f"{PREFLIGHT_ROUND_TRIP_INFEASIBLE}: planned round trip breaches "
                f"the reserve: {preflight.reason}",
                "step2_preflight", clock,
            )
            return mission

        # ---- Step 3: fly the delivery leg ---------------------------- #
        parcel = uav.payload.load(task.payload_weight, parcel_id=int(task.task_id))
        uav.begin_delivery(task_id=int(task.task_id))
        mission.advance(MissionStatus.EXECUTING, clock)
        uav.apply_leg(task.location, outbound.energy_wh, outbound.duration_s,
                      outbound.distance_m)
        clock += outbound.duration_s

        mission.delivery_path = outbound.waypoints
        mission.distance_delivery_m = outbound.distance_m
        mission.duration_delivery_s = outbound.duration_s
        mission.energy_delivery_wh = outbound.energy_wh
        # Accumulate as we go, not at the end: a mission that fails half-way still
        # burned this energy, and the fleet telemetry will report it either way.
        mission.energy_consumed += outbound.energy_wh

        # ---- Step 4: unload -- the mass drops here -------------------- #
        uav.begin_unload()
        uav.hover(config.unload_time, hover_wh)
        clock += config.unload_time
        mission.duration_hover_s = config.unload_time
        mission.energy_hover_wh = hover_wh
        mission.energy_consumed += hover_wh

        released = uav.unload(parcel)
        assert uav.payload.is_empty, "the cargo bay must be empty after unloading"
        mission.advance(MissionStatus.DELIVERED, clock)
        mission.soc_at_delivery = uav.soc
        if not mission.met_deadline and config.on_deadline_missed == "drop":
            mission.fail(
                f"delivered {clock - task.deadline:.0f} s late and the policy drops it",
                "step4_deadline", clock,
            )
            return mission

        # ---- Step 5: RE-PLAN the return leg, now empty ---------------- #
        inbound, clock, wait_reason = self._plan_return(uav, mission, clock, reserve)
        mission.planned_energy_wh = (
            outbound.energy_wh + hover_wh
            + (inbound.energy_wh if inbound is not None and inbound.success
               else return_bound)
        )

        if inbound is None or not inbound.success:
            # Delivered but with no way home: the parcel arrived, the aircraft is
            # stranded. Recording both is the point of separating the two.
            #
            # Being stranded is NOT a battery violation. The battery is only in
            # violation if it actually fell below its threshold, which
            # `uav.battery_violations` already tracks; conflating the two made a
            # geometric dead end read as an energy fault in the metrics.
            mission.stranded = True
            detail = "" if inbound is None else f": {inbound.failure_reason}"
            mission.fail(f"{wait_reason}{detail}", "step5_plan_return", clock)
            mission.margin_wh = uav.remaining_energy - reserve
            return mission

        # ---- Step 6: fly home ---------------------------------------- #
        uav.begin_return()
        mission.advance(MissionStatus.RETURNING, clock)
        uav.apply_leg(uav.home_base, inbound.energy_wh, inbound.duration_s,
                      inbound.distance_m)
        clock += inbound.duration_s
        mission.return_path = inbound.waypoints
        mission.distance_return_m = inbound.distance_m
        mission.duration_return_s = inbound.duration_s
        mission.energy_return_wh = inbound.energy_wh
        mission.energy_consumed += inbound.energy_wh

        # ---- Step 7: land, recharge, close --------------------------- #
        violations_before = uav.battery_violations
        uav.arrive_home()
        mission.soc_at_home = uav.soc
        mission.battery_violation = uav.battery_violations > violations_before
        mission.margin_wh = uav.remaining_energy - reserve
        mission.advance(MissionStatus.COMPLETED, clock)

        if config.recharge_at_depot:
            charge_seconds = uav.battery.time_to_full()
            uav.start_charging()
            uav.finish_charging()
            clock += min(charge_seconds, config.max_episode_time)
        clock += config.reload_time
        uav.mission_time = clock

        del released  # the unloaded mass is already reflected in uav.payload
        return mission

    # ------------------------------------------------------------------ #
    def _plan_return(
        self, uav: UAVState, mission: Mission, clock: float, reserve: float
    ) -> tuple[Any, float, str]:
        """Plan the empty return leg, holding position if a mover is in the way.

        Returns `(leg_or_None, clock, reason)`. The UAV has already delivered, so
        "no path right now" is not the same as "no path ever": a moving obstacle
        drifting across the drop point clears in seconds, and a multirotor can hold.
        The wait is a real manoeuvre -- it burns hover energy, advances the clock,
        and is abandoned the moment continuing would eat into the reserve. Retries
        happen on a fixed schedule (0, retry_interval, 2*retry_interval, ...) so the
        outcome is reproducible rather than dependent on how fast the machine is.

        The UAV never teleports: every attempt re-plans from where it actually is.
        """
        config = self.config
        attempts = int(config.max_wait_s // config.retry_interval_s) + 1
        reason = RETURN_NO_GEOMETRIC_PATH
        leg = None

        for attempt in range(attempts):
            leg = self.planner.plan_leg(
                uav.position, uav.home_base,
                mass=uav.return_mass,
                carrying=False,
                mission_state=MissionState.RETURN,
                payload_weight=0.0,
                start_energy_wh=uav.remaining_energy,
                reserve_energy_wh=reserve,
                home=uav.home_base,
                empty_mass=uav.empty_mass,
                t0=clock,
                dynamic_mode=config.return_dynamic_mode,
            )
            mission.replans += 1
            mission.expanded_nodes += leg.expanded_nodes
            mission.planning_ms += leg.runtime_ms
            if leg.success:
                return leg, clock, ""

            blocked_by_mover = BLOCKED_BY_MOVER in leg.failure_reason
            if not blocked_by_mover:
                # A building does not move. Waiting cannot help, so do not pretend
                # it might by burning energy on a hold.
                return leg, clock, RETURN_NO_GEOMETRIC_PATH
            reason = (
                RETURN_START_TEMPORARILY_BLOCKED
                if "start voxel" in leg.failure_reason
                else RETURN_DYNAMIC_PATH_BLOCKED
            )

            # Holding is only safe if the aircraft is not itself inside an obstacle.
            # If it is, this is a collision happening now, not a queue to wait in,
            # and calling it a "wait" would dress a crash up as normal operation.
            if self._in_collision(uav, clock):
                return leg, clock, RETURN_START_IN_COLLISION

            if attempt == attempts - 1:
                return leg, clock, RETURN_WAIT_TIMEOUT

            # Hold for one interval. Empty mass -- the parcel is already delivered.
            hold_wh = self.energy_model.hover_energy(
                uav.return_mass, config.retry_interval_s, carrying_payload=False
            )
            if uav.remaining_energy - hold_wh < reserve:
                # Holding any longer would break the reserve, which is the one
                # promise the planner is not allowed to break.
                return leg, clock, RETURN_WAIT_ENERGY_INSUFFICIENT
            uav.hover(config.retry_interval_s, hold_wh)
            clock += config.retry_interval_s
            mission.duration_hover_s += config.retry_interval_s
            mission.energy_hover_wh += hold_wh
            mission.energy_consumed += hold_wh
            mission.return_wait_s += config.retry_interval_s
            mission.return_wait_energy_wh += hold_wh

        return leg, clock, reason

    def _in_collision(self, uav: UAVState, when: float) -> bool:
        """Whether a moving obstacle actually covers the UAV right now."""
        obstacles = getattr(self.environment, "obstacles", None)
        if obstacles is None or len(obstacles) == 0:
            return False
        return bool(obstacles.occupied(uav.position, when))

    # ------------------------------------------------------------------ #
    def _wind_lookup(self):
        """Position -> wind vector, from the Stage-1 voxel field."""
        voxel_map = self.map

        def lookup(position: np.ndarray) -> np.ndarray:
            return voxel_map.wind_at(voxel_map.world_to_index(position))

        return lookup

    def __repr__(self) -> str:
        return (
            f"DeliveryManager({self.planner.search.name}, "
            f"unload={self.config.unload_time:g}s, "
            f"recharge={self.config.recharge_at_depot})"
        )
