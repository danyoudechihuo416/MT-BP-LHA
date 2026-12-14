"""
planner/path_planner.py
-----------------------
The task-level planner interface:  plan_path(environment, uav_state, task).

Stage      : 4
Status     : IMPLEMENTED.

`astar3d.py` answers "cheapest route between two voxels". This module answers the
question the delivery system actually asks:

    Task + UAV + environment  ->  path, energy, time, feasibility

and it is where the mission-level structure lives:

  * a vertical take-off stub from the depot pad up into the flyable band, and a
    matching descent to the hover point over the parcel -- the depot sits on the
    ground and the drop point hugs a facade, so neither is inside the cruise
    airspace and the grid search cannot start or end there;
  * the cruise leg, planned by whichever `AStar3D` variant was selected;
  * the unload hover;
  * the return leg, planned at the EMPTY mass, because the cargo is gone;
  * a final verification of the whole round trip against the battery:
        E_out + E_hover + E_return + E_reserve <= E_available
    Constraint (6) is enforced inside the search with a straight-line lower bound;
    here it is re-checked against the two paths that were actually found, which is
    the `return_estimate: planned` setting.

The result is deliberately a *plan*, not an execution: nothing in this file
mutates the UAV. Stage 5 takes a `MissionPlan` and flies it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import math
import time

import numpy as np
from numpy.typing import NDArray

from uav.energy_model import EnergyModel
from uav.uav_state import MissionState, UAVState

from .astar3d import AStar3D, PlanResult, build_planner
from .constraints import ConstraintChecker

__all__ = [
    "START_STUB_INFEASIBLE","LegPlan", "MissionPlan", "PathPlanner", "plan_path"]

#: Stage 13-C. The take-off stub alone breaches the reserve, so the leg is
#: refused BEFORE the graph search rather than after it -- a distinct outcome
#: from "the search found no path", and it must read that way in a record.
START_STUB_INFEASIBLE = "start_stub_energy_infeasible"

FloatArray = NDArray[np.float64]


@dataclass
class LegPlan:
    """One flown leg: the cruise search plus its vertical take-off/landing stubs."""

    success: bool
    waypoints: list[list[float]] = field(default_factory=list)
    distance_m: float = 0.0
    duration_s: float = 0.0
    energy_wh: float = 0.0
    risk_accum: float = 0.0
    expanded_nodes: int = 0
    runtime_ms: float = 0.0
    failure_reason: str = ""
    result: PlanResult | None = None

    def __bool__(self) -> bool:
        return self.success

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "waypoints": len(self.waypoints),
            "distance_m": round(self.distance_m, 2),
            "duration_s": round(self.duration_s, 2),
            "energy_wh": round(self.energy_wh, 3),
            "expanded_nodes": self.expanded_nodes,
            "runtime_ms": round(self.runtime_ms, 2),
            "failure_reason": self.failure_reason,
        }


@dataclass
class MissionPlan:
    """A complete delivery round trip: out, unload, back."""

    feasible: bool
    uav_id: int = -1
    task_id: int = -1
    planner: str = "astar3d"
    # geometry
    outbound: list[list[float]] = field(default_factory=list)
    inbound: list[list[float]] = field(default_factory=list)
    # physics
    energy_out_wh: float = 0.0
    energy_hover_wh: float = 0.0
    energy_return_wh: float = 0.0
    distance_out_m: float = 0.0
    distance_return_m: float = 0.0
    duration_out_s: float = 0.0
    duration_hover_s: float = 0.0
    duration_return_s: float = 0.0
    risk_out: float = 0.0
    risk_return: float = 0.0
    # bookkeeping
    payload_weight: float = 0.0
    reserve_wh: float = 0.0
    margin_wh: float = 0.0
    expanded_nodes: int = 0
    runtime_ms: float = 0.0
    outbound_result: PlanResult | None = None
    inbound_result: PlanResult | None = None
    failure_reason: str = ""

    def __bool__(self) -> bool:
        return self.feasible

    # ------------------------------------------------------------------ #
    @property
    def energy_total_wh(self) -> float:
        return self.energy_out_wh + self.energy_hover_wh + self.energy_return_wh

    @property
    def distance_total_m(self) -> float:
        return self.distance_out_m + self.distance_return_m

    @property
    def duration_total_s(self) -> float:
        return self.duration_out_s + self.duration_hover_s + self.duration_return_s

    @property
    def path(self) -> list[list[float]]:
        """The whole round trip as one polyline."""
        if not self.inbound:
            return list(self.outbound)
        return [*self.outbound, *self.inbound[1:]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "uav_id": self.uav_id,
            "task_id": self.task_id,
            "planner": self.planner,
            "payload_weight_kg": round(self.payload_weight, 3),
            "distance_out_m": round(self.distance_out_m, 2),
            "distance_return_m": round(self.distance_return_m, 2),
            "distance_total_m": round(self.distance_total_m, 2),
            "energy_out_wh": round(self.energy_out_wh, 3),
            "energy_hover_wh": round(self.energy_hover_wh, 3),
            "energy_return_wh": round(self.energy_return_wh, 3),
            "energy_total_wh": round(self.energy_total_wh, 3),
            "duration_out_s": round(self.duration_out_s, 2),
            "duration_total_s": round(self.duration_total_s, 2),
            "risk_out": round(self.risk_out, 4),
            "reserve_wh": round(self.reserve_wh, 3),
            "margin_wh": round(self.margin_wh, 3),
            "waypoints_out": len(self.outbound),
            "waypoints_return": len(self.inbound),
            "expanded_nodes": self.expanded_nodes,
            "runtime_ms": round(self.runtime_ms, 2),
            "failure_reason": self.failure_reason,
        }

    def __repr__(self) -> str:
        if not self.feasible:
            return f"MissionPlan(INFEASIBLE: {self.failure_reason})"
        return (
            f"MissionPlan(task={self.task_id} uav={self.uav_id}, "
            f"{self.distance_total_m:.0f} m, {self.energy_total_wh:.1f} Wh, "
            f"{self.duration_total_s / 60:.1f} min, margin {self.margin_wh:.1f} Wh)"
        )


class PathPlanner:
    """Turns (environment, uav_state, task) into a verified `MissionPlan`."""

    def __init__(
        self,
        voxel_map: Any,
        energy_model: EnergyModel,
        search: AStar3D,
        unload_time: float = 20.0,
        extra_reserve_wh: float = 0.0,
        verify_planned_return: bool = True,
        resource_dominance: bool = False,
        use_a1_anchor: bool = False,
    ) -> None:
        self.map = voxel_map
        self.energy_model = energy_model
        self.search = search
        self.unload_time = float(unload_time)
        self.extra_reserve_wh = float(extra_reserve_wh)
        self.verify_planned_return = bool(verify_planned_return)
        #: Finite-battery Pareto resource labels for every leg this planner
        #: plans. Defaults to False so Stage 5 / 6.6 execution is bit-identical
        #: to its published behaviour; Stage 11-C turns it on explicitly.
        #:
        #: When it IS on, every leg must stay inside the regime the dominance
        #: proof covers. `plan_leg` therefore refuses an unsafe dynamic mode
        #: rather than silently falling back -- a fallback here would produce
        #: numbers that look like the final planner and are not.
        self.resource_dominance = bool(resource_dominance)
        #: Build an A1 admissible reverse potential per leg goal when set.
        #: `resource_dominance` alone is only HALF of the final planner: without
        #: this the search still runs the weak A0 octile anchor, which Experiment
        #: A measured at 99 s median against A1's 3.5 s. Running that and calling
        #: it P1 would mislabel the experiment, so the two are wired together.
        #: Tables are cached by goal voxel -- the depot goal repeats across every
        #: return leg, so the build cost amortises over a mission.
        self.use_a1_anchor = bool(use_a1_anchor)
        #: Stage 13-C. When True (the default), `plan_leg` hands the search the
        #: battery it will really have AT the resolved start -- pre-take-off
        #: energy minus the lift stub -- and reserves the landing stub plus the
        #: return-from-target term as energy the leg may not spend.
        #:
        #: It is authoritative rather than opt-in because it is a NO-OP wherever
        #: the published benchmarks live: `_vertical_leg` returns zero when the
        #: endpoint already coincides with the cruise point, which is exactly the
        #: voxel-to-voxel case Stage 10 and Stage 11-A measured. The opt-out
        #: exists so a regression replay can MEASURE the delta on legs with
        #: ground terminals instead of asserting it.
        self.full_leg_battery = True
        self._a1_cache: dict[tuple, Any] = {}
        #: When a list, `plan_leg` appends one anchor/leg diagnostic record per
        #: call. Stage 11-C1R uses it to prove the goal-resolution defect is gone
        #: on every leg rather than on a sampled few.
        self.leg_diagnostics: list[dict[str, Any]] | None = None

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        voxel_map: Any,
        energy_model: EnergyModel | None = None,
        constraints: ConstraintChecker | None = None,
        obstacles: Any = None,
        variant: str = "astar",
    ) -> "PathPlanner":
        model = EnergyModel.from_config(cfg) if energy_model is None else energy_model
        search = build_planner(cfg, voxel_map, model, constraints, obstacles, variant)
        battery_cfg = dict(cfg.get("planner", {}).get("battery_constraint", {}) or {})
        return cls(
            voxel_map=voxel_map,
            energy_model=model,
            search=search,
            unload_time=float(cfg.get("uav", {}).get("payload", {})
                              .get("unload_time", 20.0)),
            extra_reserve_wh=float(battery_cfg.get("extra_reserve_wh", 0.0)),
            verify_planned_return=str(
                battery_cfg.get("return_estimate", "planned")
            ) == "planned",
            # Off unless a config explicitly asks for it, so every historical
            # execution path keeps the behaviour its results were measured under.
            resource_dominance=bool(
                cfg.get("execution", {}).get("resource_dominance", False)),
            use_a1_anchor=bool(
                cfg.get("execution", {}).get("use_a1_anchor", False)),
        )

    # ------------------------------------------------------------------ #
    # vertical stubs
    # ------------------------------------------------------------------ #
    def _vertical_leg(
        self,
        ground_point: Sequence[float],
        cruise_point: Sequence[float],
        mass: float,
        carrying: bool,
    ) -> tuple[float, float, float]:
        """Cost of the take-off / landing stub. Returns (distance, duration, energy)."""
        start = np.asarray(ground_point, dtype=np.float64)
        end = np.asarray(cruise_point, dtype=np.float64)
        if float(np.linalg.norm(end - start)) < 1e-6:
            return 0.0, 0.0, 0.0
        segment = self.energy_model.edge_energy(start, end, mass, wind=None,
                                                carrying_payload=carrying)
        return segment.distance_m, segment.duration_s, segment.energy_wh

    def terminal_energy_terms(
        self,
        origin: Sequence[float],
        target: Sequence[float],
        mass: float,
        carrying: bool,
        home: Sequence[float] | None = None,
        empty_mass: float | None = None,
        t0: float = 0.0,
    ) -> tuple[float, float, float]:
        """`(lift, drop, terminal_extra)` for one leg, in Wh.

        THE single definition of what the terminal attachments cost. `plan_leg`
        and the resource-inactivity certificate both call it, so the production
        planner and the certificate cannot drift onto different predicates --
        which is exactly what Stage 12-B assumption A5 said must not be allowed
        to happen once stub energy came inside the battery constraint.

        `terminal_extra` is what the leg may never spend: the landing stub, plus
        the return-from-TARGET term at RETURN mass when a home is enforced.
        """
        checker = self.search.constraints
        start_resolved = self.search._resolve(origin, snap=True, t=t0)
        goal_resolved = self.search._resolve(target, snap=True, t=t0)

        lift = (0.0 if start_resolved is None else self._vertical_leg(
            origin, self.map.index_to_world(start_resolved), mass, carrying)[2])
        drop = (0.0 if goal_resolved is None else self._vertical_leg(
            self.map.index_to_world(goal_resolved), target, mass, carrying)[2])

        terminal_extra = drop
        if checker.config.enforce_return and home is not None:
            # The return begins at TARGET, at RETURN mass -- not at the resolved
            # goal at flight mass. Stage 13-B's audit established the
            # distinction; reusing the goal-side bound would be a different
            # quantity.
            home_index = checker.snap_to_flyable(
                self.map.world_to_index(np.asarray(home, dtype=np.float64)))
            if home_index is not None and goal_resolved is not None:
                return_mass = (self.energy_model.config.empty_mass
                               if empty_mass is None else float(empty_mass))
                terminal_extra += float(checker.return_energy_estimate(
                    tuple(int(v) for v in goal_resolved),
                    tuple(int(v) for v in home_index), return_mass))
        return lift, drop, terminal_extra

    # ------------------------------------------------------------------ #
    # one leg: cruise search + vertical stubs
    # ------------------------------------------------------------------ #
    def plan_leg(
        self,
        origin: Sequence[float],
        target: Sequence[float],
        mass: float,
        carrying: bool,
        mission_state: MissionState,
        payload_weight: float = 0.0,
        start_energy_wh: float | None = None,
        reserve_energy_wh: float = 0.0,
        home: Sequence[float] | None = None,
        empty_mass: float | None = None,
        t0: float = 0.0,
        dynamic_mode: str | None = None,
        incumbent: Any = None,
        energy_bound: Any = None,
    ) -> LegPlan:
        """Plan one leg from `origin` to `target`, stubs included.

        This is the unit the execution layer drives: it plans, and returns exactly
        what a leg costs, without touching any UAV. `plan()` composes two of these.

        `dynamic_mode` selects how moving obstacles are treated for this leg only;
        `None` keeps the configured default. Stage 5 passes `"time_indexed"` for the
        return leg so a mover that merely crosses the drop point later in the
        horizon cannot strand a UAV that has already delivered.
        """
        if self.resource_dominance:
            from .resource_labels import RESOURCE_SAFE_DYNAMIC_MODES

            effective = (dynamic_mode if dynamic_mode is not None
                         else self.search.constraints.config.dynamic_collision_mode)
            if effective not in RESOURCE_SAFE_DYNAMIC_MODES:
                raise PermissionError(
                    f"PathPlanner has resource_dominance=True but this leg asks "
                    f"for dynamic_mode={effective!r}, which is outside the "
                    f"proved scope {RESOURCE_SAFE_DYNAMIC_MODES}. Refusing rather "
                    "than falling back: a silent fallback would report scalar "
                    "best_g results under the final planner's name."
                )
        restore = None
        anchored = False
        raw_goal = goal_index = None
        snapped = cache_hit = False
        table = None
        if self.use_a1_anchor:
            # Resolve the goal EXACTLY as the search will, snapping included.
            # Building the anchor for the raw world point is wrong twice over: a
            # ground-level target such as a depot lies below `min_agl`, so the
            # backward Dijkstra settles a single state and returns `inf`
            # everywhere -- silently degrading A* to uniform cost -- and an
            # anchor built for a different goal than the search uses is not a
            # bound on the search's goal at all.
            raw_goal = tuple(int(v) for v in
                             self.map.world_to_index(np.asarray(target,
                                                                dtype=np.float64)))
            # Install the dynamic view FIRST, exactly as `plan()` will. Resolving
            # under a stale view is how an anchor ends up built for a different
            # voxel than the one the search aims at -- and then it is not a bound
            # on the search's goal at all.
            self.search.prepare_dynamic(t0, dynamic_mode)
            resolved = self.search._resolve(target, snap=True, t=t0)
            goal_index = (tuple(int(v) for v in resolved)
                          if resolved is not None else None)
            snapped = goal_index is not None and goal_index != raw_goal
        if goal_index is not None:
            # An unresolvable goal is a SCENARIO outcome, not a defect: the
            # search itself resolves the goal and returns a blocked-goal failure
            # for exactly the same input. Building no anchor and letting it do
            # that keeps a legitimate no-path from being reported as a
            # correctness violation -- while still never planning WITH a
            # degenerate anchor, which is what the guard below is for.
            anchored = True
            table = self._a1_cache.get(goal_index)
            cache_hit = table is not None
            if table is None:
                from evaluation.stage10d_anchors import build_a1

                class _Build:                     # the minimal surface build_a1 needs
                    planner = self.search
                    carrying = True

                _Build.mass = mass
                anchor_started = time.perf_counter()
                table = build_a1(_Build, goal_index)
                table.build_wall_s = time.perf_counter() - anchor_started
                self._a1_cache[goal_index] = table
            restore = self.search.heuristic
            self.search.heuristic = (             # type: ignore[method-assign]
                lambda index, goal, m, _t=table: float(_t.lookup(index)))
        # ---- Stage 13-C: the full-leg battery contract ------------------- #
        # Both stubs are known before the search: the lift from `origin` to the
        # resolved start, and the drop from the resolved goal to `target`. They
        # are deterministic for fixed endpoints, mass and phase, so nothing here
        # depends on what the search finds.
        search_start_energy = start_energy_wh
        terminal_energy_wh = 0.0
        lift_energy = drop_energy = 0.0
        if self.full_leg_battery:
            lift_energy, drop_energy, terminal_energy_wh = (
                self.terminal_energy_terms(origin, target, mass, carrying,
                                           home, empty_mass, t0))
            if start_energy_wh is not None:
                search_start_energy = float(start_energy_wh) - lift_energy
                # The lift must itself be executable. Refused BEFORE the graph,
                # with its own classification -- never clamped, because a clamp
                # turns an infeasible sortie into a feasible-looking one.
                floor = (float(reserve_energy_wh)
                         + float(self.search.constraints.config.extra_reserve_wh))
                if search_start_energy < floor - 1e-9:
                    if restore is not None:
                        self.search.heuristic = restore   # type: ignore[method-assign]
                    return LegPlan(
                        success=False,
                        failure_reason=(
                            f"{START_STUB_INFEASIBLE}: the take-off stub costs "
                            f"{lift_energy:.6f} Wh, leaving "
                            f"{search_start_energy:.6f} Wh at the resolved start "
                            f"against a {floor:.6f} Wh reserve"),
                    )
        try:
            search = self.search.plan(
                origin, target,
                payload_weight=payload_weight,
                mission_state=mission_state,
                start_energy_wh=search_start_energy,
                reserve_energy_wh=reserve_energy_wh,
                terminal_energy_wh=terminal_energy_wh,
                home=home,
                empty_mass=empty_mass,
                t0=t0,
                dynamic_mode=dynamic_mode,
                resource_dominance=self.resource_dominance,
                # Opt-in per leg, like the other two flags: None is the default
                # and leaves the search exactly as every published run had it.
                incumbent=incumbent,
                energy_bound=energy_bound,
            )
        finally:
            if restore is not None:
                self.search.heuristic = restore   # type: ignore[method-assign]
        if self.use_a1_anchor:
            # The admissibility guard below must NOT depend on whether anyone
            # attached a diagnostics sink -- a correctness check that only runs
            # in debug mode is not a correctness check. `h(start)` is therefore
            # computed whenever it could be needed, and only skipped when the
            # leg failed and nobody is recording.
            h_start = float("inf")
            # Re-resolve now that `plan()` has installed its own view: this is
            # the goal the search actually used. Asserting the match rather than
            # assuming it is the whole point of the Stage 11-C1R correction.
            post = self.search._resolve(target, snap=True, t=t0)
            post_goal = tuple(int(v) for v in post) if post is not None else None
            matches = (post_goal == goal_index)
            if anchored and not matches:
                raise PermissionError(
                    f"A1 anchor was built for goal {goal_index} but the search "
                    f"resolved the same target to {post_goal}. An anchor for a "
                    "different goal is not a bound on this search.")
            if anchored and (search.success or self.leg_diagnostics is not None):
                start_resolved = self.search._resolve(origin, snap=True, t=t0)
                if start_resolved is not None:
                    h_start = float(
                        table.lookup(tuple(int(v) for v in start_resolved)))
            # An admissible anchor that says `inf` claims no path exists, and a
            # one-state anchor says it about everywhere. Either is a SCENARIO
            # fact on an unreachable leg -- an isolated flyable pocket is a legal
            # map -- and a CORRECTNESS failure the moment the search finds a path
            # anyway, because then the anchor over-estimated. Reachability is
            # only known afterwards, so the check belongs here rather than at
            # build time.
            if anchored and search.success and (math.isinf(h_start)
                                                or table.entries <= 1):
                raise PermissionError(
                    f"A1 anchor for resolved goal {goal_index} settled "
                    f"{table.entries} state(s) and gives h(start)={h_start}, yet "
                    "the search found a path on this leg: the anchor "
                    "over-estimates and is not admissible. This is the Stage "
                    "11-C1 degenerate-anchor signature.")
        if self.use_a1_anchor and self.leg_diagnostics is not None:
            self.leg_diagnostics.append({
                "mission_state": str(mission_state),
                "carrying": bool(carrying),
                "raw_goal": list(raw_goal),
                "resolved_goal": list(goal_index) if anchored else None,
                "snapped": bool(snapped),
                "anchored": bool(anchored),
                "goal_unresolvable": not anchored,
                "anchor_goal": list(goal_index) if anchored else None,
                "anchor_goal_matches_resolved": bool(matches),
                "anchor_settled_states": int(table.entries) if anchored else 0,
                "h_a1_start": h_start,
                "expanded": int(search.expanded_nodes),
                "budget_exhausted": bool((not search.success)
                                         and search.expanded_nodes
                                         >= self.search.max_expansions),
                # A cached table keeps its ORIGINAL build time, so charging it
                # again would triple-count the depot anchor across a mission.
                # The build cost belongs to the leg that paid it.
                "anchor_cache_hit": bool(cache_hit),
                "anchor_build_s": (0.0 if (cache_hit or not anchored)
                                   else float(getattr(table, "build_wall_s", 0.0))),
                "search_s": float(search.runtime_ms) / 1000.0,
                "success": bool(search.success),
            })
        if not search.success:
            return LegPlan(
                success=False,
                expanded_nodes=search.expanded_nodes,
                runtime_ms=search.runtime_ms,
                failure_reason=search.failure_reason,
                result=search,
            )

        lift = self._vertical_leg(origin, search.waypoints[0], mass, carrying)
        drop = self._vertical_leg(search.waypoints[-1], target, mass, carrying)
        return LegPlan(
            success=True,
            waypoints=[
                [float(v) for v in np.asarray(origin, dtype=np.float64)],
                *search.waypoints,
                [float(v) for v in np.asarray(target, dtype=np.float64)],
            ],
            distance_m=search.distance_m + lift[0] + drop[0],
            duration_s=search.duration_s + lift[1] + drop[1],
            energy_wh=search.energy_wh + lift[2] + drop[2],
            risk_accum=search.risk_accum,
            expanded_nodes=search.expanded_nodes,
            runtime_ms=search.runtime_ms,
            result=search,
        )

    # ------------------------------------------------------------------ #
    # the interface
    # ------------------------------------------------------------------ #
    def plan(
        self,
        uav: UAVState,
        task: Any,
        plan_return: bool = True,
        start_energy_wh: float | None = None,
    ) -> MissionPlan:
        """Plan the delivery of `task` by `uav`, verified against the battery."""
        payload = float(task.payload_weight)
        available = (
            uav.remaining_energy if start_energy_wh is None else float(start_energy_wh)
        )
        reserve = uav.battery.reserve_energy + self.extra_reserve_wh
        delivery_mass = uav.delivery_mass(payload)
        return_mass = uav.return_mass

        plan = MissionPlan(
            feasible=False,
            uav_id=uav.uav_id,
            task_id=int(getattr(task, "task_id", -1)),
            planner=self.search.name,
            payload_weight=payload,
            reserve_wh=reserve,
        )

        # ---- capacity, before any search ------------------------------ #
        if not uav.can_carry(payload):
            plan.failure_reason = (
                f"payload {payload:.2f} kg exceeds the free capacity "
                f"{uav.payload.remaining_capacity:.2f} kg"
            )
            return plan

        origin = np.asarray(uav.position, dtype=np.float64)
        target = np.asarray(task.location, dtype=np.float64)

        # ---- outbound cruise (with take-off / descent stubs) ---------- #
        outbound = self.plan_leg(
            origin, target,
            mass=delivery_mass,
            carrying=True,
            mission_state=MissionState.DELIVERY,
            payload_weight=payload,
            start_energy_wh=available,
            reserve_energy_wh=reserve,
            home=uav.home_base,
            empty_mass=uav.empty_mass,
        )
        plan.outbound_result = outbound.result
        plan.expanded_nodes += outbound.expanded_nodes
        plan.runtime_ms += outbound.runtime_ms
        if not outbound.success:
            plan.failure_reason = f"outbound leg: {outbound.failure_reason}"
            return plan

        plan.outbound = outbound.waypoints
        plan.distance_out_m = outbound.distance_m
        plan.duration_out_s = outbound.duration_s
        plan.energy_out_wh = outbound.energy_wh
        plan.risk_out = outbound.risk_accum

        # ---- unload hover --------------------------------------------- #
        plan.duration_hover_s = self.unload_time
        plan.energy_hover_wh = self.energy_model.hover_energy(
            delivery_mass, self.unload_time, carrying_payload=True
        )

        if not plan_return:
            plan.margin_wh = available - (
                plan.energy_out_wh + plan.energy_hover_wh + reserve
            )
            plan.feasible = plan.margin_wh >= 0.0
            if not plan.feasible:
                plan.failure_reason = "one-way energy already breaches the reserve"
            return plan

        # ---- return leg, at the EMPTY mass ---------------------------- #
        energy_at_drop = available - plan.energy_out_wh - plan.energy_hover_wh
        inbound = self.plan_leg(
            target, uav.home_base,
            mass=return_mass,
            carrying=False,
            mission_state=MissionState.RETURN,
            payload_weight=0.0,
            start_energy_wh=max(energy_at_drop, 0.0),
            reserve_energy_wh=reserve,
            home=uav.home_base,
            empty_mass=uav.empty_mass,
        )
        plan.inbound_result = inbound.result
        plan.expanded_nodes += inbound.expanded_nodes
        plan.runtime_ms += inbound.runtime_ms
        if not inbound.success:
            plan.failure_reason = f"return leg: {inbound.failure_reason}"
            return plan

        plan.inbound = inbound.waypoints
        plan.distance_return_m = inbound.distance_m
        plan.duration_return_s = inbound.duration_s
        plan.energy_return_wh = inbound.energy_wh
        plan.risk_return = inbound.risk_accum

        # ---- (6) verified against the paths that were actually found --- #
        report = uav.battery.check_feasible(
            plan.energy_out_wh + plan.energy_hover_wh,
            plan.energy_return_wh,
            self.extra_reserve_wh,
        ) if start_energy_wh is None else None

        required = plan.energy_total_wh + reserve
        plan.margin_wh = available - required
        plan.feasible = plan.margin_wh >= -1e-9
        if not plan.feasible:
            plan.failure_reason = (
                "round trip breaches the battery reserve: "
                f"needs {required:.1f} Wh, has {available:.1f} Wh"
            )
        elif report is not None and not report.feasible:
            # Belt and braces: the Battery object must agree with the arithmetic.
            plan.feasible = False
            plan.failure_reason = f"battery check: {report.reason}"
        return plan


def plan_path(
    environment: Any,
    uav_state: UAVState,
    task: Any,
    cfg: Mapping[str, Any] | None = None,
    planner: PathPlanner | AStar3D | None = None,
    variant: str = "astar",
    plan_return: bool = True,
) -> MissionPlan:
    """The Stage-4 entry point:  environment + uav_state + task -> plan.

    `environment` may be a `CityScenario` or a bare `VoxelMap`. Passing a prepared
    `PathPlanner` avoids rebuilding the constraint grids for every query, which is
    what the Stage-5 simulator and the Stage-8 label generator will do.
    """
    voxel_map = getattr(environment, "voxel_map", environment)
    obstacles = getattr(environment, "obstacles", None)

    if isinstance(planner, PathPlanner):
        engine = planner
    elif planner is not None:
        engine = PathPlanner(
            voxel_map=voxel_map,
            energy_model=planner.energy_model,
            search=planner,
            unload_time=float(
                (cfg or {}).get("uav", {}).get("payload", {}).get("unload_time", 20.0)
            ),
        )
    else:
        if cfg is None:
            raise ValueError("plan_path needs either a prepared planner or a config")
        engine = PathPlanner.from_config(
            cfg, voxel_map, obstacles=obstacles, variant=variant
        )
    return engine.plan(uav_state, task, plan_return=plan_return)
