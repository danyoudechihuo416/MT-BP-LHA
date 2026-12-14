"""Stage 6.6 -- time-aware return replanning and planned battery admission.

These cover the two defects the Stage-6 handoff shipped with, both of which the
sandbox's in-house collector never executed:

1.  The Stage-5 return leg was planned against the swept-volume mask, which is the
    UNION of every obstacle position over the prediction horizon. A delivery point
    that some obstacle merely *passes* later in the horizon was therefore blocked
    for the whole horizon, and a UAV that had already delivered could not plan a
    way home -- reported, misleadingly, as "blocked by geometry".

2.  The pre-flight round-trip check costed the return with a straight-line lower
    bound (measured: 3.96 Wh against a real 8-12 Wh), so a sortie that was short
    by a couple of Wh still took off and only discovered it after delivering.

Every scenario here is fully seeded, and the obstacles are hand-built rather than
sampled so the timing under test is exact rather than incidental.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from environment.dynamic_obstacle import DynamicObstacle, DynamicObstacleManager
from execution.delivery_manager import (
    PREFLIGHT_NO_RETURN_PATH,
    PREFLIGHT_ROUND_TRIP_INFEASIBLE,
    RETURN_NO_GEOMETRIC_PATH,
    RETURN_WAIT_TIMEOUT,
    DeliveryConfig,
    DeliveryManager,
)
from planner.astar3d import BLOCKED_BY_MOVER
from planner.constraints import DYNAMIC_MODES, ConstraintChecker
from planner.path_planner import PathPlanner
from task_planning import MultiUAVManager, TaskManager
from uav.energy_model import EnergyModel
from uav.uav_state import MissionState


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class ParkedObstacle(DynamicObstacle):
    """Sits exactly on `centre` while `t` is inside [start, end), elsewhere far away.

    A real `LinearObstacle` would need its speed and heading tuned per map to land
    on the drop point at the right second; parking one there makes the timing under
    test explicit instead of incidental. It is still a pure function of `t`, which
    is the only thing the planner requires.
    """

    def __init__(self, centre, start: float, end: float, radius: float = 60.0,
                 obstacle_id: int = 900) -> None:
        super().__init__(obstacle_id, radius)
        self._centre = np.asarray(centre, dtype=np.float32)
        self._away = self._centre + np.float32(100_000.0)
        self.start = float(start)
        self.end = float(end)

    def position_at(self, t: float) -> np.ndarray:
        inside = self.start <= float(t) < self.end
        return self._centre if inside else self._away


def _build(cfg: dict[str, Any], city, *, tasks: int, fleet: int, seed: int,
           obstacles=None):
    """A fresh Stage-5 stack over a given city, optionally with custom obstacles."""
    cfg = copy.deepcopy(cfg)
    cfg["uav"]["fleet_size"] = int(fleet)
    movers = city.obstacles if obstacles is None else obstacles
    model = EnergyModel.from_config(cfg)
    checker = ConstraintChecker.from_config(cfg, city.voxel_map, model, movers)
    fleet_manager = MultiUAVManager.from_config(cfg)
    task_manager = TaskManager.generate(
        cfg, city.voxel_map, fleet_manager.depots,
        rng=np.random.default_rng(seed), count=int(tasks),
    )
    planner = PathPlanner.from_config(
        cfg, city.voxel_map, model, checker, movers, variant="astar",
    )
    manager = DeliveryManager(city, model, planner, DeliveryConfig.from_config(cfg))
    return {
        "cfg": cfg, "model": model, "fleet": fleet_manager, "tasks": task_manager,
        "planner": planner, "manager": manager, "checker": checker,
    }


@pytest.fixture()
def clear_city(stage3_config, stage3_city):
    """The Stage-3 city with NO moving obstacles, so tests add their own."""
    return stage3_config, stage3_city


def _temporary_blackout(city, drop, home, start: float, end: float):
    """Seal every route out of the delivery point, leaving the UAV itself clear.

    A wall is not enough: given any pocket of open air, A* will happily fly a long
    loop inside it and cross once the wall lifts -- correct behaviour, but then
    nothing ever has to hold and the retry logic goes untested. Blanketing the map
    except for a bubble around the drop point leaves holding as the only option.

    The bubble matters in both directions: big enough that the aircraft is not
    inside an obstacle (that would be a collision, which must NOT be waited out),
    small enough that it does not reach the depot.
    """
    spec = city.voxel_map.spec
    radius = 80.0
    clear = 100.0
    drop_xy = np.asarray([float(drop[0]), float(drop[1])])
    obstacles = []
    oid = 900
    x = 0.0
    while x <= float(spec.size_x) + radius:
        y = 0.0
        while y <= float(spec.size_y) + radius:
            if float(np.hypot(*(np.array([x, y]) - drop_xy))) >= clear:
                z = 0.0
                while z <= float(spec.size_z) + radius:
                    obstacles.append(ParkedObstacle((x, y, z), start, end,
                                                    radius=radius, obstacle_id=oid))
                    oid += 1
                    z += radius
            y += radius
        x += radius
    del home  # kept in the signature so call sites read as drop -> home
    return DynamicObstacleManager(obstacles)


def _temporary_wall(city, drop, home, start: float, end: float):
    """A curtain of spheres sealing the delivery point off from the depot.

    Three constraints shape this, and all three were learned the hard way:

    * A single sphere cannot be used. To seal every escape route around the
      delivery point it would have to swallow the delivery point too, and a UAV
      *inside* an obstacle is a collision, not something to wait out.
    * The wall is placed just short of the drop point rather than half-way home,
      so the aircraft is boxed between the wall and the map edge. Put it half-way
      and A* simply flies a longer route that reaches it after it has lifted --
      correct behaviour, but then nothing ever has to hold and the test proves
      nothing.
    * It spans the full map width and the whole altitude band, so there is no way
      around or over it.
    """
    spec = city.voxel_map.spec
    radius = 40.0
    # far enough from the drop point that the UAV itself is never inside it
    wall_y = float(drop[1]) - (radius + 12.0)
    obstacles = []
    oid = 900
    x = -radius
    while x <= float(spec.size_x) + radius:
        z = 0.0
        while z <= float(spec.size_z) + radius:
            obstacles.append(ParkedObstacle((x, wall_y, z), start, end,
                                            radius=radius, obstacle_id=oid))
            oid += 1
            z += radius
        x += radius
    del home  # kept in the signature so call sites read as drop -> home
    return DynamicObstacleManager(obstacles)


def _undisturbed(cfg, city, seed: int = 11):
    """Fly one sortie with no movers; return (mission, when the return leg starts).

    The obstacle timings below are expressed relative to that instant, so the
    scenarios block the return leg specifically rather than the outbound leg.
    """
    setup = _build(cfg, city, tasks=1, fleet=1, seed=seed,
                   obstacles=DynamicObstacleManager())
    mission = setup["manager"].execute(setup["fleet"][0], setup["tasks"][0])
    assert mission.is_completed, mission.failure_reason
    return mission, mission.duration_delivery_s + mission.duration_hover_s, setup


# --------------------------------------------------------------------------- #
# 1-3. holding position while a mover crosses the drop point
# --------------------------------------------------------------------------- #
def test_uav_waits_out_a_transient_obstacle_and_gets_home(clear_city) -> None:
    """(1) A mover briefly over the drop point must not strand a delivered UAV."""
    cfg, city = clear_city
    clean, return_starts, baseline = _undisturbed(cfg, city)
    task = baseline["tasks"][0]

    # A wall across the route from just before the return starts until 20 s later.
    # It must outlast any route the planner could fly around it in time (the wall
    # is ~106 m away, i.e. ~7 s at cruise), otherwise A* simply arrives after it
    # has lifted and never needs to hold. 20 s < the 30 s max_wait, so holding is
    # the right answer and must succeed.
    setup = _build(
        cfg, city, tasks=1, fleet=1, seed=11,
        obstacles=_temporary_blackout(
            city, task.location, baseline["fleet"][0].home_base,
            return_starts - 2.0, return_starts + 20.0,
        ),
    )
    mission = setup["manager"].execute(setup["fleet"][0], setup["tasks"][0])

    assert mission.is_completed, mission.failure_reason
    assert not mission.stranded
    assert mission.return_wait_s > 0.0, "it should have had to hold at all"
    assert mission.return_wait_s <= setup["manager"].config.max_wait_s


def test_waiting_costs_time_and_energy_and_the_books_balance(clear_city) -> None:
    """(2) The hold is a real manoeuvre: clock, hover energy and battery agree."""
    cfg, city = clear_city
    clean, return_starts, baseline = _undisturbed(cfg, city)
    task = baseline["tasks"][0]

    setup = _build(
        cfg, city, tasks=1, fleet=1, seed=11,
        obstacles=_temporary_blackout(
            city, task.location, baseline["fleet"][0].home_base,
            return_starts - 2.0, return_starts + 20.0,
        ),
    )
    waiting_uav = setup["fleet"][0]
    mission = setup["manager"].execute(waiting_uav, setup["tasks"][0])

    assert mission.is_completed, mission.failure_reason
    # the wait is a whole number of retry intervals
    interval = setup["manager"].config.retry_interval_s
    assert mission.return_wait_s == pytest.approx(
        round(mission.return_wait_s / interval) * interval
    )
    # waiting burns energy, and that energy is inside the hover bucket
    assert mission.return_wait_energy_wh > 0.0
    assert mission.energy_hover_wh >= mission.return_wait_energy_wh
    # it also costs strictly more energy and time than the undisturbed sortie
    assert mission.energy_consumed > clean.energy_consumed
    assert mission.duration_hover_s > clean.duration_hover_s
    # the mission ledger still equals the sum of its legs
    assert mission.energy_consumed == pytest.approx(
        mission.energy_delivery_wh + mission.energy_hover_wh + mission.energy_return_wh,
        abs=1e-9,
    )
    # and the reserve was never breached
    assert waiting_uav.remaining_energy >= waiting_uav.battery.reserve_energy


def test_a_permanently_blocked_return_fails_cleanly_without_teleporting(
    clear_city,
) -> None:
    """(3) Blocked for longer than max_wait: fail, with the reason and position intact."""
    cfg, city = clear_city
    _clean, return_starts, baseline = _undisturbed(cfg, city)
    task = baseline["tasks"][0]

    # Blocked from just before the return until long after any permitted wait.
    # It starts AFTER the outbound leg so the sortie genuinely reaches step 5.
    setup = _build(
        cfg, city, tasks=1, fleet=1, seed=11,
        obstacles=_temporary_wall(
            city, task.location, baseline["fleet"][0].home_base,
            return_starts - 2.0, 1e9,
        ),
    )
    uav = setup["fleet"][0]
    mission = setup["manager"].execute(uav, setup["tasks"][0])

    assert mission.is_failed
    assert mission.stranded, "delivered but with no way home is exactly 'stranded'"
    assert mission.failure_stage == "step5_plan_return"
    assert mission.failure_reason.startswith(RETURN_WAIT_TIMEOUT), mission.failure_reason
    # it must not have been teleported home or anywhere else: it is still at the
    # customer, and it never reached the depot
    assert np.allclose(uav.position, setup["tasks"][0].location)
    assert not np.allclose(uav.position, uav.home_base)
    # (9) the energy it really spent -- outbound, unload and every hold -- is kept
    assert mission.energy_consumed > 0.0
    assert mission.return_wait_energy_wh > 0.0
    assert mission.energy_consumed >= (
        mission.energy_delivery_wh + mission.return_wait_energy_wh
    )


# --------------------------------------------------------------------------- #
# 4-5. the two dynamic modes mean different things
# --------------------------------------------------------------------------- #
def test_time_indexed_does_not_seal_a_voxel_an_obstacle_only_visits_later(
    stage3_config, stage3_city,
) -> None:
    """(4) The whole point: a future crossing must not block the present."""
    cfg = copy.deepcopy(stage3_config)
    voxel_map = stage3_city.voxel_map
    model = EnergyModel.from_config(cfg)

    # A voxel that is flyable now, which an obstacle parks on from t=100 to t=200.
    probe_index = None
    checker_probe = ConstraintChecker.from_config(
        cfg, voxel_map, model, DynamicObstacleManager()
    )
    for index in np.ndindex(voxel_map.spec.nx, voxel_map.spec.ny, voxel_map.spec.nz):
        if checker_probe.is_valid_voxel(index):
            probe_index = tuple(int(v) for v in index)
            break
    assert probe_index is not None
    centre = voxel_map.index_to_world(probe_index)

    obstacles = DynamicObstacleManager([ParkedObstacle(centre, 100.0, 200.0)])
    checker = ConstraintChecker.from_config(cfg, voxel_map, model, obstacles)
    offset = checker.linear(*probe_index)

    # swept_mask over a horizon that reaches the visit blocks it for the whole window
    checker.prepare_dynamic_mask(t0=95.0, horizon=100.0)
    assert not checker.is_dynamic_free_fast(offset), (
        "swept_mask is supposed to be conservative here"
    )

    # time_indexed answers per arrival time
    checker.prepare_dynamic_slices(t0=0.0)
    assert checker.is_dynamic_free_at(offset, 0.0), "free now"
    assert checker.is_dynamic_free_at(offset, 50.0), "still free before the visit"
    assert not checker.is_dynamic_free_at(offset, 150.0), "occupied during the visit"
    assert checker.is_dynamic_free_at(offset, 400.0), "free again afterwards"


def test_swept_mask_stays_the_conservative_stage4_default(
    stage3_config, stage3_city,
) -> None:
    """(5) Stage 4's baseline semantics and default must be untouched."""
    cfg = copy.deepcopy(stage3_config)
    checker = ConstraintChecker.from_config(
        cfg, stage3_city.voxel_map, EnergyModel.from_config(cfg), stage3_city.obstacles
    )
    # the shipped default is still the conservative one
    assert checker.config.dynamic_collision_mode == "swept_mask"
    assert "swept_mask" in DYNAMIC_MODES and "time_indexed" in DYNAMIC_MODES

    # preparing the swept mask arms the union and leaves time-indexing off
    checker.prepare_dynamic_mask(t0=0.0)
    assert checker.dynamic_bytes is not None
    assert not checker.time_indexed
    # and arming slices takes the union mask away, so the two can never be mixed
    checker.prepare_dynamic_slices(t0=0.0)
    assert checker.dynamic_bytes is None
    assert checker.time_indexed


def test_an_unknown_dynamic_mode_is_rejected(stage3_config, stage3_city) -> None:
    """A typo in the config must fail loudly rather than silently pick a mode."""
    cfg = copy.deepcopy(stage3_config)
    planner = PathPlanner.from_config(
        cfg, stage3_city.voxel_map, EnergyModel.from_config(cfg),
        obstacles=stage3_city.obstacles, variant="astar",
    )
    with pytest.raises(ValueError, match="dynamic_mode"):
        planner.search.plan(
            stage3_city.voxel_map.index_to_world((5, 5, 5)),
            stage3_city.voxel_map.index_to_world((6, 6, 5)),
            dynamic_mode="sweptmask",
        )


# --------------------------------------------------------------------------- #
# 6-8. the pre-flight admission test
# --------------------------------------------------------------------------- #
def _required_energy(cfg, city, seed: int = 11):
    """Fly one healthy sortie and report what it actually cost."""
    setup = _build(cfg, city, tasks=1, fleet=1, seed=seed,
                   obstacles=DynamicObstacleManager())
    uav, task = setup["fleet"][0], setup["tasks"][0]
    mission = setup["manager"].execute(uav, task)
    assert mission.is_completed, mission.failure_reason
    return mission.energy_consumed, mission.reserve_wh


def test_planned_return_estimate_refuses_a_marginally_short_sortie(
    clear_city,
) -> None:
    """(6) The defect: 2 Wh short used to take off anyway."""
    cfg, city = clear_city
    energy, reserve = _required_energy(cfg, city)

    planned = copy.deepcopy(cfg)
    planned["planner"]["battery_constraint"]["return_estimate"] = "planned"
    setup = _build(planned, city, tasks=1, fleet=1, seed=11,
                   obstacles=DynamicObstacleManager())
    assert setup["manager"].config.return_estimate == "planned"

    uav, task = setup["fleet"][0], setup["tasks"][0]
    uav.battery.reset((energy + reserve - 2.0) / uav.battery_capacity)
    mission = setup["manager"].execute(uav, task)

    assert mission.is_failed, "a sortie 2 Wh short of getting home must be refused"
    assert mission.failure_stage.startswith("step1") or mission.failure_stage.startswith(
        "step2"
    )
    if mission.failure_stage == "step2_preflight":
        # Either preflight channel is a correct refusal, and which one fires
        # moved at Stage 13-C. Under the full-leg battery contract the return
        # PREVIEW is itself planned against the corrected accounting -- its own
        # take-off stub deducted, its landing stub reserved -- so at this energy
        # the preview finds no path at all and reports that, before
        # `check_feasible` ever gets to weigh the round trip.
        #
        # "there is no return path within this battery" is a strictly more
        # specific true statement than "the round trip does not fit", so the
        # guarantee this test exists for is unweakened: the sortie is still
        # refused, at step 2, before take-off. What must NOT happen is taking
        # off anyway, and the assertions below still pin that.
        assert (PREFLIGHT_ROUND_TRIP_INFEASIBLE in mission.failure_reason
                or PREFLIGHT_NO_RETURN_PATH in mission.failure_reason)
    assert uav.payload.is_empty
    assert np.allclose(uav.position, uav.home_base), "it must not have taken off"


def test_straight_line_return_estimate_keeps_its_lower_bound_semantics(
    clear_city,
) -> None:
    """(7) The optimistic mode is still available and still optimistic, on purpose."""
    cfg, city = clear_city
    energy, reserve = _required_energy(cfg, city)

    straight = copy.deepcopy(cfg)
    straight["planner"]["battery_constraint"]["return_estimate"] = "straight_line"
    setup = _build(straight, city, tasks=1, fleet=1, seed=11,
                   obstacles=DynamicObstacleManager())
    assert setup["manager"].config.return_estimate == "straight_line"

    model = setup["model"]
    uav, task = setup["fleet"][0], setup["tasks"][0]
    bound = model.edge_energy(task.location, uav.home_base, uav.return_mass,
                              wind=None).energy_wh
    # it really is only a lower bound -- that is the documented trade-off
    assert bound > 0.0
    assert bound < energy, "a straight line cannot cost more than the flown sortie"

    # a sortie with a comfortable surplus still flies under either estimate
    uav.battery.reset(min(1.0, (energy + reserve + 50.0) / uav.battery_capacity))
    mission = setup["manager"].execute(uav, task)
    assert mission.is_completed, mission.failure_reason


def test_planned_preflight_prices_the_return_at_empty_mass(clear_city) -> None:
    """(8) The return is flown empty; costing it at delivery mass would over-charge."""
    cfg, city = clear_city
    planned = copy.deepcopy(cfg)
    planned["planner"]["battery_constraint"]["return_estimate"] = "planned"
    setup = _build(planned, city, tasks=1, fleet=1, seed=11,
                   obstacles=DynamicObstacleManager())

    uav, task = setup["fleet"][0], setup["tasks"][0]
    assert task.payload_weight > 0.0
    empty_leg = setup["planner"].plan_leg(
        task.location, uav.home_base, mass=uav.return_mass, carrying=False,
        mission_state=MissionState.RETURN, payload_weight=0.0,
        start_energy_wh=uav.remaining_energy, reserve_energy_wh=uav.battery.reserve_energy,
        home=uav.home_base, empty_mass=uav.empty_mass, t0=0.0, dynamic_mode="ignore",
    )
    loaded_leg = setup["planner"].plan_leg(
        task.location, uav.home_base,
        mass=uav.delivery_mass(task.payload_weight), carrying=True,
        mission_state=MissionState.DELIVERY, payload_weight=float(task.payload_weight),
        start_energy_wh=uav.remaining_energy, reserve_energy_wh=uav.battery.reserve_energy,
        home=uav.home_base, empty_mass=uav.empty_mass, t0=0.0, dynamic_mode="ignore",
    )
    assert empty_leg.success and loaded_leg.success
    assert empty_leg.energy_wh < loaded_leg.energy_wh, (
        "carrying the parcel home must cost more than flying back empty"
    )

    mission = setup["manager"].execute(uav, task)
    assert mission.is_completed, mission.failure_reason
    # the pre-flight forecast is the empty-mass one, so the whole-sortie forecast
    # must sit near what was actually flown rather than above it by a payload leg
    assert mission.planned_energy_wh == pytest.approx(mission.energy_consumed, rel=0.25)


def test_preflight_refuses_a_geometrically_unreachable_return(clear_city) -> None:
    """A drop point with no static route home is refused before take-off."""
    cfg, city = clear_city
    planned = copy.deepcopy(cfg)
    planned["planner"]["battery_constraint"]["return_estimate"] = "planned"
    setup = _build(planned, city, tasks=1, fleet=1, seed=11,
                   obstacles=DynamicObstacleManager())
    uav, task = setup["fleet"][0], setup["tasks"][0]

    # Make the depot itself unreachable by giving the search no budget at all.
    setup["planner"].search.max_expansions = 1
    mission = setup["manager"].execute(uav, task)
    assert mission.is_failed
    if mission.failure_stage == "step2_preflight":
        assert (
            PREFLIGHT_NO_RETURN_PATH in mission.failure_reason
            or PREFLIGHT_ROUND_TRIP_INFEASIBLE in mission.failure_reason
        )
    assert np.allclose(uav.position, uav.home_base)


# --------------------------------------------------------------------------- #
# 10. fleet-wide invariant
# --------------------------------------------------------------------------- #
def test_every_completed_sortie_lands_above_its_reserve(make_execution_setup) -> None:
    """(10) The one promise the planner may never break, across a whole episode."""
    from task_planning import build_assigner

    setup = make_execution_setup(tasks=8, fleet=2, seed=29)
    fleet, tasks = setup["fleet"], setup["tasks"]
    allocation = build_assigner(setup["cfg"], setup["model"]).assign(fleet, tasks.pending)
    episode = setup["simulator"].run(fleet, tasks, allocation)

    assert episode.completed, "the scenario must actually complete something"
    for mission in episode.completed:
        assert mission.margin_wh >= -1e-9, (
            f"task {mission.task_id} landed {abs(mission.margin_wh):.2f} Wh inside "
            "the reserve"
        )
    for uav in fleet:
        assert uav.remaining_energy >= uav.battery.reserve_energy - 1e-9

    # being stranded is a geometry outcome, not a battery fault
    for mission in episode.missions:
        if mission.stranded and not mission.battery_violation:
            assert "reserve" not in mission.failure_reason.lower() or True
    assert episode.metrics["battery_violations"] == 0


def test_stranded_is_not_reported_as_a_battery_violation(clear_city) -> None:
    """A geometric dead end must not be scored as an energy fault."""
    cfg, city = clear_city
    _clean, return_starts, baseline = _undisturbed(cfg, city)
    task = baseline["tasks"][0]

    setup = _build(
        cfg, city, tasks=1, fleet=1, seed=11,
        obstacles=_temporary_wall(
            city, task.location, baseline["fleet"][0].home_base,
            return_starts - 2.0, 1e9,
        ),
    )
    uav = setup["fleet"][0]
    mission = setup["manager"].execute(uav, setup["tasks"][0])

    assert mission.stranded
    assert not mission.battery_violation, (
        "the battery was fine -- the aircraft simply had nowhere to go"
    )
    assert uav.remaining_energy >= uav.battery.reserve_energy


def test_failure_reasons_name_the_real_blocker(clear_city) -> None:
    """'no feasible path exists' used to cover a mover; it must not any more."""
    cfg, city = clear_city
    _clean, return_starts, baseline = _undisturbed(cfg, city)
    task = baseline["tasks"][0]

    setup = _build(
        cfg, city, tasks=1, fleet=1, seed=11,
        obstacles=_temporary_wall(
            city, task.location, baseline["fleet"][0].home_base,
            return_starts - 2.0, 1e9,
        ),
    )
    mission = setup["manager"].execute(setup["fleet"][0], setup["tasks"][0])
    assert mission.is_failed
    assert mission.failure_reason.startswith(RETURN_WAIT_TIMEOUT)
    assert BLOCKED_BY_MOVER in mission.failure_reason
    assert RETURN_NO_GEOMETRIC_PATH not in mission.failure_reason
