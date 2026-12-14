"""
Stage 2 unit tests -- UAV state, battery, payload and energy model.

  A. Payload        -- capacity constraint, multi-parcel load/unload
  B. Battery        -- SoC, reserve, consume_energy, and the hard constraint
                       E_out + E_return + E_reserve <= E_available
  C. EnergyModel    -- each power term's expected behaviour, E = sum(P*dt),
                       vertical-rate limiting, wind response
  D. Payload energy -- the required comparison: how energy scales with cargo
  E. UAVState       -- properties, mission phases, telemetry, token
  F. Integration    -- a complete load / out / unload / return cycle

Deliberately NOT covered: task allocation and path search (Stages 3 and 4).

Run with:  pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest

from uav.battery import Battery, BatteryConfig
from uav.energy_model import EnergyModel, EnergyModelConfig
from uav.payload import Payload, PayloadCapacityError
from uav.uav_state import UAV_TOKEN_FEATURES, MissionState, UAVState

TOLERANCE = 1e-6
DEPOT = np.array([0.0, 0.0, 60.0])
DROP = np.array([2000.0, 0.0, 60.0])


# =========================================================================== #
# A. Payload
# =========================================================================== #
def test_empty_payload_state() -> None:
    payload = Payload(capacity=5.0)
    assert payload.mass == 0.0
    assert payload.is_empty
    assert payload.remaining_capacity == 5.0
    assert payload.utilisation == 0.0
    assert len(payload) == 0


def test_payload_rejects_non_positive_capacity() -> None:
    with pytest.raises(ValueError):
        Payload(capacity=0.0)


def test_load_and_unload_a_single_parcel() -> None:
    payload = Payload(capacity=5.0)
    parcel = payload.load(2.5)
    assert payload.mass == 2.5
    assert payload.remaining_capacity == 2.5
    assert abs(payload.utilisation - 0.5) < TOLERANCE
    assert payload.unload(parcel) == 2.5
    assert payload.is_empty


def test_can_carry_respects_the_current_load() -> None:
    payload = Payload(capacity=5.0)
    assert payload.can_carry(5.0)
    payload.load(3.0)
    assert payload.can_carry(2.0)
    assert not payload.can_carry(2.5)


def test_overloading_raises() -> None:
    payload = Payload(capacity=5.0)
    payload.load(4.0)
    with pytest.raises(PayloadCapacityError):
        payload.load(1.5)
    assert payload.mass == 4.0            # the failed load changed nothing


def test_negative_weight_is_rejected() -> None:
    payload = Payload(capacity=5.0)
    with pytest.raises(ValueError):
        payload.load(-1.0)
    with pytest.raises(ValueError):
        payload.can_carry(-1.0)


def test_multiple_parcels_for_multi_drop_routes() -> None:
    payload = Payload(capacity=5.0)
    payload.load(1.5, parcel_id=101)
    payload.load(2.0, parcel_id=102)
    assert payload.parcel_count == 2
    assert abs(payload.mass - 3.5) < TOLERANCE
    assert 101 in payload
    assert payload.weight_of(102) == 2.0
    assert payload.unload(101) == 1.5     # release exactly one parcel
    assert abs(payload.mass - 2.0) < TOLERANCE
    assert 101 not in payload


def test_duplicate_parcel_id_is_rejected() -> None:
    payload = Payload(capacity=5.0)
    payload.load(1.0, parcel_id=7)
    with pytest.raises(ValueError):
        payload.load(1.0, parcel_id=7)


def test_unloading_an_absent_parcel_raises() -> None:
    payload = Payload(capacity=5.0)
    with pytest.raises(KeyError):
        payload.unload(999)


def test_unload_all_empties_the_bay() -> None:
    payload = Payload(capacity=5.0)
    payload.load(1.0)
    payload.load(2.0)
    assert abs(payload.unload() - 3.0) < TOLERANCE
    assert payload.is_empty


def test_payload_from_config(config: dict) -> None:
    payload = Payload.from_config(config["uav"]["payload"])
    assert payload.capacity == config["uav"]["payload"]["capacity"]
    assert payload.unload_time == config["uav"]["payload"]["unload_time"]


# =========================================================================== #
# B. Battery
# =========================================================================== #
def test_battery_starts_full_by_default() -> None:
    battery = Battery(capacity_wh=520.0)
    assert battery.remaining_energy == 520.0
    assert battery.soc == 1.0
    assert not battery.is_depleted


def test_reserve_and_usable_energy() -> None:
    battery = Battery(capacity_wh=500.0, reserve_soc=0.2)
    assert battery.reserve_energy == 100.0
    assert battery.usable_energy() == 400.0
    assert battery.usable_energy(include_reserve=True) == 500.0


def test_consume_energy_updates_soc() -> None:
    battery = Battery(capacity_wh=500.0, reserve_soc=0.2)
    draw = battery.consume_energy(200.0)
    assert draw.consumed_wh == 200.0
    assert draw.shortfall_wh == 0.0
    assert abs(battery.soc - 0.6) < TOLERANCE
    assert draw.ok
    assert not draw.reserve_breached


def test_consume_energy_flags_the_reserve_breach() -> None:
    battery = Battery(capacity_wh=500.0, reserve_soc=0.2)
    draw = battery.consume_energy(450.0)
    assert draw.reserve_breached
    assert not draw.ok
    assert not draw.depleted


def test_over_draw_clamps_and_reports_rather_than_raising() -> None:
    battery = Battery(capacity_wh=100.0)
    draw = battery.consume_energy(150.0)
    assert draw.consumed_wh == 100.0
    assert draw.shortfall_wh == 50.0
    assert draw.depleted
    assert battery.remaining_energy == 0.0


def test_negative_consumption_is_rejected() -> None:
    with pytest.raises(ValueError):
        Battery(capacity_wh=100.0).consume_energy(-1.0)


def test_landing_threshold_detection() -> None:
    battery = Battery(capacity_wh=500.0, reserve_soc=0.2, min_landing_soc=0.1)
    battery.consume_energy(400.0)                 # 20 % left
    assert not battery.below_landing_threshold
    battery.consume_energy(60.0)                  # 8 % left
    assert battery.below_landing_threshold


def test_feasibility_constraint_holds_at_the_boundary() -> None:
    battery = Battery(capacity_wh=1000.0, reserve_soc=0.2)   # reserve = 200
    exact = battery.check_feasible(energy_out_wh=500.0, energy_return_wh=300.0)
    assert exact.feasible                          # 500 + 300 + 200 == 1000
    assert abs(exact.margin_wh) < 1e-6
    over = battery.check_feasible(energy_out_wh=500.0, energy_return_wh=300.1)
    assert not over.feasible
    assert over.margin_wh < 0.0


def test_feasibility_report_is_truthy_and_explains_itself() -> None:
    battery = Battery(capacity_wh=1000.0, reserve_soc=0.2)
    unreachable = battery.check_feasible(900.0, 50.0)
    assert not unreachable
    assert "reach the delivery point" in unreachable.reason
    no_way_back = battery.check_feasible(500.0, 400.0)
    assert not no_way_back
    assert "return leg" in no_way_back.reason
    assert battery.can_afford(300.0, 200.0) is True


def test_feasibility_uses_remaining_energy_not_the_nameplate() -> None:
    """A half-empty battery must not be declared feasible on capacity alone."""
    battery = Battery(capacity_wh=1000.0, reserve_soc=0.2)
    battery.consume_energy(600.0)                  # 400 Wh left
    assert not battery.check_feasible(300.0, 200.0)                     # remaining
    assert battery.check_feasible(300.0, 200.0, against="capacity")     # nameplate


def test_extra_reserve_tightens_the_constraint() -> None:
    battery = Battery(capacity_wh=1000.0, reserve_soc=0.2)
    assert battery.check_feasible(400.0, 300.0)
    assert not battery.check_feasible(400.0, 300.0, extra_reserve_wh=200.0)


def test_feasibility_rejects_negative_inputs() -> None:
    battery = Battery(capacity_wh=100.0)
    with pytest.raises(ValueError):
        battery.check_feasible(-1.0, 0.0)
    with pytest.raises(ValueError):
        battery.check_feasible(0.0, 0.0, against="nonsense")


def test_recharge_by_duration_and_to_full() -> None:
    battery = Battery(capacity_wh=500.0, recharge_power_w=1800.0)
    battery.consume_energy(300.0)
    added = battery.recharge(duration_s=200.0)     # 1800 W * 200 s = 100 Wh
    assert abs(added - 100.0) < 1e-6
    assert abs(battery.remaining_energy - 300.0) < 1e-6
    battery.recharge(to_full=True)
    assert battery.soc == 1.0
    assert battery.recharge(to_full=True) == 0.0   # already full


def test_time_to_full() -> None:
    battery = Battery(capacity_wh=500.0, recharge_power_w=1000.0)
    battery.consume_energy(250.0)
    assert abs(battery.time_to_full() - 900.0) < 1e-6
    assert Battery(capacity_wh=10.0, recharge_power_w=0.0).time_to_full() == float("inf")


def test_battery_config_requires_the_reserve_above_the_landing_threshold() -> None:
    with pytest.raises(ValueError):
        BatteryConfig(capacity_wh=500.0, reserve_soc=0.05, min_landing_soc=0.10)


def test_battery_from_config_honours_initial_soc(config: dict) -> None:
    section = dict(config["uav"]["battery"])
    section["initial_soc"] = 0.5
    battery = Battery.from_config(section)
    assert abs(battery.soc - 0.5) < TOLERANCE
    assert battery.capacity_wh == section["capacity_wh"]


# =========================================================================== #
# C. EnergyModel
# =========================================================================== #
def test_hover_power_grows_with_mass(energy_model: EnergyModel) -> None:
    powers = [energy_model.hover_power(m) for m in (7.0, 9.0, 12.0)]
    assert powers == sorted(powers)
    assert powers[0] > 0.0


def test_induced_power_falls_with_airspeed(energy_model: EnergyModel) -> None:
    """Translational lift: forward flight is cheaper than hovering, per unit thrust."""
    values = [energy_model.induced_power(12.0, v) for v in (0.0, 5.0, 10.0, 20.0)]
    assert values == sorted(values, reverse=True)


def test_induced_power_grows_with_mass(energy_model: EnergyModel) -> None:
    assert energy_model.induced_power(12.0, 15.0) > energy_model.induced_power(7.0, 15.0)


def test_profile_power_is_mass_independent_and_rises_with_speed(
    energy_model: EnergyModel,
) -> None:
    assert energy_model.profile_power(0.0) > 0.0
    assert energy_model.profile_power(20.0) > energy_model.profile_power(0.0)
    # profile power takes no mass argument at all -- that is the point
    assert energy_model.profile_power(15.0) == energy_model.profile_power(15.0)


def test_parasite_power_scales_with_the_cube_of_airspeed(
    energy_model: EnergyModel,
) -> None:
    single = energy_model.parasite_power(10.0)
    double = energy_model.parasite_power(20.0)
    assert abs(double / single - 8.0) < 1e-6


def test_climbing_costs_more_than_level_flight(energy_model: EnergyModel) -> None:
    level = energy_model.power(9.5, airspeed=15.0, climb_rate=0.0)
    climbing = energy_model.power(9.5, airspeed=15.0, climb_rate=3.0)
    descending = energy_model.power(9.5, airspeed=15.0, climb_rate=-3.0)
    assert climbing > level > descending


def test_power_is_floored_at_the_avionics_draw(energy_model: EnergyModel) -> None:
    plunging = energy_model.power(7.0, airspeed=0.0, climb_rate=-500.0)
    assert plunging >= energy_model.config.avionics_power - TOLERANCE


def test_payload_electronics_add_overhead(energy_model: EnergyModel) -> None:
    without = energy_model.power(9.5, 15.0, 0.0, carrying_payload=False)
    with_cargo = energy_model.power(9.5, 15.0, 0.0, carrying_payload=True)
    expected = energy_model.config.payload_electronics_power
    assert abs((with_cargo - without) - expected) < TOLERANCE


def test_power_rejects_invalid_input(energy_model: EnergyModel) -> None:
    with pytest.raises(ValueError):
        energy_model.power(0.0, 10.0)
    with pytest.raises(ValueError):
        energy_model.power(7.0, -1.0)


def test_airspeed_accounts_for_head_and_tail_wind(energy_model: EnergyModel) -> None:
    velocity = (15.0, 0.0, 0.0)
    assert abs(energy_model.airspeed(velocity, (0.0, 0.0, 0.0)) - 15.0) < TOLERANCE
    assert abs(energy_model.airspeed(velocity, (-6.0, 0.0, 0.0)) - 21.0) < TOLERANCE
    assert abs(energy_model.airspeed(velocity, (6.0, 0.0, 0.0)) - 9.0) < TOLERANCE
    cross = energy_model.airspeed(velocity, (0.0, 6.0, 0.0))
    assert abs(cross - float(np.hypot(15.0, 6.0))) < 1e-6


def test_headwind_only_mode_never_credits_a_tailwind() -> None:
    model = EnergyModel(EnergyModelConfig(wind_penalty_mode="headwind_only"))
    velocity = (15.0, 0.0, 0.0)
    assert abs(model.airspeed(velocity, (-6.0, 0.0, 0.0)) - 21.0) < TOLERANCE
    assert abs(model.airspeed(velocity, (6.0, 0.0, 0.0)) - 15.0) < TOLERANCE
    assert abs(model.airspeed(velocity, (0.0, 9.0, 0.0)) - 15.0) < TOLERANCE


def test_headwind_costs_energy_and_tailwind_saves_it(energy_model: EnergyModel) -> None:
    mass = 9.5
    calm = energy_model.edge_energy(DEPOT, DROP, mass, (0.0, 0.0, 0.0)).energy_wh
    head = energy_model.edge_energy(DEPOT, DROP, mass, (-6.0, 0.0, 0.0)).energy_wh
    tail = energy_model.edge_energy(DEPOT, DROP, mass, (6.0, 0.0, 0.0)).energy_wh
    assert head > calm > tail


def test_edge_energy_equals_power_times_duration(energy_model: EnergyModel) -> None:
    """E = sum(P * dt) must reduce to P * t for a constant-wind level segment."""
    mass = 9.5
    leg = energy_model.edge_energy(DEPOT, DROP, mass, (0.0, 0.0, 0.0))
    power = energy_model.power(mass, airspeed=energy_model.config.cruise_speed,
                              climb_rate=0.0, carrying_payload=True)
    expected_wh = power * leg.duration_s / 3600.0
    assert abs(leg.energy_wh - expected_wh) < 1e-9
    assert abs(leg.mean_power_w - power) < 1e-6


def test_integration_step_does_not_change_a_constant_wind_result() -> None:
    coarse = EnergyModel(EnergyModelConfig(integration_dt=5.0))
    fine = EnergyModel(EnergyModelConfig(integration_dt=0.05))
    a = coarse.edge_energy(DEPOT, DROP, 9.5, (0.0, 0.0, 0.0)).energy_wh
    b = fine.edge_energy(DEPOT, DROP, 9.5, (0.0, 0.0, 0.0)).energy_wh
    assert abs(a - b) < 1e-9


def test_wind_may_be_sampled_from_a_callable(energy_model: EnergyModel) -> None:
    """A position-dependent wind field is integrated along the edge."""
    def gusty(position: np.ndarray) -> tuple[float, float, float]:
        # head wind on the first half, tail wind on the second
        return (-8.0, 0.0, 0.0) if position[0] < 1000.0 else (8.0, 0.0, 0.0)

    varying = energy_model.edge_energy(DEPOT, DROP, 9.5, gusty).energy_wh
    head = energy_model.edge_energy(DEPOT, DROP, 9.5, (-8.0, 0.0, 0.0)).energy_wh
    tail = energy_model.edge_energy(DEPOT, DROP, 9.5, (8.0, 0.0, 0.0)).energy_wh
    assert tail < varying < head


def test_zero_length_segment_is_free(energy_model: EnergyModel) -> None:
    leg = energy_model.edge_energy(DEPOT, DEPOT, 9.5)
    assert leg.distance_m == 0.0
    assert leg.duration_s == 0.0
    assert leg.energy_wh == 0.0


def test_vertical_rate_limit_slows_a_steep_climb(energy_model: EnergyModel) -> None:
    """A 45-degree climb at full cruise would exceed max_climb_rate, so it must slow."""
    cfg = energy_model.config
    steep = energy_model.segment_velocity((0.0, 0.0, 50.0), (100.0, 0.0, 150.0))
    velocity, distance, duration = steep
    assert float(velocity[2]) <= cfg.max_climb_rate + TOLERANCE
    assert duration > distance / cfg.cruise_speed   # slower than unconstrained cruise


def test_shallow_segment_flies_at_cruise_speed(energy_model: EnergyModel) -> None:
    velocity, distance, duration = energy_model.segment_velocity(
        (0.0, 0.0, 60.0), (1000.0, 0.0, 62.0)
    )
    assert abs(float(np.linalg.norm(velocity)) - energy_model.config.cruise_speed) < 1e-6
    assert abs(duration - distance / energy_model.config.cruise_speed) < 1e-9


def test_descent_rate_limit_is_separate(energy_model: EnergyModel) -> None:
    velocity, _, _ = energy_model.segment_velocity((0.0, 0.0, 150.0), (10.0, 0.0, 50.0))
    assert abs(float(velocity[2])) <= energy_model.config.max_descent_rate + TOLERANCE


def test_climbing_a_leg_costs_more_than_flying_it_level(energy_model: EnergyModel) -> None:
    level = energy_model.edge_energy((0.0, 0.0, 60.0), (1000.0, 0.0, 60.0), 9.5)
    climb = energy_model.edge_energy((0.0, 0.0, 60.0), (1000.0, 0.0, 140.0), 9.5)
    assert climb.energy_wh > level.energy_wh


def test_path_energy_equals_the_sum_of_its_segments(energy_model: EnergyModel) -> None:
    path = [(0.0, 0.0, 60.0), (500.0, 0.0, 80.0), (500.0, 500.0, 80.0)]
    total = energy_model.path_energy(path, 9.5, (2.0, 1.0, 0.0))
    legs = [
        energy_model.edge_energy(path[i], path[i + 1], 9.5, (2.0, 1.0, 0.0))
        for i in range(len(path) - 1)
    ]
    assert abs(total.energy_wh - sum(leg.energy_wh for leg in legs)) < 1e-9
    assert abs(total.duration_s - sum(leg.duration_s for leg in legs)) < 1e-9
    assert abs(total.distance_m - sum(leg.distance_m for leg in legs)) < 1e-9


def test_degenerate_path_is_free(energy_model: EnergyModel) -> None:
    assert energy_model.path_energy([(0.0, 0.0, 0.0)], 9.5).energy_wh == 0.0


def test_hover_energy_matches_hover_power(energy_model: EnergyModel) -> None:
    energy = energy_model.hover_energy(9.5, 60.0, carrying_payload=True)
    expected = energy_model.hover_power(9.5, True) * 60.0 / 3600.0
    assert abs(energy - expected) < 1e-9
    with pytest.raises(ValueError):
        energy_model.hover_energy(9.5, -1.0)


def test_energy_model_config_validation() -> None:
    with pytest.raises(ValueError):
        EnergyModelConfig(figure_of_merit=1.5)
    with pytest.raises(ValueError):
        EnergyModelConfig(induced_power_factor=0.5)
    with pytest.raises(ValueError):
        EnergyModelConfig(descent_recovery=1.0)
    with pytest.raises(ValueError):
        EnergyModelConfig(rotor_count=0)
    with pytest.raises(ValueError):
        EnergyModelConfig(wind_penalty_mode="magic")


def test_energy_model_from_full_config(config: dict) -> None:
    model = EnergyModel.from_config(config)
    assert model.config.empty_mass == config["uav"]["airframe"]["empty_mass"]
    assert model.config.cruise_speed == config["uav"]["kinematics"]["cruise_speed"]
    assert model.disc_area > 0.0


def test_hover_power_is_in_a_physically_plausible_band(energy_model: EnergyModel) -> None:
    """A 7 kg multirotor should hover in the few-hundred-W-per-kg band."""
    per_kg = energy_model.hover_power(7.0) / 7.0
    assert 80.0 < per_kg < 250.0


# =========================================================================== #
# D. Payload sensitivity -- the comparison Stage 2 is required to demonstrate
# =========================================================================== #
def test_energy_per_km_increases_monotonically_with_payload(
    energy_model: EnergyModel,
) -> None:
    empty_mass = energy_model.config.empty_mass
    per_km = [energy_model.energy_per_km(empty_mass + w) for w in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)]
    assert per_km == sorted(per_km)
    assert all(b > a for a, b in zip(per_km, per_km[1:])), "each extra kg must cost more"


def test_full_payload_costs_substantially_more_per_km(energy_model: EnergyModel) -> None:
    empty_mass = energy_model.config.empty_mass
    ratio = energy_model.energy_per_km(empty_mass + 5.0) / energy_model.energy_per_km(empty_mass)
    assert 1.2 < ratio < 2.5, f"unexpected payload penalty ratio {ratio:.2f}"


def test_delivery_leg_costs_more_than_the_identical_return_leg(
    energy_model: EnergyModel,
) -> None:
    """The core payload asymmetry: same geometry, loaded out vs empty back."""
    empty_mass = energy_model.config.empty_mass
    out = energy_model.edge_energy(DEPOT, DROP, empty_mass + 5.0)
    back = energy_model.edge_energy(DROP, DEPOT, empty_mass)
    assert abs(out.distance_m - back.distance_m) < TOLERANCE
    assert abs(out.duration_s - back.duration_s) < TOLERANCE
    assert out.energy_wh > back.energy_wh


def test_round_trip_energy_is_asymmetric_by_the_payload_alone(
    energy_model: EnergyModel,
) -> None:
    empty_mass = energy_model.config.empty_mass
    loaded_round_trip = 2.0 * energy_model.edge_energy(
        DEPOT, DROP, empty_mass + 5.0
    ).energy_wh
    realistic = (
        energy_model.edge_energy(DEPOT, DROP, empty_mass + 5.0).energy_wh
        + energy_model.edge_energy(DROP, DEPOT, empty_mass).energy_wh
    )
    # Ignoring the unload would over-estimate the round trip: this is exactly the
    # error the payload-sensitive model exists to avoid.
    assert realistic < loaded_round_trip


def test_hover_endurance_shrinks_with_payload(energy_model: EnergyModel) -> None:
    usable = 416.0
    empty_mass = energy_model.config.empty_mass
    endurances = [
        energy_model.endurance_hover(empty_mass + w, usable) for w in (0.0, 2.5, 5.0)
    ]
    assert endurances == sorted(endurances, reverse=True)
    assert endurances[0] > 600.0     # more than ten minutes when empty


@pytest.mark.parametrize("payload", [0.0, 1.0, 2.5, 5.0])
def test_payload_never_reduces_power_at_fixed_airspeed(
    energy_model: EnergyModel, payload: float
) -> None:
    empty_mass = energy_model.config.empty_mass
    baseline = energy_model.power(empty_mass, 15.0, 0.0, carrying_payload=False)
    loaded = energy_model.power(empty_mass + payload, 15.0, 0.0,
                                carrying_payload=payload > 0.0)
    assert loaded >= baseline - TOLERANCE


def test_payload_penalty_is_larger_in_hover_than_in_cruise(
    energy_model: EnergyModel,
) -> None:
    """Induced power dominates in hover, so cargo hurts most while stationary."""
    empty_mass = energy_model.config.empty_mass
    hover_ratio = (energy_model.hover_power(empty_mass + 5.0)
                   / energy_model.hover_power(empty_mass))
    cruise_ratio = (energy_model.power(empty_mass + 5.0, 15.0)
                    / energy_model.power(empty_mass, 15.0))
    assert hover_ratio > cruise_ratio


# =========================================================================== #
# E. UAVState
# =========================================================================== #
def test_uav_from_config_exposes_the_required_fields(config: dict) -> None:
    uav = UAVState.from_config(config, uav_id=0)
    assert uav.battery_capacity == config["uav"]["battery"]["capacity_wh"]
    assert uav.remaining_energy == uav.battery_capacity
    assert uav.maximum_payload == config["uav"]["payload"]["capacity"]
    assert uav.payload_weight == 0.0
    assert uav.position.shape == (3,)
    assert uav.velocity.shape == (3,)
    assert uav.mission_state is MissionState.IDLE


def test_fleet_is_distributed_over_the_depots(config: dict) -> None:
    fleet = UAVState.fleet_from_config(config)
    assert len(fleet) == config["uav"]["fleet_size"]
    assert [u.uav_id for u in fleet] == list(range(len(fleet)))
    bases = {tuple(u.home_base) for u in fleet}
    assert len(bases) == min(len(fleet), len(config["uav"]["depots"]["positions"]))


def test_pad_altitude_is_applied_to_the_home_base(config: dict) -> None:
    uav = UAVState.from_config(config, uav_id=0)
    depot = config["uav"]["depots"]["positions"][0]
    pad = config["uav"]["depots"]["pad_altitude"]
    assert abs(float(uav.home_base[2]) - (depot[2] + pad)) < TOLERANCE


def test_mass_is_empty_plus_payload(config: dict) -> None:
    uav = UAVState.from_config(config)
    assert abs(uav.current_mass - uav.empty_mass) < TOLERANCE
    uav.payload.load(3.0)
    assert abs(uav.current_mass - (uav.empty_mass + 3.0)) < TOLERANCE
    assert abs(uav.return_mass - uav.empty_mass) < TOLERANCE
    assert abs(uav.delivery_mass(2.0) - (uav.empty_mass + 2.0)) < TOLERANCE
    with pytest.raises(ValueError):
        uav.delivery_mass(-1.0)


def test_mass_mode_matches_the_planner_labels(config: dict) -> None:
    uav = UAVState.from_config(config)
    assert uav.mass_mode == "empty"
    uav.payload.load(1.0)
    assert uav.mass_mode == "loaded"
    assert set(config["planner"]["common"]["mass_modes"]) == {"loaded", "empty"}


def test_unloading_makes_the_return_leg_lighter(config: dict) -> None:
    uav = UAVState.from_config(config)
    uav.payload.load(4.0)
    loaded = uav.current_mass
    uav.unload()
    assert loaded > uav.current_mass
    assert abs(uav.current_mass - uav.return_mass) < TOLERANCE


def test_mission_phase_cycle(config: dict) -> None:
    uav = UAVState.from_config(config)
    assert uav.is_available
    uav.assign([11, 12])
    uav.payload.load(2.0, parcel_id=11)
    uav.begin_delivery(task_id=11)
    assert uav.mission_state is MissionState.DELIVERY
    assert uav.mission_state.carries_cargo
    uav.begin_unload()
    assert uav.mission_state is MissionState.UNLOADING
    assert abs(uav.unload(11) - 2.0) < TOLERANCE
    assert uav.completed_deliveries == 1
    assert 11 not in uav.assigned_tasks
    uav.begin_return()
    assert uav.mission_state is MissionState.RETURN
    assert not uav.mission_state.carries_cargo
    uav.arrive_home()
    assert uav.mission_state is MissionState.IDLE
    assert uav.is_at_home


def test_delivery_cannot_start_with_an_empty_bay(config: dict) -> None:
    uav = UAVState.from_config(config)
    with pytest.raises(ValueError):
        uav.begin_delivery()


def test_mission_state_codes_are_unique_and_stable() -> None:
    codes = [state.code for state in MissionState]
    assert codes == list(range(len(MissionState)))
    assert MissionState.IDLE.code == 0
    assert MissionState.DELIVERY.carries_cargo
    assert not MissionState.RETURN.carries_cargo


def test_apply_leg_updates_position_battery_and_telemetry(config: dict) -> None:
    uav = UAVState.from_config(config)
    before = uav.remaining_energy
    uav.apply_leg((100.0, 0.0, 60.0), energy_wh=25.0, duration_s=30.0)
    assert abs(uav.remaining_energy - (before - 25.0)) < TOLERANCE
    assert abs(uav.energy_used_wh - 25.0) < TOLERANCE
    assert uav.mission_time == 30.0
    assert uav.distance_flown > 0.0
    assert np.allclose(uav.position, (100.0, 0.0, 60.0))


def test_apply_leg_records_a_violation_when_energy_runs_out(config: dict) -> None:
    uav = UAVState.from_config(config)
    uav.apply_leg((10.0, 0.0, 60.0), energy_wh=uav.battery_capacity * 2, duration_s=10.0)
    assert uav.battery_violations == 1
    assert uav.battery.is_depleted


def test_arriving_home_below_the_landing_threshold_counts_a_violation(config: dict) -> None:
    uav = UAVState.from_config(config)
    uav.battery.consume_energy(uav.battery_capacity * 0.95)
    uav.arrive_home()
    assert uav.battery_violations == 1


def test_hover_consumes_energy_and_time(config: dict) -> None:
    uav = UAVState.from_config(config)
    before = uav.remaining_energy
    uav.hover(duration_s=20.0, energy_wh=6.0)
    assert abs(uav.remaining_energy - (before - 6.0)) < TOLERANCE
    assert uav.mission_time == 20.0
    assert uav.distance_flown == 0.0


def test_charging_refills_the_battery(config: dict) -> None:
    uav = UAVState.from_config(config)
    uav.battery.consume_energy(300.0)
    uav.start_charging()
    assert uav.mission_state is MissionState.CHARGING
    assert uav.is_available
    uav.finish_charging()
    assert uav.soc == 1.0
    assert uav.mission_state is MissionState.IDLE


def test_token_length_matches_the_transformer_config(config: dict) -> None:
    uav = UAVState.from_config(config)
    token = uav.to_token()
    assert token.shape == (len(UAV_TOKEN_FEATURES),)
    assert token.shape[0] == config["task_planning"]["allocator"]["uav_feature_dim"]
    assert np.all(np.isfinite(token))


def test_token_reflects_the_state(config: dict) -> None:
    uav = UAVState.from_config(config)
    baseline = uav.to_token()
    uav.payload.load(2.5)
    uav.assign([1, 2, 3])
    uav.begin_delivery()
    updated = uav.to_token()
    index = UAV_TOKEN_FEATURES.index("payload_utilisation")
    assert updated[index] > baseline[index]
    assert updated[UAV_TOKEN_FEATURES.index("assigned_task_count")] == 3.0
    assert (updated[UAV_TOKEN_FEATURES.index("mission_state_code")]
            == MissionState.DELIVERY.code)


def test_as_dict_is_serialisable(config: dict) -> None:
    import json

    uav = UAVState.from_config(config)
    uav.payload.load(1.0, parcel_id=3)
    json.dumps(uav.as_dict())      # must not raise


# =========================================================================== #
# F. Integration -- one complete delivery cycle
# =========================================================================== #
def test_full_delivery_cycle_conserves_energy(config: dict) -> None:
    """Load -> fly out -> hover/unload -> fly back, and check the books balance."""
    model = EnergyModel.from_config(config)
    uav = UAVState.from_config(config)
    cargo = 3.0
    start_energy = uav.remaining_energy
    drop = uav.home_base + np.array([2500.0, 0.0, 20.0])
    wind = (-3.0, 2.0, 0.0)

    # plan the whole round trip before departing
    out = model.edge_energy(uav.home_base, drop, uav.delivery_mass(cargo), wind)
    hover_wh = model.hover_energy(uav.delivery_mass(cargo), uav.payload.unload_time,
                                  carrying_payload=True)
    back = model.edge_energy(drop, uav.home_base, uav.return_mass, wind)
    report = uav.check_energy_feasible(out.energy_wh + hover_wh, back.energy_wh)
    assert report, report.reason

    # execute it
    uav.payload.load(cargo, parcel_id=1)
    uav.begin_delivery(task_id=1)
    uav.apply_leg(drop, out.energy_wh, out.duration_s, out.distance_m)
    uav.begin_unload()
    uav.hover(uav.payload.unload_time, hover_wh)
    uav.unload(1)
    assert uav.payload.is_empty
    uav.begin_return()
    uav.apply_leg(uav.home_base, back.energy_wh, back.duration_s, back.distance_m)
    uav.arrive_home()

    spent = out.energy_wh + hover_wh + back.energy_wh
    assert abs(uav.energy_used_wh - spent) < 1e-6
    assert abs((start_energy - uav.remaining_energy) - spent) < 1e-6
    assert uav.completed_deliveries == 1
    assert uav.battery_violations == 0
    assert uav.mission_state is MissionState.IDLE
    assert out.energy_wh > back.energy_wh          # loaded out, empty back
    assert uav.remaining_energy > uav.battery.reserve_energy


def test_a_mission_beyond_range_is_refused_before_departure(config: dict) -> None:
    model = EnergyModel.from_config(config)
    uav = UAVState.from_config(config)
    cargo = 5.0
    far = uav.home_base + np.array([40_000.0, 0.0, 20.0])
    out = model.edge_energy(uav.home_base, far, uav.delivery_mass(cargo))
    back = model.edge_energy(far, uav.home_base, uav.return_mass)
    report = uav.check_energy_feasible(out.energy_wh, back.energy_wh)
    assert not report
    assert report.margin_wh < 0.0
    assert uav.remaining_energy == uav.battery_capacity   # nothing was consumed


def test_energy_model_consumes_the_stage1_wind_field(config: dict, small_city) -> None:  # noqa: ANN001
    """Stage 1 and Stage 2 must compose: the voxel wind field feeds `edge_energy`."""
    model = EnergyModel.from_config(config)
    voxel_map = small_city.voxel_map

    def wind_at(position: np.ndarray) -> np.ndarray:
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    start = np.array([50.0, 200.0, 80.0])
    end = np.array([350.0, 200.0, 80.0])
    windy = model.edge_energy(start, end, 9.5, wind_at)
    calm = model.edge_energy(start, end, 9.5, None)

    assert windy.energy_wh > 0.0
    assert np.isfinite(windy.energy_wh)
    assert abs(windy.distance_m - calm.distance_m) < TOLERANCE
    # a real wind field must change the answer one way or the other
    assert abs(windy.energy_wh - calm.energy_wh) > 1e-6


def test_heavier_cargo_shrinks_the_feasible_range(config: dict) -> None:
    model = EnergyModel.from_config(config)

    def max_range(cargo: float) -> float:
        uav = UAVState.from_config(config)
        reachable = 0.0
        for distance in range(500, 30_000, 500):
            drop = uav.home_base + np.array([float(distance), 0.0, 20.0])
            out = model.edge_energy(uav.home_base, drop, uav.delivery_mass(cargo))
            back = model.edge_energy(drop, uav.home_base, uav.return_mass)
            if not uav.check_energy_feasible(out.energy_wh, back.energy_wh):
                break
            reachable = float(distance)
        return reachable

    light = max_range(0.5)
    heavy = max_range(5.0)
    assert 0.0 < heavy < light, f"range should shrink with cargo: {light} vs {heavy}"
