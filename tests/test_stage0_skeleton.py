"""
Stage 0 acceptance tests.

These tests contain NO algorithm. They assert only the contract that Stage 0
promised, so that later stages cannot silently break the scaffold:

  * the module tree matches the agreed architecture;
  * every package imports cleanly;
  * configs/default.yaml parses and already carries the parameters that each
    later stage will need;
  * README documents goal / run instructions / roadmap;
  * main.py starts, and its config-override machinery behaves.

Run with:  pytest -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

# --------------------------------------------------------------------------- #
# The architecture, as agreed for MT-BP-LHA*.
# --------------------------------------------------------------------------- #
SPEC_MODULES = [
    "configs/default.yaml",
    "environment/voxel_map.py",
    "environment/terrain.py",
    "environment/building.py",
    "environment/wind_field.py",
    "environment/dynamic_obstacle.py",
    "environment/risk_field.py",       # Stage 1 addition
    "environment/city_generator.py",   # Stage 1 addition
    "environment/noise.py",            # Stage 1 addition (shared helpers)
    "uav/uav_state.py",
    "uav/battery.py",
    "uav/payload.py",
    "uav/energy_model.py",
    "task_planning/task.py",
    "task_planning/task_manager.py",      # Stage 3
    "task_planning/assignment.py",        # Stage 3
    "task_planning/multi_uav_manager.py",  # Stage 3
    "task_planning/expert_solver.py",       # Stage 6
    "task_planning/dataset_generator.py",   # Stage 6
    "task_planning/dataset_statistics.py",  # Stage 6
    "task_planning/task_dataset.py",
    "utils/device.py",                      # Stage 6
    "task_planning/transformer_allocator.py",
    "task_planning/train_allocator.py",
    "planner/node.py",
    "planner/constraints.py",
    "planner/astar3d.py",
    "planner/path_planner.py",   # Stage 4 addition
    "planner/learned_astar.py",
    "execution/mission.py",              # Stage 5
    "execution/delivery_manager.py",
    "execution/scheduler.py",            # Stage 5
    "execution/simulator.py",            # Stage 5
    "transformer/heuristic_network.py",
    "transformer/heuristic_dataset.py",
    "transformer/train_heuristic.py",
    "evaluation/metrics.py",
    "evaluation/visualization.py",
    "main.py",
    "requirements.txt",
    "requirements-geo.txt",
    "README.md",
    "tests/test_stage1_environment.py",
    "tests/test_stage2_uav.py",
    "tests/test_stage3_task_planning.py",
    "tests/test_stage4_planner.py",
    "tests/test_stage5_execution.py",
    "tests/test_stage6_dataset.py",
]

PACKAGES = [
    "environment",
    "uav",
    "task_planning",
    "planner",
    "execution",
    "transformer",
    "evaluation",
    "utils",
]

# Config keys that Stages 1-12 depend on. Adding a stage means adding its keys
# here first -- this list is the contract between the config and the code.
REQUIRED_CONFIG_PATHS = [
    # Stage 1 -- environment
    "environment.map.voxel_size",
    "environment.map.channels",
    "environment.map.cache_dir",
    "environment.airspace.min_agl",
    "environment.airspace.max_altitude",
    "environment.terrain.max_relief",
    "environment.buildings.height_max",
    "environment.wind.reference_speed",
    "environment.dynamic_obstacles.count",
    "environment.risk.population_weight",
    # Stage 2 -- UAV
    "uav.fleet_size",
    "uav.depots.positions",
    "uav.airframe.empty_mass",
    "uav.airframe.rotor_radius",
    "uav.airframe.rotor_solidity",
    "uav.airframe.tip_speed",
    "uav.airframe.figure_of_merit",
    "uav.airframe.drag_area",
    "uav.kinematics.cruise_speed",
    "uav.kinematics.max_climb_rate",
    "uav.kinematics.max_descent_rate",
    "uav.payload.capacity",
    "uav.payload.unload_time",
    "uav.battery.capacity_wh",
    "uav.battery.reserve_soc",
    "uav.battery.min_landing_soc",
    "uav.energy_model.induced_power_factor",
    "uav.energy_model.blade_drag_coefficient",
    "uav.energy_model.climb_efficiency",
    "uav.energy_model.descent_recovery",
    "uav.energy_model.avionics_power",
    "uav.energy_model.wind_penalty_mode",
    "uav.energy_model.integration_dt",
    # Stage 3 -- tasks + rule-based allocation
    "tasks.count",
    "tasks.weight.max",
    "tasks.priority.levels",
    "tasks.time_window.deadline_max",
    "task_planning.rule_based.strategy",
    "task_planning.rule_based.tie_breaker",
    "task_planning.rule_based.respect_capacity",
    "task_planning.rule_based.respect_battery",
    "task_planning.objective.w_energy",
    "task_planning.objective.w_unbalance",
    "tasks.generation.min_separation",
    "tasks.generation.delivery_altitude_agl",
    "tasks.generation.border_margin",
    "tasks.time_window.deadline_slack_factor",
    # Stage 4 -- 3D A*
    "planner.common.connectivity",
    "planner.common.cost.w_distance",
    "planner.common.cost.w_energy",
    "planner.common.cost.w_time",
    "planner.common.cost.w_risk",
    "planner.common.cost.w_turn",
    "planner.common.energy_state_bins",
    "planner.common.mass_modes",
    "planner.common.max_expansions",
    "planner.common.timeout_s",
    "planner.common.forbid_corner_cutting",
    "planner.common.snap_radius_voxels",
    "planner.astar.heuristic",
    "planner.weighted_astar.epsilon",
    "planner.battery_constraint.enforce_return",
    "planner.battery_constraint.return_estimate",
    "paths.planner_outputs",
    # Stage 5 -- execution
    "execution.sim_dt",
    "execution.phases",
    "execution.scheduler.policy",
    "execution.recharge_at_depot",
    "execution.max_episode_time",
    "execution.failure_policy.on_battery_infeasible",
    "execution.failure_policy.on_no_path",
    "execution.failure_policy.on_deadline_missed",
    "paths.execution_outputs",
    # Stage 6 / 8 -- data generation
    "data_generation.allocation.scenarios",
    "data_generation.allocation.pilot_samples",
    "data_generation.allocation.shard_size",
    "data_generation.allocation.vary.map_size",
    "data_generation.allocation.output",
    # Stage 6 -- hybrid expert and hardware
    "task_planning.expert.init_strategy",
    "task_planning.expert.evaluation",
    "task_planning.expert.local_search.neighbourhoods",
    "task_planning.expert.local_search.time_budget_s",
    "task_planning.expert.objective.w_energy",
    "task_planning.expert.objective.w_balance",
    "task_planning.expert.objective.w_risk",
    "hardware.device",
    "hardware.gpu_id",
    "hardware.amp",
    "hardware.num_workers",
    "hardware.pin_memory",
    "data_generation.heuristic.samples_per_scenario",
    "data_generation.heuristic.output",
    # Stage 7 / 9 -- networks and training
    "task_planning.allocator.d_model",
    "task_planning.allocator.feasibility_masking",
    "training.allocator.lr",
    # Stage 9-A replaced the Stage-0 placeholder here. The network that is
    # actually trained is a compact MLP over 32 structured scalars, because
    # Stage 10 calls it once per expanded node; the patch-based model is kept as
    # a deferred ablation under `model_b`. The loss weight is `lambda_over`,
    # swept on validation rather than fixed.
    "heuristic_network.stage9a.input_dim",
    "heuristic_network.stage9a.output",
    "heuristic_network.stage9a.use_local_patch",
    "heuristic_network.model_b.patch_size",
    "training.heuristic.lambda_over",
    "training.heuristic.lambda_over_sweep",
    "training.heuristic.save_best_metric",
    # Stage 10 -- BP-LHA*
    "planner.bp_lha.blend_lambda",
    "planner.bp_lha.clip_to_admissible_bound",
    "planner.bp_lha.fallback_to_astar",
    # Stage 11 -- real cities
    "real_city.cities",
    "real_city.osm.cache_dir",
    "real_city.dem.cache_dir",
    # Stage 12 -- evaluation
    "evaluation.seeds",
    "evaluation.metrics",
    "evaluation.baselines.task_planning",
    "evaluation.baselines.path_planning",
    # runtime
    "runtime.seed",
    "paths.checkpoints",
]


def _get(cfg: dict, dotted: str):
    node = cfg
    for key in dotted.split("."):
        assert isinstance(node, dict), f"{dotted}: {key} is not a mapping"
        assert key in node, f"missing config key: {dotted}"
        node = node[key]
    return node


def _run_cli(project_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=project_root,
        capture_output=True,
        text=True,
    )


# --------------------------------------------------------------------------- #
# A. structure
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("relative", SPEC_MODULES)
def test_spec_file_exists(project_root: Path, relative: str) -> None:
    assert (project_root / relative).is_file(), f"missing: {relative}"


@pytest.mark.parametrize("package", PACKAGES)
def test_package_has_init(project_root: Path, package: str) -> None:
    assert (project_root / package / "__init__.py").is_file()


@pytest.mark.parametrize("package", PACKAGES)
def test_package_imports(package: str) -> None:
    __import__(package)


def test_output_directories_exist(project_root: Path) -> None:
    for name in ("data", "experiments"):
        assert (project_root / name).is_dir()


# --------------------------------------------------------------------------- #
# B. configuration
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dotted", REQUIRED_CONFIG_PATHS)
def test_required_config_path(config: dict, dotted: str) -> None:
    assert _get(config, dotted) is not None


def test_voxel_grid_is_consistent(config: dict) -> None:
    grid = _get(config, "environment.map")
    for axis in ("size_x", "size_y", "size_z"):
        assert grid[axis] > 0
        assert grid[axis] % grid["voxel_size"] == 0, f"{axis} is not a voxel multiple"


def test_altitude_limits_are_ordered(config: dict) -> None:
    air = _get(config, "environment.airspace")
    assert 0 < air["min_agl"] < air["max_altitude"]


def test_battery_reserve_is_a_real_margin(config: dict) -> None:
    battery = _get(config, "uav.battery")
    assert 0.0 < battery["reserve_soc"] < 1.0
    assert battery["min_landing_soc"] <= battery["reserve_soc"], (
        "the reserve must sit above the landing-SoC violation threshold"
    )


def test_planner_reserve_is_only_a_top_up_not_a_second_source_of_truth(
    config: dict,
) -> None:
    """The reserve lives in uav.battery; the planner key may only add to it."""
    battery = _get(config, "uav.battery")
    extra = _get(config, "planner.battery_constraint.extra_reserve_wh")
    assert extra >= 0.0
    total = battery["capacity_wh"] * battery["reserve_soc"] + extra
    assert total < battery["capacity_wh"], "the reserve cannot swallow the whole battery"
    assert "reserve_wh" not in _get(config, "planner.battery_constraint"), (
        "planner.battery_constraint.reserve_wh duplicated uav.battery.reserve_soc; "
        "use extra_reserve_wh instead"
    )


def test_planner_uses_26_connectivity(config: dict) -> None:
    assert _get(config, "planner.common.connectivity") == 26


def test_mass_modes_cover_outbound_and_return(config: dict) -> None:
    assert set(_get(config, "planner.common.mass_modes")) == {"loaded", "empty"}


def test_payload_capacity_covers_heaviest_task(config: dict) -> None:
    assert _get(config, "tasks.weight.max") <= _get(config, "uav.payload.capacity")


def test_priority_weights_sum_to_one(config: dict) -> None:
    weights = _get(config, "tasks.priority.weights")
    assert len(weights) == _get(config, "tasks.priority.levels")
    assert abs(sum(weights) - 1.0) < 1e-9


def test_voxel_channels_match_the_implementation(config: dict) -> None:
    from environment.voxel_map import CHANNEL_NAMES

    assert _get(config, "environment.map.channels") == list(CHANNEL_NAMES)


def test_stage12_baselines_are_complete(config: dict) -> None:
    assert set(_get(config, "evaluation.baselines.task_planning")) == {
        "rule_based", "transformer",
    }
    assert set(_get(config, "evaluation.baselines.path_planning")) == {
        "dijkstra", "astar3d", "weighted_astar", "learned_astar",
    }


def test_stage11_supports_three_chinese_cities(config: dict) -> None:
    cities = _get(config, "real_city.cities")
    assert set(cities) == {"shenzhen", "chongqing", "shanghai"}
    for name, city in cities.items():
        assert -90 <= city["center_lat"] <= 90, name
        assert -180 <= city["center_lon"] <= 180, name


def test_every_referenced_directory_is_declared_in_paths(config: dict) -> None:
    declared = set(_get(config, "paths").values())
    referenced = {
        _get(config, "environment.map.cache_dir"),
        _get(config, "data_generation.allocation.output"),
        _get(config, "data_generation.heuristic.output"),
        _get(config, "real_city.osm.cache_dir"),
        _get(config, "real_city.dem.cache_dir"),
        _get(config, "planner.bp_lha.checkpoint_dir"),
    }
    assert referenced <= declared, f"not declared under paths: {referenced - declared}"


# --------------------------------------------------------------------------- #
# C. documentation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "needle",
    [
        "多无人机物流配送",          # project goal
        "Delivery Execution Layer",  # 3-layer architecture
        "h_theta(n)",                # f(n) = g(n) + h_theta(n)
        "E_out + E_return",          # battery constraint
        "m_u + m_payload",           # payload model
        "pip install -r requirements.txt",
        "python main.py info",       # run instructions
        "| Stage |",                 # roadmap table
        "深圳",                       # Stage 11 cities
    ],
)
def test_readme_documents(project_root: Path, needle: str) -> None:
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    assert needle in readme, f"README does not document: {needle}"


def test_readme_roadmap_lists_thirteen_stages(project_root: Path) -> None:
    """Still exactly 13 rows -- but a stage may now be partly done.

    Stage 8 ships a pilot dataset before its full run, which is neither ⬜ nor ✅.
    The marker set grew rather than the count shrinking: the invariant worth
    keeping is that every stage appears exactly once.
    """
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    markers = sum(readme.count(f"| {mark}") for mark in ("⬜", "✅", "🟨"))
    assert markers == 13, f"the roadmap lists {markers} stages, expected 13"


# --------------------------------------------------------------------------- #
# D. CLI
# --------------------------------------------------------------------------- #
def test_cli_help(project_root: Path) -> None:
    result = _run_cli(project_root, "--help")
    assert result.returncode == 0
    assert "MT-BP-LHA*" in result.stdout


def test_cli_info(project_root: Path) -> None:
    result = _run_cli(project_root, "info")
    assert result.returncode == 0
    assert "Stage  0" in result.stdout


def test_cli_show_config_is_valid_json(project_root: Path) -> None:
    import json

    result = _run_cli(project_root, "show-config")
    assert result.returncode == 0
    parsed = json.loads(result.stdout)
    assert parsed["project"]["name"] == "MT_BP_LHA"


# Commands that must still refuse to run. build-map (Stage 1), demo-uav (Stage 2),
# `allocate --method rule` (Stage 3), plan-path (Stage 4), simulate (Stage 5) and
# gen-allocation-data (Stage 6) are real now and are covered by their own suites.
#
# ONLY genuinely unimplemented commands may be listed here. `gen-allocation-data` was
# left in this list after Stage 6 implemented it, and the test then shelled out to a
# real 1000-sample generation that overwrote the delivered dataset. The guard test
# below now makes that mistake impossible to repeat.
_PENDING_COMMANDS: list[tuple[str, ...]] = [
    ("allocate", "--method", "transformer"),   # Stage 7
    ("plan-path", "--planner", "bp_lha"),      # Stage 10
    ("simulate", "--planner", "bp_lha"),       # Stage 10
    # `train-allocator` was removed here when Stage 7.1 implemented it. Leaving an
    # implemented command in this list makes the test below shell out and run the
    # real workload -- a full training run, in this case. See
    # `test_bare_pending_commands_are_really_unimplemented`, which guards exactly
    # that mistake.
    # `gen-heuristic-data` left this list when Stage 8 implemented it, for the
    # same reason `train-allocator` did: a real command here makes the test shell
    # out and run the workload.
    ("run-pipeline",),
    ("real-city", "--city", "shenzhen"),
    ("benchmark",),
]


@pytest.mark.parametrize("args", _PENDING_COMMANDS)
def test_unimplemented_stages_fail_cleanly(project_root: Path, args: tuple[str, ...]) -> None:
    result = _run_cli(project_root, *args)
    assert result.returncode == 2, "pending stages must exit 2, not crash"
    assert "not implemented" in result.stderr
    assert "Traceback" not in result.stderr


def test_bare_pending_commands_are_really_unimplemented() -> None:
    """Guard the hazard above: an implemented command here would really run.

    An entry may name an implemented command only if it also passes a flag selecting
    a still-pending variant (`allocate --method transformer`, `--planner bp_lha`).
    A BARE command name must map to a `_pending` handler, because running it would
    execute the real thing -- side effects and all.
    """
    import main as cli

    implemented = {
        name for name, (_, handler) in cli.STAGE_COMMANDS.items()
        # `_pending()` returns a closure literally named "handler"; every real
        # command is a module-level `cmd_*` function.
        if getattr(handler, "__name__", "") != "handler"
    }
    bare = {args[0] for args in _PENDING_COMMANDS if len(args) == 1}
    overlap = bare & implemented
    assert not overlap, (
        f"{sorted(overlap)} are implemented but listed as a bare pending command; "
        "the test would execute them for real, side effects included"
    )


def test_unknown_config_key_is_reported_not_traced(project_root: Path) -> None:
    result = _run_cli(project_root, "show-config", "--set", "uav.does_not_exist=1")
    assert result.returncode == 3
    assert "configuration error" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("position", ["before", "after"])
def test_global_flags_work_on_both_sides_of_the_subcommand(
    project_root: Path, position: str
) -> None:
    import json

    args = (("--seed", "123", "show-config") if position == "before"
            else ("show-config", "--seed", "123"))
    result = _run_cli(project_root, *args)
    assert result.returncode == 0
    assert json.loads(result.stdout)["runtime"]["seed"] == 123


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("8", 8),
        ("-3", -3),
        ("0.25", 0.25),
        ("1e-4", 1e-4),            # NOT a YAML-1.1 float: must still be 0.0001
        (".5", 0.5),
        ("true", True),
        ("false", False),
        ("null", None),
        ("[1, 2, 3]", [1, 2, 3]),
        ("[loaded, empty]", ["loaded", "empty"]),
        ("cuda:0", "cuda:0"),      # must NOT become a mapping
        ("1:2", "1:2"),            # must NOT become YAML-1.1 sexagesimal 62
        ("greedy_nearest", "greedy_nearest"),
        ("line_of_sight", "line_of_sight"),
    ],
)
def test_scalar_coercion(text: str, expected) -> None:
    import main as cli

    assert cli._coerce(text) == expected
    assert type(cli._coerce(text)) is type(expected)
