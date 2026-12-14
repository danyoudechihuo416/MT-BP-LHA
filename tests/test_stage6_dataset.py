"""
Stage 6 unit tests -- hybrid expert and dataset generation.

  A. utils/device      -- hardware resolution without torch installed
  B. ExpertObjective   -- J and its weights
  C. ExpertSolver      -- evaluation, the three neighbourhoods, rule -> hybrid gain
  D. Scenario 1        -- 5 UAVs, 10 tasks
  E. Scenario 2        -- 10 UAVs, 30 tasks
  F. build_sample      -- shapes, label consistency, determinism
  G. DatasetGenerator  -- sharding, padding, masks, manifest
  H. TaskPlanningDataset -- reading it back, collation
  I. dataset_statistics -- the report, and that it CATCHES injected corruption

No training and no Transformer anywhere in this file.

Run with:  pytest -q
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from task_planning.dataset_generator import (
    ENV_FEATURES,
    DatasetGenerator,
    GenerationConfig,
    build_sample,
    environment_summary,
)
from task_planning.dataset_statistics import analyse_dataset, write_report
from task_planning.expert_solver import (
    ExpertConfig,
    ExpertObjective,
    ExpertSolver,
)
from task_planning.task_dataset import (
    SAMPLE_KEYS,
    TaskPlanningDataset,
    collate_allocation_batch,
)
from utils.device import (
    HardwareConfig,
    describe_hardware,
    resolve_device,
    resolve_worker_count,
    seed_everything,
)

TOLERANCE = 1e-6


def _fast_generation(cfg: dict, samples: int = 6) -> GenerationConfig:
    """A tiny generation config so the suite stays quick."""
    base = GenerationConfig.from_config(cfg, samples=samples)
    return GenerationConfig(
        samples=samples,
        val_ratio=1.0 / 3.0,
        test_ratio=1.0 / 6.0,
        shard_size=2,
        output=base.output,
        max_uavs=base.max_uavs,
        max_tasks=base.max_tasks,
        fleet_size_range=(2, 3),
        task_count_range=(4, 7),
        wind_speed_range=(0.0, 6.0),
        map_size_range=(400.0, 500.0),
        fill_ratio_range=(0.3, 0.45),
        base_seed=1234,
    )


def _fast_cfg(config: dict) -> dict:
    """Real config, but with a local-search budget small enough for tests."""
    cfg = copy.deepcopy(config)
    cfg["task_planning"]["expert"]["local_search"].update(
        {"max_iterations": 60, "time_budget_s": 0.4, "no_improve_patience": 2}
    )
    cfg["environment"]["dynamic_obstacles"]["count"] = 2
    return cfg


# =========================================================================== #
# A. utils/device
# =========================================================================== #
def test_hardware_config_from_the_real_config(config: dict) -> None:
    hardware = HardwareConfig.from_config(config)
    assert hardware.device in ("auto", "cpu", "cuda", "mps")
    assert hardware.gpu_id >= 0
    assert hardware.threads_per_worker >= 1


def test_hardware_config_validation() -> None:
    with pytest.raises(ValueError):
        HardwareConfig(device="tpu")
    with pytest.raises(ValueError):
        HardwareConfig(gpu_id=-1)
    with pytest.raises(ValueError):
        HardwareConfig(num_workers=-2)
    with pytest.raises(ValueError):
        HardwareConfig(num_workers="many")
    with pytest.raises(ValueError):
        HardwareConfig(threads_per_worker=0)


def test_prefer_cpu_wins_over_auto_but_not_over_an_explicit_ask() -> None:
    assert resolve_device(HardwareConfig(device="auto"), prefer_cpu=True) == "cpu"
    explicit = resolve_device(HardwareConfig(device="cuda"), prefer_cpu=True)
    assert explicit in ("cpu", "cuda:0")   # cpu only because no CUDA is present here


def test_explicit_cpu_is_always_cpu() -> None:
    assert resolve_device(HardwareConfig(device="cpu")) == "cpu"


def test_worker_count_resolution() -> None:
    assert resolve_worker_count(HardwareConfig(num_workers="auto"), requested=3) == 3
    assert resolve_worker_count(HardwareConfig(num_workers=4)) == 4
    auto = resolve_worker_count(HardwareConfig(num_workers="auto"))
    assert auto >= 1


def test_describe_hardware_is_serialisable(config: dict) -> None:
    info = describe_hardware(config, prefer_cpu=True)
    json.dumps(info)
    assert info["resolved_device"] == "cpu"
    assert "torch_available" in info
    assert info["cpu_count"] is None or info["cpu_count"] >= 1


def test_seed_everything_is_reproducible() -> None:
    import random

    seed_everything(99)
    first = (random.random(), float(np.random.random()))
    seed_everything(99)
    assert (random.random(), float(np.random.random())) == first


# =========================================================================== #
# B. ExpertObjective
# =========================================================================== #
def test_objective_weights_from_config(config: dict) -> None:
    objective = ExpertObjective.from_config(config)
    assert objective.w_energy > 0.0
    assert objective.w_time > 0.0
    assert objective.w_balance > 0.0
    assert objective.w_risk > 0.0


def test_objective_rejects_negative_weights() -> None:
    with pytest.raises(ValueError):
        ExpertObjective(w_energy=-1.0)


def test_objective_is_a_weighted_sum() -> None:
    objective = ExpertObjective(w_energy=1.0, w_time=0.1, w_balance=10.0, w_risk=100.0,
                                w_deadline_penalty=5.0, w_infeasible_penalty=1000.0)
    terms = {
        "total_energy_wh": 200.0,
        "completion_time_s": 600.0,
        "workload_imbalance": 0.5,
        "battery_risk": 0.2,
        "deadline_violations": 1.0,
        "unassigned": 0.0,
    }
    expected = 200.0 + 60.0 + 5.0 + 20.0 + 5.0
    assert abs(objective.total(terms) - expected) < TOLERANCE


def test_every_term_can_change_the_objective() -> None:
    """A weight of zero would make a term invisible; none of them may be."""
    objective = ExpertObjective()
    base = {
        "total_energy_wh": 100.0, "completion_time_s": 100.0,
        "workload_imbalance": 0.0, "battery_risk": 0.0,
        "deadline_violations": 0.0, "unassigned": 0.0,
    }
    reference = objective.total(base)
    for key in base:
        bumped = dict(base)
        bumped[key] = base[key] + 1.0
        assert objective.total(bumped) > reference, f"term {key} has no effect on J"


def test_expert_config_validation(config: dict) -> None:
    assert ExpertConfig.from_config(config).neighbourhoods
    with pytest.raises(ValueError):
        ExpertConfig(neighbourhoods=("teleport",))
    with pytest.raises(ValueError):
        ExpertConfig(neighbourhoods=())
    with pytest.raises(ValueError):
        ExpertConfig(evaluation="oracle")


# =========================================================================== #
# C. ExpertSolver
# =========================================================================== #
def test_evaluate_scores_a_given_assignment(make_scenario, config: dict) -> None:  # noqa: ANN001
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=6, fleet=2)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    uavs = {u.uav_id: u for u in fleet}
    task_map = {t.task_id: t for t in tasks}
    assignments = {0: [0, 1, 2], 1: [3, 4, 5]}

    solution = solver.evaluate(assignments, uavs, task_map)
    assert solution.feasible
    assert solution.objective > 0.0
    assert solution.terms["total_energy_wh"] > 0.0
    assert solution.terms["completion_time_s"] > 0.0
    assert 0.0 <= solution.terms["battery_risk"] <= 1.0
    assert solution.terms["trips"] == 6
    assert solution.unassigned == []


def test_evaluate_is_deterministic(make_scenario, config: dict) -> None:  # noqa: ANN001
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=6, fleet=2)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    uavs = {u.uav_id: u for u in fleet}
    task_map = {t.task_id: t for t in tasks}
    a = solver.evaluate({0: [0, 1, 2], 1: [3, 4, 5]}, uavs, task_map)
    b = solver.evaluate({0: [0, 1, 2], 1: [3, 4, 5]}, uavs, task_map)
    assert abs(a.objective - b.objective) < 1e-12


def test_evaluate_penalises_an_unbalanced_assignment(make_scenario) -> None:  # noqa: ANN001
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=6, fleet=2)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    uavs = {u.uav_id: u for u in fleet}
    task_map = {t.task_id: t for t in tasks}
    balanced = solver.evaluate({0: [0, 1, 2], 1: [3, 4, 5]}, uavs, task_map)
    piled = solver.evaluate({0: [0, 1, 2, 3, 4, 5], 1: []}, uavs, task_map)
    assert piled.terms["workload_imbalance"] > balanced.terms["workload_imbalance"]
    assert piled.objective > balanced.objective


def test_evaluate_flags_an_assignment_it_cannot_serve(make_scenario) -> None:  # noqa: ANN001
    from task_planning.task import Task
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=3, fleet=1)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    uavs = {u.uav_id: u for u in fleet}
    far = Task(task_id=900,
               location=fleet[0].home_base + np.array([80_000.0, 0.0, 40.0]),
               payload_weight=5.0, priority=1, deadline=9_000.0)
    task_map = {t.task_id: t for t in tasks}
    task_map[900] = far
    solution = solver.evaluate({0: [0, 1, 2, 900]}, uavs, task_map)
    assert not solution.feasible
    assert solution.terms["unassigned"] >= 1.0
    assert 900 in solution.rejections


def test_evaluate_rejects_an_unknown_uav(make_scenario) -> None:  # noqa: ANN001
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=3, fleet=1)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    with pytest.raises(KeyError):
        solver.evaluate({99: [0]}, {u.uav_id: u for u in fleet},
                        {t.task_id: t for t in tasks})


@pytest.mark.parametrize("kind", ["swap", "relocate", "sequence"])
def test_neighbourhoods_preserve_the_task_multiset(make_scenario, kind: str) -> None:  # noqa: ANN001
    """A move may reshuffle work but must never create or lose a task."""
    import random

    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=6, fleet=3)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    uavs = {u.uav_id: u for u in fleet}
    start = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
    original = sorted(t for ids in start.values() for t in ids)

    seen = 0
    for candidate in solver._neighbours(kind, start, uavs, random.Random(0)):
        assert sorted(t for ids in candidate.values() for t in ids) == original
        assert set(candidate) <= set(uavs)
        seen += 1
        if seen >= 25:
            break
    assert seen > 0, f"neighbourhood {kind} produced no candidates"


def test_sequence_moves_only_reorder_within_one_uav(make_scenario) -> None:  # noqa: ANN001
    import random

    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=6, fleet=2)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    uavs = {u.uav_id: u for u in fleet}
    start = {0: [0, 1, 2], 1: [3, 4, 5]}
    for candidate in solver._neighbours("sequence", start, uavs, random.Random(1)):
        for uid, queue in candidate.items():
            assert sorted(queue) == sorted(start[uid]), "a task crossed UAVs"


def test_hybrid_expert_never_loses_to_the_rule_baseline(make_scenario) -> None:  # noqa: ANN001
    """Local search is hill climbing from the rule solution, so J can only fall."""
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=10, fleet=4, seed=53)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    solution = solver.solve(fleet, list(tasks), seed=53)

    assert solution.feasible, solution.rejections
    assert solution.objective <= solution.initial_objective + 1e-9
    assert solution.improvement >= -1e-9
    assert solution.assigned_count == 10
    assert solution.iterations > 0
    assert set(solution.moves_by_type) == {"swap", "relocate", "sequence"}


def test_expert_assigns_every_task_exactly_once(make_scenario) -> None:  # noqa: ANN001
    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=10, fleet=4, seed=59)
    solution = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg)).solve(
        fleet, list(tasks), seed=59
    )
    flat = [t for ids in solution.assignments.values() for t in ids]
    assert sorted(flat) == sorted(t.task_id for t in tasks)


def test_expert_is_reproducible_for_a_seed(make_scenario) -> None:  # noqa: ANN001
    from uav.energy_model import EnergyModel

    results = []
    for _ in range(2):
        cfg, fleet, tasks = make_scenario(tasks=8, fleet=3, seed=61)
        solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
        solution = solver.solve(fleet, list(tasks), seed=61)
        results.append((round(solution.objective, 9), solution.assignments))
    assert results[0][0] == results[1][0]
    assert results[0][1] == results[1][1]


# =========================================================================== #
# D. Scenario 1 -- 5 UAVs, 10 tasks
# =========================================================================== #
def test_scenario_5_uav_10_tasks(make_scenario) -> None:  # noqa: ANN001
    """Required scenario 1: report the assignment, the objective and the time."""
    import time

    from uav.energy_model import EnergyModel

    cfg, fleet, tasks = make_scenario(tasks=10, fleet=5, seed=67)
    solver = ExpertSolver(_fast_cfg(cfg), EnergyModel.from_config(cfg))
    started = time.perf_counter()
    solution = solver.solve(fleet, list(tasks), seed=67)
    elapsed = time.perf_counter() - started

    print(f"\n5 UAV / 10 tasks: J {solution.initial_objective:.1f} -> "
          f"{solution.objective:.1f} in {elapsed:.2f}s; "
          f"assignments {solution.assignments}")
    assert solution.feasible
    assert solution.assigned_count == 10
    assert solution.objective > 0.0
    assert elapsed < 30.0
    assert all(0 <= uid < 5 for uid in solution.assignments)


# =========================================================================== #
# E. Scenario 2 -- 10 UAVs, 30 tasks
# =========================================================================== #
def test_scenario_10_uav_30_tasks(stage3_config: dict, stage3_city) -> None:  # noqa: ANN001
    """Required scenario 2: the expert must scale to a bigger instance."""
    import time

    from task_planning.multi_uav_manager import MultiUAVManager
    from task_planning.task_manager import TaskManager
    from uav.energy_model import EnergyModel

    cfg = _fast_cfg(stage3_config)
    cfg["uav"]["fleet_size"] = 10
    cfg["tasks"]["generation"]["min_separation"] = 25.0
    model = EnergyModel.from_config(cfg)
    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(
        cfg, stage3_city.voxel_map, fleet.depots,
        rng=np.random.default_rng(71), count=30,
    )
    assert len(tasks) == 30 and fleet.fleet_size == 10

    solver = ExpertSolver(cfg, model)
    started = time.perf_counter()
    solution = solver.solve(fleet, list(tasks), seed=71)
    elapsed = time.perf_counter() - started

    print(f"\n10 UAV / 30 tasks: J {solution.initial_objective:.1f} -> "
          f"{solution.objective:.1f} in {elapsed:.2f}s")
    assert solution.assigned_count == 30
    assert solution.objective <= solution.initial_objective + 1e-9
    assert elapsed < 60.0


# =========================================================================== #
# F. build_sample
# =========================================================================== #
def test_environment_summary_shape_and_range(stage3_city, config: dict) -> None:  # noqa: ANN001
    summary = environment_summary(stage3_city, min_agl=30.0, max_altitude=110.0)
    assert summary.shape == (len(ENV_FEATURES),)
    assert summary.shape[0] == config["task_planning"]["allocator"]["env_feature_dim"]
    assert np.all(np.isfinite(summary))
    assert np.all(summary >= -1.0) and np.all(summary <= 2.0)


def test_build_sample_shapes_and_label(config: dict) -> None:
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=2)
    sample = build_sample(cfg, seed=101, generation=generation)

    n_uav, n_task = sample["n_uav"], sample["n_task"]
    assert generation.fleet_size_range[0] <= n_uav <= generation.fleet_size_range[1]
    assert generation.task_count_range[0] <= n_task <= generation.task_count_range[1]
    assert sample["uav_tokens"].shape == (
        n_uav, config["task_planning"]["allocator"]["uav_feature_dim"]
    )
    assert sample["task_tokens"].shape == (
        n_task, config["task_planning"]["allocator"]["task_feature_dim"]
    )
    assert sample["env"].shape == (len(ENV_FEATURES),)
    assert sample["assignment"].shape == (n_uav, n_task)
    assert sample["task_order"].shape == (n_task,)
    assert np.all(np.isfinite(sample["uav_tokens"]))
    assert np.all(np.isfinite(sample["task_tokens"]))
    assert np.all(np.isfinite(sample["env"]))


def test_build_sample_label_is_consistent(config: dict) -> None:
    cfg = _fast_cfg(config)
    sample = build_sample(cfg, seed=103, generation=_fast_generation(cfg, samples=2))
    assignment = sample["assignment"]
    order = sample["task_order"]
    per_task = assignment.sum(axis=0)
    assert np.all(per_task <= 1), "a task was given to more than one UAV"
    assert np.all(order[per_task > 0] >= 0)
    assert np.all(order[per_task == 0] < 0)
    for row in range(assignment.shape[0]):
        ranks = sorted(int(r) for r in order[assignment[row] > 0])
        assert ranks == list(range(len(ranks)))


def test_build_sample_is_deterministic(config: dict) -> None:
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=2)
    a = build_sample(cfg, seed=107, generation=generation)
    b = build_sample(cfg, seed=107, generation=generation)
    assert np.array_equal(a["assignment"], b["assignment"])
    assert np.allclose(a["task_tokens"], b["task_tokens"])
    assert abs(a["objective"] - b["objective"]) < 1e-9


def test_different_seeds_give_different_scenarios(config: dict) -> None:
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=2)
    a = build_sample(cfg, seed=109, generation=generation)
    b = build_sample(cfg, seed=113, generation=generation)
    assert (a["n_task"], a["n_uav"]) != (b["n_task"], b["n_uav"]) or not np.allclose(
        a["task_tokens"], b["task_tokens"]
    )


# =========================================================================== #
# G. GenerationConfig / DatasetGenerator
# =========================================================================== #
def test_generation_config_validation(config: dict) -> None:
    base = GenerationConfig.from_config(config, samples=10)
    assert base.samples == 10
    with pytest.raises(ValueError):
        GenerationConfig(samples=0)
    with pytest.raises(ValueError):
        GenerationConfig(val_ratio=0.6, test_ratio=0.5)
    with pytest.raises(ValueError):
        GenerationConfig(task_count_range=(8, 999), max_tasks=64)
    with pytest.raises(ValueError):
        GenerationConfig(fleet_size_range=(3, 99), max_uavs=16)


def test_split_assignment_is_deterministic_and_covers_everything() -> None:
    generation = GenerationConfig(samples=10, val_ratio=0.2, test_ratio=0.1)
    splits = [generation.split_of(i) for i in range(10)]
    assert splits.count("train") == 7
    assert splits.count("val") == 2
    assert splits.count("test") == 1
    assert splits == [generation.split_of(i) for i in range(10)]


def test_generator_seeds_are_unique(config: dict) -> None:
    generator = DatasetGenerator(config, _fast_generation(config, samples=8))
    seeds = generator.seeds()
    assert len(seeds) == 8
    assert len(set(seeds)) == 8


def test_generate_writes_shards_and_manifest(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=6)
    generator = DatasetGenerator(cfg, generation, tmp_path / "ds")
    manifest = generator.generate(workers=1)

    assert manifest["samples"] == 6
    assert sum(s["samples"] for s in manifest["splits"].values()) == 6
    assert (tmp_path / "ds" / "manifest.json").exists()
    for split, info in manifest["splits"].items():
        for shard in info["shards"]:
            assert (tmp_path / "ds" / split / shard).exists()

    assert manifest["format"]["env_feature_dim"] == len(ENV_FEATURES)
    assert manifest["format"]["max_tasks"] == generation.max_tasks
    assert "hybrid" in manifest["expert"]["kind"]
    assert manifest["timing"]["seconds_per_sample"] > 0.0
    assert manifest["hardware"]["resolved_device"] == "cpu"
    json.dumps(manifest)


def test_padding_and_masks_are_correct(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=4)
    DatasetGenerator(cfg, generation, tmp_path / "ds").generate(workers=1)

    dataset = TaskPlanningDataset(tmp_path / "ds", split="train", lazy=False)
    for sample in dataset:
        n_uav, n_task = int(sample["n_uav"]), int(sample["n_task"])
        assert sample["uav_tokens"].shape == (generation.max_uavs,
                                             sample["uav_tokens"].shape[-1])
        assert sample["uav_mask"].sum() == n_uav
        assert sample["task_mask"].sum() == n_task
        # padded rows must be exactly zero, and padded labels exactly empty
        assert not np.any(sample["uav_tokens"][n_uav:])
        assert not np.any(sample["task_tokens"][n_task:])
        assert not np.any(sample["assignment"][n_uav:, :])
        assert not np.any(sample["assignment"][:, n_task:])
        assert np.all(sample["task_order"][n_task:] == -1)


# =========================================================================== #
# H. TaskPlanningDataset
# =========================================================================== #
def test_dataset_reads_back_what_was_written(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=6)
    DatasetGenerator(cfg, generation, tmp_path / "ds").generate(workers=1)

    train = TaskPlanningDataset(tmp_path / "ds", split="train")
    assert len(train) >= 1
    sample = train[0]
    for key in SAMPLE_KEYS:
        assert key in sample, f"sample is missing {key}"
    assert train[-1] is not None
    with pytest.raises(IndexError):
        train[len(train)]

    dims = train.feature_dims
    assert dims["uav"] == config["task_planning"]["allocator"]["uav_feature_dim"]
    assert dims["task"] == config["task_planning"]["allocator"]["task_feature_dim"]
    assert dims["env"] == len(ENV_FEATURES)

    summary = train.summary()
    assert summary["samples"] == len(train)
    assert summary["feasible_fraction"] >= 0.0
    assert train.manifest["samples"] == 6


def test_dataset_missing_split_is_an_error(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    DatasetGenerator(cfg, _fast_generation(cfg, samples=4),
                     tmp_path / "ds").generate(workers=1)
    with pytest.raises(FileNotFoundError):
        TaskPlanningDataset(tmp_path / "ds", split="holdout")


def test_collate_produces_a_batch_without_torch(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    DatasetGenerator(cfg, _fast_generation(cfg, samples=6),
                     tmp_path / "ds").generate(workers=1)
    dataset = TaskPlanningDataset(tmp_path / "ds", split="train", lazy=False)
    batch = collate_allocation_batch([dataset[i] for i in range(len(dataset))],
                                     as_tensors=False)
    size = len(dataset)
    assert batch["uav_tokens"].shape[0] == size
    assert batch["assignment"].shape[0] == size
    assert batch["uav_mask"].dtype == bool
    assert len(batch["terms"]) == size
    with pytest.raises(ValueError):
        collate_allocation_batch([])


def test_feasible_only_filter(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    DatasetGenerator(cfg, _fast_generation(cfg, samples=6),
                     tmp_path / "ds").generate(workers=1)
    everything = TaskPlanningDataset(tmp_path / "ds", split="train")
    clean = TaskPlanningDataset(tmp_path / "ds", split="train", feasible_only=True)
    assert len(clean) <= len(everything)


# =========================================================================== #
# I. dataset_statistics
# =========================================================================== #
def test_report_describes_a_good_dataset(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    generation = _fast_generation(cfg, samples=6)
    DatasetGenerator(cfg, generation, tmp_path / "ds").generate(workers=1)

    report = analyse_dataset(tmp_path / "ds",
                            payload_capacity=cfg["uav"]["payload"]["capacity"])
    assert report.number_of_samples == 6
    assert report.passed, report.violations
    assert report.feasibility_rate == 1.0
    assert sum(int(v) for v in report.uav_number_distribution.values()) == 6
    assert sum(int(v) for v in report.task_number_distribution.values()) == 6
    assert report.payload_distribution["max"] <= cfg["uav"]["payload"]["capacity"] + 1e-6
    assert report.expert_objective_distribution["mean"] > 0.0
    assert report.expert_improvement["mean_ratio"] >= 0.0
    assert report.expert_improvement["regressed_fraction"] == 0.0
    assert report.generation_speed["mean_seconds_per_sample"] > 0.0
    assert "total_energy_wh" in report.objective_terms
    assert all(report.checks[k] for k in
               ("no_nan_or_inf", "labels_well_formed", "payload_within_capacity",
                "all_labels_feasible"))
    assert "checks" in report.format_text() or "ALL PASSED" in report.format_text()


def test_report_is_written_as_json(config: dict, tmp_path) -> None:  # noqa: ANN001
    cfg = _fast_cfg(config)
    DatasetGenerator(cfg, _fast_generation(cfg, samples=4),
                     tmp_path / "ds").generate(workers=1)
    report = analyse_dataset(tmp_path / "ds")
    path = write_report(report)
    assert path.name == "dataset_report.json"
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    assert loaded["passed"] is True
    assert loaded["number_of_samples"] == 4


def _corrupt(root, split: str, mutate) -> None:
    """Rewrite the first shard of `split` after applying `mutate` to its arrays."""
    shard = sorted((root / split).glob("shard_*.npz"))[0]
    with np.load(shard, allow_pickle=True) as data:
        arrays = {k: data[k] for k in data.files}
    mutate(arrays)
    np.savez_compressed(shard, **arrays)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("nan", "nan_or_inf"),
        ("double", "label_double_assignment"),
        ("padding", "label_padding"),
        ("order", "label_order"),
        ("infeasible", "infeasible_label"),
    ],
)
def test_report_catches_injected_corruption(config: dict, tmp_path,  # noqa: ANN001
                                            name: str, kind: str) -> None:
    """The validator has to actually fail on a broken label set."""
    cfg = _fast_cfg(config)
    root = tmp_path / "ds"
    DatasetGenerator(cfg, _fast_generation(cfg, samples=6), root).generate(workers=1)

    def mutate(arrays: dict) -> None:
        if name == "nan":
            arrays["task_tokens"][0, 0, 0] = np.nan
        elif name == "double":
            arrays["assignment"][0, :, 0] = 1          # task 0 to every UAV
        elif name == "padding":
            arrays["assignment"][0, -1, -1] = 1        # a padded slot
        elif name == "order":
            arrays["task_order"][0, 0] = 999           # not a valid rank
        else:
            arrays["feasible"][0] = False

    _corrupt(root, "train", mutate)
    report = analyse_dataset(root, payload_capacity=cfg["uav"]["payload"]["capacity"])
    assert not report.passed, f"corruption {name} slipped through"
    assert any(v["kind"] == kind for v in report.violations), (
        f"expected a {kind} violation, got {[v['kind'] for v in report.violations]}"
    )


def test_report_catches_an_overweight_task(config: dict, tmp_path) -> None:  # noqa: ANN001
    from task_planning.task import TASK_TOKEN_FEATURES

    cfg = _fast_cfg(config)
    root = tmp_path / "ds"
    DatasetGenerator(cfg, _fast_generation(cfg, samples=4), root).generate(workers=1)
    column = TASK_TOKEN_FEATURES.index("payload_weight")

    _corrupt(root, "train",
             lambda arrays: arrays["task_tokens"].__setitem__((0, 0, column), 99.0))
    report = analyse_dataset(root, payload_capacity=cfg["uav"]["payload"]["capacity"])
    assert not report.passed
    assert any(v["kind"] == "payload_over_capacity" for v in report.violations)


def test_analyse_requires_a_dataset(tmp_path) -> None:  # noqa: ANN001
    with pytest.raises(FileNotFoundError):
        analyse_dataset(tmp_path / "does_not_exist")
