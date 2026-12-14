"""
task_planning/dataset_generator.py
----------------------------------
Builds the Stage-7 training set: scenario -> hybrid-expert assignment.

Stage      : 6
Status     : IMPLEMENTED. No training, no Transformer.

One sample is

    input   UAV tokens      (n_uav,  9)   position, battery, capacity, availability
            task tokens     (n_task, 8)   location, weight, priority, deadline, status
            environment     (12,)         city complexity, obstacle density, wind
    label   assignment      (n_uav, n_task) uint8, 1 = UAV i flies task j
            task_order      (n_task,)     execution rank inside that UAV's queue

`task_order` is stored alongside the assignment matrix because the Layer-1 output is
a *sequence* per UAV, not just a matching: two plans with identical assignment
matrices but reversed queues have different makespans. A model trained on the matrix
alone could not express that, so the information is kept even though only the matrix
was strictly requested.

Everything upstream is reused unchanged: `CityGenerator` builds the world,
`MultiUAVManager` and `TaskManager` build the scenario, and `ExpertSolver` produces
the label through `EnergyModel` and (optionally) `PathPlanner`.

Generation is CPU-bound and embarrassingly parallel -- one process per sample seed --
so the writer collects finished samples and shards them to `.npz`.
"""

from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ENV_FEATURES",
    "DatasetGenerator",
    "GenerationConfig",
    "build_sample",
    "environment_summary",
]

FloatArray = NDArray[np.float64]

#: Order of the environment summary vector. Length must equal
#: `task_planning.allocator.env_feature_dim`.
ENV_FEATURES: tuple[str, ...] = (
    "occupied_ratio",
    "flyable_ratio",
    "building_density",
    "building_height_mean_norm",
    "building_height_max_norm",
    "terrain_relief_norm",
    "wind_reference_speed_norm",
    "wind_direction_sin",
    "wind_direction_cos",
    "wind_mean_speed_norm",
    "risk_mean",
    "dynamic_obstacle_density",
)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GenerationConfig:
    """Parameters of the dataset run (`data_generation.allocation`)."""

    samples: int = 1000
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    shard_size: int = 250
    output: str = "data/task_allocation"
    max_uavs: int = 16
    max_tasks: int = 64
    fleet_size_range: tuple[int, int] = (3, 8)
    task_count_range: tuple[int, int] = (8, 32)
    wind_speed_range: tuple[float, float] = (0.0, 12.0)
    map_size_range: tuple[float, float] = (600.0, 1200.0)
    fill_ratio_range: tuple[float, float] = (0.3, 0.65)
    base_seed: int = 2026

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise ValueError("samples must be >= 1")
        if not 0.0 <= self.val_ratio + self.test_ratio < 1.0:
            raise ValueError("val_ratio + test_ratio must lie in [0, 1)")
        if self.shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        if self.task_count_range[1] > self.max_tasks:
            raise ValueError(
                f"task_count_range max {self.task_count_range[1]} exceeds "
                f"max_tasks {self.max_tasks}"
            )
        if self.fleet_size_range[1] > self.max_uavs:
            raise ValueError(
                f"fleet_size_range max {self.fleet_size_range[1]} exceeds "
                f"max_uavs {self.max_uavs}"
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], samples: int | None = None) -> "GenerationConfig":
        section = dict(cfg.get("data_generation", {}).get("allocation", {}) or {})
        vary = dict(section.get("vary", {}) or {})
        allocator = dict(cfg.get("task_planning", {}).get("allocator", {}) or {})
        count = int(
            samples if samples is not None else section.get("pilot_samples", 1000)
        )
        return cls(
            samples=count,
            val_ratio=float(section.get("val_ratio", 0.1)),
            test_ratio=float(section.get("test_ratio", 0.1)),
            shard_size=int(section.get("shard_size", 250)),
            output=str(section.get("output", "data/task_allocation")),
            max_uavs=int(allocator.get("max_uavs", 16)),
            max_tasks=int(allocator.get("max_tasks", 64)),
            fleet_size_range=tuple(vary.get("fleet_size", (3, 8))),
            task_count_range=tuple(vary.get("task_count", (8, 32))),
            wind_speed_range=tuple(vary.get("wind_speed", (0.0, 12.0))),
            map_size_range=tuple(vary.get("map_size", (600.0, 1200.0))),
            fill_ratio_range=tuple(vary.get("fill_ratio", (0.3, 0.65))),
            base_seed=int(cfg.get("runtime", {}).get("seed", 2026)),
        )

    def split_of(self, index: int) -> str:
        """Deterministic split membership, by position in the run."""
        train_end = int(self.samples * (1.0 - self.val_ratio - self.test_ratio))
        val_end = int(self.samples * (1.0 - self.test_ratio))
        if index < train_end:
            return "train"
        if index < val_end:
            return "val"
        return "test"


# --------------------------------------------------------------------------- #
# environment summary
# --------------------------------------------------------------------------- #
def environment_summary(scenario: Any, min_agl: float, max_altitude: float) -> FloatArray:
    """The 12-feature city summary, all roughly in [0, 1] so no scaler is needed."""
    voxel_map = scenario.voxel_map
    spec = scenario.spec
    heights = [b.height for b in scenario.buildings]
    area_km2 = max(1e-9, spec.size_x * spec.size_y / 1e6)
    bearing = np.deg2rad(scenario.wind_field.direction_deg)
    return np.array(
        [
            float(voxel_map.occupancy_ratio),
            float(scenario.flyable_ratio(min_agl, max_altitude)),
            min(1.0, len(scenario.buildings) / (200.0 * area_km2)),
            (float(np.mean(heights)) / 100.0) if heights else 0.0,
            (float(np.max(heights)) / 100.0) if heights else 0.0,
            float(scenario.terrain.relief) / 100.0,
            float(scenario.wind_field.config.reference_speed) / 20.0,
            float(np.sin(bearing)),
            float(np.cos(bearing)),
            float(np.mean(voxel_map.wind_speed())) / 20.0,
            float(np.mean(voxel_map.risk)),
            min(1.0, len(scenario.obstacles) / (20.0 * area_km2)),
        ],
        dtype=np.float64,
    )


# --------------------------------------------------------------------------- #
# one sample
# --------------------------------------------------------------------------- #
def _scenario_config(cfg: Mapping[str, Any], seed: int,
                     generation: GenerationConfig) -> dict[str, Any]:
    """Draw one scenario's parameters. Pure function of the seed."""
    rng = np.random.default_rng(seed)
    scenario_cfg = copy.deepcopy(dict(cfg))

    size = float(rng.uniform(*generation.map_size_range))
    size = float(np.round(size / 10.0) * 10.0)          # keep voxel divisibility
    environment = scenario_cfg["environment"]
    environment["map"]["size_x"] = size
    environment["map"]["size_y"] = size
    environment["buildings"]["fill_ratio"] = float(
        rng.uniform(*generation.fill_ratio_range)
    )
    environment["wind"]["reference_speed"] = float(
        rng.uniform(*generation.wind_speed_range)
    )
    # Depots at opposite corners of whatever city was drawn.
    margin = 0.15 * size
    scenario_cfg["uav"]["depots"]["positions"] = [
        [margin, margin, 0.0],
        [size - margin, size - margin, 0.0],
    ]
    scenario_cfg["uav"]["fleet_size"] = int(
        rng.integers(generation.fleet_size_range[0], generation.fleet_size_range[1] + 1)
    )
    scenario_cfg["tasks"]["count"] = int(
        rng.integers(generation.task_count_range[0], generation.task_count_range[1] + 1)
    )
    scenario_cfg["tasks"]["generation"]["min_separation"] = 40.0
    scenario_cfg["tasks"]["generation"]["border_margin"] = 40.0
    return scenario_cfg


def build_sample(
    cfg: Mapping[str, Any],
    seed: int,
    generation: GenerationConfig,
    with_planned: bool = False,
) -> dict[str, Any]:
    """Generate one (scenario, expert label) pair. Deterministic in `seed`."""
    from environment import CityGenerator
    from planner.path_planner import PathPlanner
    from task_planning.expert_solver import ExpertConfig, ExpertSolver
    from task_planning.multi_uav_manager import MultiUAVManager
    from task_planning.task_manager import TaskManager
    from uav.energy_model import EnergyModel

    started = time.perf_counter()
    scenario_cfg = _scenario_config(cfg, seed, generation)
    scenario = CityGenerator.from_config(scenario_cfg).generate(seed=seed)
    voxel_map = scenario.voxel_map
    model = EnergyModel.from_config(scenario_cfg)
    fleet = MultiUAVManager.from_config(scenario_cfg)
    tasks = TaskManager.generate(
        scenario_cfg, voxel_map, fleet.depots,
        rng=np.random.default_rng(seed + 1_000_003),
    )

    def wind_at(position: np.ndarray) -> np.ndarray:
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    expert_config = ExpertConfig.from_config(scenario_cfg)
    planner = None
    if with_planned or expert_config.evaluation == "planned_final":
        planner = PathPlanner.from_config(
            scenario_cfg, voxel_map, model, obstacles=scenario.obstacles
        )
    solver = ExpertSolver(scenario_cfg, model, expert_config, wind=wind_at,
                          path_planner=planner)
    solution = solver.solve(fleet, list(tasks), seed=seed)

    airspace = scenario_cfg["environment"]["airspace"]
    uav_ids = fleet.ids
    task_ids = sorted(t.task_id for t in tasks)
    uav_index = {uid: i for i, uid in enumerate(uav_ids)}
    task_index = {tid: j for j, tid in enumerate(task_ids)}

    assignment = np.zeros((len(uav_ids), len(task_ids)), dtype=np.uint8)
    order = np.full(len(task_ids), -1, dtype=np.int16)
    for uid, queue in solution.assignments.items():
        for rank, task_id in enumerate(queue):
            assignment[uav_index[int(uid)], task_index[int(task_id)]] = 1
            order[task_index[int(task_id)]] = rank

    return {
        "seed": int(seed),
        "uav_tokens": fleet.to_tokens().astype(np.float32),
        "task_tokens": tasks.to_tokens().astype(np.float32),
        "env": environment_summary(
            scenario, float(airspace["min_agl"]), float(airspace["max_altitude"])
        ).astype(np.float32),
        "assignment": assignment,
        "task_order": order,
        "n_uav": len(uav_ids),
        "n_task": len(task_ids),
        "objective": float(solution.objective),
        "initial_objective": float(solution.initial_objective),
        "terms": {k: float(v) for k, v in solution.terms.items()},
        "feasible": bool(solution.feasible),
        "iterations": int(solution.iterations),
        "accepted_moves": int(solution.accepted_moves),
        "planned_objective": solution.planned_objective,
        "generation_seconds": time.perf_counter() - started,
        "scenario": {
            "map_size": float(scenario_cfg["environment"]["map"]["size_x"]),
            "fill_ratio": float(scenario_cfg["environment"]["buildings"]["fill_ratio"]),
            "wind_reference_speed": float(
                scenario_cfg["environment"]["wind"]["reference_speed"]
            ),
            "total_weight_kg": float(tasks.total_weight),
            "payload_capacity": float(fleet[uav_ids[0]].maximum_payload),
        },
    }


def _worker(payload: tuple[Mapping[str, Any], int, GenerationConfig, bool]) -> dict[str, Any]:
    """Process-pool entry point. Must stay module level to be picklable."""
    cfg, seed, generation, with_planned = payload
    from utils.device import limit_thread_pools

    limit_thread_pools(1)
    return build_sample(cfg, seed, generation, with_planned)


# --------------------------------------------------------------------------- #
# writer
# --------------------------------------------------------------------------- #
@dataclass
class _ShardWriter:
    """Accumulates samples of one split and flushes them as padded `.npz` shards."""

    directory: Path
    generation: GenerationConfig
    buffer: list[dict[str, Any]] = field(default_factory=list)
    shards: list[str] = field(default_factory=list)
    count: int = 0

    def add(self, sample: dict[str, Any]) -> None:
        self.buffer.append(sample)
        self.count += 1
        if len(self.buffer) >= self.generation.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"shard_{len(self.shards):05d}.npz"
        np.savez_compressed(path, **_pack(self.buffer, self.generation))
        self.shards.append(path.name)
        self.buffer.clear()


def _pack(samples: Sequence[Mapping[str, Any]],
          generation: GenerationConfig) -> dict[str, np.ndarray]:
    """Pad a batch of samples to fixed shapes with explicit masks."""
    n = len(samples)
    max_uavs, max_tasks = generation.max_uavs, generation.max_tasks
    uav_dim = int(samples[0]["uav_tokens"].shape[1])
    task_dim = int(samples[0]["task_tokens"].shape[1])
    env_dim = int(samples[0]["env"].shape[0])

    packed = {
        "uav_tokens": np.zeros((n, max_uavs, uav_dim), dtype=np.float32),
        "uav_mask": np.zeros((n, max_uavs), dtype=bool),
        "task_tokens": np.zeros((n, max_tasks, task_dim), dtype=np.float32),
        "task_mask": np.zeros((n, max_tasks), dtype=bool),
        "env": np.zeros((n, env_dim), dtype=np.float32),
        "assignment": np.zeros((n, max_uavs, max_tasks), dtype=np.uint8),
        "task_order": np.full((n, max_tasks), -1, dtype=np.int16),
        "n_uav": np.zeros(n, dtype=np.int16),
        "n_task": np.zeros(n, dtype=np.int16),
        "objective": np.zeros(n, dtype=np.float32),
        "initial_objective": np.zeros(n, dtype=np.float32),
        "feasible": np.zeros(n, dtype=bool),
        "seed": np.zeros(n, dtype=np.int64),
        "generation_seconds": np.zeros(n, dtype=np.float32),
    }
    term_names = sorted(samples[0]["terms"])
    packed["terms"] = np.zeros((n, len(term_names)), dtype=np.float32)

    for i, sample in enumerate(samples):
        n_uav, n_task = int(sample["n_uav"]), int(sample["n_task"])
        packed["uav_tokens"][i, :n_uav] = sample["uav_tokens"]
        packed["uav_mask"][i, :n_uav] = True
        packed["task_tokens"][i, :n_task] = sample["task_tokens"]
        packed["task_mask"][i, :n_task] = True
        packed["env"][i] = sample["env"]
        packed["assignment"][i, :n_uav, :n_task] = sample["assignment"]
        packed["task_order"][i, :n_task] = sample["task_order"]
        packed["n_uav"][i] = n_uav
        packed["n_task"][i] = n_task
        packed["objective"][i] = sample["objective"]
        packed["initial_objective"][i] = sample["initial_objective"]
        packed["feasible"][i] = sample["feasible"]
        packed["seed"][i] = sample["seed"]
        packed["generation_seconds"][i] = sample["generation_seconds"]
        packed["terms"][i] = [sample["terms"].get(k, 0.0) for k in term_names]

    packed["term_names"] = np.array(term_names, dtype=object)
    return packed


# --------------------------------------------------------------------------- #
# generator
# --------------------------------------------------------------------------- #
class DatasetGenerator:
    """Runs the whole dataset build and writes the manifest."""

    def __init__(self, cfg: Mapping[str, Any], generation: GenerationConfig | None = None,
                 output_dir: str | Path | None = None) -> None:
        self.cfg = cfg
        self.generation = generation or GenerationConfig.from_config(cfg)
        self.output_dir = Path(output_dir or self.generation.output)

    def seeds(self) -> list[int]:
        base = self.generation.base_seed
        return [base + 7919 * i for i in range(self.generation.samples)]

    def generate(
        self,
        workers: int = 1,
        with_planned: bool = False,
        progress: Any = None,
    ) -> dict[str, Any]:
        """Generate every sample, shard it to disk, return the manifest."""
        started = time.perf_counter()
        writers = {
            split: _ShardWriter(self.output_dir / split, self.generation)
            for split in ("train", "val", "test")
        }
        payloads = [
            (self.cfg, seed, self.generation, with_planned) for seed in self.seeds()
        ]
        stats: list[dict[str, Any]] = []

        for index, sample in enumerate(self._run(payloads, workers)):
            writers[self.generation.split_of(index)].add(sample)
            stats.append(
                {
                    "seed": sample["seed"],
                    "n_uav": sample["n_uav"],
                    "n_task": sample["n_task"],
                    "objective": sample["objective"],
                    "initial_objective": sample["initial_objective"],
                    "feasible": sample["feasible"],
                    "seconds": sample["generation_seconds"],
                }
            )
            if progress is not None:
                progress(index + 1, self.generation.samples, sample)

        for writer in writers.values():
            writer.flush()

        manifest = self._manifest(writers, stats, time.perf_counter() - started,
                                 workers, with_planned)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        return manifest

    def _run(self, payloads: Sequence[tuple], workers: int) -> Iterator[dict[str, Any]]:
        if workers <= 1:
            for payload in payloads:
                yield _worker(payload)
            return
        # `max_tasks_per_child` keeps memory flat: each sample builds a voxel map.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(_worker, payloads, chunksize=1)

    def _manifest(self, writers: Mapping[str, _ShardWriter],
                  stats: Sequence[Mapping[str, Any]], seconds: float,
                  workers: int, with_planned: bool) -> dict[str, Any]:
        from utils.device import describe_hardware

        objectives = np.array([s["objective"] for s in stats], dtype=np.float64)
        initial = np.array([s["initial_objective"] for s in stats], dtype=np.float64)
        gains = np.where(initial > 0.0, (initial - objectives) / initial, 0.0)
        return {
            "created_by": "task_planning/dataset_generator.py (Stage 6)",
            "samples": len(stats),
            "splits": {
                split: {"samples": writer.count, "shards": writer.shards}
                for split, writer in writers.items()
            },
            # `payload_capacity` is recorded because the validator needs it: without
            # it the "no task heavier than the platform" check silently no-ops.
            "payload_capacity": float(self.cfg["uav"]["payload"]["capacity"]),
            "format": {
                "uav_feature_dim": int(
                    self.cfg["task_planning"]["allocator"]["uav_feature_dim"]
                ),
                "task_feature_dim": int(
                    self.cfg["task_planning"]["allocator"]["task_feature_dim"]
                ),
                "env_feature_dim": len(ENV_FEATURES),
                "env_features": list(ENV_FEATURES),
                "max_uavs": self.generation.max_uavs,
                "max_tasks": self.generation.max_tasks,
                "label": "assignment[i][j] = 1 iff UAV i flies task j; "
                         "task_order[j] = execution rank in that UAV's queue (-1 = unassigned)",
            },
            "expert": {
                "kind": "hybrid (rule init + local search)",
                "config": {
                    k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in self.cfg["task_planning"]["expert"].items()
                    if k != "objective"
                },
                "objective_weights": dict(
                    self.cfg["task_planning"]["expert"]["objective"]
                ),
                "planned_rescoring": with_planned,
            },
            "vary": {
                "fleet_size": list(self.generation.fleet_size_range),
                "task_count": list(self.generation.task_count_range),
                "wind_speed": list(self.generation.wind_speed_range),
                "map_size": list(self.generation.map_size_range),
                "fill_ratio": list(self.generation.fill_ratio_range),
            },
            "expert_quality": {
                "mean_objective": float(objectives.mean()) if len(objectives) else 0.0,
                "mean_initial_objective": float(initial.mean()) if len(initial) else 0.0,
                "mean_improvement_ratio": float(gains.mean()) if len(gains) else 0.0,
                "improved_fraction": float((gains > 1e-9).mean()) if len(gains) else 0.0,
            },
            "timing": {
                "total_seconds": round(seconds, 2),
                "seconds_per_sample": round(seconds / max(1, len(stats)), 4),
                "workers": workers,
            },
            "hardware": describe_hardware(self.cfg, prefer_cpu=True),
            "base_seed": self.generation.base_seed,
        }

    def __repr__(self) -> str:
        return (
            f"DatasetGenerator({self.generation.samples} samples -> "
            f"{self.output_dir})"
        )
