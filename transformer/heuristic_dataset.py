"""
transformer/heuristic_dataset.py
--------------------------------
Reads the Stage 8 cost-to-go shards written by `heuristic_data_generator.py`.

Stage      : 8
Status     : IMPLEMENTED (pilot).

The dataset is deliberately thin: it loads arrays, checks that a shard says what
its manifest says, and hands out rows. The label semantics -- what `exact` means,
why the state carries a heading, why an unreachable row has a NaN target rather
than a large constant -- all live in the generator and in
`docs/STAGE8_HEURISTIC_DATA.md`, because a loader that quietly reinterprets its
labels is how a dataset stops meaning one thing.

Torch is optional here. Stage 8 produces data on CPU; only Stage 9 needs a GPU,
and the regression environment has no torch at all.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .heuristic_data_generator import (
    LABEL_QUALITY,
    LABEL_SOLVERS,
    SAMPLE_CATEGORIES,
    STAGE7_SEED_MAX,
)

__all__ = [
    "SPLITS",
    "ARRAY_KEYS",
    "HeuristicDataset",
    "load_manifest",
    "dataset_statistics",
]

#: The pilot has no `final_test`. That is a decision, not an omission -- see
#: `generate_pilot()`.
SPLITS: tuple[str, ...] = ("train", "val", "development")

#: Every column a shard must carry. A shard missing one is rejected rather than
#: silently defaulted: a zero-filled `reachable` column would turn unreachable
#: states into cost-zero states, which is the worst possible failure mode here.
ARRAY_KEYS: tuple[str, ...] = (
    "state_features", "goal_features", "environment_features",
    "target_cost_to_go", "analytic_heuristic", "reachable",
    "state_position", "goal_position", "home_position",
    "heading", "remaining_energy", "energy_lower_bound", "payload",
    "mission_state", "time_s", "scenario_seed", "sample_category",
    "category_mask", "label_quality", "label_solver", "optimality_known",
    "solver_budget", "solver_settled_states",
)


def load_manifest(root: str | Path = "data/heuristic") -> dict[str, Any]:
    path = Path(root) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found -- run `python main.py gen-heuristic-data` first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


class HeuristicDataset:
    """One split of the Stage 8 pilot.

    Indexing yields a dict of numpy scalars/arrays, not tensors. Stage 9 wraps
    this in a `torch.utils.data.Dataset`; keeping torch out of here means the
    whole regression suite can check the data without a GPU environment.
    """

    def __init__(
        self,
        root: str | Path = "data/heuristic",
        split: str = "train",
        verify: bool = True,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.root = Path(root)
        self.split = split
        self.manifest = load_manifest(self.root)
        entry = self.manifest["splits"].get(split)
        if entry is None:
            raise KeyError(f"the manifest has no {split!r} split")
        self.entry = entry

        shard = self.root / entry["shard"]
        with np.load(shard, allow_pickle=False) as blob:
            missing = [key for key in ARRAY_KEYS if key not in blob]
            if missing:
                raise KeyError(f"{shard} is missing columns: {missing}")
            self.arrays = {key: np.asarray(blob[key]) for key in ARRAY_KEYS}

        n = int(self.arrays["target_cost_to_go"].shape[0])
        for key, value in self.arrays.items():
            if value.shape[0] != n:
                raise ValueError(
                    f"{shard}: column {key} has {value.shape[0]} rows, expected {n}"
                )
        if verify:
            self._verify(n)

    def _verify(self, n: int) -> None:
        if n != int(self.entry["samples"]):
            raise ValueError(
                f"{self.split}: shard holds {n} rows, manifest claims "
                f"{self.entry['samples']}"
            )
        seeds = np.asarray(self.arrays["scenario_seed"])
        if seeds.size and int(seeds.min()) <= STAGE7_SEED_MAX:
            raise PermissionError(
                f"{self.split} contains seed {int(seeds.min())}, which lies in the "
                f"Stage 6/7 range (<= {STAGE7_SEED_MAX})"
            )
        declared = set(int(s) for s in self.entry["seeds"])
        found = set(int(s) for s in np.unique(seeds))
        if found - declared:
            raise ValueError(
                f"{self.split} contains seeds the manifest does not list: "
                f"{sorted(found - declared)}"
            )
        reachable = np.asarray(self.arrays["reachable"], dtype=bool)
        target = np.asarray(self.arrays["target_cost_to_go"], dtype=np.float64)
        if np.isnan(target[reachable]).any():
            raise ValueError(f"{self.split}: a reachable row has a NaN target")
        if not np.isnan(target[~reachable]).all():
            raise ValueError(
                f"{self.split}: an unreachable row carries a finite cost -- an "
                "unreachable state has no cost-to-go and must not be given one"
            )

    def __len__(self) -> int:
        return int(self.arrays["target_cost_to_go"].shape[0])

    def __getitem__(self, i: int) -> dict[str, Any]:
        return {key: value[i] for key, value in self.arrays.items()}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self)):
            yield self[i]

    @property
    def seeds(self) -> list[int]:
        return sorted(int(s) for s in np.unique(self.arrays["scenario_seed"]))

    def __repr__(self) -> str:
        return (
            f"HeuristicDataset({self.split}, {len(self)} samples, "
            f"{len(self.seeds)} scenarios)"
        )


def dataset_statistics(root: str | Path = "data/heuristic") -> dict[str, Any]:
    """Per-split and pooled statistics of the pilot.

    Reported over REACHABLE rows only. Averaging a NaN target with a finite one
    would be meaningless, and silently dropping the NaNs without saying so is how
    an unreachable-state count goes missing from a paper.
    """
    root = Path(root)
    manifest = load_manifest(root)
    out: dict[str, Any] = {"splits": {}, "root": str(root)}
    pooled_target: list[NDArray[np.float64]] = []
    pooled_gap: list[NDArray[np.float64]] = []

    for split in SPLITS:
        if split not in manifest["splits"]:
            continue
        data = HeuristicDataset(root, split)
        target = np.asarray(data.arrays["target_cost_to_go"], dtype=np.float64)
        analytic = np.asarray(data.arrays["analytic_heuristic"], dtype=np.float64)
        reachable = np.asarray(data.arrays["reachable"], dtype=bool)
        good = target[reachable]
        gap = good - analytic[reachable]

        categories = {
            SAMPLE_CATEGORIES[int(c)]: int(n)
            for c, n in zip(*np.unique(data.arrays["sample_category"],
                                       return_counts=True))
        }
        qualities = {
            LABEL_QUALITY[int(c)]: int(n)
            for c, n in zip(*np.unique(data.arrays["label_quality"],
                                       return_counts=True))
        }
        solvers = {
            LABEL_SOLVERS[int(c)]: int(n)
            for c, n in zip(*np.unique(data.arrays["label_solver"],
                                       return_counts=True))
        }
        out["splits"][split] = {
            "samples": len(data),
            "scenarios": len(data.seeds),
            "unreachable": int((~reachable).sum()),
            "label_quality": qualities,
            "label_solver": solvers,
            "sample_category": categories,
            "target": _describe(good),
            "analytic_vs_target": {
                "mae": float(np.mean(np.abs(gap))) if gap.size else None,
                "mean_relative_gap": (
                    float(np.mean(gap / np.maximum(good, 1e-9))) if gap.size else None),
                "admissible_rows": int(np.sum(analytic[reachable] <= good + 1e-4)),
                "admissible_ratio": (
                    float(np.mean(analytic[reachable] <= good + 1e-4))
                    if good.size else None),
            },
            "finite_features": bool(
                np.isfinite(data.arrays["state_features"]).all()
                and np.isfinite(data.arrays["goal_features"]).all()
                and np.isfinite(data.arrays["environment_features"]).all()
            ),
        }
        pooled_target.append(good)
        pooled_gap.append(gap)

    if pooled_target:
        every = np.concatenate(pooled_target)
        out["pooled"] = {
            "reachable_samples": int(every.size),
            "target": _describe(every),
            "analytic_mae": float(np.mean(np.abs(np.concatenate(pooled_gap)))),
        }
    out["generation"] = manifest.get("generation", {})
    out["seed_space"] = manifest.get("seed_space", {})
    return out


def _describe(values: NDArray[np.float64]) -> dict[str, float | None]:
    if values.size == 0:
        return {key: None for key in
                ("mean", "std", "median", "min", "max", "p05", "p25", "p75", "p95")}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
    }
