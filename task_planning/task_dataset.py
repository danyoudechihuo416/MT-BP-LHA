"""
task_planning/task_dataset.py
-----------------------------
Reader for the Stage-6 allocation dataset.

Stage      : 6 (reader, IMPLEMENTED)  /  7 (consumed by the trainer)
Status     : IMPLEMENTED. No model, no training.

    dataset = TaskPlanningDataset("data/task_allocation", split="train")
    sample  = dataset[0]        # dict of numpy arrays, already padded + masked
    batch   = collate_allocation_batch([dataset[i] for i in range(8)])

torch is an OPTIONAL dependency here. The dataset is fully usable, inspectable and
testable without it -- which matters because Stage 6 must be verifiable on a machine
with no torch installed. When torch IS present, `TaskPlanningDataset` also satisfies
`torch.utils.data.Dataset` (it has `__len__` and `__getitem__`, which is the whole
protocol for a map-style dataset) and `collate_allocation_batch` returns tensors, so
Stage 7 can hand it straight to a `DataLoader`.

Every sample is stored pre-padded to `(max_uavs, max_tasks)` with boolean masks, so
batching needs no ragged handling and the masks are exactly what the Transformer's
attention and its pointer softmax need.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "SAMPLE_KEYS",
    "TaskPlanningDataset",
    "collate_allocation_batch",
    "load_manifest",
]

FloatArray = NDArray[np.float32]

#: Keys present in every sample returned by `TaskPlanningDataset.__getitem__`.
SAMPLE_KEYS: tuple[str, ...] = (
    "uav_tokens",
    "uav_mask",
    "task_tokens",
    "task_mask",
    "env",
    "assignment",
    "task_order",
    "n_uav",
    "n_task",
    "objective",
    "initial_objective",
    "feasible",
    "seed",
)

_ARRAY_KEYS = SAMPLE_KEYS + ("terms", "generation_seconds")


def load_manifest(root: str | Path) -> dict[str, Any]:
    """Read `manifest.json` from a dataset directory."""
    path = Path(root) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"no manifest.json in {root}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class TaskPlanningDataset:
    """Map-style dataset over the sharded `.npz` files of one split."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        lazy: bool = True,
        feasible_only: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = str(split)
        self.lazy = bool(lazy)
        self.directory = self.root / self.split
        if not self.directory.is_dir():
            raise FileNotFoundError(f"no split {self.split!r} under {self.root}")

        self.shard_paths = sorted(self.directory.glob("shard_*.npz"))
        if not self.shard_paths:
            raise FileNotFoundError(f"no shards in {self.directory}")

        # index = (shard, row) pairs, so a sample can be fetched without loading all
        self._index: list[tuple[int, int]] = []
        self._cache: dict[int, dict[str, np.ndarray]] = {}
        self.term_names: list[str] = []
        for shard_id, path in enumerate(self.shard_paths):
            with np.load(path, allow_pickle=True) as data:
                rows = int(data["objective"].shape[0])
                if not self.term_names and "term_names" in data:
                    self.term_names = [str(v) for v in data["term_names"]]
                feasible = data["feasible"] if feasible_only else None
            for row in range(rows):
                if feasible_only and not bool(feasible[row]):
                    continue
                self._index.append((shard_id, row))
            if not self.lazy:
                self._load(shard_id)

        try:
            self.manifest: dict[str, Any] = load_manifest(self.root)
        except FileNotFoundError:
            self.manifest = {}

    # ------------------------------------------------------------------ #
    def _load(self, shard_id: int) -> dict[str, np.ndarray]:
        cached = self._cache.get(shard_id)
        if cached is None:
            with np.load(self.shard_paths[shard_id], allow_pickle=True) as data:
                cached = {k: data[k] for k in data.files if k != "term_names"}
            self._cache[shard_id] = cached
        return cached

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"sample {index} out of range for {len(self)} samples")
        shard_id, row = self._index[index]
        shard = self._load(shard_id)
        sample: dict[str, Any] = {}
        for key in _ARRAY_KEYS:
            if key in shard:
                sample[key] = shard[key][row]
        sample["terms"] = {
            name: float(sample["terms"][i]) for i, name in enumerate(self.term_names)
        } if self.term_names and "terms" in sample else {}
        return sample

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self)):
            yield self[i]

    # ------------------------------------------------------------------ #
    @property
    def feature_dims(self) -> dict[str, int]:
        first = self[0]
        return {
            "uav": int(first["uav_tokens"].shape[-1]),
            "task": int(first["task_tokens"].shape[-1]),
            "env": int(first["env"].shape[-1]),
            "max_uavs": int(first["uav_tokens"].shape[0]),
            "max_tasks": int(first["task_tokens"].shape[0]),
        }

    def column(self, key: str) -> np.ndarray:
        """Stack one field across the whole split (used by the statistics report)."""
        return np.stack([self[i][key] for i in range(len(self))], axis=0)

    def summary(self) -> dict[str, Any]:
        n_uav = self.column("n_uav")
        n_task = self.column("n_task")
        objective = self.column("objective")
        return {
            "split": self.split,
            "samples": len(self),
            "shards": len(self.shard_paths),
            "feature_dims": self.feature_dims,
            "uav_count": {"min": int(n_uav.min()), "max": int(n_uav.max()),
                          "mean": round(float(n_uav.mean()), 3)},
            "task_count": {"min": int(n_task.min()), "max": int(n_task.max()),
                           "mean": round(float(n_task.mean()), 3)},
            "objective": {"min": round(float(objective.min()), 3),
                          "max": round(float(objective.max()), 3),
                          "mean": round(float(objective.mean()), 3)},
            "feasible_fraction": round(float(self.column("feasible").mean()), 4),
        }

    def __repr__(self) -> str:
        return (
            f"TaskPlanningDataset({self.root.name}/{self.split}, "
            f"{len(self)} samples, {len(self.shard_paths)} shards)"
        )


# --------------------------------------------------------------------------- #
# batching
# --------------------------------------------------------------------------- #
def collate_allocation_batch(
    samples: Sequence[Mapping[str, Any]],
    as_tensors: bool | None = None,
) -> dict[str, Any]:
    """Stack samples into a batch.

    Returns torch tensors when torch is importable (or when `as_tensors=True`), and
    numpy arrays otherwise, so the same function serves the Stage-7 DataLoader and a
    torch-free inspection session.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")

    keys = [k for k in SAMPLE_KEYS if k in samples[0]]
    batch: dict[str, Any] = {
        key: np.stack([np.asarray(s[key]) for s in samples], axis=0) for key in keys
    }
    batch["terms"] = [dict(s.get("terms", {})) for s in samples]

    if as_tensors is None:
        try:
            import torch  # noqa: F401

            as_tensors = True
        except ImportError:
            as_tensors = False
    if not as_tensors:
        return batch

    import torch

    dtypes = {
        "uav_tokens": torch.float32,
        "task_tokens": torch.float32,
        "env": torch.float32,
        "objective": torch.float32,
        "initial_objective": torch.float32,
        "uav_mask": torch.bool,
        "task_mask": torch.bool,
        "feasible": torch.bool,
        "assignment": torch.float32,
        "task_order": torch.long,
        "n_uav": torch.long,
        "n_task": torch.long,
        "seed": torch.long,
    }
    tensors: dict[str, Any] = {}
    for key, value in batch.items():
        if key == "terms":
            tensors[key] = value
            continue
        tensors[key] = torch.as_tensor(value, dtype=dtypes.get(key, torch.float32))
    return tensors
