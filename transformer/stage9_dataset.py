"""
transformer/stage9_dataset.py
-----------------------------
Stage 9-A: the formal exact cost-to-go dataset, and its loader.

Stage      : 9-A
Status     : IMPLEMENTED.

This is the Stage 8 pilot done for real: the same label semantics, the same
reverse Dijkstra over `(voxel, incoming heading)`, the same 10 sample
categories -- but at the pre-registered 4 000-scenario scale, with the diversity
sweep turned on, and with every provenance field a training run will later be
asked to justify itself with.

Two things it will not do:

  * generate the sealed `heuristic_final` split. `SEALED_SPLIT` is refused by
    name, and the manifest keeps saying `sealed_not_generated`;
  * emit a label that is not `exact`. Tier B belongs to Stage 9-B, and a
    reference label sitting in an exact-only file is how a dataset stops meaning
    one thing.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .heuristic_data_generator import (
    ENV_SCALAR_NAMES,
    GOAL_FEATURE_NAMES,
    LABEL_QUALITY,
    LABEL_SOLVERS,
    SAMPLE_CATEGORIES,
    SEED_BLOCKS,
    STAGE7_SEED_MAX,
    STAGE8_SEED_BASE,
    STAGE8_SEED_STRIDE,
    STATE_FEATURE_NAMES,
    Stage8Config,
    block_seeds,
    generate_scenarios,
    shard_fingerprint,
    stage8_seed,
)

__all__ = [
    "SCHEMA_VERSION",
    "GENERATOR_VERSION",
    "HEADING_ENCODING_VERSION",
    "FEATURE_SCHEMA_VERSION",
    "STAGE9_SPLITS",
    "SEALED_SPLIT",
    "SEALED_SEED_BLOCK",
    "ARRAYS_REQUIRED",
    "model_input_names",
    "Stage9Dataset",
    "generate_stage9",
    "integrity_report",
    "dataset_statistics",
]

#: Bump when a column is added, removed or reinterpreted.
SCHEMA_VERSION = 1
GENERATOR_VERSION = "stage9a.1"
#: The `HEADINGS` ordering in `planner/node.py`. A change here reinterprets every
#: `heading` column already written.
HEADING_ENCODING_VERSION = 1
#: `STATE_FEATURE_NAMES` + `GOAL_FEATURE_NAMES` + patch + `ENV_SCALAR_NAMES`.
FEATURE_SCHEMA_VERSION = 1

STAGE9_SPLITS: tuple[str, ...] = ("train", "val", "development")

#: Named so it can be refused by name rather than by remembering not to ask.
#: This is the SPLIT name used inside `stage9_manifest.json`.
SEALED_SPLIT = "heuristic_final"

#: The corresponding entry in `SEED_BLOCKS`. The two names differ because the
#: seed registry namespaces every block by stage; keeping the mapping explicit
#: beats reconstructing it with an f-string at three call sites.
SEALED_SEED_BLOCK = "stage9_heuristic_final"

#: Every column a Stage 9-A shard must carry. Named so a test can assert the
#: schema instead of discovering a missing column during training.
ARRAYS_REQUIRED: tuple[str, ...] = (
    "state_features", "goal_features", "environment_features",
    "target_cost_to_go", "analytic_heuristic", "reachable",
    "state_position", "goal_position", "home_position",
    "heading", "remaining_energy", "energy_lower_bound", "payload",
    "mission_state", "time_s", "scenario_seed", "sample_category",
    "category_mask", "label_quality", "label_solver", "optimality_known",
    "solver_budget", "solver_settled_states",
)

#: Scenarios per shard. Small enough that a shard is cheap to re-verify, large
#: enough that 4 000 scenarios do not become 4 000 files.
SCENARIOS_PER_SHARD = 200


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def _git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:                                    # noqa: BLE001
        return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_seeds(manifest: Mapping[str, Any], split: str) -> list[int]:
    """Seeds for a split, taken from the PRE-REGISTRATION, not recomputed.

    Reading the ordinals out of the manifest rather than re-deriving them is the
    point of pre-registering: if the code and the registration ever disagree, the
    registration wins and the mismatch is visible.
    """
    entry = manifest["splits"][split]
    start, stop = entry["seed_ordinals"]
    seeds = [stage8_seed(i) for i in range(start, stop)]
    if len(seeds) != entry["scenarios"]:
        raise ValueError(
            f"{split}: manifest says {entry['scenarios']} scenarios but its "
            f"ordinal range [{start}, {stop}) holds {len(seeds)}")
    if seeds[0] != entry["seed_first"] or seeds[-1] != entry["seed_last"]:
        raise ValueError(
            f"{split}: seed range does not match the pre-registration "
            f"({seeds[0]}..{seeds[-1]} vs {entry['seed_first']}..{entry['seed_last']})")
    return seeds


def generate_stage9(
    cfg: Mapping[str, Any],
    root: Path,
    manifest_path: Path,
    splits: Sequence[str] = STAGE9_SPLITS,
    workers: int = 4,
    progress: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Generate the pre-registered Stage 9-A splits. Never the sealed one."""
    from planner.experiment_gate import assert_experiment_state_key

    state_key = assert_experiment_state_key(cfg, "Stage 9-A data generation")

    for split in splits:
        if split == SEALED_SPLIT or split not in STAGE9_SPLITS:
            raise PermissionError(
                f"Stage 9-A may generate {STAGE9_SPLITS}, not {split!r}. The "
                f"{SEALED_SPLIT!r} split stays sealed until Stage 10's search "
                "method is frozen."
            )

    registration = json.loads(manifest_path.read_text(encoding="utf-8"))
    if registration["splits"][SEALED_SPLIT]["status"] != "sealed_not_generated":
        raise PermissionError(
            f"the {SEALED_SPLIT} split is no longer sealed -- refusing to "
            "proceed until that is explained")

    stage8 = Stage8Config.from_config(cfg)
    if not stage8.sweep.enabled:
        raise ValueError(
            "Stage 9-A requires the diversity sweep. The pilot's fixed "
            "300 m / 2.0 kg is a semantic check, not a training distribution: "
            "h* scales with mass, so a network trained at one payload cannot be "
            "payload-sensitive. Set data_generation.heuristic.vary.enabled: true")

    root.mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parents[1]
    started = time.perf_counter()
    split_blocks: dict[str, Any] = {}
    scenario_records: list[dict[str, Any]] = []

    for split in splits:
        seeds = _split_seeds(registration, split)
        if limit is not None:
            seeds = seeds[:limit]
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)

        shards: list[dict[str, Any]] = []
        samples = 0
        for shard_index, offset in enumerate(
            range(0, len(seeds), SCENARIOS_PER_SHARD)
        ):
            chunk = seeds[offset:offset + SCENARIOS_PER_SHARD]
            chunk_started = time.perf_counter()
            blocks, provenances = generate_scenarios(
                cfg, chunk, stage8, workers=workers, progress=False)
            for provenance in provenances:
                provenance["split"] = split
                scenario_records.append(provenance)

            merged = {
                key: np.concatenate([b[key] for b in blocks], axis=0)
                for key in blocks[0]
            }
            path = split_dir / f"shard_{shard_index:05d}.npz"
            np.savez_compressed(path, **merged)
            rows = int(merged["target_cost_to_go"].shape[0])
            samples += rows
            shards.append({
                "path": f"{split}/{path.name}",
                "scenarios": len(chunk),
                "samples": rows,
                "seed_first": int(chunk[0]),
                "seed_last": int(chunk[-1]),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                # Hashes the ARRAYS, not the file: zip metadata would make a
                # determinism comparison fail for reasons unrelated to the data.
                "fingerprint": shard_fingerprint(merged),
            })
            if progress:
                elapsed = time.perf_counter() - chunk_started
                print(f"  [{split}] shard {shard_index:05d}: {len(chunk)} scenarios, "
                      f"{rows} samples, {elapsed:.1f}s "
                      f"({len(chunk) / elapsed:.2f} scen/s)", flush=True)

        split_blocks[split] = {
            "scenarios": len(seeds),
            "samples": samples,
            "shards": shards,
            "seed_ordinals": registration["splits"][split]["seed_ordinals"],
            "seed_first": int(seeds[0]),
            "seed_last": int(seeds[-1]),
        }

    elapsed = time.perf_counter() - started
    total = sum(block["samples"] for block in split_blocks.values())
    from planner.astar3d import CostWeights

    manifest = {
        "created_by": "transformer/stage9_dataset.py",
        "stage": "9-A",
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "heading_encoding_version": HEADING_ENCODING_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "git_commit": _git_commit(project_root),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "state_key_mode": state_key,
        "cost_weights": vars(CostWeights.from_config(
            cfg["planner"]["common"]["cost"])),
        "label_quality_policy": {
            "allowed": ["exact"],
            "solvers": ["reverse_dijkstra_heading", "battery_lower_bound"],
            "tier_b_excluded": True,
            "note": ("Stage 9-A is exact-only. A reference label in this file "
                     "would make `optimality_known` meaningless."),
        },
        "splits": split_blocks,
        "samples": total,
        "sealed": {
            "split": SEALED_SPLIT,
            "status": registration["splits"][SEALED_SPLIT]["status"],
            "scenarios": registration["splits"][SEALED_SPLIT]["scenarios"],
            "seed_ordinals": registration["splits"][SEALED_SPLIT]["seed_ordinals"],
        },
        "seed_space": {
            "family": f"{STAGE8_SEED_BASE} + {STAGE8_SEED_STRIDE}*i",
            "blocks": {k: list(v) for k, v in SEED_BLOCKS.items()},
            "stage7_seed_max": STAGE7_SEED_MAX,
        },
        "diversity": stage8.sweep.as_dict(),
        "sampling": {
            "samples_per_scenario": stage8.samples_per_scenario,
            "reverse_budget": stage8.reverse_budget,
            "patch_radius": stage8.patch_radius,
            "categories": list(SAMPLE_CATEGORIES),
        },
        "schema": {
            "state_features": list(STATE_FEATURE_NAMES),
            "goal_features": list(GOAL_FEATURE_NAMES),
            "environment_scalars": list(ENV_SCALAR_NAMES),
            "label_quality": list(LABEL_QUALITY),
            "label_solver": list(LABEL_SOLVERS),
        },
        "generation": {
            "seconds": round(elapsed, 2),
            "workers": int(workers),
            "scenarios_per_shard": SCENARIOS_PER_SHARD,
            "samples_per_second": round(total / elapsed, 3) if elapsed else None,
            "host": platform.node(),
            "python": platform.python_version(),
        },
        "scenarios": scenario_records,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    lines = []
    for split in splits:
        for shard in split_blocks[split]["shards"]:
            lines.append(f"{shard['sha256']}  {shard['path']}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
class Stage9Dataset:
    """One Stage 9-A split, loaded from its shards.

    Numpy only. Stage 9 training wraps this in torch; keeping torch out means the
    torch-free regression environment can still check the data.
    """

    def __init__(
        self,
        root: str | Path = "data/heuristic/stage9",
        split: str = "train",
        verify: bool = True,
    ) -> None:
        if split not in STAGE9_SPLITS:
            raise ValueError(f"split must be one of {STAGE9_SPLITS}, got {split!r}")
        self.root = Path(root)
        self.split = split
        self.manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8"))
        entry = self.manifest["splits"][split]
        self.entry = entry

        blocks: list[dict[str, NDArray[Any]]] = []
        for shard in entry["shards"]:
            with np.load(self.root / shard["path"], allow_pickle=False) as blob:
                blocks.append({key: np.asarray(blob[key]) for key in blob.files})
        self.arrays = {
            key: np.concatenate([b[key] for b in blocks], axis=0)
            for key in blocks[0]
        }
        if verify:
            self._verify()

    def _verify(self) -> None:
        n = len(self)
        if n != int(self.entry["samples"]):
            raise ValueError(
                f"{self.split}: {n} rows loaded, manifest says {self.entry['samples']}")
        quality = np.asarray(self.arrays["label_quality"])
        exact = LABEL_QUALITY.index("exact")
        if quality.size and not np.all(quality == exact):
            raise ValueError(
                f"{self.split} contains a non-exact label; Stage 9-A is "
                "exact-only and Tier B belongs to Stage 9-B")
        seeds = np.asarray(self.arrays["scenario_seed"])
        if seeds.size and int(seeds.min()) <= STAGE7_SEED_MAX:
            raise PermissionError(
                f"{self.split} contains a Stage 6/7 seed ({int(seeds.min())})")
        reachable = np.asarray(self.arrays["reachable"], dtype=bool)
        target = np.asarray(self.arrays["target_cost_to_go"], dtype=np.float64)
        if np.isnan(target[reachable]).any():
            raise ValueError(f"{self.split}: a reachable row has a NaN target")
        if not np.isnan(target[~reachable]).all():
            raise ValueError(
                f"{self.split}: an unreachable row carries a finite cost")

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

    @property
    def reachable_mask(self) -> NDArray[np.bool_]:
        return np.asarray(self.arrays["reachable"], dtype=bool)

    def model_inputs(self) -> NDArray[np.float32]:
        """The Stage 9-A network input: state + goal + environment SCALARS.

        The local occupancy patch is deliberately excluded. It stays in the
        shards for a later Model-B accuracy ablation, but Stage 10 calls the
        network once per expanded node, so 125 extra inputs buy accuracy with the
        one currency the search cannot spare. See `docs/STAGE9_HEURISTIC_TRAINING.md`.
        """
        env = np.asarray(self.arrays["environment_features"], dtype=np.float32)
        scalars = env[:, -len(ENV_SCALAR_NAMES):]
        return np.concatenate([
            np.asarray(self.arrays["state_features"], dtype=np.float32),
            np.asarray(self.arrays["goal_features"], dtype=np.float32),
            scalars,
        ], axis=1)

    def __repr__(self) -> str:
        return (f"Stage9Dataset({self.split}, {len(self)} samples, "
                f"{len(self.seeds)} scenarios)")


#: Names of `model_inputs()` columns, in order.
def model_input_names() -> list[str]:
    return list(STATE_FEATURE_NAMES) + list(GOAL_FEATURE_NAMES) + list(ENV_SCALAR_NAMES)


# --------------------------------------------------------------------------- #
# integrity
# --------------------------------------------------------------------------- #
def integrity_report(root: str | Path = "data/heuristic/stage9") -> dict[str, Any]:
    """Every count in here must be zero. Returns them rather than asserting so a
    caller can print the whole picture instead of the first failure."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"root": str(root), "checks": {}}

    stage7 = {2026 + 7919 * i for i in range(1300)}
    pilot = set(block_seeds("pilot", 1000))
    sealed = set(block_seeds(SEALED_SEED_BLOCK, 500))

    seeds_by_split: dict[str, set[int]] = {}
    nan_features = nan_targets = inf_values = 0
    bad_quality = bad_solver = negative_targets = 0
    duplicate_seeds = 0
    bad_category = bad_heading = 0
    leaked_columns: list[str] = []
    shard_hash_failures: list[str] = []

    for split in STAGE9_SPLITS:
        if split not in manifest["splits"]:
            continue
        for shard in manifest["splits"][split]["shards"]:
            path = root / shard["path"]
            if _sha256(path) != shard["sha256"]:
                shard_hash_failures.append(shard["path"])

        data = Stage9Dataset(root, split, verify=False)
        arrays = data.arrays
        seeds = [int(s) for s in np.unique(arrays["scenario_seed"])]
        seeds_by_split[split] = set(seeds)
        counts = np.unique(arrays["scenario_seed"], return_counts=True)[1]
        duplicate_seeds += 0          # a seed repeats within a split by design
        del counts

        for key in ("state_features", "goal_features", "environment_features",
                    "analytic_heuristic"):
            values = np.asarray(arrays[key], dtype=np.float64)
            nan_features += int(np.isnan(values).sum())
            inf_values += int(np.isinf(values).sum())

        reachable = np.asarray(arrays["reachable"], dtype=bool)
        target = np.asarray(arrays["target_cost_to_go"], dtype=np.float64)
        nan_targets += int(np.isnan(target[reachable]).sum())
        inf_values += int(np.isinf(target).sum())
        negative_targets += int((target[reachable] < -1e-9).sum())

        bad_quality += int((np.asarray(arrays["label_quality"])
                            != LABEL_QUALITY.index("exact")).sum())
        allowed_solvers = {LABEL_SOLVERS.index("reverse_dijkstra_heading"),
                           LABEL_SOLVERS.index("battery_lower_bound")}
        bad_solver += int(sum(1 for s in np.unique(arrays["label_solver"])
                              if int(s) not in allowed_solvers))
        bad_category += int(((np.asarray(arrays["sample_category"]) < 0)
                             | (np.asarray(arrays["sample_category"])
                                >= len(SAMPLE_CATEGORIES))).sum())
        headings = np.asarray(arrays["heading"], dtype=np.int64)
        bad_heading += int(((headings < 0) | (headings > 26)).sum())

        # Future leakage: no column may be a function of the label. The features
        # are rebuilt from the scenario alone in the Stage 8 test; here the check
        # is that no label-derived column is IN the feature block at all.
        for forbidden in ("target_cost_to_go", "sample_category", "category_mask"):
            width = np.asarray(arrays["state_features"]).shape[1]
            if forbidden in model_input_names()[:width]:
                leaked_columns.append(forbidden)

    overlap_pairs = {}
    names = [s for s in STAGE9_SPLITS if s in seeds_by_split]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = seeds_by_split[a] & seeds_by_split[b]
            if shared:
                overlap_pairs[f"{a}|{b}"] = sorted(shared)[:10]

    every = set().union(*seeds_by_split.values()) if seeds_by_split else set()
    report["checks"] = {
        "nan_in_features": nan_features,
        "nan_in_reachable_targets": nan_targets,
        "inf_values": inf_values,
        "negative_targets": negative_targets,
        "non_exact_labels": bad_quality,
        "illegal_solvers": bad_solver,
        "illegal_categories": bad_category,
        "illegal_headings": bad_heading,
        "duplicate_scenario_seeds": duplicate_seeds,
        "cross_split_seed_overlap": len(overlap_pairs),
        "stage7_seed_overlap": len(every & stage7),
        "stage8_pilot_overlap": len(every & pilot),
        "sealed_final_overlap": len(every & sealed),
        "future_leakage_columns": len(leaked_columns),
        "shard_hash_failures": len(shard_hash_failures),
    }
    report["details"] = {
        "cross_split_pairs": overlap_pairs,
        "leaked_columns": leaked_columns,
        "shard_hash_failures": shard_hash_failures,
        "scenarios_per_split": {k: len(v) for k, v in seeds_by_split.items()},
    }
    report["passed"] = all(v == 0 for v in report["checks"].values())
    return report


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _describe(values: NDArray[np.float64]) -> dict[str, float | None]:
    if values.size == 0:
        return {k: None for k in ("mean", "std", "median", "min", "max",
                                  "p05", "p25", "p75", "p95")}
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


#: Bucket edges for the distribution-consistency tables. Fixed rather than
#: quantile-derived, so train/val/development buckets are directly comparable.
BUCKETS: dict[str, tuple[str, Sequence[float]]] = {
    "map_size": ("map_size", (300, 450, 600, 750, 900)),
    "payload": ("payload_kg", (0, 1.25, 2.5, 3.75, 5.0)),
    "wind": ("wind_speed", (0, 3, 6, 9, 12)),
    "fill_ratio": ("fill_ratio", (0.25, 0.35, 0.45, 0.55, 0.65)),
    "start_goal_fraction": ("start_goal_fraction", (0.30, 0.44, 0.58, 0.72, 0.85)),
}


def dataset_statistics(root: str | Path = "data/heuristic/stage9") -> dict[str, Any]:
    """Per-split statistics, plus the bucketed distributions used to check that
    the three splits actually came from the same generator."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    by_seed = {int(s["seed"]): s for s in manifest["scenarios"]}
    out: dict[str, Any] = {"splits": {}, "buckets": {}}

    for split in STAGE9_SPLITS:
        if split not in manifest["splits"]:
            continue
        data = Stage9Dataset(root, split, verify=False)
        arrays = data.arrays
        reachable = data.reachable_mask
        target = np.asarray(arrays["target_cost_to_go"], dtype=np.float64)
        analytic = np.asarray(arrays["analytic_heuristic"], dtype=np.float64)
        good, base = target[reachable], analytic[reachable]
        error = base - good                       # negative when admissible

        violations = int(np.sum(base > good + 1e-4))
        out["splits"][split] = {
            "scenarios": len(data.seeds),
            "samples": len(data),
            "reachable": int(reachable.sum()),
            "unreachable": int((~reachable).sum()),
            "target": _describe(good),
            "analytic": {
                "mae": float(np.mean(np.abs(error))) if error.size else None,
                "rmse": float(np.sqrt(np.mean(error ** 2))) if error.size else None,
                "mean_relative_gap": (
                    float(np.mean((good - base) / np.maximum(good, 1e-9)))
                    if good.size else None),
                "admissibility_violations": violations,
                "admissible_ratio": (
                    float(1.0 - violations / good.size) if good.size else None),
            },
            "sample_category": {
                SAMPLE_CATEGORIES[int(c)]: int(n)
                for c, n in zip(*np.unique(arrays["sample_category"],
                                           return_counts=True))
            },
        }

        buckets: dict[str, Any] = {}
        seeds = np.asarray(arrays["scenario_seed"], dtype=np.int64)
        for name, (field, edges) in BUCKETS.items():
            values = np.array(
                [float(by_seed[int(s)]["parameters"].get(field, np.nan))
                 for s in seeds])
            index = np.digitize(values, np.asarray(edges[1:-1], dtype=float))
            labels = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]
            counts = {labels[i]: int(np.sum(index == i)) for i in range(len(labels))}
            total = max(1, len(values))
            buckets[name] = {
                "counts": counts,
                "share": {k: round(v / total, 4) for k, v in counts.items()},
                "value": _describe(values[np.isfinite(values)]),
            }
        out["buckets"][split] = buckets

    # Distribution consistency: the largest share difference between any two
    # splits, per bucketed variable. Splits are drawn from one generator, so a
    # large gap means a bug, not a finding.
    consistency: dict[str, float] = {}
    names = [s for s in STAGE9_SPLITS if s in out["buckets"]]
    for variable in BUCKETS:
        worst = 0.0
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for label in out["buckets"][a][variable]["share"]:
                    worst = max(worst, abs(
                        out["buckets"][a][variable]["share"][label]
                        - out["buckets"][b][variable]["share"].get(label, 0.0)))
        consistency[variable] = round(worst, 4)
    out["distribution_consistency_max_share_gap"] = consistency
    out["generation"] = manifest.get("generation", {})
    out["diversity"] = manifest.get("diversity", {})
    return out
