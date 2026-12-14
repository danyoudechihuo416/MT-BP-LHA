"""
transformer/train_heuristic.py
------------------------------
Stage 9-A: train `h_theta` on exact cost-to-go.

Stage      : 9-A
Status     : IMPLEMENTED.

The loss was frozen at Stage 8.5 and is implemented here verbatim:

    L = SmoothL1(h_pred, h_target) + lambda_over * ReLU(h_pred - h_target)^2

The second term is one-sided on purpose. Over-estimating is the failure mode
that costs a search its optimality guarantee; under-estimating only costs
expansions. `lambda_over` is NOT fixed here -- it is swept on validation, because
picking it by argument rather than measurement is how a "principled" weight ends
up being whatever the author guessed.

**No admissibility is claimed.** A one-sided penalty biases the model towards
under-estimation; it does not bound it. Whether the search stays optimal is a
Stage 10 question answered with search metrics, not a Stage 9 assertion.

Split discipline
----------------
`train` fits the weights AND the feature normaliser. `val` selects everything --
lambda_over, the epoch, the run. `development` is touched exactly once, after
all of that is frozen, and never informs a choice. `heuristic_final` does not
exist yet and this module refuses to name it.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .heuristic_network import (
    FeatureNormalizer,
    HeuristicNetworkConfig,
    count_parameters,
)
from .feature_schema import (FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, SCHEMA_REGISTRY,
                             payload_capacity_from_config, project_v1_to_v2)
from .stage9_dataset import STAGE9_SPLITS, Stage9Dataset, model_input_names

__all__ = [
    "HeuristicTrainConfig",
    "TRAINING_SPLITS",
    "assert_split_allowed",
    "heuristic_loss",
    "regression_metrics",
    "CHECKPOINT_RULE",
    "select_checkpoint",
    "train",
    "evaluate_split",
    "benchmark_inference",
]

#: Splits a training run may read. `development` is deliberately absent: it is
#: read once, by an explicit one-shot call, after everything is frozen.
TRAINING_SPLITS = frozenset({"train", "val"})


def assert_split_allowed(split: str) -> None:
    """Same mechanism as Stage 7's, for the same reason.

    In Stage 7.4-A twelve runs scored a held-out split because "do not read it"
    was a convention. It is a mechanism here.
    """
    if split not in TRAINING_SPLITS:
        raise PermissionError(
            f"a Stage 9-A training run may not read the {split!r} split. "
            "`development` is a single post-freeze confirmation and "
            "`heuristic_final` is sealed."
        )


# --------------------------------------------------------------------------- #
# the frozen checkpoint rule
# --------------------------------------------------------------------------- #
#: Written down BEFORE `development` is looked at, which is the only thing that
#: makes it a rule rather than a rationalisation.
CHECKPOINT_RULE = {
    "primary": "val_mae",
    "direction": "minimise",
    "guardrail": "val_overestimate_rate",
    "guardrail_tolerance_mae": 0.02,
    "statement": (
        "Select the epoch with the lowest validation MAE. Among epochs whose MAE "
        "is within 0.02 Wh-equivalent of the best, prefer the lowest validation "
        "overestimate rate. MAE is the primary metric because a composite score "
        "invented after seeing the numbers is not a rule; the guardrail exists "
        "because two models with the same MAE are not equally useful to a search "
        "-- the one that over-estimates less loses less of the optimality it "
        "cannot prove it has."
    ),
}


def select_checkpoint(history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply `CHECKPOINT_RULE` to a run history. Validation metrics only."""
    rows = [row for row in history if row.get("val_mae") is not None]
    if not rows:
        raise ValueError("no epoch reported a validation MAE")
    best_mae = min(float(row["val_mae"]) for row in rows)
    tolerance = float(CHECKPOINT_RULE["guardrail_tolerance_mae"])
    contenders = [row for row in rows
                  if float(row["val_mae"]) <= best_mae + tolerance]
    chosen = min(contenders, key=lambda row: (float(row["val_overestimate_rate"]),
                                              float(row["val_mae"])))
    return dict(chosen)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HeuristicTrainConfig:
    """`training.heuristic` in YAML."""

    epochs: int = 40
    batch_size: int = 256
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    warmup_steps: int = 500
    lambda_over: float = 0.5
    lambda_over_sweep: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)
    smooth_l1_beta: float = 1.0
    early_stopping_patience: int = 8
    seed: int = 17

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "HeuristicTrainConfig":
        block = dict((cfg.get("training", {}) or {}).get("heuristic", {}) or {})
        defaults = cls()
        sweep = block.get("lambda_over_sweep", defaults.lambda_over_sweep)
        return cls(
            epochs=int(block.get("epochs", defaults.epochs)),
            batch_size=int(block.get("batch_size", defaults.batch_size)),
            lr=float(block.get("lr", defaults.lr)),
            weight_decay=float(block.get("weight_decay", defaults.weight_decay)),
            grad_clip=float(block.get("grad_clip", defaults.grad_clip)),
            scheduler=str(block.get("scheduler", defaults.scheduler)),
            warmup_steps=int(block.get("warmup_steps", defaults.warmup_steps)),
            lambda_over=float(block.get("lambda_over", defaults.lambda_over)),
            lambda_over_sweep=tuple(float(v) for v in sweep),
            smooth_l1_beta=float(block.get("smooth_l1_beta",
                                           defaults.smooth_l1_beta)),
            early_stopping_patience=int(block.get("early_stopping_patience",
                                                  defaults.early_stopping_patience)),
            seed=int(block.get("seed", defaults.seed)),
        )


# --------------------------------------------------------------------------- #
# loss and metrics
# --------------------------------------------------------------------------- #
def heuristic_loss(
    prediction: Any,
    target: Any,
    lambda_over: float,
    beta: float = 1.0,
) -> Any:
    """The frozen Stage 9 loss.

    `lambda_over = 0` must reduce EXACTLY to SmoothL1 -- not approximately, not
    "close enough". A regularised objective whose zero-weight case differs from
    the plain one is a different objective wearing a familiar name, and the
    sweep's own baseline would then be meaningless.
    """
    import torch
    import torch.nn.functional as F

    base = F.smooth_l1_loss(prediction, target, beta=beta)
    if lambda_over == 0.0:
        return base
    excess = torch.relu(prediction - target)
    return base + lambda_over * torch.mean(excess ** 2)


def regression_metrics(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    """The five metrics Stage 8.5 froze, plus bias and the under-estimate rate.

    `mean_positive_overestimate` and `p95_positive_overestimate` are conditioned
    on the over-estimating rows only. Averaging the signed error over everything
    hides the failure: a model that over-estimates badly on 5 % of states and
    under-estimates mildly elsewhere can show a near-zero mean bias.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    true = np.asarray(target, dtype=np.float64)
    error = pred - true
    over = error[error > 0.0]
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(np.mean(error)),
        "overestimate_rate": float(np.mean(error > 0.0)),
        "underestimate_rate": float(np.mean(error < 0.0)),
        "mean_positive_overestimate": float(np.mean(over)) if over.size else 0.0,
        "p95_positive_overestimate": (
            float(np.percentile(over, 95)) if over.size else 0.0),
        "max_positive_overestimate": float(np.max(over)) if over.size else 0.0,
        "samples": int(pred.size),
    }


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def _split_arrays(
    root: Path, split: str, schema_version: str = "v1",
    payload_capacity: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """`(inputs, targets)` for the REACHABLE rows of a split, in `schema_version`.

    Unreachable rows carry a NaN target by design -- they have no cost-to-go, and
    Stage 8 refused to invent one. They are dropped here rather than imputed.

    v2 is a PROJECTION of the same 200 000 exact rows: kept columns are copied
    from where they already were, and `payload_ratio` is recomputed from the
    `payload` column each shard already stores. No target is touched.
    """
    data = Stage9Dataset(root, split)
    mask = data.reachable_mask
    inputs = data.model_inputs()[mask]
    if schema_version == FEATURE_SCHEMA_V2.version:
        inputs = project_v1_to_v2(
            inputs, np.asarray(data.arrays["payload"], dtype=np.float32)[mask],
            payload_capacity)
    elif schema_version != FEATURE_SCHEMA_V1.version:
        raise ValueError(f"unknown feature schema {schema_version!r}")
    targets = np.asarray(data.arrays["target_cost_to_go"], dtype=np.float32)[mask]
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError(f"{split}: non-finite values survived the reachable mask")
    return inputs, targets


def _analytic_baseline(root: Path, split: str) -> dict[str, float]:
    data = Stage9Dataset(root, split)
    mask = data.reachable_mask
    analytic = np.asarray(data.arrays["analytic_heuristic"], dtype=np.float64)[mask]
    target = np.asarray(data.arrays["target_cost_to_go"], dtype=np.float64)[mask]
    return regression_metrics(analytic, target)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train(
    cfg: Mapping[str, Any],
    root: str | Path = "data/heuristic/stage9",
    run_name: str = "stage9a",
    lambda_over: float | None = None,
    out_dir: str | Path = "experiments",
    device: str | None = None,
    progress: bool = True,
    schema_version: str = "v1",
) -> dict[str, Any]:
    """One training run. Reads `train` and `val`; nothing else."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from planner.experiment_gate import assert_experiment_state_key
    from utils.device import resolve_device, seed_everything

    assert_experiment_state_key(cfg, "Stage 9-A training")
    for split in ("train", "val"):
        assert_split_allowed(split)

    root = Path(root)
    train_config = HeuristicTrainConfig.from_config(cfg)
    weight = train_config.lambda_over if lambda_over is None else float(lambda_over)
    seed_everything(train_config.seed)

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["label_quality_policy"]["allowed"] != ["exact"]:
        raise ValueError("Stage 9-A trains on exact labels only")

    schema = SCHEMA_REGISTRY[schema_version]
    capacity = payload_capacity_from_config(cfg)
    x_train, y_train = _split_arrays(root, "train", schema_version, capacity)
    x_val, y_val = _split_arrays(root, "val", schema_version, capacity)

    # Fitted on TRAIN ONLY. Passing anything else here would leak the validation
    # distribution into the model's input scaling.
    normalizer = FeatureNormalizer.fit(x_train)
    x_train_n = normalizer.transform(x_train)
    x_val_n = normalizer.transform(x_val)

    network_config = HeuristicNetworkConfig.from_config(
        cfg, input_dim=x_train.shape[1])
    from .heuristic_network import CompactHeuristicNetwork

    # `resolve_device` takes the whole config (or a HardwareConfig), not a
    # device string -- an explicit `device` argument short-circuits it.
    resolved = str(device) if device else resolve_device(cfg)
    model = CompactHeuristicNetwork(network_config).to(resolved)
    parameters = count_parameters(model)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train_n), torch.from_numpy(y_train)),
        batch_size=train_config.batch_size, shuffle=True, drop_last=False)
    val_x = torch.from_numpy(x_val_n).to(resolved)
    val_y = torch.from_numpy(y_val).to(resolved)

    optimiser = torch.optim.AdamW(model.parameters(), lr=train_config.lr,
                                  weight_decay=train_config.weight_decay)
    total_steps = max(1, train_config.epochs * len(loader))
    warmup = min(train_config.warmup_steps, max(1, total_steps // 10))

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress_ratio = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress_ratio)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_at)

    history: list[dict[str, Any]] = []
    # Every epoch's weights, not just the running best. `select_checkpoint()`
    # applies the frozen rule to the WHOLE history -- MAE first, then the
    # overestimate guardrail among near-ties -- and its answer is often not the
    # minimum-MAE epoch. Keeping only the running best silently saved one set of
    # weights while the log claimed another, which is how a documented selection
    # rule becomes decoration. At 71 k parameters a full history costs ~11 MB.
    states: dict[int, dict[str, Any]] = {}
    best_mae = float("inf")
    patience = 0
    step = 0
    started = time.perf_counter()

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        epoch_loss, batches = 0.0, 0
        for features, targets in loader:
            features = features.to(resolved, non_blocking=True)
            targets = targets.to(resolved, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            loss = heuristic_loss(model(features), targets, weight,
                                  train_config.smooth_l1_beta)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), train_config.grad_clip)
            optimiser.step()
            scheduler.step()
            epoch_loss += float(loss.detach())
            batches += 1
            step += 1

        model.eval()
        with torch.no_grad():
            predictions = model(val_x)
            val_loss = float(heuristic_loss(predictions, val_y, weight,
                                            train_config.smooth_l1_beta))
        metrics = regression_metrics(predictions.cpu().numpy(), y_val)
        row = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(1, batches),
            "val_loss": val_loss,
            "lr": float(scheduler.get_last_lr()[0]),
            "grad_norm": float(grad_norm),
            "seconds": round(time.perf_counter() - started, 2),
            **{f"val_{k}": v for k, v in metrics.items()},
        }
        history.append(row)
        if progress:
            print(f"  epoch {epoch:>3}  train {row['train_loss']:.4f}  "
                  f"val MAE {row['val_mae']:.4f}  RMSE {row['val_rmse']:.4f}  "
                  f"over {row['val_overestimate_rate']:.3f}", flush=True)

        states[epoch] = {k: v.detach().cpu().clone()
                         for k, v in model.state_dict().items()}
        # Early stopping still watches the running best MAE; that is a stopping
        # criterion, not the selection rule.
        if row["val_mae"] < best_mae - 1e-6:
            best_mae = row["val_mae"]
            patience = 0
        else:
            patience += 1
            if patience >= train_config.early_stopping_patience:
                if progress:
                    print(f"  early stop at epoch {epoch}", flush=True)
                break

    chosen = select_checkpoint(history)
    model.load_state_dict(states[int(chosen["epoch"])])

    out_dir = Path(out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoints" / f"{run_name}_heuristic_best.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "network_config": vars(network_config),
        "normalizer": normalizer.as_dict(),
        # Bound to its schema, by version AND by name list. A v1 checkpoint can
        # never be silently loaded under v2: the provider checks both.
        "feature_schema_version": schema.version,
        "input_names": list(schema.names),
        "payload_capacity": capacity,
        "lambda_over": weight,
        "train_config": vars(train_config),
        "checkpoint_rule": CHECKPOINT_RULE,
        "selected_epoch": chosen["epoch"],
        "dataset_manifest_commit": manifest.get("git_commit"),
        "schema_version": manifest.get("schema_version"),
    }, checkpoint_path)

    summary = {
        "run_name": run_name,
        "lambda_over": weight,
        "device": resolved,
        "parameters": parameters,
        "input_dim": int(x_train.shape[1]),
        "feature_schema_version": schema.version,
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "epochs_run": len(history),
        "selected_epoch": chosen["epoch"],
        "selected": {k: v for k, v in chosen.items() if k.startswith("val_")},
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "seconds": round(time.perf_counter() - started, 2),
        "history": history,
        "analytic_baseline_val": _analytic_baseline(root, "val"),
        "checkpoint_rule": CHECKPOINT_RULE,
    }
    (out_dir / "logs" / f"{run_name}_training_log.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def evaluate_split(
    checkpoint: str | Path,
    root: str | Path = "data/heuristic/stage9",
    split: str = "val",
    device: str | None = None,
) -> dict[str, Any]:
    """Score a checkpoint on a split. Refuses the sealed one by name."""
    import torch

    from utils.device import resolve_device

    if split not in STAGE9_SPLITS:
        raise PermissionError(
            f"{split!r} is not a Stage 9-A split. The sealed heuristic_final "
            "split has not been generated and must not be.")

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    from .heuristic_network import CompactHeuristicNetwork

    config = HeuristicNetworkConfig(**blob["network_config"])
    model = CompactHeuristicNetwork(config)
    # strict=True: a checkpoint that does not exactly match the architecture is
    # a different model, and silently tolerating the difference is how a run
    # reports numbers for weights it did not load.
    model.load_state_dict(blob["state_dict"], strict=True)
    resolved = str(device) if device else resolve_device(
        {"hardware": {"device": "auto"}})
    model.to(resolved).eval()

    normalizer = FeatureNormalizer.from_dict(blob["normalizer"])
    inputs, targets = _split_arrays(
        Path(root), split, blob.get("feature_schema_version", "v1"),
        float(blob.get("payload_capacity", 5.0)))
    with torch.no_grad():
        predictions = model(
            torch.from_numpy(normalizer.transform(inputs)).to(resolved)
        ).cpu().numpy()

    return {
        "split": split,
        "checkpoint": str(checkpoint),
        "lambda_over": blob.get("lambda_over"),
        "learned": regression_metrics(predictions, targets),
        "analytic": _analytic_baseline(Path(root), split),
    }


# --------------------------------------------------------------------------- #
# inference benchmark
# --------------------------------------------------------------------------- #
def benchmark_inference(
    checkpoint: str | Path,
    batch_sizes: Sequence[int] = (1, 16, 64, 256),
    repeats: int = 200,
    devices: Sequence[str] = ("cpu", "cuda"),
) -> dict[str, Any]:
    """Latency and throughput per device and batch size.

    `batch=1` is the number that matters and the one a GPU throughput figure
    hides: plain A* evaluates the heuristic one node at a time, so if a single
    forward pass costs more than the expansion it saves, the learned heuristic
    makes the search slower no matter how good the large-batch number looks.
    """
    import torch

    from .heuristic_network import CompactHeuristicNetwork

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = HeuristicNetworkConfig(**blob["network_config"])
    results: dict[str, Any] = {"parameters": None, "batches": {}}

    for device in devices:
        if device == "cuda" and not torch.cuda.is_available():
            continue
        model = CompactHeuristicNetwork(config)
        model.load_state_dict(blob["state_dict"], strict=True)
        model.to(device).eval()
        results["parameters"] = count_parameters(model)
        rows: dict[str, Any] = {}
        for batch in batch_sizes:
            features = torch.randn(batch, config.input_dim, device=device)
            with torch.no_grad():
                for _ in range(20):                       # warm-up
                    model(features)
                if device == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                for _ in range(repeats):
                    model(features)
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
            per_batch = elapsed / repeats
            rows[str(batch)] = {
                "batch_latency_ms": round(per_batch * 1000.0, 6),
                "latency_per_sample_us": round(per_batch / batch * 1e6, 4),
                "samples_per_s": round(batch * repeats / elapsed, 1),
            }
        results["batches"][device] = rows
    return results
