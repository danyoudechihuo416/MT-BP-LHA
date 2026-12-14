"""
evaluation/stage15_training.py
------------------------------
Stage 15: the nine formal CUDA runs -- M2, M2b and M3 at seeds 17, 43 and 79.

Everything the three families share is shared by CONSTRUCTION rather than by
convention: one dataset, one label array, one optimiser policy, one schedule,
one early-stopping rule, one validation split. The families differ in exactly
two switches, both declared in `FAMILIES`:

* which stored token representation they read -- `uav_tokens` (absolute `z`, M2)
  or `uav_tokens_agl` (the frozen AGL repair, M2b and M3);
* whether a geometry bias is added to the assignment logits (M3 only).

M2b and M3 read the SAME base tokens, so `M3 - M2b` isolates pairwise geometry
and nothing else. A smoke test asserts their base-token tensors are bit-identical
before injection, because that identity is the whole causal claim.

`val_total_cost` comes from `evaluation.stage73_diagnostics.score_plan` through a
real-city bank -- the existing scoring path, unchanged.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "stage15"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_training"
CHECKPOINT_DIR = PROJECT_ROOT / "experiments" / "checkpoints"

TRAIN_CITIES = ("shenzhen", "chongqing", "shanghai")
VALIDATION_CITY = "guangzhou"
SEEDS = (17, 43, 79)
FAMILIES = {
    "M2": {"id": "REAL_TRAINED_ORIGINAL_REPRESENTATION",
           "tokens": "absolute", "geometry": False},
    "M2b": {"id": "REAL_TRAINED_CITY_INVARIANT_REPRESENTATION",
            "tokens": "agl", "geometry": False},
    "M3": {"id": "GEOMETRY_AWARE_TRANSFORMER",
           "tokens": "agl", "geometry": True},
}

#: The Stage 7 checkpoint every family initialises its shared weights from.
INIT_CHECKPOINT = "stage74a_lambda025_seed17_allocator_best.pt"

DATASET_COMMIT = "610b4e7"
FEATURE_SCHEMA_SHA = "1d639a81c11093a1"
NORMALISATION_SHA = ("001abf61464456a3797436e1ea3001129080402e2d27fa2bb5a"
                     "a1eb1747beb99")
TEACHER_PROTOCOL_SHA = "ef6b4f98952ff605"

#: ---- FROZEN HYPERPARAMETERS -- committed before the first training result -- #
#: Inherited wholesale from the Stage 7 allocator config rather than re-chosen,
#: so the three families sit on the policy the architecture was tuned under and
#: none of them is advantaged by a search the others did not get.
HYPERPARAMETERS: dict[str, Any] = {
    "frozen_before_results": True,
    "inherited_from": "configs/default.yaml training.allocator (Stage 7)",
    "optimizer": "adamw",
    "lr": 3e-4,
    "weight_decay": 0.01,
    "batch_size": 64,
    "max_epochs": 60,
    "grad_clip": 1.0,
    "scheduler": "cosine with linear warmup",
    "warmup_steps": 80,
    "label_smoothing": 0.05,
    "loss": "pointer_cross_entropy + lambda_order * plackett_luce",
    "lambda_order": 0.25,
    "early_stopping_patience": 10,
    "validation_cadence": "every epoch",
    "checkpoint_metric": "val_total_cost (lower is better)",
    "checkpoint_tie_break": "the earlier epoch",
    "deterministic": {
        "torch_manual_seed": "the run seed",
        "numpy_seed": "the run seed",
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "note": ("determinism is requested, not asserted: cuDNN kernel choice "
                 "and float32 reduction order can still differ between "
                 "machines, and claiming bitwise reproducibility across "
                 "hardware would be an overclaim"),
    },
    "geometry_encoder_parameter_group": {
        "applies_to": "M3 only",
        "policy": "THE SAME optimiser, lr, weight decay and schedule",
        "why": ("the geometry MLP is newly initialised while the trunk is "
                "warm-started, which is an initialisation difference, not a "
                "reason to give it a different optimisation policy"),
    },
    "not_tuned_per_model": True,
}

#: The geometry encoder. Deliberately small and declared here rather than in a
#: config sweep: the question is whether pairwise geometry helps at all, not
#: which width helps most, and a per-model capacity search would confound the
#: comparison the stage exists to make.
GEOMETRY_HIDDEN = 64

__all__ = ["FAMILIES", "SEEDS", "HYPERPARAMETERS", "RUN_MANIFEST",
           "manifest_sha256", "Stage15Dataset", "build_model", "train_one"]

RUN_MANIFEST: dict[str, Any] = {
    "stage": "15 formal CUDA training",
    "dataset_commit": DATASET_COMMIT,
    "feature_schema_sha": FEATURE_SCHEMA_SHA,
    "normalisation_sha": NORMALISATION_SHA,
    "teacher_protocol_sha": TEACHER_PROTOCOL_SHA,
    "init_checkpoint": INIT_CHECKPOINT,
    "families": FAMILIES,
    "seeds": list(SEEDS),
    "runs": len(FAMILIES) * len(SEEDS),
    "train": {c: 600 for c in TRAIN_CITIES},
    "validation": {VALIDATION_CITY: 200},
    "sealed": ["beijing", "chengdu"],
    "hyperparameters": HYPERPARAMETERS,
    "geometry_hidden": GEOMETRY_HIDDEN,
    "no_seed_may_be_dropped": True,
    "verdict_reserved": ("GEOMETRY_AWARE_SUPPORTED may NOT be declared from "
                         "training or from Guangzhou"),
}


def manifest_sha256() -> str:
    blob = json.dumps(RUN_MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
class Stage15Dataset:
    """The one authoritative corpus, read per family by representation.

    `tokens="absolute"` serves `uav_tokens` / `task_tokens`; `tokens="agl"`
    serves the repaired pair. Labels, `phi`, `env` and ordinals are the same
    arrays either way -- there is one copy and every family reads it.
    """

    def __init__(self, split: str, tokens: str) -> None:
        if tokens not in ("absolute", "agl"):
            raise ValueError(f"unknown token representation {tokens!r}")
        cities = TRAIN_CITIES if split == "train" else (VALIDATION_CITY,)
        suffix = "" if tokens == "absolute" else "_agl"
        parts: dict[str, list] = {}
        self.city_of: list[str] = []
        for city in cities:
            with np.load(DATA_DIR / split / f"{city}.npz") as shard:
                for key in ("env", "phi", "assignment", "task_order", "ordinal"):
                    parts.setdefault(key, []).append(shard[key])
                parts.setdefault("uav_tokens", []).append(
                    shard[f"uav_tokens{suffix}"])
                parts.setdefault("task_tokens", []).append(
                    shard[f"task_tokens{suffix}"])
                self.city_of.extend([city] * shard["assignment"].shape[0])
        self.arrays = {k: np.concatenate(v) for k, v in parts.items()}
        self.split, self.tokens = split, tokens
        self.n = self.arrays["assignment"].shape[0]

    def __len__(self) -> int:
        return self.n

    def batch(self, index: np.ndarray) -> dict[str, Any]:
        import torch

        a = self.arrays
        n_uav = a["assignment"].shape[1]
        n_task = a["assignment"].shape[2]
        out = {
            "uav_tokens": torch.from_numpy(a["uav_tokens"][index]).float(),
            "task_tokens": torch.from_numpy(a["task_tokens"][index]).float(),
            "env": torch.from_numpy(a["env"][index]).float(),
            "phi": torch.from_numpy(a["phi"][index]).float(),
            "assignment": torch.from_numpy(
                a["assignment"][index].astype(np.int64)),
            "task_order": torch.from_numpy(
                a["task_order"][index].astype(np.int64)),
            "uav_mask": torch.ones(len(index), n_uav, dtype=torch.bool),
            "task_mask": torch.ones(len(index), n_task, dtype=torch.bool),
            "ordinal": torch.from_numpy(a["ordinal"][index].astype(np.int64)),
        }
        return out


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
def build_model(family: str, config: Any, device: str) -> Any:
    """A `TransformerAllocator`, with a geometry bias bolted on for M3 only."""
    import torch
    from torch import nn

    from task_planning.transformer_allocator import TransformerAllocator

    spec = FAMILIES[family]
    model = TransformerAllocator(config)

    if not spec["geometry"]:
        model.geometry_bias = None
        return model.to(device)

    from task_planning.geometry_features import FEATURE_DIM_V3

    class _GeometryBias(nn.Module):
        """`phi -> scalar`, added to the assignment logits.

        The final layer is zero-initialised so the bias starts at exactly 0 and
        M3 begins from M2b's function. That is not a trick to help it: it makes
        the zeroing test below meaningful and means any divergence is learned
        rather than an artefact of a random init perturbing a warm-started
        trunk.
        """

        def __init__(self, dim: int, hidden: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)

        def forward(self, phi: "torch.Tensor") -> "torch.Tensor":
            return self.net(phi).squeeze(-1)          # (B, tasks, uavs)

    model.geometry_bias = _GeometryBias(FEATURE_DIM_V3, GEOMETRY_HIDDEN)

    base_forward = model.forward

    def forward(batch):
        out = base_forward(batch)
        phi = batch.get("phi")
        if phi is None or model.geometry_bias is None:
            return out
        bias = model.geometry_bias(phi)
        # `-inf` on padded UAVs must stay `-inf`; adding a finite bias to it is
        # still `-inf`, but masking again keeps that explicit.
        logits = out.pointer_logits + bias
        logits = logits.masked_fill(~batch["uav_mask"].bool()[:, None, :],
                                    float("-inf"))
        return out._replace(pointer_logits=logits)

    model.forward = forward
    return model.to(device)


def load_stage7_weights(model: Any, checkpoint: Path) -> dict[str, Any]:
    """Warm-start the SHARED trunk; leave the geometry encoder newly random.

    Explicit rather than `load_allocator_state`, because the one legitimate
    mismatch here is a NEW module: M3's geometry head has no counterpart in a
    Stage 7 checkpoint. Everything else must match exactly, so the check below
    allows missing keys ONLY under `geometry_bias.` and allows no unexpected
    key at all -- a silently half-loaded trunk would make every family's
    warm start different.
    """
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved.get("model_state_dict") or saved.get("model") or saved
    report = model.load_state_dict(state, strict=False)
    missing = [k for k in report.missing_keys
               if not k.startswith("geometry_bias")]
    if missing or report.unexpected_keys:
        raise RuntimeError(
            "the Stage 7 checkpoint does not match the shared trunk: "
            f"missing={missing} unexpected={list(report.unexpected_keys)}")
    return {
        "checkpoint": checkpoint.name,
        "sha256": sha256_file(checkpoint),
        "stage7_epoch": saved.get("epoch"),
        "stage7_metric": saved.get("metric_value"),
        "newly_initialised": sorted(report.missing_keys),
    }


# --------------------------------------------------------------------------- #
# validation -- the existing scoring path, on a real-city bank
# --------------------------------------------------------------------------- #
def validate(model: Any, dataset: "Stage15Dataset", bank: Any, device: str,
             decode: Any, batch_size: int) -> dict[str, Any]:
    """`val_total_cost` and the loss diagnostics over Guangzhou.

    The cost comes from `stage73_diagnostics.score_plan`, called UNCHANGED: it
    validates the plan, builds the queues from `task_order`, and asks
    `ExpertSolver.evaluate` for J. Nothing about the objective is recomputed
    here.
    """
    import torch

    from evaluation.stage73_diagnostics import score_plan
    from task_planning.train_allocator import (order_pair_accuracy,
                                               pointer_cross_entropy,
                                               pointer_targets)

    model.eval()
    costs: list[float] = []
    total_loss = total_tokens = correct = 0
    order_agree = order_pairs = 0
    n_uav = dataset.arrays["assignment"].shape[1]
    n_task = dataset.arrays["assignment"].shape[2]

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            index = np.arange(start, min(start + batch_size, len(dataset)))
            batch = {k: (v.to(device) if hasattr(v, "to") else v)
                     for k, v in dataset.batch(index).items()}
            logits, scores = model(batch)
            target = pointer_targets(batch["assignment"], batch["task_mask"])
            loss = pointer_cross_entropy(logits, target, batch["uav_mask"], 0.0)
            valid = int((target != -100).sum())
            total_loss += float(loss.detach()) * valid
            total_tokens += valid
            correct += int(((logits.argmax(dim=-1) == target)
                            & (target != -100)).sum())
            agree, pairs = order_pair_accuracy(
                scores, batch["assignment"], batch["task_order"],
                batch["uav_mask"])
            order_agree += agree
            order_pairs += pairs

            assignment, pred_order = model.allocate(batch, decode)
            ordinals = batch["ordinal"].cpu().numpy()
            for b in range(len(index)):
                cost, _terms = score_plan(bank, int(ordinals[b]), assignment[b],
                                          pred_order[b], n_uav, n_task)
                costs.append(cost)

    return {
        "val_loss": total_loss / max(1, total_tokens),
        "val_accuracy": correct / max(1, total_tokens),
        "val_order_pair_accuracy": order_agree / max(1, order_pairs),
        "val_total_cost": float(np.mean(costs)) if costs else float("nan"),
        "scored": len(costs),
    }


# --------------------------------------------------------------------------- #
# one registered run
# --------------------------------------------------------------------------- #
def train_one(family: str, seed: int) -> dict[str, Any]:
    """One registered run. No seed is dropped, whatever the result looks like."""
    import torch
    import yaml

    from evaluation.stage15_val_scoring import RealCityScenarioBank
    from task_planning.train_allocator import (plackett_luce_order_loss,
                                               pointer_cross_entropy,
                                               pointer_targets)
    from task_planning.transformer_allocator import (AllocatorConfig,
                                                     DecodeConfig)

    hp = HYPERPARAMETERS
    spec = FAMILIES[family]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config = AllocatorConfig.from_config(cfg)
    decode = DecodeConfig.from_config(cfg)

    train_set = Stage15Dataset("train", spec["tokens"])
    val_set = Stage15Dataset("validation", spec["tokens"])
    bank = RealCityScenarioBank()

    model = build_model(family, config, device)
    init = load_stage7_weights(model, CHECKPOINT_DIR / INIT_CHECKPOINT)

    # Normalisation is fitted on the TRAIN cities only and then frozen. The
    # buffers travel with the checkpoint, so inference cannot silently use
    # different statistics.
    n_uav = train_set.arrays["assignment"].shape[1]
    n_task = train_set.arrays["assignment"].shape[2]
    with torch.no_grad():
        model.fit_normalisation(
            torch.from_numpy(train_set.arrays["uav_tokens"]).float().to(device),
            torch.ones(len(train_set), n_uav, dtype=torch.bool, device=device),
            torch.from_numpy(train_set.arrays["task_tokens"]).float().to(device),
            torch.ones(len(train_set), n_task, dtype=torch.bool, device=device),
            torch.from_numpy(train_set.arrays["env"]).float().to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                  weight_decay=hp["weight_decay"])
    steps_per_epoch = max(1, int(np.ceil(len(train_set) / hp["batch_size"])))
    total_steps = steps_per_epoch * hp["max_epochs"]

    def lr_factor(step: int) -> float:
        if step < hp["warmup_steps"]:
            return (step + 1) / max(1, hp["warmup_steps"])
        progress = (step - hp["warmup_steps"]) / max(
            1, total_steps - hp["warmup_steps"])
        return 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    rng = np.random.default_rng(seed)

    best: dict[str, Any] = {"val_total_cost": float("inf"), "epoch": -1}
    history: list[dict[str, Any]] = []
    tag = "stage15_%s_seed%d" % (family, seed)
    checkpoint_path = CHECKPOINT_DIR / (tag + "_best.pt")
    started = time.perf_counter()
    nan_events = 0
    grad_norms: list[float] = []

    for epoch in range(hp["max_epochs"]):
        model.train()
        order = rng.permutation(len(train_set))
        epoch_loss, epoch_tokens = 0.0, 0
        for start in range(0, len(order), hp["batch_size"]):
            index = order[start:start + hp["batch_size"]]
            batch = {k: (v.to(device) if hasattr(v, "to") else v)
                     for k, v in train_set.batch(index).items()}
            logits, scores = model(batch)
            target = pointer_targets(batch["assignment"], batch["task_mask"])
            loss = pointer_cross_entropy(logits, target, batch["uav_mask"],
                                         hp["label_smoothing"])
            loss = loss + hp["lambda_order"] * plackett_luce_order_loss(
                scores, batch["assignment"], batch["task_order"],
                batch["uav_mask"])
            if not torch.isfinite(loss):
                nan_events += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                  hp["grad_clip"])
            grad_norms.append(float(norm))
            optimizer.step()
            scheduler.step()
            valid = int((target != -100).sum())
            epoch_loss += float(loss.detach()) * valid
            epoch_tokens += valid

        metrics = validate(model, val_set, bank, device, decode,
                           hp["batch_size"])
        record = {"epoch": epoch,
                  "train_loss": epoch_loss / max(1, epoch_tokens),
                  "lr": float(scheduler.get_last_lr()[0])}
        record.update(metrics)
        history.append(record)
        print("  %s epoch %02d train %.4f val_J %.2f acc %.3f"
              % (tag, epoch, record["train_loss"], record["val_total_cost"],
                 record["val_accuracy"]), flush=True)

        # Strictly less than: a tie keeps the EARLIER epoch, per the frozen rule.
        if record["val_total_cost"] < best["val_total_cost"]:
            best = dict(record)
            torch.save({"model": model.state_dict(), "family": family,
                        "seed": seed, "epoch": epoch,
                        "val_total_cost": record["val_total_cost"],
                        "tokens": spec["tokens"],
                        "geometry": spec["geometry"]}, checkpoint_path)
        if epoch - best["epoch"] >= hp["early_stopping_patience"]:
            break

    return {
        "family": family, "family_id": spec["id"], "seed": seed,
        "device": device,
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "init": init,
        "tokens": spec["tokens"], "geometry": spec["geometry"],
        "epochs_trained": len(history),
        "selected_epoch": best["epoch"],
        "best_val_total_cost": best["val_total_cost"],
        "best_val_accuracy": best.get("val_accuracy"),
        "best_val_order_pair_accuracy": best.get("val_order_pair_accuracy"),
        "best_val_loss": best.get("val_loss"),
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "nan_or_inf_batches": nan_events,
        "grad_norm_median": (float(np.median(grad_norms))
                             if grad_norms else None),
        "grad_norm_max": float(np.max(grad_norms)) if grad_norms else None,
        "wall_seconds": time.perf_counter() - started,
        "gpu_peak_mb": (torch.cuda.max_memory_allocated() / 1e6
                        if torch.cuda.is_available() else None),
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": (sha256_file(checkpoint_path)
                              if checkpoint_path.exists() else None),
        "history": history,
    }
