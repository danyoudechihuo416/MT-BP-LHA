"""Stage 7 training entry point for Transformer 1 (the task allocator).

Supervised training on the Stage 6 dataset: for every real task, point at the
UAV that the hybrid expert gave it, and score the result with the *same*
objective that produced the labels.

`val_total_cost` is not cross-entropy
-------------------------------------
`training.allocator.save_best_metric` is `val_total_cost`, and it is computed by
handing the predicted allocation to `ExpertSolver.evaluate()` — the very function
that scored the expert labels. There is no second scoring path, which is a hard
project rule: a parallel implementation of the objective is how a paper stops
being reproducible.

That costs something. The dataset stores tokens, not the UAV and Task objects, so
each validation scenario has to be rebuilt from its stored `seed` before it can be
scored. Rebuilding is cached across epochs — it is deterministic, so once is
enough.

Two heads, one objective
------------------------
    L_total = L_assignment + lambda_order * L_order

`L_assignment` is the pointer cross-entropy; `L_order` is a listwise
Plackett-Luce likelihood over each UAV's queue. `lambda_order` lives in
`training.allocator` so the balance is a configured quantity rather than a
literal buried in the loop.

Not implemented here: the RL fine-tune stanza (`rl_finetune.enabled` is false and
must stay false — RL as a planner is out of scope by project rule).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from task_planning.task_dataset import TaskPlanningDataset, collate_allocation_batch
from task_planning.transformer_allocator import (
    AllocatorConfig,
    DecodeConfig,
    TransformerAllocator,
)
from utils.device import (
    autocast_context,
    limit_thread_pools,
    resolve_device,
    seed_everything,
)

__all__ = [
    "TRAINING_SPLITS",
    "TrainConfig",
    "assert_not_sealed_seeds",
    "assert_split_allowed",
    "evaluate",
    "order_pair_accuracy",
    "plackett_luce_order_loss",
    "pointer_cross_entropy",
    "pointer_targets",
    "train",
]


@dataclass(frozen=True)
class TrainConfig:
    """`training.allocator`."""

    epochs: int = 60
    batch_size: int = 64
    optimizer: str = "adamw"
    lr: float = 3.0e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    warmup_steps: int = 80
    label_smoothing: float = 0.05
    loss: str = "pointer_cross_entropy"
    order_loss: str = "plackett_luce"
    lambda_order: float = 0.5
    early_stopping_patience: int = 10
    save_best_metric: str = "val_total_cost"
    rl_finetune_enabled: bool = False
    # Whether a run ends by scoring the held-out split. Default true for a real
    # training run, but an EXPERIMENT that must not look at a held-out split has
    # to be able to switch it off -- Stage 7.4-A learned this the hard way, when
    # all 12 sweep runs scored development_test as a side effect nobody asked for.
    final_test_pass: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.optimizer != "adamw":
            raise ValueError(f"only adamw is implemented, got {self.optimizer!r}")
        if self.scheduler not in ("none", "cosine", "step"):
            raise ValueError(f"unknown scheduler {self.scheduler!r}")
        if self.loss != "pointer_cross_entropy":
            raise ValueError(
                f"only pointer_cross_entropy is implemented, got {self.loss!r}"
            )
        if self.order_loss not in ("plackett_luce", "none"):
            raise ValueError(f"unknown order_loss {self.order_loss!r}")
        if self.lambda_order < 0.0:
            raise ValueError("lambda_order must be >= 0")
        if self.rl_finetune_enabled:
            raise ValueError(
                "rl_finetune is out of scope by project rule -- reinforcement "
                "learning as a planner is explicitly excluded. Keep it false."
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "TrainConfig":
        section = dict(cfg.get("training", {}).get("allocator", {}) or {})
        rl = dict(section.get("rl_finetune", {}) or {})
        return cls(
            epochs=int(section.get("epochs", 60)),
            batch_size=int(section.get("batch_size", 64)),
            optimizer=str(section.get("optimizer", "adamw")),
            lr=float(section.get("lr", 3.0e-4)),
            weight_decay=float(section.get("weight_decay", 0.01)),
            grad_clip=float(section.get("grad_clip", 1.0)),
            scheduler=str(section.get("scheduler", "cosine")),
            warmup_steps=int(section.get("warmup_steps", 80)),
            label_smoothing=float(section.get("label_smoothing", 0.05)),
            loss=str(section.get("loss", "pointer_cross_entropy")),
            order_loss=str(section.get("order_loss", "plackett_luce")),
            lambda_order=float(section.get("lambda_order", 0.5)),
            early_stopping_patience=int(section.get("early_stopping_patience", 10)),
            save_best_metric=str(section.get("save_best_metric", "val_total_cost")),
            rl_finetune_enabled=bool(rl.get("enabled", False)),
            final_test_pass=bool(section.get("final_test_pass", True)),
        )


@dataclass
class EpochRecord:
    """One row of the training log."""

    epoch: int
    train_loss: float
    train_assign_loss: float
    train_order_loss: float
    val_loss: float
    val_accuracy: float
    val_order_loss: float
    val_order_pair_accuracy: float
    val_total_cost: float
    expert_cost: float
    rule_cost: float
    lr: float
    gpu_peak_mib: float
    seconds: float
    scored: int = 0
    grad_norm: float = float("nan")
    terms: dict[str, float] = field(default_factory=dict)
    structure: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": round(self.train_loss, 6),
            "train_assign_loss": round(self.train_assign_loss, 6),
            "train_order_loss": round(self.train_order_loss, 6),
            "val_loss": round(self.val_loss, 6),
            "val_accuracy": round(self.val_accuracy, 6),
            "val_order_loss": round(self.val_order_loss, 6),
            "val_order_pair_accuracy": round(self.val_order_pair_accuracy, 6),
            "val_total_cost": round(self.val_total_cost, 4),
            "expert_cost": round(self.expert_cost, 4),
            "rule_cost": round(self.rule_cost, 4),
            "lr": self.lr,
            "gpu_peak_mib": round(self.gpu_peak_mib, 1),
            "seconds": round(self.seconds, 2),
            "scored_scenarios": self.scored,
            # mean per scenario, straight from ExpertSolution.terms
            "val_energy_wh": round(self.terms.get("total_energy_wh", float("nan")), 3),
            "val_completion_time_s": round(self.terms.get("completion_time_s", float("nan")), 3),
            "val_deadline_violations": round(self.terms.get("deadline_violations", float("nan")), 4),
            "val_workload_imbalance": round(self.terms.get("workload_imbalance", float("nan")), 4),
            "val_battery_risk": round(self.terms.get("battery_risk", float("nan")), 5),
            "val_unassigned": round(self.terms.get("unassigned", float("nan")), 4),
            "grad_norm": round(self.grad_norm, 5),
            "val_matched_accuracy": round(
                self.structure.get("matched_accuracy", float("nan")), 6),
            "val_used_uav_count": round(
                self.structure.get("used_uav_count", float("nan")), 4),
            "val_idle_uav_ratio": round(
                self.structure.get("idle_uav_ratio", float("nan")), 4),
            "val_max_queue_length": round(
                self.structure.get("max_queue_length", float("nan")), 4),
            "val_queue_length_std": round(
                self.structure.get("queue_length_std", float("nan")), 4),
            **self.extra,
        }


# --------------------------------------------------------------------------- #
# label -> pointer target
# --------------------------------------------------------------------------- #
def pointer_targets(assignment: "Any", task_mask: "Any") -> "Any":
    """`assignment` (B, U, T) -> per-task UAV index (B, T), -100 where absent.

    -100 is torch's default `ignore_index`: padded tasks, and the rare real task
    the expert left unassigned, contribute no gradient rather than a wrong one.
    """
    import torch

    a = assignment.to(torch.float32)
    has_owner = a.sum(dim=1) > 0                              # (B, T)
    owner = a.argmax(dim=1)                                   # (B, T)
    keep = has_owner & task_mask.bool()
    return torch.where(keep, owner, torch.full_like(owner, -100))


def pointer_cross_entropy(
    logits: "Any", target: "Any", uav_mask: "Any", label_smoothing: float = 0.0
) -> "Any":
    """Cross-entropy over the REAL UAVs only.

    `nn.CrossEntropyLoss(label_smoothing=...)` cannot be used directly here. The
    pointer logits are `-inf` on padded UAV slots so those can never be chosen,
    but label smoothing hands every class a slice of the probability mass --
    including the `-inf` ones, whose log-probability is `-inf`. The loss then
    evaluates to `inf` and the gradients go with it. (Observed, not theorised:
    the first Stage-7.1 run reported `train_loss inf` for all five epochs.)

    Smoothing the distribution over the valid classes only, with the per-sample
    count `K` rather than the padded 16, keeps it finite and means the smoothing
    strength does not silently depend on how many UAVs a scenario happens to have.
    """
    import torch

    supervised = target != -100
    if not bool(supervised.any()):
        return logits.sum() * 0.0

    log_p = torch.log_softmax(logits, dim=-1)                 # (B, T, U)
    nll = -log_p.gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)

    if label_smoothing > 0.0:
        valid = uav_mask.bool()[:, None, :]                   # (B, 1, U)
        # masked_fill BEFORE the sum: the padded entries are -inf, and -inf * 0
        # is nan, so they have to be removed rather than weighted away.
        spread = -(log_p.masked_fill(~valid, 0.0)).sum(dim=-1)
        k = valid.sum(dim=-1).clamp_min(1).to(log_p.dtype)
        nll = (1.0 - label_smoothing) * nll + label_smoothing * (spread / k)

    return nll[supervised].mean()


#: Stand-in for -inf in the ranking loss. Real -inf makes `logcumsumexp` produce
#: nan gradients on all-masked prefixes; exp(-1e9) is 0 to every dtype here, so a
#: large finite number is numerically identical and differentiable.
_NEG = -1.0e9


def plackett_luce_order_loss(
    scores: "Any", assignment: "Any", task_order: "Any", uav_mask: "Any"
) -> "Any":
    """Listwise ranking loss over each UAV's queue, per sample.

    The expert gives a full permutation per queue, so the natural likelihood is
    Plackett-Luce: pick the first task from the whole queue, then the second from
    what is left, and so on --

        L = - sum_t [ s_(t) - logsumexp( s_(t), s_(t+1), ... ) ]

    with `(t)` the expert's t-th choice. Three properties matter here:

    * **Queues are independent.** Every softmax is taken over one UAV's tasks
      only, so no term couples two UAVs -- which is what the objective assumes.
    * **Padding cannot participate.** Membership comes from the ground-truth
      `assignment`, and tasks with `task_order == -1` are never members, so padded
      slots and unassigned tasks contribute nothing.
    * **Teacher-forced on the assignment.** Ordering is scored against the queues
      the expert actually built, not the ones the model predicted. Otherwise a bad
      matching would corrupt the ordering gradient and the two heads would fight.

    Queues shorter than 2 are skipped: a single-task queue has exactly one
    ordering, so it carries no information and would only dilute the mean.
    """
    import torch

    member = (assignment > 0.5) & uav_mask[:, :, None].bool()      # (B, U, T)
    ranks = task_order.to(torch.long)                              # (B, T)
    member = member & (ranks >= 0)[:, None, :]

    sizes = member.sum(dim=-1)                                     # (B, U)
    usable = sizes >= 2
    if not bool(usable.any()):
        return scores.sum() * 0.0

    big = ranks.shape[-1] + 1
    key = torch.where(member, ranks[:, None, :].expand_as(member),
                      torch.full_like(member, big, dtype=torch.long))
    order_idx = key.argsort(dim=-1)                                # members first

    s = scores[:, None, :].expand_as(member)
    s = torch.where(member, s, torch.full_like(s, _NEG))
    s_sorted = s.gather(-1, order_idx)                             # (B, U, T)

    # suffix logsumexp: at step t the choice is over the tasks not yet placed
    flipped = torch.flip(s_sorted, dims=(-1,))
    suffix = torch.flip(torch.logcumsumexp(flipped, dim=-1), dims=(-1,))

    steps = torch.arange(member.shape[-1], device=scores.device)
    active = (steps[None, None, :] < sizes[:, :, None]) & usable[:, :, None]
    if not bool(active.any()):
        return scores.sum() * 0.0

    nll = suffix - s_sorted
    return nll[active].mean()


def order_pair_accuracy(
    scores: "Any", assignment: "Any", task_order: "Any", uav_mask: "Any"
) -> tuple[int, int]:
    """Fraction of within-queue task pairs the scores rank the expert's way.

    The Plackett-Luce value is a likelihood and hard to read; this is the same
    signal in units anyone can sanity-check. 0.5 is chance, 1.0 is the expert's
    exact order. Returns `(agreeing_pairs, total_pairs)` so batches can be pooled
    without weighting small queues like large ones.
    """
    import torch

    member = (assignment > 0.5) & uav_mask[:, :, None].bool()
    ranks = task_order.to(torch.long)
    member = member & (ranks >= 0)[:, None, :]

    both = member[:, :, :, None] & member[:, :, None, :]            # (B,U,T,T)
    r = ranks[:, None, :, None] < ranks[:, None, None, :]           # expert says i first
    s = scores[:, None, :, None] > scores[:, None, None, :]         # model says i first
    considered = both & r                                            # ordered pairs once
    return int((considered & s).sum()), int(considered.sum())


# --------------------------------------------------------------------------- #
# scenario rebuild, for the objective-based validation metric
# --------------------------------------------------------------------------- #
class _ScenarioCache:
    """Adapter over `evaluation.stage73_diagnostics.ScenarioBank`.

    There is exactly ONE scoring path in this project now
    (`stage73_diagnostics.score_plan`). This class used to contain a second one,
    which silently queued tasks by index and ignored `task_order`; every
    `val_total_cost` from Stage 7.1 to 7.2-B was measured with it, on a plan the
    model had not proposed. It is a delegate rather than a reimplementation so
    that cannot happen twice.
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        from evaluation.stage73_diagnostics import ScenarioBank

        self.bank = ScenarioBank(cfg)

    def get(self, seed: int):
        return self.bank.get(seed)

    def score(self, seed: int, assignment: np.ndarray, task_order: np.ndarray,
              n_uav: int, n_task: int) -> tuple[float, dict[str, float]]:
        """J and terms for one plan. `task_order` is REQUIRED, never inferred."""
        from evaluation.stage73_diagnostics import score_plan

        if task_order is None:
            raise ValueError(
                "task_order is required: scoring a plan without its queue order "
                "silently measures a different plan (see docs/STAGE7_DIAGNOSTICS.md)"
            )
        return score_plan(self.bank, int(seed), assignment, task_order,
                          int(n_uav), int(n_task))


# --------------------------------------------------------------------------- #
#: Splits a training run is allowed to read. `test` is `development_test`, which
#: has informed method design since Stage 7.2; the sealed final split is not a
#: `TaskPlanningDataset` split at all. Both are held out, and a convention in a
#: config file is not a guard -- this is.
TRAINING_SPLITS: frozenset[str] = frozenset({"train", "val"})


def assert_split_allowed(split: str) -> None:
    """Refuse to open a held-out split from inside training."""
    if split not in TRAINING_SPLITS:
        raise PermissionError(
            f"training may not read the {split!r} split. development_test has "
            "already informed method design and the final test is sealed "
            "(data/final_test_manifest.json). Evaluate a held-out split from a "
            "dedicated entry point, once, deliberately."
        )


def assert_not_sealed_seeds(seeds: "Any") -> None:
    """Refuse to score a scenario drawn from the sealed final-test seed list."""
    manifest = Path(__file__).resolve().parents[1] / "data/final_test_manifest.json"
    if not manifest.exists():
        return
    sealed = set(json.loads(manifest.read_text(encoding="utf-8")).get("seeds", []))
    hit = sealed.intersection(int(s) for s in np.asarray(seeds).ravel())
    if hit:
        raise PermissionError(
            f"{len(hit)} scenario seed(s) belong to the SEALED final test split; "
            "training and validation must never touch them"
        )


def _git_commit() -> str:
    """Which commit produced this log. A run nobody can locate is not evidence."""
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, cwd=str(Path(__file__).resolve().parents[1]))
        return out.stdout.strip() or "unknown"
    except OSError:                              # pragma: no cover
        return "unknown"


def _make_scheduler(optimizer: Any, config: TrainConfig, total_steps: int) -> Any:
    """Linear warmup then the configured decay, as a step-wise LambdaLR."""
    import math as _math

    import torch

    warmup = max(0, min(config.warmup_steps, max(total_steps - 1, 0)))
    if warmup != config.warmup_steps:
        print(f"  [schedule] warmup_steps {config.warmup_steps} >= total steps "
              f"{total_steps}; clamped to {warmup} so the decay phase still runs")

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        if config.scheduler == "none":
            return 1.0
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(1.0, max(0.0, progress))
        if config.scheduler == "cosine":
            return 0.5 * (1.0 + _math.cos(_math.pi * progress))
        return 0.1 ** int(progress * 3)                       # "step"

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _batches(dataset: TaskPlanningDataset, batch_size: int, shuffle: bool,
             rng: np.random.Generator | None = None):
    """Yield collated batches. Deliberately not a DataLoader.

    The whole dataset is 540 KB and already in memory; spawning worker processes
    on Windows to move it would cost more than it saves, and would add a source of
    run-to-run variation this stage is trying to rule out.
    """
    order = np.arange(len(dataset))
    if shuffle:
        (rng or np.random.default_rng(0)).shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        yield collate_allocation_batch([dataset[int(i)] for i in chunk]), chunk


def evaluate(
    model: Any,
    dataset: TaskPlanningDataset,
    config: TrainConfig,
    device: str,
    label_smoothing: float = 0.0,
    cache: _ScenarioCache | None = None,
    decode: Any = None,
    max_scored: int | None = None,
) -> dict[str, float]:
    """Validation: loss, pointer accuracy and the objective-based cost."""
    import torch

    model.eval()
    total_loss, total_tokens, correct = 0.0, 0, 0
    order_loss_sum, order_batches = 0.0, 0
    order_agree, order_pairs = 0, 0
    term_sums: dict[str, float] = {}
    struct: dict[str, list] = {k: [] for k in (
        "used_uav_count", "idle_uav_ratio", "max_queue_length",
        "queue_length_std", "matched_accuracy")}
    costs: list[float] = []
    expert_costs: list[float] = []
    rule_costs: list[float] = []
    scored = 0

    with torch.no_grad():
        for batch, _ in _batches(dataset, config.batch_size, shuffle=False):
            batch = {k: (v.to(device) if hasattr(v, "to") else v)
                     for k, v in batch.items()}
            logits, scores = model(batch)
            target = pointer_targets(batch["assignment"], batch["task_mask"])
            loss = pointer_cross_entropy(logits, target, batch["uav_mask"],
                                         label_smoothing)
            valid = int((target != -100).sum())
            total_loss += float(loss.detach()) * valid
            total_tokens += valid
            picked = logits.argmax(dim=-1)
            correct += int(((picked == target) & (target != -100)).sum())

            if config.order_loss != "none":
                o = plackett_luce_order_loss(scores, batch["assignment"],
                                             batch["task_order"], batch["uav_mask"])
                order_loss_sum += float(o.detach())
                order_batches += 1
                agree, pairs = order_pair_accuracy(
                    scores, batch["assignment"], batch["task_order"],
                    batch["uav_mask"])
                order_agree += agree
                order_pairs += pairs

            if cache is not None:
                assignment, pred_order = model.allocate(batch, decode)
                seeds = batch["seed"].cpu().numpy()
                n_uavs = batch["n_uav"].cpu().numpy()
                n_tasks = batch["n_task"].cpu().numpy()
                expert = batch["objective"].cpu().numpy()
                initial = batch["initial_objective"].cpu().numpy()
                for b in range(len(seeds)):
                    if max_scored is not None and scored >= max_scored:
                        break
                    nu_b, nt_b = int(n_uavs[b]), int(n_tasks[b])
                    assert_not_sealed_seeds([seeds[b]])
                    cost, terms = cache.score(int(seeds[b]), assignment[b],
                                              pred_order[b], nu_b, nt_b)
                    counts = assignment[b][:nu_b, :nt_b].sum(axis=1)
                    struct["used_uav_count"].append(float((counts > 0).sum()))
                    struct["idle_uav_ratio"].append(float((counts == 0).mean()))
                    struct["max_queue_length"].append(float(counts.max()))
                    struct["queue_length_std"].append(float(counts.std()))
                    try:
                        from evaluation.stage73_diagnostics import (
                            hungarian_match_accuracy)

                        truth = batch["assignment"][b].cpu().numpy().astype(bool)
                        _raw, matched, _perm = hungarian_match_accuracy(
                            assignment[b].astype(bool), truth, nu_b, nt_b)
                        struct["matched_accuracy"].append(matched)
                    except ImportError:          # scipy is requirements-dev
                        pass
                    costs.append(cost)
                    for key, value in terms.items():
                        term_sums[key] = term_sums.get(key, 0.0) + value
                    expert_costs.append(float(expert[b]))
                    rule_costs.append(float(initial[b]))
                    scored += 1

    return {
        "val_loss": total_loss / max(1, total_tokens),
        "val_accuracy": correct / max(1, total_tokens),
        "val_order_loss": order_loss_sum / max(1, order_batches),
        "val_order_pair_accuracy": order_agree / max(1, order_pairs),
        "val_total_cost": float(np.mean(costs)) if costs else float("nan"),
        "expert_cost": float(np.mean(expert_costs)) if expert_costs else float("nan"),
        "rule_cost": float(np.mean(rule_costs)) if rule_costs else float("nan"),
        "scored": scored,
        "terms": {k: v / max(1, scored) for k, v in term_sums.items()},
        "structure": {k: (float(np.mean(v)) if v else float("nan"))
                      for k, v in struct.items()},
    }


def train(cfg: Mapping[str, Any], run_name: str = "stage7") -> dict[str, Any]:
    """Supervised training. Returns the run summary (also written to disk)."""
    import torch
    from torch import nn

    train_cfg = TrainConfig.from_config(cfg)
    model_cfg = AllocatorConfig.from_config(cfg)
    decode_cfg = DecodeConfig.from_config(cfg)
    hardware = dict(cfg.get("hardware", {}) or {})
    runtime = dict(cfg.get("runtime", {}) or {})
    paths = dict(cfg.get("paths", {}) or {})
    root = Path(str(cfg.get("data_generation", {}).get("allocation", {})
                    .get("output", "data/task_allocation")))

    limit_thread_pools(int(hardware.get("threads_per_worker", 1)))
    seed = seed_everything(int(runtime.get("seed", 2026)),
                           bool(hardware.get("deterministic", True)))
    device = resolve_device(hardware)
    amp = bool(hardware.get("amp", False)) and device.startswith("cuda")

    for _split in ("train", "val"):
        assert_split_allowed(_split)
    train_ds = TaskPlanningDataset(root, split="train", lazy=True)
    val_ds = TaskPlanningDataset(root, split="val", lazy=True)
    assert_not_sealed_seeds([train_ds[i]["seed"] for i in range(len(train_ds))])
    assert_not_sealed_seeds([val_ds[i]["seed"] for i in range(len(val_ds))])
    print(f"  dataset: train={len(train_ds)}  val={len(val_ds)}  root={root}")

    model = TransformerAllocator(model_cfg).to(device)

    # Fit the input standardisation on the TRAINING split only -- using val would
    # leak validation statistics into the model.
    full = collate_allocation_batch([train_ds[i] for i in range(len(train_ds))])
    model.fit_normalisation(
        full["uav_tokens"].to(device), full["uav_mask"].to(device),
        full["task_tokens"].to(device), full["task_mask"].to(device),
        full["env"].to(device),
    )
    del full

    params = model.count_parameters()
    print(f"  model: {params:,} trainable parameters on {device}"
          f"{' (amp on)' if amp else ''}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr,
                                  weight_decay=train_cfg.weight_decay)
    steps_per_epoch = max(1, -(-len(train_ds) // train_cfg.batch_size))
    total_steps = steps_per_epoch * train_cfg.epochs
    scheduler = _make_scheduler(optimizer, train_cfg, total_steps)
    print(f"  schedule: {steps_per_epoch} steps/epoch x {train_cfg.epochs} epochs "
          f"= {total_steps} steps, warmup {train_cfg.warmup_steps}")
    print(f"  decoding: {decode_cfg.mode} scale={decode_cfg.score_scale} "
          f"alpha={decode_cfg.load_penalty_alpha} "
          f"proxy={decode_cfg.load_proxy} traversal={decode_cfg.task_order_policy}")
    print(f"  val_total_cost is ORDER-AWARE: model assignment + model task_order "
          f"scored by ExpertSolver.evaluate")

    cache = _ScenarioCache(cfg)
    rng = np.random.default_rng(seed)
    ckpt_dir = Path(str(paths.get("checkpoints", "experiments/checkpoints")))
    log_dir = Path(str(paths.get("logs", "experiments/logs")))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{run_name}_allocator_best.pt"

    history: list[EpochRecord] = []
    best_metric = float("inf")
    best_epoch = -1
    since_improved = 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        start_mib = torch.cuda.memory_allocated() / 1024 ** 2
    else:
        start_mib = 0.0

    for epoch in range(1, train_cfg.epochs + 1):
        began = time.perf_counter()
        model.train()
        running, seen = 0.0, 0
        running_assign, running_order = 0.0, 0.0
        grad_norms: list[float] = []
        for batch, _ in _batches(train_ds, train_cfg.batch_size, shuffle=True, rng=rng):
            batch = {k: (v.to(device) if hasattr(v, "to") else v)
                     for k, v in batch.items()}
            target = pointer_targets(batch["assignment"], batch["task_mask"])
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                logits, scores = model(batch)
                assign_loss = pointer_cross_entropy(
                    logits, target, batch["uav_mask"], train_cfg.label_smoothing)
                if train_cfg.order_loss == "none" or train_cfg.lambda_order == 0.0:
                    order_loss = assign_loss.new_zeros(())
                else:
                    order_loss = plackett_luce_order_loss(
                        scores, batch["assignment"], batch["task_order"],
                        batch["uav_mask"])
                loss = assign_loss + train_cfg.lambda_order * order_loss
            loss.backward()
            if train_cfg.grad_clip > 0:
                # clip_grad_norm_ returns the norm BEFORE clipping, which is the
                # diagnostic value: it says whether the clip is even engaging.
                grad_norms.append(float(nn.utils.clip_grad_norm_(
                    model.parameters(), train_cfg.grad_clip)))
            optimizer.step()
            scheduler.step()
            valid = int((target != -100).sum())
            running += float(loss.detach()) * valid
            running_assign += float(assign_loss.detach()) * valid
            running_order += float(order_loss.detach()) * valid
            seen += valid

        metrics = evaluate(model, val_ds, train_cfg, device,
                           train_cfg.label_smoothing, cache, decode_cfg)
        peak = (torch.cuda.max_memory_allocated() / 1024 ** 2
                if device.startswith("cuda") else 0.0)
        record = EpochRecord(
            epoch=epoch,
            train_loss=running / max(1, seen),
            train_assign_loss=running_assign / max(1, seen),
            train_order_loss=running_order / max(1, seen),
            val_loss=metrics["val_loss"],
            val_accuracy=metrics["val_accuracy"],
            val_order_loss=metrics["val_order_loss"],
            val_order_pair_accuracy=metrics["val_order_pair_accuracy"],
            val_total_cost=metrics["val_total_cost"],
            expert_cost=metrics["expert_cost"],
            rule_cost=metrics["rule_cost"],
            lr=float(optimizer.param_groups[0]["lr"]),
            gpu_peak_mib=peak,
            seconds=time.perf_counter() - began,
            scored=int(metrics["scored"]),
            terms=dict(metrics.get("terms", {})),
            structure=dict(metrics.get("structure", {})),
            grad_norm=float(np.mean(grad_norms)) if grad_norms else float("nan"),
        )
        history.append(record)
        print(f"  epoch {epoch:>3}/{train_cfg.epochs}  "
              f"train_loss {record.train_loss:.4f}  val_loss {record.val_loss:.4f}  "
              f"val_acc {record.val_accuracy:.3f}  "
              f"ord_loss {record.val_order_loss:.3f}  "
              f"ord_pair {record.val_order_pair_accuracy:.3f}  "
              f"val_total_cost {record.val_total_cost:.1f}  "
              f"(expert {record.expert_cost:.1f} / rule {record.rule_cost:.1f})  "
              f"lr {record.lr:.2e}  gpu {record.gpu_peak_mib:.0f} MiB  "
              f"{record.seconds:.1f}s")

        current = metrics.get(train_cfg.save_best_metric, float("nan"))
        if not np.isfinite(current):
            current = metrics["val_loss"]
        if current < best_metric - 1e-9:
            best_metric = current
            best_epoch = epoch
            since_improved = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                    "metric_name": train_cfg.save_best_metric,
                    "metric_value": float(best_metric),
                    "allocator_config": vars(model_cfg),
                    "train_config": vars(train_cfg),
                    "decode_config": vars(decode_cfg),
                    "order_aware_metric": True,
                    "lambda_order": train_cfg.lambda_order,
                    "training_seed": seed,
                    "seed": seed,
                    "parameters": params,
                },
                best_path,
            )
        else:
            since_improved += 1
            if since_improved >= train_cfg.early_stopping_patience:
                print(f"  early stopping: no improvement for "
                      f"{since_improved} epochs")
                break

    # ---- held-out test split, from the BEST checkpoint ---------------------- #
    # Reloading rather than using the in-memory weights is deliberate: it proves the
    # checkpoint is usable, and it guarantees the reported number comes from the
    # epoch that `save_best_metric` actually selected, not from wherever training
    # happened to stop.
    test_metrics: dict[str, Any] = {}
    if not train_cfg.final_test_pass:
        print("")
        print("  held-out split NOT scored (training.allocator.final_test_pass "
              "is false) -- this run selected on validation only")
    if best_epoch >= 0 and train_cfg.final_test_pass:
        from task_planning.transformer_allocator import load_allocator_state

        blob = torch.load(best_path, map_location=device, weights_only=False)
        reloaded = TransformerAllocator(model_cfg).to(device)
        report = load_allocator_state(reloaded, blob["model_state_dict"])
        assert_split_allowed("test")          # will raise unless explicitly allowed
        test_ds = TaskPlanningDataset(root, split="test", lazy=True)
        test_metrics = evaluate(reloaded, test_ds, train_cfg, device,
                                train_cfg.label_smoothing, cache, decode_cfg)
        test_metrics["reload_missing"] = report["missing"]
        test_metrics["samples"] = len(test_ds)
        print("")
        print(f"  TEST (best checkpoint, epoch {blob['epoch']}, "
              f"{len(test_ds)} samples, reload missing={report['missing']}):")
        print(f"    val_total_cost analogue : {test_metrics['val_total_cost']:.1f}")
        print(f"    expert / rule           : {test_metrics['expert_cost']:.1f} / "
              f"{test_metrics['rule_cost']:.1f}")
        print(f"    assignment accuracy     : {test_metrics['val_accuracy']:.4f}")
        print(f"    order pair accuracy     : {test_metrics['val_order_pair_accuracy']:.4f}")
        for k, v in sorted(test_metrics.get("terms", {}).items()):
            print(f"    {k:<24}: {v:.4f}")

    end_mib = (torch.cuda.memory_allocated() / 1024 ** 2
               if device.startswith("cuda") else 0.0)
    summary = {
        "run_name": run_name,
        # Provenance for the headline metric: without these, a number in this file
        # cannot be compared with a number from a different run.
        "lambda_order": train_cfg.lambda_order,
        "training_seed": seed,
        "warmup_steps": train_cfg.warmup_steps,
        "epochs_configured": train_cfg.epochs,
        "batch_size": train_cfg.batch_size,
        "git_commit": _git_commit(),
        "decoder_mode": decode_cfg.mode,
        "score_scale": decode_cfg.score_scale,
        "load_penalty_alpha": decode_cfg.load_penalty_alpha,
        "load_proxy": decode_cfg.load_proxy,
        "task_order_policy": decode_cfg.task_order_policy,
        "order_aware_metric": True,
        "final_test_pass": train_cfg.final_test_pass,
        "objective_weights": dict(
            cfg.get("task_planning", {}).get("expert", {}).get("objective", {}) or {}),
        "metric_path": (
            "model assignment (configured decoder) + model task_order "
            "-> ExpertSolver.evaluate -> objective"),
        "device": device,
        "seed": seed,
        "parameters": params,
        "epochs_run": len(history),
        "steps_per_epoch": steps_per_epoch,
        "best_epoch": best_epoch,
        "best_metric_name": train_cfg.save_best_metric,
        "best_metric_value": None if best_epoch < 0 else float(best_metric),
        "checkpoint": str(best_path) if best_epoch >= 0 else None,
        "gpu_start_mib": round(start_mib, 1),
        "gpu_peak_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2 if device.startswith("cuda")
            else 0.0, 1),
        "gpu_end_mib": round(end_mib, 1),
        "history": [r.as_dict() for r in history],
        "test": test_metrics,
    }
    log_path = log_dir / f"{run_name}_training_log.json"
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  log        -> {log_path}")
    if best_epoch >= 0:
        print(f"  checkpoint -> {best_path}  (epoch {best_epoch}, "
              f"{train_cfg.save_best_metric} {best_metric:.4f})")
    return summary


def main(argv: list[str] | None = None) -> int:      # pragma: no cover - thin CLI
    """`python -m task_planning.train_allocator --config configs/default.yaml`."""
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Stage 7: train the allocator")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-name", default="stage7")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train(copy.deepcopy(cfg), run_name=args.run_name)
    return 0


if __name__ == "__main__":                            # pragma: no cover
    raise SystemExit(main())
