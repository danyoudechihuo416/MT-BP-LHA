"""Transformer 1: multi-UAV task allocation.

Stage 7. Encodes the UAV tokens, task tokens and the scenario summary, then
points each task at the UAV that should fly it.

Shape of the thing
------------------
The supervision available is `assignment`, a `(max_uavs, max_tasks)` 0/1 matrix
with at most one 1 per column. That makes the natural head a **pointer over UAVs,
per task**: for every real task emit a distribution over the real UAVs, and train
it with cross-entropy — which is exactly what `training.allocator.loss:
pointer_cross_entropy` asks for.

The second head: delivery order
------------------------------
Layer 1's real output is one *sequence* per UAV. Two plans with the same
`assignment` but reversed queues have different makespans, so `assignment` alone
cannot express half of what the objective measures.

Ordering is therefore a second head: one scalar score per task, trained with a
listwise Plackett–Luce loss over each UAV's queue (see
`train_allocator.plackett_luce_order_loss`). A scalar score is enough because
ranking is all that is needed — at inference the queue is `argsort(-score)`,
which yields a legal `0..k-1` permutation by construction, with no repair step
that could fail.

This deliberately stops short of the *autoregressive* pointer decoder named in
`configs/default.yaml`. A scored ranking assumes each task's position depends on
the task and its context but not on which tasks were already emitted; a true
autoregressive decoder drops that assumption at the cost of sequential decoding.
The listwise head is the smaller change and is trainable in one shot, so it is
what Stage 7.1.5 adds; whether the autoregressive version earns its complexity is
a Stage 7.2 question, to be answered by measurement rather than by the config
comment.

Input scaling
-------------
The raw features mix units badly: `x, y` run to ~1200 m while `soc` is in [0, 1],
so an unnormalised linear layer sees one feature 1000x larger than another and
trains poorly. The model therefore carries per-feature mean/std **buffers**,
fitted once on the training split by `fit_normalisation()` and saved inside the
checkpoint, so inference reproduces training exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple

import numpy as np

try:                                                # torch is optional project-wide
    import torch
    from torch import nn
except ImportError:                                 # pragma: no cover
    torch = None                                    # type: ignore[assignment]
    nn = None                                       # type: ignore[assignment]

__all__ = [
    "DECODE_MODES",
    "AllocatorConfig",
    "AllocatorOutput",
    "DecodeConfig",
    "SCORE_SCALES",
    "TransformerAllocator",
    "allocator_config_from_checkpoint",
    "decode_assignment",
    "load_allocator_state",
    "ranks_from_scores",
    "standardize_scores",
]

#: How pointer logits become an allocation. Both are kept: `independent_argmax`
#: is the ablation that documents the collapse, not dead code.
DECODE_MODES: tuple[str, ...] = ("independent_argmax", "load_aware_greedy")

#: Which task gets decided first when decoding sequentially.
TASK_ORDER_POLICIES: tuple[str, ...] = ("margin_desc", "input_order")

#: How a pointer logit is put on a scale before the load penalty is subtracted.
#: `raw` is what Stage 7.3-B shipped and is kept for ablation; `standardized`
#: exists because the best alpha under `raw` scales proportionally with a
#: checkpoint's logit spread (measured: x0.25 -> 0.1, x4 -> 2.0), which would
#: confound any sweep where each setting yields a differently-confident model.
SCORE_SCALES: tuple[str, ...] = ("raw", "standardized")


@dataclass(frozen=True)
class DecodeConfig:
    """`task_planning.allocator.decoding` — how logits become a plan."""

    mode: str = "load_aware_greedy"
    score_scale: str = "raw"
    load_penalty_alpha: float = 1.0
    load_proxy: str = "task_count"
    task_order_policy: str = "margin_desc"

    def __post_init__(self) -> None:
        if self.mode not in DECODE_MODES:
            raise ValueError(f"decoding.mode must be one of {DECODE_MODES}, "
                             f"got {self.mode!r}")
        if self.score_scale not in SCORE_SCALES:
            raise ValueError(f"decoding.score_scale must be one of {SCORE_SCALES}, "
                             f"got {self.score_scale!r}")
        if self.load_penalty_alpha < 0.0:
            raise ValueError("load_penalty_alpha must be >= 0")
        if self.load_proxy != "task_count":
            raise ValueError(
                f"only load_proxy 'task_count' is implemented, got {self.load_proxy!r}"
            )
        if self.task_order_policy not in TASK_ORDER_POLICIES:
            raise ValueError(
                f"task_order_policy must be one of {TASK_ORDER_POLICIES}, "
                f"got {self.task_order_policy!r}"
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "DecodeConfig":
        section = dict(cfg.get("task_planning", {}).get("allocator", {}) or {})
        decoding = section.get("decoding", {})
        if not isinstance(decoding, Mapping):
            # Pre-7.3-B configs had `decoding: greedy`, a scalar. Refusing loudly
            # beats silently decoding a different way than the file says.
            raise ValueError(
                "task_planning.allocator.decoding must be a mapping "
                "(mode / load_penalty_alpha / load_proxy / task_order_policy); "
                f"got the legacy scalar {decoding!r}. See configs/default.yaml."
            )
        return cls(
            mode=str(decoding.get("mode", "load_aware_greedy")),
            score_scale=str(decoding.get("score_scale", "raw")),
            load_penalty_alpha=float(decoding.get("load_penalty_alpha", 1.0)),
            load_proxy=str(decoding.get("load_proxy", "task_count")),
            task_order_policy=str(decoding.get("task_order_policy", "margin_desc")),
        )


def allocator_config_from_checkpoint(saved: Mapping[str, Any]) -> "AllocatorConfig":
    """Rebuild an `AllocatorConfig` from a checkpoint, tolerating retired fields.

    Checkpoints written before Stage 7.3-B carry `decoding: "greedy"`, a field
    that no longer exists here -- decoding moved to `DecodeConfig`, because it is
    a choice made at inference and not a property of the weights. Passing the
    saved dict straight to the constructor would raise on that stale key and make
    a perfectly good checkpoint unloadable.
    """
    known = {f for f in AllocatorConfig.__dataclass_fields__}
    return AllocatorConfig(**{k: v for k, v in saved.items() if k in known})


def standardize_scores(logits: np.ndarray, n_task: int, n_uav: int) -> np.ndarray:
    """Per-task z-score over the REAL, FEASIBLE UAVs only.

        z(u, j) = (logit(u, j) - mean_j) / max(std_j, eps)

    Padded and infeasible UAVs are `-inf` on entry and are excluded from the mean
    and the std -- including them would drag the statistics toward slots that can
    never be chosen, and the correction would depend on how much padding a batch
    happens to carry.

    Two degenerate cases have to be safe, because both occur in real scenarios:
    a task with exactly one feasible UAV (std undefined) and a task whose logits
    are all equal (std 0). Both are given z = 0, which leaves the load penalty as
    the only tie-break -- exactly the right behaviour when the model expresses no
    preference.
    """
    out = np.full_like(logits, -np.inf, dtype=np.float64)
    block = logits[:n_task, :n_uav].astype(np.float64)
    for j in range(n_task):
        row = block[j]
        ok = np.isfinite(row)
        if not ok.any():
            continue
        vals = row[ok]
        std = float(vals.std())
        centred = vals - vals.mean()
        new = centred / std if std > 1e-6 else np.zeros_like(centred)
        slot = np.full(n_uav, -np.inf)
        slot[ok] = new
        out[j, :n_uav] = slot
    return out


def ranks_from_scores(
    assignment: np.ndarray, scores: np.ndarray, n_uav: int, n_task: int
) -> np.ndarray:
    """Queue positions 0..k-1 per UAV, highest order-score first.

    Separate from assignment decoding on purpose: the two never overwrite one
    another. Assignment decides *who*, this decides *when*, and it only ever
    permutes within a queue that is already fixed.
    """
    order = np.full(assignment.shape[1], -1, dtype=np.int16)
    for u in range(n_uav):
        cols = np.flatnonzero(assignment[u, :n_task])
        if not len(cols):
            continue
        # stable: exact score ties keep task order, so decoding is deterministic
        for rank, j in enumerate(cols[np.argsort(-scores[cols], kind="stable")]):
            order[j] = rank
    return order


class AllocatorOutput(NamedTuple):
    """What the network emits.

    Two heads, because the label has two parts: which UAV flies a task, and where
    the task sits in that UAV's queue.
    """

    #: (B, max_tasks, max_uavs) — pointer logits, -inf on padded UAV slots.
    pointer_logits: "Any"
    #: (B, max_tasks) — ranking score; higher means earlier in the queue.
    order_scores: "Any"

#: Index of `remaining_capacity_kg` inside UAV_TOKEN_FEATURES.
_UAV_CAPACITY = 5
#: Index of `payload_weight` inside TASK_TOKEN_FEATURES.
_TASK_WEIGHT = 3


@dataclass(frozen=True)
class AllocatorConfig:
    """`task_planning.allocator` — the network's shape."""

    d_model: int = 256
    n_heads: int = 8
    encoder_layers: int = 4
    decoder_layers: int = 2
    ffn_dim: int = 512
    dropout: float = 0.1
    activation: str = "gelu"
    norm_first: bool = True
    max_uavs: int = 16
    max_tasks: int = 64
    uav_feature_dim: int = 9
    task_feature_dim: int = 8
    env_feature_dim: int = 12
    pointer_temperature: float = 1.0
    feasibility_masking: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError(
                f"d_model {self.d_model} must be divisible by n_heads {self.n_heads}"
            )
        if self.pointer_temperature <= 0.0:
            raise ValueError("pointer_temperature must be > 0")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "AllocatorConfig":
        section = dict(cfg.get("task_planning", {}).get("allocator", {}) or {})
        return cls(
            d_model=int(section.get("d_model", 256)),
            n_heads=int(section.get("n_heads", 8)),
            encoder_layers=int(section.get("encoder_layers", 4)),
            decoder_layers=int(section.get("decoder_layers", 2)),
            ffn_dim=int(section.get("ffn_dim", 512)),
            dropout=float(section.get("dropout", 0.1)),
            activation=str(section.get("activation", "gelu")),
            norm_first=bool(section.get("norm_first", True)),
            max_uavs=int(section.get("max_uavs", 16)),
            max_tasks=int(section.get("max_tasks", 64)),
            uav_feature_dim=int(section.get("uav_feature_dim", 9)),
            task_feature_dim=int(section.get("task_feature_dim", 8)),
            env_feature_dim=int(section.get("env_feature_dim", 12)),
            pointer_temperature=float(section.get("pointer_temperature", 1.0)),
            feasibility_masking=bool(section.get("feasibility_masking", True)),
        )


def decode_assignment(
    logits: "torch.Tensor",
    uav_mask: "torch.Tensor",
    task_mask: "torch.Tensor",
    order_scores: "torch.Tensor | None" = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn pointer logits into an `(B, max_uavs, max_tasks)` 0/1 matrix + order.

    Constructive by design, so the output cannot be malformed:

    * only real tasks are assigned, so padded columns stay zero;
    * only real UAVs can be chosen, so padded rows stay zero;
    * each task picks exactly one UAV, so no task is double-assigned;
    * `task_order` is a 0..k-1 permutation inside each UAV's queue.

    With `order_scores`, each queue is sorted by descending score — the learned
    order. Without them the fallback is task index, which is still a legal
    permutation but carries no information; that is what Stage 7.1 emitted.
    """
    n_uav = int(uav_mask.shape[1])
    n_task = int(task_mask.shape[1])
    masked = logits.masked_fill(~uav_mask[:, None, :], float("-inf"))
    choice = masked.argmax(dim=-1).cpu().numpy()            # (B, max_tasks)
    valid = task_mask.cpu().numpy()
    scores = None if order_scores is None else order_scores.detach().cpu().numpy()

    batch = logits.shape[0]
    assignment = np.zeros((batch, n_uav, n_task), dtype=np.uint8)
    order = np.full((batch, n_task), -1, dtype=np.int16)
    for b in range(batch):
        queues: dict[int, list[int]] = {}
        for j in range(n_task):
            if not valid[b, j]:
                continue
            u = int(choice[b, j])
            assignment[b, u, j] = 1
            queues.setdefault(u, []).append(j)
        for u, members in queues.items():
            if scores is not None:
                # stable: equal scores keep task order, so decoding is deterministic
                members = sorted(members, key=lambda j: -float(scores[b, j]))
            for rank, j in enumerate(members):
                order[b, j] = rank
    return assignment, order


def decode_load_aware(
    logits: np.ndarray,
    uav_mask: np.ndarray,
    task_mask: np.ndarray,
    n_uav: int,
    n_task: int,
    config: DecodeConfig,
) -> np.ndarray:
    """Sequential greedy decode with a running penalty on how loaded a UAV is.

        score(u, j) = pointer_logit(u, j) - alpha * (tasks already given to u)

    `alpha = 0` is exactly `independent_argmax`, so the two modes are one family
    and the ablation is anchored rather than merely similar.

    **Traversal order matters and is not the input order.** A sequential decoder
    decides some tasks before others, and going by task index would make the plan
    depend on how the dataset happened to number them -- permute the input and
    you get a different allocation. Deciding the most clear-cut tasks first
    (largest top1-top2 logit margin) depends only on the model's own output, so
    the plan is invariant to input permutation; exact ties fall back to index so
    the result is still deterministic.

    Feasibility always wins: a `-inf` logit is never chosen no matter how large
    `alpha` grows, because the penalty is finite and subtracted, not added.
    """
    assignment = np.zeros((uav_mask.shape[0], task_mask.shape[0]), dtype=np.uint8)
    real = [j for j in range(n_task) if task_mask[j]]
    if not real:
        return assignment

    # Scale first: the traversal margin and the load penalty must both be read on
    # the same scale, or alpha means something different for each task.
    logits = np.asarray(logits, dtype=np.float64).copy()
    logits[:n_task, :n_uav] = np.where(uav_mask[:n_uav][None, :],
                                       logits[:n_task, :n_uav], -np.inf)
    if config.score_scale == "standardized":
        logits = standardize_scores(logits, n_task, n_uav)

    if config.task_order_policy == "margin_desc":
        margins = []
        for j in real:
            row = np.where(uav_mask[:n_uav], logits[j, :n_uav].astype(np.float64),
                           -np.inf)
            finite = np.sort(row[np.isfinite(row)])
            # a single feasible UAV is maximally clear-cut; no feasible UAV is
            # maximally unclear and should be decided last
            if finite.size >= 2:
                margins.append(float(finite[-1] - finite[-2]))
            elif finite.size == 1:
                margins.append(float("inf"))
            else:
                margins.append(float("-inf"))
        real = [j for _, _, j in sorted(
            ((-m, j, j) for m, j in zip(margins, real)))]

    load = np.zeros(n_uav, dtype=np.float64)
    alpha = float(config.load_penalty_alpha)
    for j in real:
        row = logits[j, :n_uav].astype(np.float64) - alpha * load
        row = np.where(uav_mask[:n_uav], row, -np.inf)
        u = int(np.argmax(row))
        assignment[u, j] = 1
        load[u] += 1.0
    return assignment


def load_allocator_state(model: Any, state_dict: Mapping[str, Any]) -> dict[str, list[str]]:
    """Load weights, tolerating checkpoints written before the order head existed.

    `strict=False` is used deliberately and narrowly. A Stage-7.1 checkpoint has no
    `order_head.*` entries, and refusing to load it would throw away a perfectly
    good encoder over a head that is simply newer. What `strict=False` must NOT be
    allowed to do is hide a genuine mismatch, so this reports exactly what was
    missing or unexpected and raises if anything OTHER than the order head is
    absent -- a silently half-loaded encoder would train to nonsense.
    """
    missing, unexpected = model.load_state_dict(dict(state_dict), strict=False)
    missing, unexpected = list(missing), list(unexpected)
    unexplained = [k for k in missing if not k.startswith("order_head.")]
    if unexplained or unexpected:
        raise RuntimeError(
            "checkpoint does not match the model: "
            f"missing={unexplained} unexpected={unexpected}"
        )
    return {"missing": missing, "unexpected": unexpected}


if torch is not None:

    class TransformerAllocator(nn.Module):
        """Encoder over [env | UAVs | tasks], then a pointer from tasks to UAVs."""

        def __init__(self, config: AllocatorConfig) -> None:
            super().__init__()
            self.config = config
            d = config.d_model

            # Standardisation buffers: part of the model, so they travel with the
            # checkpoint and inference cannot silently use different statistics.
            self.register_buffer("uav_mean", torch.zeros(config.uav_feature_dim))
            self.register_buffer("uav_std", torch.ones(config.uav_feature_dim))
            self.register_buffer("task_mean", torch.zeros(config.task_feature_dim))
            self.register_buffer("task_std", torch.ones(config.task_feature_dim))
            self.register_buffer("env_mean", torch.zeros(config.env_feature_dim))
            self.register_buffer("env_std", torch.ones(config.env_feature_dim))

            self.uav_proj = nn.Linear(config.uav_feature_dim, d)
            self.task_proj = nn.Linear(config.task_feature_dim, d)
            self.env_proj = nn.Linear(config.env_feature_dim, d)
            # Tells the encoder which of the three kinds each token is; without it
            # a UAV and a task at the same coordinates are indistinguishable.
            self.type_embedding = nn.Embedding(3, d)
            self.input_norm = nn.LayerNorm(d)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=config.n_heads, dim_feedforward=config.ffn_dim,
                dropout=config.dropout, activation=config.activation,
                batch_first=True, norm_first=config.norm_first,
            )
            # nested tensors do not apply to pre-LN layers; saying so explicitly
            # keeps torch from warning about it on every construction.
            self.encoder = nn.TransformerEncoder(
                encoder_layer, config.encoder_layers, enable_nested_tensor=False
            )

            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d, nhead=config.n_heads, dim_feedforward=config.ffn_dim,
                dropout=config.dropout, activation=config.activation,
                batch_first=True, norm_first=config.norm_first,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, config.decoder_layers)

            self.query = nn.Linear(d, d)
            self.key = nn.Linear(d, d)
            self.scale = 1.0 / (math.sqrt(d) * config.pointer_temperature)

            # Order head: one scalar per task, read off the same decoded
            # representation the pointer uses. Ranking needs only a score, and
            # sharing the trunk means ordering and assignment inform each other
            # instead of learning the scenario twice.
            self.order_head = nn.Sequential(
                nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
            )

        # -------------------------------------------------------------- #
        def fit_normalisation(
            self,
            uav_tokens: "torch.Tensor",
            uav_mask: "torch.Tensor",
            task_tokens: "torch.Tensor",
            task_mask: "torch.Tensor",
            env: "torch.Tensor",
        ) -> None:
            """Fit the standardisation buffers on REAL tokens only.

            Padding is exactly zero, so including it would drag every mean toward
            zero by an amount that depends on how full the batch happens to be.
            """
            def stats(x: "torch.Tensor", mask: "torch.Tensor" | None):
                flat = x.reshape(-1, x.shape[-1]) if mask is None else x[mask]
                mean = flat.mean(dim=0)
                std = flat.std(dim=0)
                # A constant feature has std 0; dividing by it produces inf.
                std = torch.where(std < 1e-6, torch.ones_like(std), std)
                return mean, std

            with torch.no_grad():
                m, s = stats(uav_tokens, uav_mask.bool())
                self.uav_mean.copy_(m); self.uav_std.copy_(s)
                m, s = stats(task_tokens, task_mask.bool())
                self.task_mean.copy_(m); self.task_std.copy_(s)
                m, s = stats(env, None)
                self.env_mean.copy_(m); self.env_std.copy_(s)

        # -------------------------------------------------------------- #
        def forward(self, batch: Mapping[str, "torch.Tensor"]) -> AllocatorOutput:
            """-> (pointer logits (B, max_tasks, max_uavs), order scores (B, max_tasks))."""
            uav = (batch["uav_tokens"] - self.uav_mean) / self.uav_std
            task = (batch["task_tokens"] - self.task_mean) / self.task_std
            env = (batch["env"] - self.env_mean) / self.env_std
            uav_mask = batch["uav_mask"].bool()
            task_mask = batch["task_mask"].bool()
            b = uav.shape[0]

            u = self.uav_proj(uav) + self.type_embedding.weight[1]
            t = self.task_proj(task) + self.type_embedding.weight[2]
            e = self.env_proj(env).unsqueeze(1) + self.type_embedding.weight[0]

            tokens = self.input_norm(torch.cat([e, u, t], dim=1))
            env_mask = torch.ones(b, 1, dtype=torch.bool, device=uav.device)
            valid = torch.cat([env_mask, uav_mask, task_mask], dim=1)

            encoded = self.encoder(tokens, src_key_padding_mask=~valid)
            n_uav = uav.shape[1]
            memory = encoded[:, : 1 + n_uav]                # env + UAVs
            memory_valid = valid[:, : 1 + n_uav]
            task_repr = encoded[:, 1 + n_uav :]

            decoded = self.decoder(
                task_repr, memory,
                tgt_key_padding_mask=~task_mask,
                memory_key_padding_mask=~memory_valid,
            )

            q = self.query(decoded)                          # (B, max_tasks, d)
            k = self.key(encoded[:, 1 : 1 + n_uav])          # (B, max_uavs, d)
            logits = torch.bmm(q, k.transpose(1, 2)) * self.scale

            # A padded UAV must never win the softmax, in training or inference.
            logits = logits.masked_fill(~uav_mask[:, None, :], float("-inf"))
            scores = self.order_head(decoded).squeeze(-1)    # (B, max_tasks)
            return AllocatorOutput(logits, scores)

        # -------------------------------------------------------------- #
        @torch.no_grad()
        def allocate(
            self,
            batch: Mapping[str, "torch.Tensor"],
            decode: DecodeConfig | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            """Predict an allocation. Returns (assignment, task_order) as numpy.

            `decode=None` keeps `independent_argmax`, which is what every caller
            written before Stage 7.3-B expects. Production callers pass the
            configured `DecodeConfig`; the default is not silently the good one,
            because a default that changes results depending on when the call site
            was written is worse than an explicit argument.
            """
            self.eval()
            logits, scores = self.forward(batch)
            if self.config.feasibility_masking:
                logits = self._mask_infeasible(logits, batch)
            uav_mask = batch["uav_mask"].bool()
            task_mask = batch["task_mask"].bool()

            if decode is None or decode.mode == "independent_argmax":
                return decode_assignment(logits, uav_mask, task_mask, scores)

            lg = logits.detach().cpu().numpy()
            um = uav_mask.cpu().numpy()
            tm = task_mask.cpu().numpy()
            sc = scores.detach().cpu().numpy()
            n_uav_max, n_task_max = um.shape[1], tm.shape[1]
            batch_size = lg.shape[0]
            assignment = np.zeros((batch_size, n_uav_max, n_task_max), dtype=np.uint8)
            order = np.full((batch_size, n_task_max), -1, dtype=np.int16)
            for b in range(batch_size):
                n_uav = int(um[b].sum())
                n_task = int(tm[b].sum())
                assignment[b] = decode_load_aware(
                    lg[b], um[b], tm[b], n_uav, n_task, decode)
                order[b] = ranks_from_scores(assignment[b], sc[b], n_uav, n_task)
            return assignment, order

        def _mask_infeasible(
            self, logits: "torch.Tensor", batch: Mapping[str, "torch.Tensor"]
        ) -> "torch.Tensor":
            """Mask UAVs that physically cannot carry the parcel.

            Capacity only. Battery feasibility depends on the route and belongs to
            `check_task_feasibility()`, which needs the real UAV and Task objects --
            re-deriving it from tokens would be a second, divergent copy of a rule
            that already exists, which the project forbids.
            """
            capacity = batch["uav_tokens"][..., _UAV_CAPACITY]        # (B, U)
            weight = batch["task_tokens"][..., _TASK_WEIGHT]          # (B, T)
            fits = weight[:, :, None] <= capacity[:, None, :] + 1e-6  # (B, T, U)
            # Never mask a task out completely: if nothing fits, leave the row alone
            # and let the decoder pick its best guess rather than emit -inf * all.
            keep = fits.any(dim=-1, keepdim=True)
            return logits.masked_fill(keep & ~fits, float("-inf"))

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

else:                                                         # pragma: no cover

    class TransformerAllocator:                               # type: ignore[no-redef]
        """Placeholder raised when torch is absent (torch is an optional dep)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "TransformerAllocator needs PyTorch. "
                "Install it with: pip install -r requirements-train.txt"
            )
