"""
transformer/heuristic_network.py
--------------------------------
`h_theta(s, g)`: the learned cost-to-go for BP-LHA*.

Stage      : 9-A
Status     : IMPLEMENTED (compact model).

Why this is an MLP and not a Transformer
----------------------------------------
The package is called `transformer/` because Transformer 1 lives next door, not
because every learned component here has to be one. Stage 9-A's input is 32
low-dimensional structured scalars -- position, goal delta, energy, payload,
heading, wind, risk, clearance -- with no sequence and no set structure for
attention to exploit.

The binding constraint is inference cost, not capacity. Stage 10 calls this once
per expanded node, and Stage 8.5 measured the corrected search expanding ~23 000
nodes per query. A heuristic that is 5 % more accurate and 10x slower to evaluate
makes the search worse, so the model is deliberately small: ~70 k parameters
against the Stage 7 allocator's ~11.6 M, i.e. about 0.6 %.

The local 5x5x5 occupancy patch stays in the dataset and out of this model. It is
125 extra inputs for a marginal accuracy gain, and it is reserved for a Model-B
ablation once Stage 10 has told us what an expansion is actually worth.

Output
------
One non-negative scalar. Never an action, never a voxel, never a path -- a
heuristic that predicts where to go is a policy, and a policy inside A* is a
different algorithm with different guarantees.

Non-negativity is enforced with `softplus`, not `relu`: a cost-to-go of exactly
zero only occurs at the goal, and a hard zero region gives the optimiser dead
gradients across the whole near-goal population, which is where the heuristic
matters most.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "HeuristicNetworkConfig",
    "CompactHeuristicNetwork",
    "FeatureNormalizer",
    "build_network",
    "count_parameters",
]


@dataclass(frozen=True)
class HeuristicNetworkConfig:
    """`heuristic_network.stage9a` in YAML."""

    input_dim: int = 32
    hidden_dim: int = 128
    residual_blocks: int = 2
    dropout: float = 0.05
    activation: str = "gelu"
    output_activation: str = "softplus"

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], input_dim: int | None = None
    ) -> "HeuristicNetworkConfig":
        block = dict((cfg.get("heuristic_network", {}) or {}).get("stage9a", {}) or {})
        defaults = cls()
        return cls(
            input_dim=int(input_dim if input_dim is not None
                          else block.get("input_dim", defaults.input_dim)),
            hidden_dim=int(block.get("hidden_dim", defaults.hidden_dim)),
            residual_blocks=int(block.get("residual_blocks",
                                          defaults.residual_blocks)),
            dropout=float(block.get("dropout", defaults.dropout)),
            activation=str(block.get("activation", defaults.activation)),
            output_activation=str(block.get("output_activation",
                                            defaults.output_activation)),
        )


@dataclass
class FeatureNormalizer:
    """Per-feature standardisation, fitted on TRAIN ONLY.

    Kept as a plain dataclass so it can be built, checked and serialised without
    torch. `fit()` takes one array and has no split argument, which is
    deliberate: a normaliser that could be handed a validation split is one that
    eventually is. The caller passes train features or nothing.

    Constant columns keep `std = 1`. Dividing by a near-zero std turns a feature
    that carries no information into one that dominates the input scale.
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray, eps: float = 1e-6) -> "FeatureNormalizer":
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"expected (N, F) features, got {values.shape}")
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std = np.where(std < eps, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, features: np.ndarray) -> np.ndarray:
        return ((np.asarray(features, dtype=np.float32) - self.mean)
                / self.std).astype(np.float32)

    def as_dict(self) -> dict[str, list[float]]:
        return {"mean": [float(v) for v in self.mean],
                "std": [float(v) for v in self.std]}

    @classmethod
    def from_dict(cls, blob: Mapping[str, Sequence[float]]) -> "FeatureNormalizer":
        return cls(mean=np.asarray(blob["mean"], dtype=np.float32),
                   std=np.asarray(blob["std"], dtype=np.float32))


def count_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _torch():
    try:
        import torch
    except ImportError as error:                          # pragma: no cover
        raise ImportError(
            "PyTorch is required for the heuristic network.\n"
            "  install it with:  pip install -r requirements-train.txt"
        ) from error
    return torch


def build_network(config: HeuristicNetworkConfig) -> "CompactHeuristicNetwork":
    return CompactHeuristicNetwork(config)


class _Lazy:
    """Defers the `nn.Module` definition until torch is importable.

    The regression environment has no torch on purpose, and importing this
    module must not fail there -- `FeatureNormalizer` and the config are checked
    without a GPU.
    """


def _define():
    torch = _torch()
    import torch.nn as nn

    class _ResidualBlock(nn.Module):
        def __init__(self, dim: int, dropout: float, activation: nn.Module) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim)
            self.fc2 = nn.Linear(dim, dim)
            self.act = activation
            self.drop = nn.Dropout(dropout)

        def forward(self, x):                              # noqa: ANN001, ANN201
            h = self.norm(x)
            h = self.fc2(self.drop(self.act(self.fc1(h))))
            return x + h

    class CompactHeuristicNetwork(nn.Module):
        """32 -> hidden -> residual blocks -> 1 non-negative scalar."""

        def __init__(self, config: HeuristicNetworkConfig) -> None:
            super().__init__()
            self.config = config
            activation = {"gelu": nn.GELU(), "relu": nn.ReLU(),
                          "silu": nn.SiLU()}.get(config.activation)
            if activation is None:
                raise ValueError(f"unknown activation {config.activation!r}")
            if config.output_activation not in ("softplus", "relu"):
                raise ValueError(
                    f"output_activation must be softplus or relu, got "
                    f"{config.output_activation!r}")

            self.input = nn.Linear(config.input_dim, config.hidden_dim)
            self.act = activation
            self.blocks = nn.ModuleList([
                _ResidualBlock(config.hidden_dim, config.dropout, activation)
                for _ in range(config.residual_blocks)
            ])
            self.head_norm = nn.LayerNorm(config.hidden_dim)
            self.head = nn.Linear(config.hidden_dim, 1)
            # Start near zero so the first predictions are small positive costs
            # rather than whatever the initialisation happened to produce; the
            # target distribution is strictly non-negative and starting on the
            # wrong side of softplus wastes the first epochs.
            nn.init.zeros_(self.head.bias)
            nn.init.normal_(self.head.weight, std=0.01)

        def forward(self, features):                       # noqa: ANN001, ANN201
            h = self.act(self.input(features))
            for block in self.blocks:
                h = block(h)
            raw = self.head(self.head_norm(h)).squeeze(-1)
            if self.config.output_activation == "softplus":
                return torch.nn.functional.softplus(raw)
            return torch.relu(raw)

        @torch.no_grad()
        def predict(self, features):                       # noqa: ANN001, ANN201
            """Inference path used by Stage 10. Always eval, always no-grad."""
            was_training = self.training
            self.eval()
            out = self.forward(features)
            if was_training:
                self.train()
            return out

    return CompactHeuristicNetwork


def __getattr__(name: str):                                # noqa: ANN202
    """Materialise `CompactHeuristicNetwork` on first access."""
    if name == "CompactHeuristicNetwork":
        cls = _define()
        globals()["CompactHeuristicNetwork"] = cls
        return cls
    raise AttributeError(name)
