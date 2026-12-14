"""Stage 7.3-C: how much of the allocator's performance is actually *learned*.

Stage 7.3-B showed that swapping independent argmax for a load-aware greedy took
the same weights from far worse than the rule baseline to better than it. That
raises an uncomfortable question the paper has to answer before claiming a
learned contribution: **how much of that is the Transformer, and how much is just
load balancing?**

The control that settles it is `uniform` — identical logits on every feasible
UAV, so the decoder keeps its feasibility mask and its load penalty but has no
learned preference at all. If `trained` and `uniform` score alike, the honest
headline is a structured decoder, not a learned allocator.

Read-only: nothing here trains, and no default is changed.

Feature indices used by the non-learning baseline (fixed constants, see
`TASK_TOKEN_FEATURES` / `UAV_TOKEN_FEATURES`):
    task: 3 payload_weight · 4 priority · 5 release_time · 6 deadline
    uav : 5 remaining_capacity_kg
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "LOGIT_SCALINGS",
    "balanced_feasible_greedy",
    "edf_order",
    "normalise_logits",
    "paired_stats",
    "uniform_logits",
]

_TASK_WEIGHT, _TASK_PRIORITY, _TASK_RELEASE, _TASK_DEADLINE = 3, 4, 5, 6
_UAV_CAPACITY = 5

#: How a pointer score can be put on a common scale before the load penalty is
#: subtracted. `raw` is what Stage 7.3-B shipped.
LOGIT_SCALINGS: tuple[str, ...] = ("raw", "log_softmax", "standardized")


def feasible_mask(uav_tokens: np.ndarray, task_tokens: np.ndarray,
                  n_uav: int, n_task: int) -> np.ndarray:
    """(n_task, n_uav) capacity feasibility, the same rule the model masks with."""
    capacity = uav_tokens[:n_uav, _UAV_CAPACITY]
    weight = task_tokens[:n_task, _TASK_WEIGHT]
    fits = weight[:, None] <= capacity[None, :] + 1e-6
    # never strand a task: if nothing fits, everything is allowed and the
    # planner's own battery check is left to reject it later
    return np.where(fits.any(axis=1, keepdims=True), fits, True)


def uniform_logits(n_task: int, n_uav: int, feasible: np.ndarray,
                   shape: tuple[int, int]) -> np.ndarray:
    """Identical score on every feasible UAV: the no-learning control.

    Deliberately does not read the trained logits at all — the point is to show
    what the decoder alone achieves.
    """
    out = np.full(shape, -np.inf, dtype=np.float64)
    out[:n_task, :n_uav] = np.where(feasible, 0.0, -np.inf)
    return out


def normalise_logits(logits: np.ndarray, feasible: np.ndarray,
                     n_task: int, n_uav: int, mode: str) -> np.ndarray:
    """Put pointer scores on a common scale, per task, over feasible UAVs only.

    `raw` leaves them alone, which makes the load penalty's meaning depend on how
    confident a particular checkpoint happens to be — a 2x change in logit spread
    silently halves the effective alpha. The other two remove that coupling.
    """
    if mode not in LOGIT_SCALINGS:
        raise ValueError(f"scaling must be one of {LOGIT_SCALINGS}, got {mode!r}")
    out = np.full_like(logits, -np.inf, dtype=np.float64)
    block = logits[:n_task, :n_uav].astype(np.float64)
    block = np.where(feasible, block, -np.inf)
    if mode == "raw":
        out[:n_task, :n_uav] = block
        return out
    for j in range(n_task):
        row = block[j]
        ok = np.isfinite(row)
        if not ok.any():
            continue
        vals = row[ok]
        if mode == "log_softmax":
            m = vals.max()
            new = vals - m - np.log(np.exp(vals - m).sum())
        else:                                   # standardized
            std = vals.std()
            new = (vals - vals.mean()) / max(float(std), 1e-6)
        row_out = np.full(n_uav, -np.inf)
        row_out[ok] = new
        out[j, :n_uav] = row_out
    return out


def decode(scores: np.ndarray, n_task: int, n_uav: int, alpha: float,
           traversal: str = "margin_desc", shape: tuple[int, int] | None = None
           ) -> np.ndarray:
    """Load-aware greedy over an arbitrary score matrix (task, uav).

    Same rule as `transformer_allocator.decode_load_aware`, restated here so a
    diagnostic can feed it scores the model never produced (uniform, normalised,
    randomly-initialised) without touching the production path.
    """
    rows, cols = shape if shape is not None else (16, 64)
    assignment = np.zeros((rows, cols), dtype=np.uint8)
    order_of_visit = list(range(n_task))
    if traversal == "margin_desc":
        margins = []
        for j in order_of_visit:
            vals = np.sort(scores[j, :n_uav][np.isfinite(scores[j, :n_uav])])
            margins.append(float(vals[-1] - vals[-2]) if vals.size >= 2
                           else (float("inf") if vals.size == 1 else float("-inf")))
        order_of_visit = [j for _, j in sorted(zip((-m for m in margins),
                                                   order_of_visit))]
    load = np.zeros(n_uav)
    for j in order_of_visit:
        row = scores[j, :n_uav] - alpha * load
        u = int(np.argmax(row))
        assignment[u, j] = 1
        load[u] += 1.0
    return assignment


# --------------------------------------------------------------------------- #
# non-learning structured baseline
# --------------------------------------------------------------------------- #
def balanced_feasible_greedy(
    uav_tokens: np.ndarray, task_tokens: np.ndarray, n_uav: int, n_task: int,
    shape: tuple[int, int] = (16, 64),
) -> tuple[np.ndarray, np.ndarray]:
    """A strong, entirely non-learning baseline: balance load among feasible UAVs.

    This exists because comparing a Transformer only against `greedy_nearest` is
    not a fair test. `greedy_nearest` minimises distance and lets queues grow;
    most of the Stage-7.3-B gain came from *balancing*, and any competent
    hand-written rule can balance. If the Transformer cannot beat this, it has
    not earned its place.

    Deterministic and invariant to how tasks are numbered: the priority key is
    (deadline, -priority, release_time) with the task's own id as the final
    tie-break, all of which are task properties rather than array positions.
    Uses no pointer logits and no expert search.
    """
    feasible = feasible_mask(uav_tokens, task_tokens, n_uav, n_task)
    key = [
        (float(task_tokens[j, _TASK_DEADLINE]),
         -float(task_tokens[j, _TASK_PRIORITY]),
         float(task_tokens[j, _TASK_RELEASE]),
         j)
        for j in range(n_task)
    ]
    assignment = np.zeros(shape, dtype=np.uint8)
    load = np.zeros(n_uav)
    for _dl, _pr, _rel, j in sorted(key):
        candidates = np.flatnonzero(feasible[j])
        # least loaded feasible UAV; lowest index breaks exact ties
        u = int(candidates[np.argmin(load[candidates])])
        assignment[u, j] = 1
        load[u] += 1.0
    return assignment, edf_order(assignment, task_tokens, n_uav, n_task)


def edf_order(assignment: np.ndarray, task_tokens: np.ndarray,
              n_uav: int, n_task: int) -> np.ndarray:
    """Earliest-deadline-first inside each queue. No learning involved."""
    order = np.full(assignment.shape[1], -1, dtype=np.int16)
    for u in range(n_uav):
        cols = np.flatnonzero(assignment[u, :n_task])
        if not len(cols):
            continue
        keys = [(float(task_tokens[j, _TASK_DEADLINE]), int(j)) for j in cols]
        for rank, (_dl, j) in enumerate(sorted(keys)):
            order[j] = rank
    return order


def index_order(assignment: np.ndarray, n_uav: int, n_task: int) -> np.ndarray:
    """Queue by ascending task index -- the no-order-head control."""
    order = np.full(assignment.shape[1], -1, dtype=np.int16)
    for u in range(n_uav):
        for rank, j in enumerate(np.flatnonzero(assignment[u, :n_task])):
            order[j] = rank
    return order


# --------------------------------------------------------------------------- #
# paired statistics
# --------------------------------------------------------------------------- #
def paired_stats(a: Sequence[float], b: Sequence[float],
                 n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """Paired comparison of two methods over the SAME scenarios.

    Means alone hide everything that matters here: a handful of scenarios with a
    200-Wh deadline penalty can move a mean while the method loses on most
    instances. Win/loss counts, a paired bootstrap CI and Wilcoxon say whether a
    difference is real; Cliff's delta says whether it is large.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"paired inputs must match: {x.shape} vs {y.shape}")
    d = x - y                                   # negative => x (first) is better
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    wins = int((d < -1e-9).sum())               # first method cheaper
    losses = int((d > 1e-9).sum())
    ties = int(d.size - wins - losses)
    # Cliff's delta on the paired differences: how often is one below the other
    cliff = (losses - wins) / d.size

    out = {
        "n": int(d.size),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "wins_first_better": wins,
        "ties": ties,
        "losses_first_worse": losses,
        "bootstrap_ci95_mean_diff": [float(lo), float(hi)],
        "significant_at_95": bool(hi < 0.0 or lo > 0.0),
        "cliffs_delta": float(cliff),
    }
    try:
        from scipy.stats import wilcoxon

        nonzero = d[np.abs(d) > 1e-12]
        if nonzero.size:
            stat, pval = wilcoxon(nonzero)
            out["wilcoxon_stat"] = float(stat)
            out["wilcoxon_p"] = float(pval)
        else:
            out["wilcoxon_p"] = 1.0
    except ImportError:                          # pragma: no cover
        out["wilcoxon_p"] = None
        out["wilcoxon_note"] = "scipy unavailable (requirements-dev)"
    return out
