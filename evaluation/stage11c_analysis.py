"""
evaluation/stage11c_analysis.py
-------------------------------
Paired analysis for the Stage 11-C end-to-end system evaluation.

Every scenario runs both arms on the same environment, fleet and task set, so the
comparison is paired throughout. Continuous metrics get a paired median delta,
Wilcoxon signed-rank and Cliff's delta; success counts get proportions and
win/tie/loss. p-values are reported, never leaned on -- with n = 120 a tiny and
operationally meaningless difference can be highly significant, which is exactly
the trap the transfer question has to avoid.

The transfer verdict is computed mechanically from thresholds fixed in the
manifest before the split was read, so seeing the numbers cannot move the bar.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage11c_system_final"

#: Operational metrics the transfer question is about, with the direction that
#: counts as better. Fixed before the data was seen.
METRICS = (
    ("tasks_delivered", "higher"),
    ("delivery_rate", "higher"),
    ("task_completion_rate", "higher"),
    ("total_energy_wh", "lower"),
    ("energy_per_task_wh", "lower"),
    ("makespan_s", "lower"),
    ("average_delivery_time_s", "lower"),
    ("deadline_violations", "lower"),
    ("workload_imbalance", "lower"),
    ("stranded_uavs", "lower"),
    ("replans_total", "lower"),
    ("allocator_runtime_ms", "lower"),
    ("planner_runtime_ms_total", "lower"),
    ("total_runtime_ms", "lower"),
)

#: A difference must clear this to count as MATERIAL. 5% of the control arm's
#: median, which is the smallest change anyone would act on operationally.
MATERIAL_RELATIVE = 0.05

__all__ = ["load_pairs", "paired_stats", "classify_transfer", "summarise"]


def load_pairs() -> list[dict[str, Any]]:
    path = RESULT_DIR / "paired_results.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return sorted(rows, key=lambda r: r["ordinal"])


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    greater = sum(int(x > y) for x in a for y in b)
    less = sum(int(x < y) for x in a for y in b)
    return (greater - less) / (len(a) * len(b))


def _magnitude(delta: float) -> str:
    value = abs(delta)
    if value < 0.147:
        return "negligible"
    if value < 0.33:
        return "small"
    if value < 0.474:
        return "medium"
    return "large"


def paired_stats(rows: list[dict[str, Any]], field: str,
                 better: str) -> dict[str, Any]:
    """One metric, paired across arms on identical scenario instances."""
    s1 = np.array([r["arms"]["S1_transformer"].get(field, math.nan)
                   for r in rows], dtype=float)
    s2 = np.array([r["arms"]["S2_greedy"].get(field, math.nan)
                   for r in rows], dtype=float)
    keep = np.isfinite(s1) & np.isfinite(s2)
    s1, s2 = s1[keep], s2[keep]
    if not len(s1):
        return {"field": field, "n": 0}
    delta = s1 - s2                       # transformer minus greedy
    sign = -1.0 if better == "lower" else 1.0
    wins = int(np.sum(sign * delta > 1e-12))
    losses = int(np.sum(sign * delta < -1e-12))
    ties = int(len(delta) - wins - losses)

    out: dict[str, Any] = {
        "field": field, "better": better, "n": int(len(s1)),
        "median_S1": float(np.median(s1)), "median_S2": float(np.median(s2)),
        "mean_S1": float(np.mean(s1)), "mean_S2": float(np.mean(s2)),
        "paired_median_delta": float(np.median(delta)),
        "wins": wins, "ties": ties, "losses": losses,
        "cliffs_delta": float(_cliffs_delta(s1, s2)),
    }
    out["cliffs_magnitude"] = _magnitude(out["cliffs_delta"])
    base = abs(out["median_S2"])
    out["relative_change"] = (out["paired_median_delta"] / base) if base > 1e-12 else math.nan
    improved = sign * out["paired_median_delta"] > 0
    out["material"] = bool(
        improved and base > 1e-12
        and abs(out["relative_change"]) >= MATERIAL_RELATIVE)
    out["material_regression"] = bool(
        (not improved) and base > 1e-12
        and abs(out["relative_change"]) >= MATERIAL_RELATIVE
        and abs(out["paired_median_delta"]) > 1e-12)
    try:
        from scipy.stats import wilcoxon

        if len(delta) >= 10 and np.any(delta != 0):
            out["wilcoxon_p"] = float(wilcoxon(s1, s2).pvalue)
    except Exception:
        pass
    return out


#: Metrics that decide the verdict. Runtime is excluded deliberately: the
#: allocator's inference cost is not an operational delivery outcome, and letting
#: it drive the verdict would answer a different question.
OPERATIONAL = ("tasks_delivered", "delivery_rate", "task_completion_rate",
               "total_energy_wh", "energy_per_task_wh", "makespan_s",
               "average_delivery_time_s", "deadline_violations")
SAFETY = ("stranded_uavs", "deadline_violations")


def classify_transfer(stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """TRANSFER CONFIRMED / PARTIAL / NO OPERATIONAL TRANSFER, mechanically."""
    improved = [f for f in OPERATIONAL if stats.get(f, {}).get("material")]
    regressed = [f for f in OPERATIONAL
                 if stats.get(f, {}).get("material_regression")]
    safety_regressed = [f for f in SAFETY
                        if stats.get(f, {}).get("material_regression")]
    if improved and not regressed and not safety_regressed:
        verdict = "TRANSFER CONFIRMED"
    elif improved:
        verdict = "PARTIAL TRANSFER"
    else:
        verdict = "NO OPERATIONAL TRANSFER"
    return {"verdict": verdict, "materially_improved": improved,
            "materially_regressed": regressed,
            "safety_regressed": safety_regressed,
            "material_threshold_relative": MATERIAL_RELATIVE,
            "note": ("Runtime metrics are deliberately excluded from the verdict: "
                     "allocator inference cost is not a delivery outcome.")}


def summarise(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = rows if rows is not None else load_pairs()
    stats = {field: paired_stats(rows, field, better)
             for field, better in METRICS}
    out: dict[str, Any] = {
        "n_pairs": len(rows),
        "manifest_sha256":
            "29213d1c52d5e83a15438b6ab971b329341c9c77c86797d94a5f35a572b2ffa4",
        "scope": ("allocation transfer under the proved-scope swept-mask "
                  "resource-aware planner; does NOT validate resource Pareto "
                  "dominance under time-indexed dynamic planning"),
        "paired_metrics": stats,
        "transfer": classify_transfer(stats),
    }
    for key in ("fleet_size", "task_count", "fill_ratio"):
        buckets: dict[str, Any] = {}
        for level in sorted({r[key] for r in rows}):
            subset = [r for r in rows if r[key] == level]
            buckets[str(level)] = {
                "n": len(subset),
                **{f: paired_stats(subset, f, b)
                   for f, b in METRICS if f in OPERATIONAL},
            }
        out.setdefault("stratified", {})[key] = buckets
    return out
