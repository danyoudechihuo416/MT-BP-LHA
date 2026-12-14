"""
evaluation/stage14_statistics.py
--------------------------------
Stage 14 paired statistics and the frozen transfer verdict.

Per metric: both arms' mean and median, the paired difference, wins/ties/losses,
a paired Wilcoxon test and Cliff's delta -- **per city and pooled**. City-level
heterogeneity is never hidden behind a pooled mean, because the whole question
is whether an effect measured on synthetic maps survives on three different real
ones.

The verdict categories were frozen in the protocol before any result was read,
and they are defined by the PRINCIPAL PATTERN -- better balance and timeliness,
possibly at higher energy per delivered task -- not by any numeric threshold and
not by the Transformer winning everything.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage14_real_city"

#: `higher_is_better` decides the direction of "win". Getting one of these
#: backwards would silently invert a conclusion, so they are explicit.
METRICS: dict[str, bool] = {
    "task_completion_rate_assigned": True,
    "workload_imbalance": False,
    "average_delivery_time_s": False,
    "deadline_violations": False,
    "deadline_violation_rate": False,
    "makespan_s": False,
    "energy_per_task_wh": False,
    "energy_per_assigned_task_wh": False,
    "total_energy_wh": False,
    # diagnostic only -- never a cross-allocator completion claim
    "attempt_success_rate": True,
}

#: Protocol section 10-E asked for LATENESS. `evaluation/metrics.py` does not
#: emit it, and computing it here would be a second, parallel scoring path --
#: exactly what CLAUDE.md rule 7 forbids. It is therefore recorded as
#: UNAVAILABLE rather than invented, and deadline adherence is carried by
#: `deadline_violations` and `deadline_violation_rate`, which the authoritative
#: module does emit.
UNAVAILABLE_METRICS = {
    "lateness_s": ("not emitted by evaluation/metrics.py::episode_metrics; "
                   "not recomputed here, because a second scoring path is how "
                   "a paper becomes unreproducible (CLAUDE.md rule 7). "
                   "Deadline adherence is reported via deadline_violations and "
                   "deadline_violation_rate."),
}

PRINCIPAL = ("workload_imbalance", "average_delivery_time_s",
             "deadline_violations")

__all__ = ["analyse", "cliffs_delta", "wilcoxon_signed_rank"]


def cliffs_delta(a: list[float], b: list[float]) -> float:
    """P(a>b) - P(a<b). Sign convention: positive means `a` is LARGER."""
    if not a or not b:
        return 0.0
    greater = sum(1 for x, y in zip(a, b) if x > y)
    less = sum(1 for x, y in zip(a, b) if x < y)
    return (greater - less) / len(a)


def _magnitude(delta: float) -> str:
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def wilcoxon_signed_rank(a: list[float], b: list[float]) -> dict[str, Any]:
    """Paired Wilcoxon. Uses scipy when available; otherwise reports why not.

    A missing p-value is reported as missing rather than replaced by a normal
    approximation dressed up as the same test.
    """
    pairs = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    diffs = [x - y for x, y in pairs if x != y]
    if not diffs:
        return {"statistic": None, "p_value": None, "n_nonzero": 0,
                "note": "every pair is tied"}
    try:
        from scipy.stats import wilcoxon

        stat, p = wilcoxon([x for x, y in pairs], [y for x, y in pairs],
                           zero_method="wilcox", alternative="two-sided")
        return {"statistic": float(stat), "p_value": float(p),
                "n_nonzero": len(diffs), "method": "scipy.stats.wilcoxon"}
    except Exception as error:                        # pragma: no cover - env
        return {"statistic": None, "p_value": None, "n_nonzero": len(diffs),
                "note": f"scipy unavailable: {type(error).__name__}"}


def _paired(records: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    a: list[float] = []
    b: list[float] = []
    for r in records:
        arms = r.get("arms")
        if not arms:
            continue
        x = arms["A_transformer"].get(metric)
        y = arms["B_greedy"].get(metric)
        if x is None or y is None:
            continue
        a.append(float(x))
        b.append(float(y))
    if not a:
        return {"n": 0, "note": "metric absent from every record"}

    higher_better = METRICS[metric]
    if higher_better:
        wins = sum(1 for x, y in zip(a, b) if x > y)
        losses = sum(1 for x, y in zip(a, b) if x < y)
    else:
        wins = sum(1 for x, y in zip(a, b) if x < y)
        losses = sum(1 for x, y in zip(a, b) if x > y)
    ties = len(a) - wins - losses
    delta = cliffs_delta(a, b)
    return {
        "n": len(a),
        "transformer_mean": sum(a) / len(a),
        "transformer_median": sorted(a)[len(a) // 2],
        "greedy_mean": sum(b) / len(b),
        "greedy_median": sorted(b)[len(b) // 2],
        "paired_mean_difference": sum(x - y for x, y in zip(a, b)) / len(a),
        "wins": wins, "ties": ties, "losses": losses,
        "higher_is_better": higher_better,
        "cliffs_delta": delta,
        "cliffs_magnitude": _magnitude(delta),
        "cliffs_sign_convention": "positive = Transformer LARGER",
        "wilcoxon": wilcoxon_signed_rank(a, b),
    }


def _favours_transformer(stats: dict[str, Any]) -> bool | None:
    """Did the Transformer win this metric on the paired count?"""
    if not stats or stats.get("n", 0) == 0:
        return None
    if stats["wins"] == stats["losses"]:
        return None
    return stats["wins"] > stats["losses"]


def analyse(path: Path | None = None) -> dict[str, Any]:
    source = path or (RESULT_DIR / "formal.jsonl")
    rows = [json.loads(l) for l in source.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    usable = [r for r in rows if r.get("arms")]
    refused = [r for r in rows if r.get("refused")]
    errored = [r for r in rows if r.get("error")]

    per_city: dict[str, Any] = {}
    for city in ("shenzhen", "chongqing", "shanghai"):
        subset = [r for r in usable if r["city"] == city]
        per_city[city] = {
            "n_paired": len(subset),
            "metrics": {m: _paired(subset, m) for m in METRICS},
        }
    pooled = {m: _paired(usable, m) for m in METRICS}

    # --- the frozen verdict ------------------------------------------------ #
    # The principal pattern is BALANCE + TIMELINESS. Energy is allowed to be
    # worse -- C1R's own result had it worse -- so it is NOT part of the test,
    # only of the description.
    city_verdicts: dict[str, Any] = {}
    for city, block in per_city.items():
        favoured = {m: _favours_transformer(block["metrics"][m])
                    for m in PRINCIPAL}
        holds = all(v is True for v in favoured.values())
        partly = any(v is True for v in favoured.values())
        city_verdicts[city] = {
            "principal_metrics": favoured,
            "principal_pattern_holds": holds,
            "any_principal_effect": partly,
        }

    holds_everywhere = all(v["principal_pattern_holds"]
                           for v in city_verdicts.values())
    anywhere = any(v["any_principal_effect"] for v in city_verdicts.values())
    verdict = ("STRONG_TRANSFER" if holds_everywhere
               else "PARTIAL_TRANSFER" if anywhere
               else "NO_TRANSFER")

    correctness = {
        "path_validity_rate": None,
        "reserve_violations": sum(
            int(r["arms"][arm].get("battery_violations", 0) or 0)
            for r in usable for arm in ("A_transformer", "B_greedy")),
        "budget_exhausted_legs": sum(
            int(r["arms"][arm]["planner_outcomes"]["budget_exhausted"])
            for r in usable for arm in ("A_transformer", "B_greedy")),
        "no_path_legs": sum(
            int(r["arms"][arm]["planner_outcomes"]["no_path"])
            for r in usable for arm in ("A_transformer", "B_greedy")),
        "note": ("budget_exhausted and no_path are DISTINCT; neither is "
                 "infeasibility. Reported as a system interaction, and no "
                 "scenario was dropped for having them."),
    }

    return {
        "stage": "14 paired statistics",
        "n_rows": len(rows), "n_paired": len(usable),
        "n_refused": len(refused), "n_errored": len(errored),
        "refused": [{"ordinal": r["ordinal"], "city": r["city"],
                     "reason": r["refused"][:160]} for r in refused],
        "errored": [{"ordinal": r["ordinal"], "city": r["city"],
                     "error": r["error"][:160]} for r in errored],
        "unavailable_metrics": UNAVAILABLE_METRICS,
        "per_city": per_city,
        "pooled": pooled,
        "city_verdicts": city_verdicts,
        "verdict": verdict,
        "verdict_rule": {
            "principal_pattern": ("better balance and timeliness; energy per "
                                  "delivered task is allowed to be worse"),
            "principal_metrics": list(PRINCIPAL),
            "STRONG_TRANSFER": "the principal pattern holds in all three cities",
            "PARTIAL_TRANSFER": "some effects transfer, or effects are city-dependent",
            "NO_TRANSFER": "the principal pattern is not reproduced",
            "success_is_not": "the Transformer winning every metric",
        },
        "correctness": correctness,
    }
