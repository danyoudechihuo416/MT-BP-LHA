"""
evaluation/stage11c1r_analysis.py
---------------------------------
Analysis for Stage 11-C1R, the defect-corrected replication of Stage 11-C1.

Two questions, deliberately answered in this order:

1. **Did the fix work?** Anchor health and planner behaviour per leg, with the
   return leg broken out, because that is where the C1 defect lived. If the
   answer is no, the allocation numbers below mean as little as C1's did.
2. **Does the allocator's advantage transfer?** The same paired protocol as C1,
   reusing `stage11c_analysis` verbatim rather than restating it -- a second
   scoring path is how a result stops being reproducible.

The C1-versus-C1R comparison is **descriptive only**. The two cohorts are
different splits with different scenarios; pairing them statistically would
invent a correspondence that does not exist. It is here to quantify the
practical impact of the defect, not to test a hypothesis.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.stage11c_analysis import (METRICS, OPERATIONAL, classify_transfer,
                                          paired_stats)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage11c1r_system_final"
C1_PRESERVED = (PROJECT_ROOT / "experiments" / "results"
                / "stage11c1_preserved_result.json")
MANIFEST_SHA256 = ("ec08e756c1358815d13c61cd30180703aff1cdb291393940ddc2634"
                   "86c4d2257")

__all__ = ["load_pairs", "anchor_health", "defect_impact", "summarise"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_pairs() -> list[dict[str, Any]]:
    rows = _read_jsonl(RESULT_DIR / "paired_results.jsonl")
    for row in rows:
        for arm in row["arms"].values():
            _add_comparable_denominator(arm)
    return sorted(rows, key=lambda r: r["ordinal"])


def _add_comparable_denominator(arm: dict[str, Any]) -> None:
    """Add `delivered_per_assigned`, whose denominator is the same in both arms.

    `episode_metrics()` defines `total = len(missions)` -- the missions an arm
    ATTEMPTED -- so `delivery_rate` and `task_completion_rate` are conditional on
    attempting, and an arm that attempts fewer tasks scores a flattering rate.
    Measured here: both arms assign all 2 400 tasks and 0 go unassigned, yet the
    recorded denominators are 2 373 and 2 308.

    `episode_metrics()` is not touched -- rule 7 -- and this ratio is not a second
    scoring path: it is two already-recorded integers divided with the
    denominator stated. It is REPORTED ONLY and deliberately kept out of the
    frozen verdict rule, which was fixed before any of this data existed.
    """
    delivered = float(arm.get("tasks_delivered", 0.0))
    assigned = float(arm.get("assigned_count", 0) or 0)
    arm["missions_attempted"] = float(arm.get("tasks_total", 0.0))
    arm["delivered_per_assigned"] = (delivered / assigned) if assigned else float("nan")


# --------------------------------------------------------------------------- #
# 1. did the fix work?
# --------------------------------------------------------------------------- #
def anchor_health() -> dict[str, Any]:
    """Per-leg anchor and search behaviour across all 240 episodes.

    Reported separately for delivery and return legs. An aggregate alone would
    have looked acceptable in C1 too: outbound legs were always fine, and it was
    the depot-goal return leg that got the degenerate anchor.
    """
    rows = _read_jsonl(RESULT_DIR / "leg_diagnostics.jsonl")
    legs = [leg for row in rows for leg in row["legs"]]
    if not legs:
        return {"n_legs": 0}

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        expanded = np.array([leg["expanded"] for leg in subset], dtype=float)
        settled = np.array([leg["anchor_settled_states"] for leg in subset],
                           dtype=float)
        builds = [leg["anchor_build_s"] for leg in subset
                  if leg["anchored"] and not leg["anchor_cache_hit"]]
        return {
            "n": len(subset),
            "median_expanded": float(np.median(expanded)),
            "p95_expanded": float(np.percentile(expanded, 95)),
            "max_expanded": float(expanded.max()),
            "budget_exhausted": int(sum(leg["budget_exhausted"]
                                        for leg in subset)),
            "budget_exhausted_rate": float(
                sum(leg["budget_exhausted"] for leg in subset) / len(subset)),
            "success_rate": float(sum(leg["success"] for leg in subset)
                                  / len(subset)),
            "min_anchor_settled_states": float(settled.min()),
            "median_anchor_settled_states": float(np.median(settled)),
            # Only an ANCHORED leg can have a degenerate anchor. An
            # unresolvable goal records 0 settled states because no anchor was
            # built, and counting those was what first read as a persisting
            # pathology.
            "unanchored": int(sum(1 for leg in subset if not leg["anchored"])),
            "degenerate_anchors": int(sum(
                1 for leg in subset
                if leg["anchored"] and leg["anchor_settled_states"] <= 1)),
            "snapped_rate": float(sum(leg["snapped"] for leg in subset)
                                  / len(subset)),
            "anchor_goal_mismatches": int(sum(
                1 for leg in subset if not leg["anchor_goal_matches_resolved"])),
            "infinite_h_start": int(sum(
                1 for leg in subset if leg["anchored"]
                and not math.isfinite(leg["h_a1_start"]))),
            "infinite_h_start_but_solved": int(sum(
                1 for leg in subset if leg["anchored"]
                and not math.isfinite(leg["h_a1_start"]) and leg["success"])),
            "anchor_builds": len(builds),
            "anchor_cache_hit_rate": float(
                1.0 - len(builds) / len(subset)),
            "median_anchor_build_s": float(np.median(builds or [0.0])),
            "total_anchor_build_s": float(sum(leg["anchor_build_s"]
                                              for leg in subset)),
            "median_search_s": float(np.median([leg["search_s"]
                                                for leg in subset])),
            "total_search_s": float(sum(leg["search_s"] for leg in subset)),
        }

    per_arm = {}
    for arm in sorted({row["arm"] for row in rows}):
        subset = [leg for row in rows if row["arm"] == arm for leg in row["legs"]]
        per_arm[arm] = {"all": block(subset),
                        "outbound": block([l for l in subset if l["carrying"]]),
                        "return": block([l for l in subset if not l["carrying"]])}

    combined = {"all": block(legs),
                "outbound": block([l for l in legs if l["carrying"]]),
                "return": block([l for l in legs if not l["carrying"]])}
    combined["verdict"] = (
        "PATHOLOGY REMOVED" if (combined["return"]["budget_exhausted_rate"] < 0.05
                                and combined["all"]["degenerate_anchors"] == 0
                                and combined["all"]["anchor_goal_mismatches"] == 0
                                and combined["all"]["infinite_h_start_but_solved"]
                                == 0)
        else "PATHOLOGY PERSISTS")
    return {"n_legs": len(legs), "combined": combined, "per_arm": per_arm}


# --------------------------------------------------------------------------- #
# 2. what the defect actually cost -- DESCRIPTIVE ONLY
# --------------------------------------------------------------------------- #
def defect_impact(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Old C1 against C1R, side by side. Different cohorts; NOT paired.

    C1 ran [41000, 41120) and C1R runs [43300, 43420). The scenarios differ, so
    no test statistic is computed and none should be: this is a
    magnitude-of-impact statement, not a hypothesis test.

    Both sides go through the SAME `paired_stats`, recomputed from each split's
    raw records. Quoting C1's published medians here instead would introduce a
    second scoring path for the sake of a table.
    """
    from evaluation.stage11c_analysis import load_pairs as load_c1_pairs

    rows = rows if rows is not None else load_pairs()
    out: dict[str, Any] = {
        "comparison_type": "DESCRIPTIVE ONLY -- different splits, NOT paired",
        "why_not_paired": ("C1 and C1R are disjoint scenario cohorts; pairing "
                           "them would invent a correspondence that does not "
                           "exist"),
        "old_c1": {"split": [41000, 41120], "commit": "979fcb0",
                   "status": ("PAIRED_COMPARISON_VALID BUT "
                              "FINAL_PLANNER_IMPLEMENTATION_DEFECT_PRESENT")},
        "c1r": {"split": [43300, 43420], "manifest_sha256": MANIFEST_SHA256},
    }
    try:
        old_rows = load_c1_pairs()
    except Exception as error:                       # pragma: no cover
        out["old_c1_unavailable"] = str(error)
        return out

    fields = [f for f, _ in METRICS] + ["planning_ms_total"]
    table = {}
    for field in fields:
        better = dict(METRICS).get(field, "lower")
        old = paired_stats(old_rows, field, better)
        fresh = paired_stats(rows, field, better)
        if not old.get("n") or not fresh.get("n"):
            continue
        table[field] = {
            "c1_median_S1": old["median_S1"], "c1_median_S2": old["median_S2"],
            "c1r_median_S1": fresh["median_S1"],
            "c1r_median_S2": fresh["median_S2"],
        }
    out["n_c1"] = len(old_rows)
    out["n_c1r"] = len(rows)
    out["side_by_side"] = table
    return out


# --------------------------------------------------------------------------- #
def summarise(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = rows if rows is not None else load_pairs()
    stats = {field: paired_stats(rows, field, better) for field, better in METRICS}
    return {
        "stage": "11-C1R",
        "n_pairs": len(rows),
        "manifest_sha256": MANIFEST_SHA256,
        "supersedes_for_paper": {"stage": "11-C1", "commit": "979fcb0",
                                 "retained_as": "provenance only"},
        "scope": ("allocation transfer under the proved-scope swept-mask "
                  "resource-aware planner with the CORRECTED A1 anchor; does "
                  "NOT validate resource Pareto dominance under time-indexed "
                  "dynamic planning"),
        "anchor_health": anchor_health(),
        "paired_metrics": stats,
        "reported_only": {
            "note": ("delivery_rate / task_completion_rate use "
                     "`total = len(missions)`, the ATTEMPTED count, which "
                     "differs between arms; delivered_per_assigned shares one "
                     "denominator. Reported, never fed to the frozen verdict."),
            "delivered_per_assigned": paired_stats(rows, "delivered_per_assigned",
                                                   "higher"),
            "missions_attempted": paired_stats(rows, "missions_attempted",
                                               "higher"),
        },
        "transfer": classify_transfer(stats),
        "defect_impact": defect_impact(rows),
        "stratified": {
            key: {str(level): {"n": len([r for r in rows if r[key] == level]),
                               **{f: paired_stats([r for r in rows
                                                   if r[key] == level], f, b)
                                  for f, b in METRICS if f in OPERATIONAL}}
                  for level in sorted({r[key] for r in rows})}
            for key in ("fleet_size", "task_count", "fill_ratio")
        },
    }
