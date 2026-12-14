"""
evaluation/stage10b_analysis.py
-------------------------------
Formal aggregation and guardrail evaluation for the Stage 10-B2 sweep.

Stage      : 10-B2 fresh validation.
Status     : IMPLEMENTED.

Metric semantics are the corrected Stage 10-B1 ones and are not reinterpreted
here:

* `path_validity_rate`  -- of the paths a method RETURNED, how many are legal.
* `solve_rate_400k`     -- method AND budget. Not feasibility: nobody proved no
                           route exists for a budget-exhausted scenario.
* `optimality_gap`      -- only over scenarios the method solved, against the
                           frozen exact `J*_battery`.

Runtime is reported over ALL scenarios by default. Dropping budget exhaustions
would flatter exactly the methods that failed on the expensive scenarios, so
`median_runtime_all_s` is primary and the solved-only figure is secondary. The
common-solved subset is reported alongside every conditional mean, because
different solve rates make conditional means incomparable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "logs" / "stage10b_candidates"

__all__ = ["load_all", "method_metrics", "apply_guardrail"]


def load_reference() -> dict[int, float]:
    from evaluation.stage10b_reference_canonical import parse_complete_records

    path = (PROJECT_ROOT / "experiments" / "results"
            / "stage10b_validation_reference_canonical.jsonl")
    records, _ = parse_complete_records(path)
    return {r["ordinal"]: float(r["j_star_battery"]) for r in records}


def load_all() -> dict[str, dict[int, dict[str, Any]]]:
    from evaluation.stage10b_validation_manifest import CANDIDATES

    out: dict[str, dict[int, dict[str, Any]]] = {}
    for candidate in CANDIDATES:
        path = RESULT_DIR / f"{candidate.method_id}.jsonl"
        rows: dict[int, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[record["ordinal"]] = record
        out[candidate.method_id] = rows
    return out


def method_metrics(records: dict[int, dict[str, Any]], reference: dict[int, float],
                   common: set[int] | None = None) -> dict[str, Any]:
    values = list(records.values())
    solved = [r for r in values if r["success"]]
    runtime_all = np.array([r["wall_s"] for r in values])
    returned = [r for r in values if r["success"]]
    validated = [r for r in returned if r.get("path_validated")]

    gaps = np.array([(r["cost"] - reference[r["ordinal"]])
                     / reference[r["ordinal"]] * 100.0 for r in solved])
    out: dict[str, Any] = {
        "records": len(values),
        "path_validity_rate": (len(validated) / len(returned)) if returned else 1.0,
        "solve_rate_400k": len(solved) / len(values),
        "budget_exhausted": len(values) - len(solved),
        "median_runtime_all_s": float(np.median(runtime_all)),
        "mean_runtime_all_s": float(runtime_all.mean()),
        "median_runtime_solved_s": (float(np.median([r["wall_s"] for r in solved]))
                                    if solved else math.nan),
        "mean_gap_pct": float(gaps.mean()) if len(gaps) else math.nan,
        "p95_gap_pct": float(np.percentile(gaps, 95)) if len(gaps) else math.nan,
        "max_gap_pct": float(gaps.max()) if len(gaps) else math.nan,
        "median_expansions_all": float(np.median([r["expanded"] for r in values])),
        "median_generated_all": float(np.median([r["generated"] for r in values])),
    }
    if common:
        subset = [records[o] for o in sorted(common)]
        sub_gaps = np.array([(r["cost"] - reference[r["ordinal"]])
                             / reference[r["ordinal"]] * 100.0 for r in subset])
        out["common_solved"] = {
            "n": len(subset),
            "median_runtime_s": float(np.median([r["wall_s"] for r in subset])),
            "mean_runtime_s": float(np.mean([r["wall_s"] for r in subset])),
            "median_expansions": float(np.median([r["expanded"] for r in subset])),
            "mean_gap_pct": float(sub_gaps.mean()),
            "p95_gap_pct": float(np.percentile(sub_gaps, 95)),
            "max_gap_pct": float(sub_gaps.max()),
        }
    fr = [r["frontier"] for r in values if "frontier" in r]
    if fr:
        out["frontier"] = {
            "median_labels_admitted": float(np.median([f["labels_admitted"] for f in fr])),
            "median_labels_generated": float(np.median([f["labels_generated"] for f in fr])),
            "median_dominance_pruned": float(np.median([f["labels_dominance_pruned"] for f in fr])),
            "median_states_multi_label": float(np.median([f["states_with_multiple_labels"] for f in fr])),
            "mean_labels_per_state": float(np.mean([f["labels_per_state_mean"] for f in fr])),
            "max_labels_per_state": int(max(f["labels_per_state_max"] for f in fr)),
            "median_memory_proxy": float(np.median([f["memory_proxy"] for f in fr])),
        }
    pv = [r["provider"] for r in values if "provider" in r]
    if pv:
        def total(key: str) -> float:
            return float(np.median([p.get(key, 0) for p in pv]))
        out["learned"] = {
            "median_states_requested": total("states_requested"),
            "median_states_predicted": total("states_predicted"),
            "median_forward_calls": total("forward_calls"),
            "median_cache_hits": total("cache_hits"),
            "median_feature_seconds": total("feature_seconds"),
            "median_network_seconds": total("network_seconds"),
            "median_provider_seconds": total("total_seconds"),
        }
    fo = [r["focal"] for r in values if "focal" in r]
    if fo and isinstance(fo[0], dict):
        keys = [k for k in fo[0] if isinstance(fo[0][k], (int, float))]
        out["focal"] = {f"median_{k}": float(np.median([f.get(k, 0) for f in fo]))
                        for k in keys}
    return out


def apply_guardrail(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The frozen guardrail. Never relaxed; a no-selection verdict is a result."""
    from evaluation.stage10b_validation_manifest import CANDIDATES, GUARDRAIL

    eligible = {c.method_id: c for c in CANDIDATES
                if c.kind in GUARDRAIL["eligible_kinds"]}
    passing = []
    for method_id, candidate in eligible.items():
        m = metrics[method_id]
        checks = {
            "path_validity_rate": m["path_validity_rate"] >= GUARDRAIL["path_validity_rate"],
            "solve_rate_400k": m["solve_rate_400k"] >= GUARDRAIL["solve_rate_400k"],
            "mean_gap_pct": m["mean_gap_pct"] <= GUARDRAIL["mean_gap_pct"],
            "p95_gap_pct": m["p95_gap_pct"] <= GUARDRAIL["p95_gap_pct"],
            "max_gap_pct": m["max_gap_pct"] <= GUARDRAIL["max_gap_pct"],
        }
        if all(checks.values()):
            passing.append((method_id, candidate, m))
    if not passing:
        return {"selected": None, "passing": [],
                "verdict": ("NO OPERATING POINT SATISFIED THE STAGE10-B2 "
                            "PREREGISTERED QUALITY GUARDRAIL")}
    best = min(passing, key=lambda item: item[2][GUARDRAIL["primary_metric"]])
    floor = best[2][GUARDRAIL["primary_metric"]]
    tied = [item for item in passing
            if item[2][GUARDRAIL["primary_metric"]]
            <= floor * (1.0 + GUARDRAIL["tie_break_relative"])]
    tied.sort(key=lambda item: (item[1].weight, item[1].lam, item[1].method_id))
    return {"selected": tied[0][0], "passing": [i[0] for i in passing],
            "tied_within_3pct": [i[0] for i in tied],
            "verdict": "PASS"}
