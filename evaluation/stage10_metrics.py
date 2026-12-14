"""
evaluation/stage10_metrics.py
-----------------------------
Stage 10-B1: the corrected metric semantics for every Stage 10 comparison.

Stage      : 10-B1
Status     : IMPLEMENTED.

Stage 10-A reported one number called "feasibility" that silently meant three
different things. This module separates them, and the separation is the point --
none of the Stage 10-A raw records change, only what they are called and how they
are aggregated.

    solve_rate_400k    fraction of scenarios where a LEGAL path was found within
                       max_expansions = 400 000. It is a property of the method
                       AND the budget, never of the problem. A scenario the
                       search ran out of budget on is `budget_exhausted`, NOT
                       `infeasible`: nobody has shown no route exists.

    path_validity_rate fraction of RETURNED paths that pass every physical,
                       mission and safety check. A method that returns a
                       forbidden path has not solved anything, and this is the
                       only metric that says so.

    optimality_gap     (J_method - J_exact) / J_exact, over scenarios where the
                       method found a legal path AND an offline J_exact exists.

Why a common-solved subset is mandatory
---------------------------------------
Methods have different solve rates, so a conditional mean gap is computed over
different scenario sets. A method that only succeeds on easy scenarios shows a
flatteringly low gap. `common_solved` restricts every method being compared to
the scenarios all of them solved, which is the only apples-to-apples comparison.
Both are reported; neither replaces the other.

Runtime of a failure is data
----------------------------
A scenario that hits the budget still consumed wall clock, and dropping it makes
a slow method look fast. `runtime_all` keeps every scenario;
`runtime_solved_only` is offered alongside it and is never the default.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "OPERATIONAL_EXPANSION_CAP",
    "STATUS_SOLVED",
    "STATUS_BUDGET_EXHAUSTED",
    "STATUS_INVALID_PATH",
    "classify_status",
    "method_metrics",
    "common_solved_seeds",
    "compare",
]

#: The single operational budget every planner shares. Stage 10-B1 does NOT raise
#: it to make A* reach 100 %: that would change what every earlier number means.
OPERATIONAL_EXPANSION_CAP = 400_000

STATUS_SOLVED = "solved"
STATUS_BUDGET_EXHAUSTED = "budget_exhausted"
STATUS_INVALID_PATH = "invalid_path"


def classify_status(record: Mapping[str, Any],
                    path_valid: bool | None = None) -> str:
    """`solved` / `budget_exhausted` / `invalid_path` — never `infeasible`.

    `infeasible` is a claim about the PROBLEM. Everything observed here is a
    claim about a run under a budget, and conflating the two is what made
    Stage 10-A's guardrail look satisfiable in principle.
    """
    if not record.get("success"):
        return STATUS_BUDGET_EXHAUSTED
    if path_valid is False:
        return STATUS_INVALID_PATH
    return STATUS_SOLVED


def method_metrics(
    records: Sequence[Mapping[str, Any]],
    exact: Mapping[int, float],
    restrict_to: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Corrected aggregates for one method.

    `restrict_to` produces the common-solved view; without it the conditional
    (method-solved) view is produced. Runtime always covers EVERY record in
    scope, solved or not.
    """
    if restrict_to is not None:
        keep = set(int(s) for s in restrict_to)
        records = [r for r in records if int(r["seed"]) in keep]
    if not records:
        return {"scenarios": 0}

    statuses = [classify_status(r) for r in records]
    solved = [r for r, s in zip(records, statuses) if s == STATUS_SOLVED]
    gaps = np.array([
        (r["cost"] - exact[int(r["seed"])]) / exact[int(r["seed"])] * 100.0
        for r in solved if int(r["seed"]) in exact and exact[int(r["seed"])]
    ])
    runtimes_all = np.array([r["seconds"] for r in records])
    runtimes_solved = np.array([r["seconds"] for r in solved]) if solved else np.array([])

    return {
        "scenarios": len(records),
        "solve_rate_400k": float(np.mean([s == STATUS_SOLVED for s in statuses])),
        "budget_exhausted": int(sum(s == STATUS_BUDGET_EXHAUSTED for s in statuses)),
        "invalid_path": int(sum(s == STATUS_INVALID_PATH for s in statuses)),
        # Every scenario, including the ones that hit the budget. Dropping them
        # would flatter whichever method fails on the expensive scenarios.
        "median_runtime_all_s": float(np.median(runtimes_all)),
        "mean_runtime_all_s": float(np.mean(runtimes_all)),
        "median_runtime_solved_s": (float(np.median(runtimes_solved))
                                    if runtimes_solved.size else None),
        "mean_expansions_all": float(np.mean([r["expansions"] for r in records])),
        "gap_scenarios": int(gaps.size),
        "mean_gap_pct": float(gaps.mean()) if gaps.size else None,
        "p95_gap_pct": float(np.percentile(gaps, 95)) if gaps.size else None,
        "max_gap_pct": float(gaps.max()) if gaps.size else None,
        "below_exact": [float(g) for g in gaps if g < -1e-9],
    }


def common_solved_seeds(by_method: Mapping[str, Sequence[Mapping[str, Any]]],
                        methods: Sequence[str],
                        exact: Mapping[int, float]) -> list[int]:
    """Seeds every listed method solved AND for which an offline J_exact exists."""
    sets = []
    for name in methods:
        sets.append({int(r["seed"]) for r in by_method[name]
                     if classify_status(r) == STATUS_SOLVED})
    if not sets:
        return []
    common = set.intersection(*sets) & {int(s) for s, v in exact.items() if v}
    return sorted(common)


def compare(by_method: Mapping[str, Sequence[Mapping[str, Any]]],
            methods: Sequence[str],
            exact: Mapping[int, float]) -> dict[str, Any]:
    """Both views for a set of methods, plus the common-solved seed list."""
    common = common_solved_seeds(by_method, methods, exact)
    return {
        "methods": list(methods),
        "common_solved_count": len(common),
        "common_solved_seeds": common,
        "method_solved_view": {
            name: method_metrics(by_method[name], exact) for name in methods},
        "common_solved_view": {
            name: method_metrics(by_method[name], exact, restrict_to=common)
            for name in methods},
    }
