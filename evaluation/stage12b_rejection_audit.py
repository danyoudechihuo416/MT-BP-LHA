"""
evaluation/stage12b_rejection_audit.py
--------------------------------------
Stage 12-B: the certificate's REJECTION and fallback branch, on its own split.

`stage12b_certificate_audit` is degenerate for this purpose: with `home=None` and
`start = reserve + kappa * E_min`, every `kappa >= 1` is battery feasible by
construction, so that cohort can only ever accept. It evidences implementation
consistency, no false rejection, no below-reference cost, and equality when
accepted — and nothing at all about what happens when a certificate fails.

This module supplies that missing half on a **fresh, disjoint, preregistered**
split, `stage12b_screen_rejection_audit`, frozen and committed before first read.
Its records are not appended to the acceptance cohort, because pretending the two
grids were registered together would be exactly the kind of retrofitting the
split discipline exists to prevent.

Everything else is held identical to the acceptance audit so the two are
comparable: `home=None` for a like-for-like predicate against the reference, the
same `TransitionModel`, the same `CostWeights`, the same A1 anchor, the same
`ignore`/`swept_mask` proved scope, the same 104 Wh reserve, the same
`resource_exact_reference`, and the same 1e-6 cost tolerance.

**The grid may not move after reading.** If this cohort still fails to produce a
rejection, that is reported as a failure to exercise the branch, and the
correctness evidence falls back to the frozen deterministic adversarial cases
(the section-16 counterexample and the constructed binding cases in
`tests/test_stage12b_certificate.py`). Adapting kappa to manufacture a rejection
would make the branch coverage a function of the answer it is meant to check.

What this grid can and cannot reach
-----------------------------------
The sub-unit grid is structurally determined in the other direction, and that
must be said as plainly as the acceptance cohort's degeneracy. With
`start = reserve + kappa * E_min` and `kappa < 1`, the cheapest path already
ends below the reserve, and every other path costs at least `E_min`, so **no**
path is feasible. The cohort therefore covers

    reject -> fallback -> both solvers agree the leg is infeasible

and it structurally **cannot** cover

    reject -> fallback -> a costlier path that IS feasible

because at these battery levels no such path exists. That second sub-case is the
adversarial one, and its evidence is the deterministic section-16 counterexample
(`test_D_a_costlier_feasible_path_is_what_the_fallback_returns`), where the
fallback recovers `J = 11.973935` strictly above the relaxed optimum.

`fallbacks_that_found_a_path` is reported for exactly this reason: a reader can
see at a glance which half of the branch this cohort reached.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evaluation.stage12b_certificate_audit import (COST_TOL, _append, _audit_one,
                                                   _check, _load, AuditFailure)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12b_rejection_audit"
BLOCK = (45_000, 45_030)
WORKERS = 8

#: FROZEN before first read. Sub-unit multipliers of the relaxed optimum's own
#: energy, so the relaxed path cannot finish above the reserve and the
#: certificate MUST reject. 0.95 is a near miss, 0.80 a clear one.
REJECTION_KAPPA_GRID: tuple[float, ...] = (0.80, 0.95)

__all__ = ["run_rejection_audit", "summarise", "MANIFEST", "manifest_sha256",
           "BLOCK", "REJECTION_KAPPA_GRID"]

MANIFEST: dict[str, Any] = {
    "stage": "12-B rejection audit",
    "purpose": ("exercise the certificate's REJECTION and Pareto-fallback "
                "branch against an independent finite-battery exact reference"),
    "not_for_selection": ("correctness coverage only; it chooses no planner, "
                          "no parameter and no operating point"),
    "split": list(BLOCK),
    "kappa_grid": list(REJECTION_KAPPA_GRID),
    "kappa_meaning": "start_energy = reserve + kappa * E_min(relaxed optimum)",
    "why_sub_unit": ("kappa < 1 leaves the relaxed optimum short of the reserve, "
                     "so the certificate must reject and the frozen Pareto "
                     "search must run"),
    "held_identical_to_the_acceptance_audit": [
        "home=None, for a like-for-like predicate against the reference",
        "same TransitionModel and CostWeights",
        "same A1 anchor (use_a1_anchor=True)",
        "same proved dynamic scope (ignore / swept_mask); never time_indexed",
        "reserve 104.0 Wh",
        "same evaluation.resource_exact_reference",
        "same COST_TOL",
    ],
    "cost_tolerance": COST_TOL,
    "reserve_wh": 104.0,
    "required_outcomes": {
        "incorrect_acceptances": 0,
        "below_reference_costs": 0,
        "cost_disagreements": 0,
        "fallback_correctness_failures": 0,
    },
    "non_vacuity_requirement": ("at least one certificate rejection AND at least "
                                "one Pareto fallback execution"),
    "if_still_vacuous": ("report the failure to exercise the branch and rely on "
                         "the frozen deterministic adversarial cases. The grid "
                         "is NOT adapted after reading."),
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_rejection_audit() -> list[dict[str, Any]]:
    path = RESULT_DIR / "audit.jsonl"
    done = _load(path)
    todo = [(o, k) for o in range(*BLOCK) for k in REJECTION_KAPPA_GRID
            if f"{o}|{float(k)}" not in done]
    print(f"rejection audit: {len(done)} complete, {len(todo)} to run",
          flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(_audit_one, item): item for item in todo}
            for index, future in enumerate(as_completed(futures), 1):
                record = future.result()
                problems = _check(record)
                if problems:
                    raise AuditFailure(
                        f"ordinal {record['ordinal']} kappa {record['kappa']}: "
                        + "; ".join(problems))
                _append(path, record)
                if index % 10 == 0 or index == len(todo):
                    print(f"  {index}/{len(todo)}", flush=True)
    return list(_load(path).values())


def summarise(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    import numpy as np

    records = records if records is not None else list(
        _load(RESULT_DIR / "audit.jsonl").values())
    scored = [r for r in records if not r.get("skipped")]
    violations = [p for r in scored for p in _check(r)]
    rejected = [r for r in scored if not r["accepted"]]
    fell_back = [r for r in scored if r["fallback_used"]]
    solved_after_fallback = [r for r in fell_back if r["screen_success"]]

    non_vacuous = bool(rejected) and bool(fell_back)
    per_kappa = {}
    for kappa in sorted({r["kappa"] for r in scored}):
        subset = [r for r in scored if r["kappa"] == kappa]
        per_kappa[str(kappa)] = {
            "n": len(subset),
            "rejections": sum(1 for r in subset if not r["accepted"]),
            "fallbacks": sum(1 for r in subset if r["fallback_used"]),
            "median_total_expanded": float(np.median(
                [r["screen_expanded"] for r in subset])) if subset else 0.0,
        }

    return {
        "stage": "12-B rejection audit",
        "split": list(BLOCK),
        "manifest_sha256": manifest_sha256(),
        "kappa_grid": list(REJECTION_KAPPA_GRID),
        "n_records": len(records),
        "n_scored": len(scored),
        "n_skipped": len(records) - len(scored),
        "rejections": len(rejected),
        "fallbacks": len(fell_back),
        "fallbacks_that_found_a_path": len(solved_after_fallback),
        "incorrect_acceptances": sum(
            1 for r in scored for p in _check(r) if "INCORRECT" in p),
        "below_reference": sum(
            1 for r in scored for p in _check(r) if "BELOW REFERENCE" in p),
        "cost_disagreements": sum(
            1 for r in scored for p in _check(r) if "disagreement" in p),
        "a3_violations": sum(
            1 for r in scored for p in _check(r) if "A3 VIOLATED" in p),
        "total_violations": len(violations),
        "per_kappa": per_kappa,
        "non_vacuous": non_vacuous,
        "coverage_note": (
            "kappa < 1 puts the battery below E_min, so no path is feasible at "
            "all: this cohort reaches reject -> fallback -> agree-on-infeasible "
            "and structurally cannot reach reject -> fallback -> costlier "
            "feasible path. The latter is covered by the deterministic "
            "section-16 counterexample."),
        "costlier_feasible_path_case_covered_by": (
            "tests/test_stage12b_certificate.py::TestBindingBattery::"
            "test_D_a_costlier_feasible_path_is_what_the_fallback_returns"),
        "verdict": (
            "REJECTION BRANCH EXERCISED AND CORRECT" if non_vacuous and not violations
            else "VIOLATIONS FOUND" if violations
            else "VACUOUS -- the cohort produced no rejection; the grid was NOT "
                 "adapted, and correctness rests on the frozen deterministic "
                 "adversarial cases"),
    }
