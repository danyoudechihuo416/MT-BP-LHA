"""
evaluation/stage10b_validation_manifest.py
------------------------------------------
The Stage 10-B2 fresh-validation manifest. FROZEN BEFORE FIRST READ.

Stage      : 10-B2 fresh validation.
Status     : FROZEN at correctness-closure commit a8a5945.

Everything that could bias a selection is pinned here, in one file, written and
committed before `stage10b_search_validation` was read for the first time. After
that first read, nothing in this module may change: not the candidate set, not
the guardrail, not the tolerances, not the tie-break.

If a semantic correctness bug is found once reading has begun, the split is
CONSUMED. The rule is stop, report, and do not repair-then-reselect on the same
split -- a fix chosen after seeing the data is a selection on the data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MANIFEST", "CANDIDATES", "GUARDRAIL", "TOLERANCE",
    "VALIDATION_BLOCK", "manifest_sha256", "candidate_id",
]

#: The correctness-closure commit this validation is bound to.
CODE_SHA = "a8a5945"

#: `stage10b_search_validation`, as registered in Stage 10-B1. Ordinals, not seeds.
VALIDATION_BLOCK = (32_000, 32_200)

#: Canonical numeric tolerance for every bound and equality check below.
#: Costs are sums of ~10^2-10^5 float64 terms, so an exact `==` would fail on
#: ulp noise; 1e-9 absolute is far below any gap the guardrail can resolve.
TOLERANCE = 1e-9

#: Operational budget. NOT raised to make a method reach 100% -- raising it
#: changes what every earlier Stage 10 number means.
MAX_EXPANSIONS = 400_000

#: Execution configuration, frozen. Selected at Stage 10-A and unchanged since.
EXECUTION = {
    "state_key_mode": "voxel_heading",
    "dynamic_mode": "ignore",
    "cache_size": 16_384,
    "device": "cpu",
    "workers": 10,
    "diversity_sweep": True,      # `vary` on: the cohort spans 300-900 m maps
    "resource_dominance": True,   # mandatory for every formal method
    "frontier": "planner.resource_frontier.ParetoFrontier",
    "battery_protocol": "stage10b2.finite_battery.v1",
    "kappa": {"tight": 1.15, "moderate": 1.50, "loose": 2.50},
    "stratum_assignment": "ordinal % 3",
}

_V2 = "stage9a_prime_lambda{}_static_v2_heuristic_best.pt"
_LAMBDA_FILE = {0.25: "025", 0.5: "05", 2.0: "20"}


@dataclass(frozen=True)
class Candidate:
    """One formal method. `method_id` is the resume identity."""

    method_id: str
    kind: str
    lam: float | None = None
    epsilon: float | None = None
    weight: float | None = None
    beta: float | None = None
    checkpoint: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _learned(lam: float) -> str:
    return _V2.format(_LAMBDA_FILE[lam])


def _build_candidates() -> tuple[Candidate, ...]:
    out: list[Candidate] = [
        Candidate("corrected_astar", "analytic", epsilon=1.0),
    ]
    for eps in (1.001, 1.0025, 1.005, 1.010, 1.050):
        out.append(Candidate(f"weighted_astar_eps{eps}", "analytic", epsilon=eps))
    for lam in (0.25, 0.5, 2.0):
        out.append(Candidate(f"direct_lambda{lam}", "learned", lam=lam,
                             checkpoint=_learned(lam)))
    # Legacy hybrid ablation. min(h_theta, h_analytic) can never be a speed-up --
    # it is pointwise <= the analytic bound, so it expands at least as many nodes
    # while paying for a network call. Kept as the ablation it has always been.
    out.append(Candidate("hybrid_lambda2.0_beta0.25", "hybrid", lam=2.0,
                         beta=0.25, checkpoint=_learned(2.0)))
    for lam in (0.25, 0.5, 2.0):
        for w in (1.000, 1.001, 1.0025, 1.005, 1.010):
            out.append(Candidate(f"bf_lambda{lam}_w{w}", "bounded_focal",
                                 lam=lam, weight=w, checkpoint=_learned(lam)))
    return tuple(out)


CANDIDATES: tuple[Candidate, ...] = _build_candidates()
assert len(CANDIDATES) == 25, f"candidate set must be 25, got {len(CANDIDATES)}"
assert sum(1 for c in CANDIDATES if c.kind == "bounded_focal") == 15


#: The primary guardrail. Pre-registered, and NOT relaxed if nobody passes --
#: Stage 10-A already produced a "no operating point" verdict and that stands as
#: a legitimate result.
GUARDRAIL = {
    "eligible_kinds": ("bounded_focal",),
    "path_validity_rate": 1.0,
    "solve_rate_400k": 1.0,
    "mean_gap_pct": 0.10,
    "p95_gap_pct": 0.50,
    "max_gap_pct": 1.00,
    "primary_metric": "median_runtime_all_s",
    "primary_direction": "min",
    # Frozen tie-break, inherited unchanged: within 3% median runtime, prefer the
    # smaller w (tighter bound), then the smaller lambda, then the method_id
    # lexicographically. Deterministic and independent of the data.
    "tie_break_relative": 0.03,
    "tie_break_order": ("weight", "lam", "method_id"),
}


MANIFEST: dict[str, Any] = {
    "stage": "10-B2",
    "code_sha": CODE_SHA,
    "validation_block_ordinals": list(VALIDATION_BLOCK),
    "scenario_count": VALIDATION_BLOCK[1] - VALIDATION_BLOCK[0],
    "battery_protocol": EXECUTION["battery_protocol"],
    "kappa": EXECUTION["kappa"],
    "stratum_assignment": EXECUTION["stratum_assignment"],
    "max_expansions": MAX_EXPANSIONS,
    "tolerance": TOLERANCE,
    "execution": EXECUTION,
    "candidates": [c.as_dict() for c in CANDIDATES],
    "guardrail": GUARDRAIL,
    "exact_reference": {
        "module": "evaluation.resource_exact_reference",
        "learned_heuristic": False,
        "focal": False,
        "operational_cap": False,
        "settlement": "active, resource-feasible, global-min-g goal label only",
    },
    "consumption_rule": (
        "Once stage10b_search_validation is read, no algorithm, protocol, "
        "candidate or selection semantics may change. A semantic correctness "
        "bug found after that point consumes the split: stop and report, do "
        "not repair and reselect on it."
    ),
}


def manifest_sha256() -> str:
    """Stable hash of the frozen manifest."""
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def candidate_id(candidate: Candidate) -> str:
    return candidate.method_id
