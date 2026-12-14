"""
evaluation/stage10d1_manifest.py
--------------------------------
The Stage 10-D1 manifest. FROZEN BEFORE FIRST READ of [36000, 36200).

Stage      : 10-D1 formal certified search evaluation.
Status     : FROZEN at code SHA 68c64fe (Stage 10-D0 GO).

The question
------------
Stage 10-D0 established that a strong admissible anchor pays for itself: A1
raised certified success from 3/12 to 7/12 while cutting total wall clock from
190.32 s to 92.90 s, build included. That was an anchor result, and the anchor is
purely classical -- no learned component anywhere in it.

So D1 does NOT ask whether A1 is tighter. It asks:

    does learned guidance provide incremental deployment value AFTER the strong
    admissible A1 anchor is present?

The comparison that answers it is **B vs D** below: identical map, battery, A1
anchor, transition model, frontier and cap, differing only in whether a learned
priority is used. Everything else in this manifest exists to make that one
comparison trustworthy.

This manifest is written and committed before the split is read. After first
access nothing here may change -- not `delta`, not the anchor, not the
checkpoint, not the battery protocol, not the cap.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

__all__ = [
    "MANIFEST", "PRIMARY", "BASELINES", "DELTA_PRIMARY", "DELTA_SENSITIVITY",
    "VALIDATION_BLOCK", "DEVELOPMENT_BLOCK", "AUDIT_SUBSET", "INTERPRETATION",
    "manifest_sha256", "audit_ordinals", "ATTRIBUTION_RULE",
    "evaluate_attribution",
]

CODE_SHA = "68c64fe"

VALIDATION_BLOCK = (36_000, 36_200)
DEVELOPMENT_BLOCK = (36_200, 36_400)

#: The frozen operating point. NOT selected on D1 data -- carried from the
#: Stage 10-D0 feasibility study, where delta >= 0.005 was where the certificate
#: rate moved at all.
DELTA_PRIMARY = 0.005

#: Reported for sensitivity only. These are NOT candidates: whatever they show,
#: the primary stays 0.005. Recording that here is what stops a post-hoc swap.
DELTA_SENSITIVITY = (0.0, 0.010)

TOLERANCE = 1e-9
MAX_EXPANSIONS = 400_000

#: Exactly the provider configuration Stage 10-D0 used, pinned by hash. D0 fixed
#: the file but did not record its digest, so it is recorded here, and it matches
#: the entry in experiments/checkpoints/STAGE9A_PRIME_CHECKPOINTS.sha256.
LEARNED = {
    "checkpoint": "stage9a_prime_lambda025_static_v2_heuristic_best.pt",
    "checkpoint_sha256": (
        "ac5b3b5d12e4609f74242add8c60dc3af8b8109b90707a8b51f6e613a7559d79"),
    "lambda_over": 0.25,
    "feature_schema": "v2_static",
    "cache_size": 16_384,
    "device": "cpu",
    "batching": ("one h_batch per expansion, admission before batching; "
                 "the search never mixes the learned value into g, the anchor, "
                 "or any feasibility test"),
}

#: A1 is pinned by the SHA256 of `build_a1`'s source, so a later edit to the
#: relaxation cannot silently redefine what was validated.
ANCHOR = {
    "tier": "A1",
    "definition": ("backward Dijkstra over VOXELS, edge weight "
                   "step_cost(u, v, previous=None): base + w_energy*energy at "
                   "airspeed + risk_coeff*risk, turn term omitted; same edge "
                   "set, same forbid_corner_cutting rule as the forward search"),
    "admissibility": ("turn_coeff*turn >= 0, so the relaxed weight is pointwise "
                      "<= the true edge cost on the same edge set; hence "
                      "A1 <= J*_static_unbounded <= J*_finite_battery for any "
                      "battery"),
    "source_sha256": (
        "52e2229e84e5d230f23619ab1324ff5f08617949d2ec007d4020fbfba068586d"),
    "module": "evaluation/stage10d_anchors.build_a1",
}

BATTERY_PROTOCOL = {
    "protocol_version": "stage10b2.finite_battery.v1",
    "rule": "start = reserve + kappa * E_min, clipped to capacity",
    "kappa": {"tight": 1.15, "moderate": 1.50, "loose": 2.50},
    "stratum_assignment": "ordinal % 3",
    "hardware_infeasible_policy": (
        "stop before any candidate runs; no seed substitution, no resampling, "
        "never scored as a planner failure"),
}

#: The certificate, stated once so the implementation and the write-up cannot
#: drift apart.
CERTIFICATE = {
    "L_OPEN": "min over ACTIVE OPEN resource labels of (g + h_A1)",
    "L_cert": "min(J_inc, L_OPEN)",
    "soundness": "L_cert <= J*",
    "return_condition": "J_inc <= (1 + delta) * L_cert",
    "consequence": "J_inc <= (1 + delta) * J*",
    "terminal_convention": (
        "OPEN empty => L_OPEN = +inf => L_cert = J_inc, so an exhausted OPEN "
        "certifies the incumbent exactly; this is the convention the Stage "
        "10-C0 certificate tests already prove"),
    "learned_exclusion": (
        "h_theta never enters L_OPEN, L_cert, g, the constraints, resource "
        "dominance or battery feasibility -- it selects expansion order only"),
}

PRIMARY = {
    "method_id": "a1_certified_bp_lha",
    "anchor": "A1",
    "learned_priority": True,
    "delta": DELTA_PRIMARY,
}

BASELINES = (
    {"method_id": "a0_corrected_astar", "anchor": "A0",
     "learned_priority": False, "delta": None,
     "role": "historical analytic anchor"},
    {"method_id": "a1_corrected_astar", "anchor": "A1",
     "learned_priority": False, "delta": DELTA_PRIMARY,
     "role": "CRITICAL CLASSICAL BASELINE -- same A1 build, no learned "
             "heuristic. The primary must beat THIS to have earned anything."},
    {"method_id": "direct_learned", "anchor": None,
     "learned_priority": True, "delta": None,
     "role": "non-admissible, unbounded; speed and reach comparison only, "
             "never a quality claim"},
    {"method_id": "a2_certified_bp_lha", "anchor": "A2",
     "learned_priority": True, "delta": DELTA_PRIMARY,
     "role": "DIAGNOSTIC ONLY -- preprocessing/tightness trade-off. May not "
             "become the primary after validation is seen."},
)

#: Deterministic, content-blind, fixed before first read: every tenth ordinal.
#: Because stratum is `ordinal % 3`, stepping by 10 cycles 0,1,2,... so the 20
#: audit scenarios are balanced across tight/moderate/loose by construction.
AUDIT_SUBSET = {"rule": "every 10th ordinal from the block start", "step": 10,
                "count": 20}


def audit_ordinals() -> tuple[int, ...]:
    start, stop = VALIDATION_BLOCK
    return tuple(range(start, stop, AUDIT_SUBSET["step"]))


METRICS = {
    "primary": "certified_solve_rate_400k",
    "reported_separately": (
        "incumbent_found_rate", "certified_solve_rate_400k",
        "uncertified_incumbent_rate", "no_incumbent_rate",
        "budget_exhausted_count"),
    "never_collapsed": (
        "'good path found but not certified' is NOT 'no path found'; they are "
        "different outcomes with different deployment meanings and are counted "
        "separately"),
    "runtime": (
        "total wall clock = anchor build + search + learned inference + "
        "resource-frontier maintenance + certificate maintenance. Search-only "
        "time is never reported as a deployment speed-up."),
    "path_validity": (
        "every returned certified path is replayed through the scenario's own "
        "ConstraintChecker: flyability, adjacency, corner-cutting, battery and "
        "reserve"),
    "paired_attribution": (
        "solve/certified rate, wall clock, expansions, generated labels, "
        "admitted labels, dominance-pruned labels, peak OPEN, frontier time"),
}

#: The numeric attribution rule for B vs D. Pre-registered, mechanical, and
#: applied without reinterpretation after the data is seen.
#:
#: B and D are NOT identical-quality methods and must never be described as
#: such. B returns an EXACT solution whenever it solves within budget. D returns
#: a CERTIFIED solution satisfying `J <= 1.005 * J*`. D is therefore permitted at
#: most 0.5% certified suboptimality, and the rule below is what that concession
#: has to buy: either materially more certified reach at no meaningful runtime
#: cost, or materially less runtime at essentially unchanged reach.
ATTRIBUTION_RULE = {
    "comparison": {"B": "a1_corrected_astar", "D": "a1_certified_bp_lha"},
    "quality_asymmetry": (
        "B is exact when solved under budget; D is certified to within "
        "1.005 * J*. Do not present them as equal-quality methods -- D trades "
        "up to 0.5% certified suboptimality for potential reach/runtime gain."),
    "condition_A_certified_reach": {
        "certified_solve_rate_D - solve_rate_B": ">= 0.05",
        "median_total_runtime_D": "<= 1.10 * median_total_runtime_B",
    },
    "condition_B_efficiency": {
        "abs(certified_solve_rate_D - solve_rate_B)": "<= 0.02",
        "median_total_runtime_D": "<= 0.90 * median_total_runtime_B",
    },
    "mandatory_regardless": {
        "path_validity_D": "100%",
        "certificate_correctness": "100%",
        "reserve_and_hard_constraint_violations": "0",
    },
    "verdict": ("D1_SUPPORTED iff (condition A OR condition B) AND all "
                "mandatory conditions hold; otherwise D1_NOT_SUPPORTED"),
    "on_not_supported": (
        "Once the admissible anchor is strengthened, the learned heuristic "
        "provides no material incremental benefit at the path-planning layer."),
    "no_post_hoc_reinterpretation": (
        "'material' is defined by the numbers above and nowhere else. It is not "
        "redefined after seeing the data."),
}


def evaluate_attribution(certified_solve_rate_d: float, solve_rate_b: float,
                         median_total_runtime_d: float,
                         median_total_runtime_b: float,
                         path_validity_d: float,
                         certificate_correctness: float,
                         violations: int) -> dict:
    """Apply the frozen rule mechanically. No judgement enters here."""
    delta_rate = certified_solve_rate_d - solve_rate_b
    condition_a = (delta_rate >= 0.05
                   and median_total_runtime_d <= 1.10 * median_total_runtime_b)
    condition_b = (abs(delta_rate) <= 0.02
                   and median_total_runtime_d <= 0.90 * median_total_runtime_b)
    mandatory = (path_validity_d >= 1.0 and certificate_correctness >= 1.0
                 and violations == 0)
    supported = (condition_a or condition_b) and mandatory
    return {
        "delta_certified_rate": delta_rate,
        "runtime_ratio_d_over_b": (median_total_runtime_d / median_total_runtime_b
                                   if median_total_runtime_b else float("inf")),
        "condition_A_certified_reach": condition_a,
        "condition_B_efficiency": condition_b,
        "mandatory_satisfied": mandatory,
        "verdict": "D1_SUPPORTED" if supported else "D1_NOT_SUPPORTED",
    }


#: Pre-registered, and binding in BOTH directions.
INTERPRETATION = {
    "comparison": "a1_corrected_astar (B) vs a1_certified_bp_lha (D)",
    "negative": (
        "If D does not improve on B in certified success or deployment-relevant "
        "search efficiency, conclude: 'Once the admissible anchor is "
        "strengthened, the learned heuristic provides no material incremental "
        "benefit at the path-planning layer.' Then stop developing learned path "
        "heuristics."),
    "positive": (
        "If learned guidance materially improves certified success and/or "
        "runtime at the same A1 guarantee, the combined method is supported."),
    "no_forcing": (
        "A learned-method success story is not to be manufactured. The negative "
        "conclusion is a legitimate outcome and is written as such."),
}

WATCHDOGS = (
    "invalid returned path",
    "reserve violation",
    "certificate returned while J_inc <= (1+delta)*L_cert is false",
    "A1 overestimate on the exact-audit subset",
    "certified cost above (1+delta)*J*_battery on the audit subset",
    "resource-frontier correctness failure",
)
#: Explicitly NOT a correctness failure. It is a legitimate outcome of the cap.
NOT_A_WATCHDOG = "budget exhaustion at 400 000 expansions"

MANIFEST: dict[str, Any] = {
    "stage": "10-D1",
    "question": ("does learned guidance provide incremental deployment value "
                 "after the strong admissible A1 anchor is present?"),
    "code_sha": CODE_SHA,
    "validation_block": list(VALIDATION_BLOCK),
    "development_block": list(DEVELOPMENT_BLOCK),
    "delta_primary": DELTA_PRIMARY,
    "delta_sensitivity_only": list(DELTA_SENSITIVITY),
    "tolerance": TOLERANCE,
    "max_expansions": MAX_EXPANSIONS,
    "learned": LEARNED,
    "anchor": ANCHOR,
    "battery_protocol": BATTERY_PROTOCOL,
    "certificate": CERTIFICATE,
    "primary": PRIMARY,
    "baselines": list(BASELINES),
    "audit_subset": {**AUDIT_SUBSET, "ordinals": list(audit_ordinals())},
    "metrics": METRICS,
    "interpretation": INTERPRETATION,
    "attribution_rule": ATTRIBUTION_RULE,
    "watchdogs": list(WATCHDOGS),
    "not_a_watchdog": NOT_A_WATCHDOG,
    "exact_reference_policy": (
        "No 200-scenario unlimited J* reference. The quality guarantee is the "
        "ONLINE certificate; the audit subset is an implementation check on it, "
        "not the source of the theorem."),
    "frozen_after_first_read": (
        "delta, A1, checkpoint, lambda, battery protocol, resource dominance, "
        "reopen and the 400k cap are all fixed. D1 is not a candidate sweep."),
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
