"""
evaluation/stage11a_manifest.py
-------------------------------
Stage 11-A planner benchmark manifest. FROZEN BEFORE FIRST READ of
`stage11_synthetic_final` [40000, 40300).

Stage      : 11-A final planner benchmark.
Status     : FROZEN at protocol commit 1ca1a68.

This experiment measures a planner that is already frozen. It selects nothing.
Its job is to produce Tables 2 and 3 and Figure 4 -- the evidence for RQ2, RQ3
and RQ4 -- on a split no planner decision has ever seen.

One entry deserves its warning up front. **P2 is not a baseline.** The scalar
`best_g` duplicate policy is UNSOUND under a finite battery: Stage 10-B2.1
section 16 exhibits a scenario where it discards the only label that can finish
and returns NO PATH. It is included as a correctness ablation so RQ2 can be
answered with measurement rather than assertion, and every table that shows it
must say so on the same page. A P2 failure is a wrong answer, not a slow one.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

__all__ = ["MANIFEST", "METHODS", "VALIDATION_BLOCK", "EXACT_SUBSET",
           "manifest_sha256", "exact_ordinals"]

PROTOCOL_COMMIT = "1ca1a68"
PLANNER_TAG = "stage10-final-classical-planner"

VALIDATION_BLOCK = (40_000, 40_300)
TOLERANCE = 1e-9
MAX_EXPANSIONS = 400_000
WORKERS = 8

#: Deterministic and content-blind, fixed before first read: every tenth
#: ordinal. Stratum is `ordinal % 3`, so stepping by 10 cycles 0,1,2 and the 30
#: audit scenarios come out balanced across tight/moderate/loose.
EXACT_SUBSET = {"rule": "every 10th ordinal from the block start", "step": 10,
                "count": 30}


def exact_ordinals() -> tuple[int, ...]:
    start, stop = VALIDATION_BLOCK
    return tuple(range(start, stop, EXACT_SUBSET["step"]))


PROVENANCE = {
    "protocol_commit": PROTOCOL_COMMIT,
    "final_planner_tag": PLANNER_TAG,
    "final_path_planner_yaml_sha256":
        "4b3c4c901c4a6f692d32b2b933f9b8bb84f8255e064155bf5da84df1b280ff88",
    "a1_source_sha256":
        "52e2229e84e5d230f23619ab1324ff5f08617949d2ec007d4020fbfba068586d",
    "module_sha256": {
        "planner/astar3d.py":
            "8ab8540554cdd33d7f1a5c074a4ec89494b62babe8d4ba94c13664af5fd0b4b0",
        "planner/resource_frontier.py":
            "ac09ddfffddcc8a0b6b7bc9fe95291e256cefc362f493ae327617760e7a94b20",
        "planner/resource_labels.py":
            "f41d67bcadcb28ae191fbc8524d01d8a593cb2579f35ed295f4daa7c4da24156",
        "evaluation/stage10d_anchors.py":
            "c091f02a946dc2bf38902975f1bbd0dea04134138770e85cadb43835a4e78152",
        "evaluation/finite_battery_protocol.py":
            "8cc39865d720e24f754b6257fab639f9a696c7979d7325b80ce704157a638508",
        "evaluation/resource_exact_reference.py":
            "13c17482e02530634c2b583b5b7477b4f394036174907ee0ce50799d98c6a452",
        "evaluation/stage10c_certified.py":
            "a18d0bc4c3728fb4fcdb3a4c7c7dcd3ebdcb150b7c2834b1324f973c0476d26e",
    },
    "learned_checkpoint": "stage9a_prime_lambda025_static_v2_heuristic_best.pt",
    "learned_checkpoint_sha256":
        "ac5b3b5d12e4609f74242add8c60dc3af8b8109b90707a8b51f6e613a7559d79",
    "learned_lambda_over": 0.25,
    "learned_feature_schema": "v2_static",
    "learned_cache_size": 16_384,
    "learned_device": "cpu",
    "learned_delta": 0.005,
}

SEMANTICS = {
    "state_key_mode": "voxel_heading",
    "resource_dominance": True,
    "allow_reopen": True,
    "max_expansions": MAX_EXPANSIONS,
    "dynamic_mode": "ignore",
    "forbid_corner_cutting": True,
    "cost_weights": {"w_distance": 0.0, "w_energy": 1.0, "w_time": 0.2,
                     "w_risk": 0.4, "w_turn": 0.05},
    "battery_protocol": "stage10b2.finite_battery.v1",
    "kappa": {"tight": 1.15, "moderate": 1.50, "loose": 2.50},
    "stratum_assignment": "ordinal % 3",
    "finite_start_energy": "required; start_energy_wh=None is unbounded energy "
                           "and is not a deployment configuration",
}

#: Every variant shares the semantics above EXCEPT where the row says otherwise.
#: `resource_dominance` is the single deliberate difference, and only for P2.
METHODS = (
    {"id": "P0", "method_id": "p0_a0_resource_astar", "anchor": "A0",
     "pareto": True, "learned": False, "guarantee": "exact when solved",
     "role": "weak analytic anchor -- the previous default"},
    {"id": "P1", "method_id": "p1_a1_resource_astar", "anchor": "A1",
     "pareto": True, "learned": False, "guarantee": "exact when solved",
     "role": "FINAL PLANNER"},
    {"id": "P2", "method_id": "p2_scalar_best_g", "anchor": "A1",
     "pareto": False, "learned": False,
     "guarantee": "NONE -- UNSOUND under a finite battery",
     "role": "CORRECTNESS ABLATION ONLY. Stage 10-B2.1 section 16 proves it can "
             "return NO PATH where one exists. Not a baseline; a P2 failure is a "
             "wrong answer, not a slow one."},
    {"id": "P3", "method_id": "p3_direct_learned", "anchor": None,
     "pareto": True, "learned": True,
     "guarantee": "NONE -- non-admissible, unbounded",
     "role": "diagnostic; up to 19.04% off optimal at Stage 10-B2"},
    {"id": "P4", "method_id": "p4_a1_learned_certified", "anchor": "A1",
     "pareto": True, "learned": True, "guarantee": "J <= 1.005 * J*",
     "role": "diagnostic incremental-value comparison against P1"},
    {"id": "P5", "method_id": "p5_weighted_astar_1.01", "anchor": "A1",
     "pareto": True, "learned": False, "guarantee": "epsilon = 1.01 bounded",
     "role": "classical speed/quality trade-off baseline; named as OPTIONAL in "
             "the frozen Stage 11 protocol and included here, so it is not a "
             "method added after first access"},
)

WATCHDOGS = (
    "returned path collides / leaves flyable space",
    "non-adjacent transition",
    "corner-cutting violation",
    "battery reserve violation",
    "returned cost inconsistent with an authoritative replay",
    "on the exact subset: J_method < J*_battery - tolerance for any method whose "
    "guarantee forbids it",
    "on the exact subset: P1 solved without budget exhaustion but cost != J*",
)
NOT_A_WATCHDOG = "budget exhaustion at 400 000 expansions"

METRICS = {
    "per_method": (
        "path_validity_rate", "solve_rate_400k", "budget_exhausted_count",
        "median_runtime_s", "mean_runtime_s", "expansions", "generated",
        "labels_admitted", "labels_dominance_pruned",
        "states_with_multiple_labels", "labels_per_state_mean/p95/max",
        "peak_open", "memory_proxy", "energy_wh", "min_reserve_margin_wh",
        "cost_J", "path_length"),
    "exact_subset": ("mean_gap_pct", "median_gap_pct", "p95_gap_pct",
                     "max_gap_pct"),
    "learned_only": ("feature_seconds", "network_seconds", "states_scored",
                     "cache_hit_rate", "forward_calls"),
    "paired_statistics": (
        "paired median difference; Wilcoxon signed-rank on the commonly solved "
        "subset; Cliff's delta as effect size. Significance tests are NOT run on "
        "invalid-path or no-path outcomes as though they were continuous "
        "performance metrics -- those are reported as counts and proportions."),
}

EXECUTION = {
    "workers": WORKERS,
    "pools": "one method pool at a time; wall clock is a reported metric, so "
             "concurrent method pools would corrupt it",
    "blas_threads": 1,
    "blas_set_before_numpy_import": True,
    "persistence": "one JSONL per method; append + flush + fsync per record",
    "resume": "only records whose full identity matches are reused; duplicates "
              "must agree on every scientific field or the run stops",
    "method_order": ["P1", "P0", "P3", "P4", "P2", "P5"],
    "order_note": "method order must not affect interpretation; it is recorded "
                  "only so the run is reproducible",
}

INTERPRETATION = {
    "RQ2": ("P2 vs P1 is a CORRECTNESS comparison. A P2 failure is a false "
            "no-path, not slowness. Report false-no-path counts, not runtime "
            "superiority."),
    "RQ3": ("P0 vs P1 is the primary planner comparison. Any improvement is "
            "attributable to the A1 anchor, NOT to learned guidance."),
    "RQ4": ("P3 vs P1 and P4 vs P1. If P3 is faster with a worse exact-subset "
            "gap, that is a speed-quality trade-off, not superiority, and P3's "
            "lack of guarantee must be stated wherever it appears. If P4 fails "
            "to beat P1, the Stage 10-D1 conclusion stands."),
    "no_new_contribution": ("No new algorithmic contribution may be invented "
                            "from these results. The planner is frozen."),
}

MANIFEST: dict[str, Any] = {
    "stage": "11-A",
    "purpose": "final planner benchmark; measures a frozen planner, selects "
               "nothing",
    "validation_block": list(VALIDATION_BLOCK),
    "scenario_count": VALIDATION_BLOCK[1] - VALIDATION_BLOCK[0],
    "tolerance": TOLERANCE,
    "provenance": PROVENANCE,
    "semantics": SEMANTICS,
    "methods": list(METHODS),
    "exact_subset": {**EXACT_SUBSET, "ordinals": list(exact_ordinals())},
    "exact_reference_policy": ("exact J* on the 30-ordinal subset only; NOT on "
                              "all 300 -- a full reference cost ~2 days at "
                              "Stage 10-B2 and answers nothing extra here"),
    "watchdogs": list(WATCHDOGS),
    "not_a_watchdog": NOT_A_WATCHDOG,
    "metrics": METRICS,
    "execution": EXECUTION,
    "interpretation": INTERPRETATION,
    "frozen_after_first_read": ("method set, anchors, checkpoint, battery "
                                "protocol, 400k cap, metrics, exact-subset rule "
                                "and statistical protocol are all fixed"),
}


def manifest_sha256() -> str:
    blob = json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
