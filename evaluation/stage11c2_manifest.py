"""
evaluation/stage11c2_manifest.py
--------------------------------
Stage 11-C2: controlled battery-regime allocation transfer.

Stage      : 11-C2.
Status     : profiling grid and selection rule FROZEN before any profiling data
             was read; the formal battery regime is filled in mechanically
             afterwards and the system manifest is hashed before [43100, 43220)
             is touched.

Why C2 exists
-------------
NOT to rescue C1. C1 is a complete, valid, full-capacity result and stays part of
the evidence unchanged: `PARTIAL TRANSFER`, Transformer 349 delivered against
greedy's 214, imbalance 0.800 against 3.043, with per-task energy regressed.

C1 also produced a finding that bounds what it could measure: with ~35x battery
slack, few resource labels dominate one another, the frontier grows toward the
400 000 cap, and BOTH arms were limited by planner budget rather than by energy
or by allocation quality. C2 asks the same allocation question in a regime where
the frozen planner can actually serve a meaningful share of the tasks.

The two rules that keep this honest
-----------------------------------
1. **The battery is scenario-fixed and allocator-independent.** Both arms receive
   identical capacity, initial energy, reserve and UAV states. Deriving a budget
   from each allocator's own assignment would confound the very comparison the
   experiment exists to make.
2. **The regime is selected on PLANNER OPERABILITY alone.** Transformer delivery
   rate, greedy delivery rate and their energy difference are explicitly barred
   from the selection. The rule below is frozen before the profiling split is
   read, so seeing the numbers cannot move it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

__all__ = ["PROFILING_BLOCK", "VALIDATION_BLOCK", "BATTERY_GRID",
           "SELECTION_RULE", "PROFILING_MANIFEST", "profiling_sha256",
           "evaluate_operability", "select_regime"]

C1_COMMIT = "979fcb0"
PROFILING_BLOCK = (43_000, 43_030)      # design-only
VALIDATION_BLOCK = (43_100, 43_220)     # registered, NOT read during profiling

CAPACITY_WH = 520.0
RESERVE_SOC = 0.20                      # unchanged; reserve = 104 Wh

#: Frozen grid. Fractions of the existing physical capacity -- no continuous
#: scan, no tuning. `0.20` equals the reserve exactly and therefore leaves ZERO
#: usable energy; it is kept in the grid deliberately as an extreme the rule must
#: reject on its own, rather than being quietly dropped in advance.
BATTERY_GRID: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50)


def start_energy_wh(fraction: float) -> float:
    return round(CAPACITY_WH * float(fraction), 6)


#: Frozen BEFORE the profiling split was read. Every criterion is a property of
#: the PLANNER on fixed probe legs; none of them can be computed from an
#: allocator's output.
SELECTION_RULE: dict[str, Any] = {
    "objective": ("find an allocator-independent finite-energy level that puts "
                  "P1 into a meaningful operational regime"),
    "forbidden_inputs": ["transformer delivery rate", "greedy delivery rate",
                         "any allocator comparison", "energy-per-task difference"],
    "criteria": {
        "path_validity_rate": "== 1.0",
        "reserve_violations": "== 0",
        "budget_exhausted_fraction": "< 0.20",
        "median_leg_expansions": "<= 100000  (25% of the 400k cap)",
        "dominance_still_active": ("median states_with_multiple_labels > 0 AND "
                                   "median dominance-pruned labels > 0 -- the "
                                   "battery must still be pruning, or the regime "
                                   "is non-binding and measures nothing"),
        "not_trivial": ("0.05 <= leg_success_rate <= 0.98 -- neither all-fail nor "
                        "all-trivially-succeed"),
    },
    "tie_break": ("among qualifying levels choose the SMALLEST start energy, i.e. "
                  "the tightest battery that still operates. Tighter means more "
                  "dominance pruning, which is the regime the method is designed "
                  "for; the rule is data-independent and fixed in advance."),
    "if_none_qualify": ("STOP and report. Do not widen the grid after seeing the "
                        "data, and do not relax a criterion to admit a level."),
}

PROBE = {
    "name": "allocator_independent_leg_probe",
    "procedure": ("for each profiling scenario, in task-id order and with NO "
                  "allocator involved, plan depot -> task at loaded mass and "
                  "task -> depot at empty mass with the frozen P1 planner, each "
                  "leg starting from the battery level under test"),
    "why": ("a fixed neutral probe measures planner operability only. Any "
            "allocator-derived ordering would let allocation quality leak into "
            "the regime choice."),
    "records": ["success", "expansions", "budget_exhausted", "path_valid",
                "reserve_margin_wh", "labels_admitted", "dominance_pruned",
                "states_with_multiple_labels", "runtime_s"],
}

PROFILING_MANIFEST: dict[str, Any] = {
    "stage": "11-C2 profiling",
    "purpose": "select a battery regime from planner operability alone",
    "c1_commit": C1_COMMIT,
    "c1_status": "COMPLETE, PERMANENT, never superseded or reinterpreted",
    "profiling_block": list(PROFILING_BLOCK),
    "validation_block": list(VALIDATION_BLOCK),
    "validation_status": "REGISTERED, NOT READ during profiling",
    "capacity_wh": CAPACITY_WH,
    "reserve_soc": RESERVE_SOC,
    "reserve_wh": CAPACITY_WH * RESERVE_SOC,
    "battery_grid_fractions": list(BATTERY_GRID),
    "battery_grid_start_wh": [start_energy_wh(f) for f in BATTERY_GRID],
    "battery_rule": ("every UAV in a scenario receives the SAME predefined "
                     "fraction of physical capacity as initial energy; reserve "
                     "semantics unchanged; scenario-fixed and "
                     "allocator-independent"),
    "probe": PROBE,
    "selection_rule": SELECTION_RULE,
    "planner": {"variant": "P1 = resource-aware A* + A1", "resource_dominance": True,
                "use_a1_anchor": True, "dynamic_mode": "swept_mask",
                "max_expansions": 400_000,
                "tag": "stage10-final-classical-planner"},
}


def profiling_sha256() -> str:
    blob = json.dumps(PROFILING_MANIFEST, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluate_operability(stats: dict[str, Any]) -> dict[str, Any]:
    """Apply the frozen criteria to one battery level. No judgement enters here."""
    checks = {
        "path_validity_rate": stats["path_validity_rate"] >= 1.0,
        "reserve_violations": stats["reserve_violations"] == 0,
        "budget_exhausted_fraction": stats["budget_exhausted_fraction"] < 0.20,
        "median_leg_expansions": stats["median_leg_expansions"] <= 100_000,
        "dominance_still_active": (stats["median_states_multi_label"] > 0
                                   and stats["median_dominance_pruned"] > 0),
        "not_trivial": 0.05 <= stats["leg_success_rate"] <= 0.98,
    }
    return {"qualifies": all(checks.values()), "checks": checks}


def select_regime(per_level: dict[float, dict[str, Any]]) -> dict[str, Any]:
    """Mechanical selection: qualifying levels, then smallest start energy."""
    verdicts = {f: evaluate_operability(s) for f, s in per_level.items()}
    qualifying = sorted(f for f, v in verdicts.items() if v["qualifies"])
    if not qualifying:
        return {"selected": None, "qualifying": [], "verdicts": verdicts,
                "outcome": ("NO BATTERY LEVEL QUALIFIED -- stop and report; the "
                            "grid is not widened and no criterion is relaxed")}
    chosen = qualifying[0]
    return {"selected": chosen, "selected_start_wh": start_energy_wh(chosen),
            "qualifying": qualifying, "verdicts": verdicts,
            "tie_break_applied": "smallest qualifying start energy",
            "outcome": "REGIME SELECTED"}
