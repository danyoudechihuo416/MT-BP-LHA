"""
evaluation/stage12d_promote.py
------------------------------
Stage 12-D section 12: write `configs/final_path_planner_v2.yaml`, but only if
the gate said PROMOTE.

The module refuses to write on any other decision. That is the whole reason it
is a module and not a hand-edited file: a config produced by hand after reading
a favourable result is indistinguishable, later, from one produced by the rule.

What v2 IS, in the stage brief's words: a **certified dispatch layer around the
frozen exact planner**. It is not a new approximate planner, and this file must
never describe it as one.

  accept -> return the exact relaxed optimum, which Proposition 1 makes the
            finite-battery optimum
  reject -> invoke exactly the frozen v1 Pareto resource-aware A*, at its
            original 400 000 cap

`stage10-final-classical-planner` is NOT moved, and
`configs/final_path_planner.yaml` is NOT edited. v2 is an addition.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_CONFIG = PROJECT_ROOT / "configs" / "final_path_planner_v2.yaml"
V2_TAG = "stage12-final-certified-planner-v2"
FROZEN_V1_TAG = "stage10-final-classical-planner"

OPERATIONAL_CAP = 400_000

#: Every source file whose behaviour the v2 decision rests on. A change to any
#: of these invalidates the freeze and needs a new validation, not an edit.
PINNED_SOURCES = (
    "planner/resource_certificate.py",
    "planner/astar3d.py",
    "planner/path_planner.py",
    "planner/resource_frontier.py",
    "planner/resource_labels.py",
    "planner/experiment_gate.py",
    "evaluation/stage10d_anchors.py",
    "evaluation/finite_battery_protocol.py",
    "evaluation/path_validity.py",
    "evaluation/resource_exact_reference.py",
    "evaluation/stage12d_promotion_audit.py",
    "evaluation/stage12d_regression_bridge.py",
    "evaluation/stage12d_promotion_gate.py",
)

__all__ = ["PINNED_SOURCES", "V2_CONFIG", "V2_TAG", "source_hashes",
           "write_v2_config"]


def source_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for relative in PINNED_SOURCES:
        path = PROJECT_ROOT / relative
        out[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _head_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          cwd=PROJECT_ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def write_v2_config(decision: dict[str, Any], fallback_case: dict[str, Any],
                    bridge: dict[str, Any]) -> Path:
    """Write the v2 config. Refuses unless the gate said PROMOTE."""
    if decision.get("decision") != "PROMOTE":
        raise PermissionError(
            "stage12d_promote refuses to write a v2 config on decision "
            f"{decision.get('decision')!r}. Failed items: "
            f"{decision.get('failed_items')}. A config written after a "
            "DO_NOT_PROMOTE is a config written because the result was read.")

    hashes = source_hashes()
    case = fallback_case.get("case", {})
    summary = bridge["summary"]
    lines = [
        "# configs/final_path_planner_v2.yaml",
        "# " + "=" * 75,
        "# THE CERTIFIED DISPATCH LAYER AROUND THE FROZEN EXACT PLANNER.",
        "#",
        f"# Promoted at Stage 12-D, commit {_head_commit()}, tag {V2_TAG}.",
        "#",
        "# v2 is NOT a new planner and NOT an approximation. It is a dispatch",
        "# decision in front of the Stage 10-D1 freeze:",
        "#",
        "#   accept -> return the exact relaxed optimum, which Proposition 1",
        "#             makes the finite-battery optimum",
        "#   reject -> invoke exactly the frozen v1 Pareto resource-aware A*,",
        "#             at its original 400 000 cap",
        "#",
        "# There is no learned component anywhere in this file. The project's",
        "# one supported learned contribution is the Stage 7 allocator, which",
        "# sits in a different layer.",
        "#",
        f"# `{FROZEN_V1_TAG}` is UNCHANGED and",
        "# `configs/final_path_planner.yaml` is untouched. v2 is an addition,",
        "# not a replacement of the record.",
        "# " + "=" * 75,
        "",
        "final_path_planner_v2:",
        "  version: stage12.certified_dispatch.v1",
        f"  frozen_at_commit: {_head_commit()}",
        f"  tag: {V2_TAG}",
        f"  wraps: {FROZEN_V1_TAG}",
        "  learned_components: none",
        "  is_a_new_planner: false",
        "  description: certified dispatch layer around the frozen exact planner",
        "",
        "  # ---- the dispatch ------------------------------------------------",
        "  planner: certified_resource_inactivity_screen",
        "  relaxed_solver:",
        "    kind: exact A1 search",
        "    module: planner.path_planner.PathPlanner.plan_leg",
        "    start_energy_wh: null           # the resource dimension removed",
        "    anchor: A1 voxel-only backward reverse potential",
        "  certificate:",
        "    kind: authoritative finite-battery replay",
        "    energy_source: planner.astar3d.TransitionModel.step_energy",
        "    why: |",
        "      The search prunes with the tabulated _Primitive.energy, not",
        "      ConstraintChecker.edge_cost. The two differ by 5.4e-05 Wh on the",
        "      fixture path, and inside that window the tabulated replay rejects",
        "      while edge_cost accepts. A disagreement above 1e-9 with the",
        "      planner's own total REFUSES the certificate.",
        "    prefixes_checked: all",
        "    constraint_6_home_term: included",
        "  accept:",
        "    returns: the exact relaxed optimum",
        "    justification: |",
        "      Proposition 1. The relaxed no-battery problem's feasible set",
        "      contains the finite-battery one and the cost is shared, so a",
        "      relaxed optimum that is finite-battery feasible is a",
        "      finite-battery optimum.",
        "  reject:",
        "    returns: frozen v1 Pareto resource-aware A*",
        "    relaxed_path_reuse: none        # discarded entirely, never repaired",
        f"    operational_cap: {OPERATIONAL_CAP}",
        "",
        "  # ---- the budget ---------------------------------------------------",
        f"  operational_cap: {OPERATIONAL_CAP}",
        "  operational_cap_raised: false",
        "  audit_cap_note: |",
        f"    The Stage 12-D correctness audit used {fallback_case.get('audit_cap')}",
        "    expansions to settle ONE correctness question. That is not a",
        "    deployment budget and is not this planner's cap. Raising the first",
        "    was not raising the second.",
        "",
        "  # ---- scope, inherited and not widened ------------------------------",
        "  scope:",
        "    dynamic_collision_mode: [ignore, swept_mask]",
        "    time_indexed: refused           # resource dominance is proved for",
        "                                    # time-free views only",
        "    state_key_mode: voxel_heading",
        "    resource_dominance: true",
        "    allow_reopen: true",
        "",
        "  # ---- unchanged from v1 ---------------------------------------------",
        "  cost_weights:",
        "    w_distance: 0.0",
        "    w_energy: 1.0",
        "    w_time: 0.2",
        "    w_risk: 0.4",
        "    w_turn: 0.05",
        "  battery:",
        "    capacity_wh: 520.0",
        "    reserve_soc: 0.20",
        "    feasibility: E_out + E_return + E_reserve <= E_available",
        "",
        "  # ---- provenance -----------------------------------------------------",
        "  provenance:",
        f"    promotion_audit_manifest_sha256: {fallback_case.get('manifest_sha256')}",
        f"    regression_bridge_manifest_sha256: {bridge.get('bridge_manifest_sha256')}",
        f"    promotion_split: {fallback_case.get('split')}",
        "    binding_fallback_case:",
        f"      city: {case.get('city')}",
        f"      subarea: {case.get('subarea_name')}",
        f"      extent_m: {fallback_case.get('extent_m')}",
        f"      e_min_wh: {fallback_case.get('e_min_wh')}",
        f"      e_obj_wh: {fallback_case.get('e_obj_wh')}",
        f"      start_energy_wh: {fallback_case.get('start_energy_wh')}",
        "    regression_bridge:",
        f"      compared: {summary['compared']}",
        f"      agree: {summary['agree']}",
        f"      disagreements: {summary['disagreements']}",
        f"      v1_unsolved_excluded: {summary['v1_unsolved_excluded']}",
        "    source_sha256:",
    ]
    for relative, digest in hashes.items():
        lines.append(f"      {relative}: {digest}")
    lines += [
        "",
        "  # ---- what this freeze does NOT claim ---------------------------------",
        "  not_claimed:",
        "    uniform_speedup: |",
        "      The screen is a regime-dependent accelerator with a proof. It",
        "      skips the Pareto search only when the battery is provably",
        "      inactive; when it is not, v2 pays the relaxed solve AND the full",
        "      fallback.",
        "    approximation: |",
        "      v2 is exact on both branches. Accept returns the relaxed optimum",
        "      that Proposition 1 certifies; reject returns the frozen exact",
        "      planner's own answer.",
        "    time_indexed_validity: |",
        "      Not proved, not measured, refused at the API. Do not describe a",
        "      time-indexed run as bounded.",
        "",
    ]
    V2_CONFIG.write_text("\n".join(lines), encoding="utf-8")
    return V2_CONFIG


def promotion_record(decision: dict[str, Any], fallback_case: dict[str, Any],
                     bridge: dict[str, Any]) -> dict[str, Any]:
    """The audit record, written whichever way the decision went."""
    promoted = decision.get("decision") == "PROMOTE"
    return {
        "stage": "12-D: final planner-v2 promotion audit",
        "decision": decision.get("decision"),
        "failed_items": decision.get("failed_items"),
        "gate": decision,
        "prior_blocker": "F_real_city_fallback_feasible_branch (Stage 12-C)",
        "v2_definition": ("a certified dispatch layer around the frozen exact "
                          "planner -- not a new approximate planner"),
        "config_created": (str(V2_CONFIG.relative_to(PROJECT_ROOT))
                           if promoted else None),
        "config_sha256": (hashlib.sha256(V2_CONFIG.read_bytes()).hexdigest()
                          if promoted and V2_CONFIG.exists() else None),
        "tag_created": V2_TAG if promoted else None,
        "frozen_v1_tag_moved": False,
        "operational_cap": OPERATIONAL_CAP,
        "operational_cap_raised": False,
        "source_sha256": source_hashes(),
        "formal_three_city_experiment": (
            "UNBLOCKED -- both allocator arms must run on "
            f"{V2_TAG}, with no method-specific planner choice"
            if promoted else
            "FORMAL_THREE_CITY_EXPERIMENT_BLOCKED"),
        "if_blocked_do_not": (
            None if promoted else
            ["return to 600 m", "raise the 400 000 cap",
             "use the screen informally", "run formal city experiments"]),
        "bridge_summary": bridge.get("summary", {}) if bridge else None,
        "fallback_case_outcome": (fallback_case or {}).get("outcome"),
    }


def _json_default(obj: Any) -> Any:
    return str(obj)


def write_promotion_record(record: dict[str, Any]) -> Path:
    out = (PROJECT_ROOT / "experiments" / "results" / "stage12d_promotion"
           / "planner_v2_promotion_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=_json_default),
                   encoding="utf-8")
    return out
