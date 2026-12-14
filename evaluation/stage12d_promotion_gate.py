"""
evaluation/stage12d_promotion_gate.py
-------------------------------------
Stage 12-D section 11: the nine-item promotion gate.

Every item is READ FROM A RECORD. None is asserted in prose here, and none is
satisfied by this module's own opinion -- the point of a gate is that it can
fail, and a gate whose evidence is a sentence someone typed cannot.

The brief's closing instruction governs the whole file: **do not use runtime
superiority as a substitute for any item.** v2 exists because it is
computationally different, and that difference is exactly the thing that must
not be allowed to stand in for correctness. No item below reads a runtime, an
expansion count or a solve rate.

A single failing item gives `DO_NOT_PROMOTE`. There is no weighting, no
majority, and no "substantially satisfied".
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage12d_promotion"

#: The frozen classical planner. Item 9 checks it has not moved.
FROZEN_TAG = "stage10-final-classical-planner"
FROZEN_CONFIG = PROJECT_ROOT / "configs" / "final_path_planner.yaml"

#: Where the frozen tag has pointed since it was created (2026-08-28).
#:
#: Note this is NOT `final_path_planner.yaml`'s `frozen_at_commit: 4971b9f`.
#: That field names the Stage 10-D1 commit whose MEASUREMENTS the freeze rests
#: on; the tag points at `c4bc864`, the commit that wrote the freeze one step
#: later. Both are right about different things, and item 9 checks the tag has
#: not MOVED -- "it still resolves" is not the same claim.
EXPECTED_FROZEN_TAG_COMMIT = "c4bc864"

#: The operational cap, the cost weights and the battery semantics that item 9
#: requires to be unchanged. These are the values of record, not aspirations:
#: each is read back out of `configs/default.yaml` and compared.
EXPECTED_CAP = 400_000
EXPECTED_WEIGHTS = {"w_distance": 0.0, "w_energy": 1.0, "w_time": 0.2,
                    "w_risk": 0.4, "w_turn": 0.05}
EXPECTED_BATTERY = {"capacity_wh": 520.0, "reserve_fraction": 0.2}

__all__ = ["FROZEN_TAG", "GATE_ITEMS", "evaluate_gate"]

GATE_ITEMS = (
    "1_proposition_1_valid",
    "2_acceptance_audit_zero_violations",
    "3_rejection_audit_zero_violations",
    "4_section16_passes",
    "5_real_city_reject_fallback_feasible_case_passes",
    "6_independent_exact_agreement_passes",
    "7_regression_bridge_zero_scientific_disagreements",
    "8_three_city_smoke_validity_passes",
    "9_no_cap_weights_or_battery_semantics_changed",
)


def _read(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _item(status: bool | None, evidence: str, **extra: Any) -> dict[str, Any]:
    return {"status": ("PASS" if status is True
                       else "FAIL" if status is False else "UNEVALUATED"),
            "evidence": evidence, **extra}


# --------------------------------------------------------------------------- #
# item 9 -- nothing formal moved
# --------------------------------------------------------------------------- #
def _frozen_semantics_unchanged() -> dict[str, Any]:
    """Cap, weights, battery semantics and the frozen tag, checked mechanically.

    Item 9 is the one that a promotion is most likely to violate by accident:
    the temptation, once v2 looks good, is to give it a little more budget or a
    slightly different objective and call the result the same experiment.
    """
    import yaml

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    common = cfg["planner"]["common"]
    findings: list[str] = []

    cap = int(common.get("max_expansions", EXPECTED_CAP))
    if cap != EXPECTED_CAP:
        findings.append(f"operational cap is {cap}, expected {EXPECTED_CAP}")

    weights = dict(common.get("cost", {}) or {})
    for key, expected in EXPECTED_WEIGHTS.items():
        found = float(weights.get(key, float("nan")))
        if abs(found - expected) > 1e-12:
            findings.append(f"{key} is {found}, expected {expected}")

    battery = dict(cfg["uav"].get("battery", {}) or {})
    for key, expected in EXPECTED_BATTERY.items():
        found = float(battery.get(key, float("nan")))
        if abs(found - expected) > 1e-12:
            findings.append(f"battery.{key} is {found}, expected {expected}")

    # The frozen tag must still point where it did. `git tag` is the record;
    # a file listing the hash would just be a copy that can drift.
    tag_commit = None
    try:
        tag_commit = subprocess.run(
            ["git", "rev-list", "-n", "1", FROZEN_TAG],
            cwd=PROJECT_ROOT, capture_output=True, text=True,
            check=True).stdout.strip()
    except Exception as exc:                       # pragma: no cover - env
        findings.append(f"could not resolve {FROZEN_TAG}: {exc}")
    else:
        if not tag_commit.startswith(EXPECTED_FROZEN_TAG_COMMIT):
            findings.append(
                f"{FROZEN_TAG} points at {tag_commit[:7]}, expected "
                f"{EXPECTED_FROZEN_TAG_COMMIT} -- the frozen tag has MOVED")

    if not FROZEN_CONFIG.exists():
        findings.append(f"{FROZEN_CONFIG.name} is missing")

    return _item(not findings,
                 ("cap, cost weights, battery semantics and the frozen tag all "
                  "read back unchanged" if not findings
                  else "; ".join(findings)),
                 operational_cap=cap, cost_weights=weights,
                 battery=battery, frozen_tag=FROZEN_TAG,
                 frozen_tag_commit=tag_commit,
                 frozen_tag_expected=EXPECTED_FROZEN_TAG_COMMIT,
                 findings=findings)


# --------------------------------------------------------------------------- #
# the gate
# --------------------------------------------------------------------------- #
def evaluate_gate(*, fallback_case: dict[str, Any] | None = None,
                  bridge: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply all nine items and return PROMOTE or DO_NOT_PROMOTE."""
    prior = _read(PROJECT_ROOT / "experiments" / "results" / "stage12c_fallback"
                  / "planner_v2_promotion_decision.json")
    acceptance = _read(PROJECT_ROOT / "experiments" / "results"
                       / "stage12b_certificate_audit" / "summary.json")
    rejection = _read(PROJECT_ROOT / "experiments" / "results"
                      / "stage12b_rejection_audit" / "summary.json")
    smoke = _read(PROJECT_ROOT / "experiments" / "results" / "stage12b_smoke"
                  / "stage12b_smoke_report.json")
    if fallback_case is None:
        fallback_case = _read(RESULT_DIR / "realcity_binding_fallback_case.json")
    if bridge is None:
        bridge = _read(RESULT_DIR / "planner_v2_regression_bridge.json")

    items: dict[str, Any] = {}

    # 1 -- Proposition 1. Carried forward from Stage 12-C, which passed it, and
    # only valid while the proof record still exists and the proof tests hold.
    proof_doc = (PROJECT_ROOT / "docs"
                 / "STAGE12B_RESOURCE_INACTIVITY_CERTIFICATE.md")
    prior_a = (prior or {}).get("criteria", {}).get("A_proposition_1_valid", {})
    items[GATE_ITEMS[0]] = _item(
        proof_doc.exists() and prior_a.get("status") == "PASS",
        f"{prior_a.get('evidence', 'no prior record')}; proof record present",
        record=str(proof_doc.relative_to(PROJECT_ROOT)),
        carried_from="Stage 12-C criterion A")

    # 2 -- acceptance audit.
    if acceptance is None:
        items[GATE_ITEMS[1]] = _item(None, "acceptance audit summary missing")
    else:
        ok = (int(acceptance["total_violations"]) == 0
              and int(acceptance["n_scored"]) > 0)
        items[GATE_ITEMS[1]] = _item(
            ok, (f"{acceptance['n_scored']} scored, "
                 f"{acceptance['total_violations']} violations"),
            split=acceptance.get("split"),
            coverage_caveat=acceptance.get("coverage_class"),
            acceptance_rate_is_not_a_finding=acceptance.get(
                "acceptance_rate_is_not_a_finding"))

    # 3 -- rejection audit.
    if rejection is None:
        items[GATE_ITEMS[2]] = _item(None, "rejection audit summary missing")
    else:
        ok = (int(rejection["total_violations"]) == 0
              and int(rejection["n_scored"]) > 0
              and bool(rejection.get("non_vacuous")))
        items[GATE_ITEMS[2]] = _item(
            ok, (f"{rejection['n_scored']} scored, {rejection['rejections']} "
                 f"rejections, {rejection['fallbacks']} fallbacks, "
                 f"{rejection['total_violations']} violations"),
            split=rejection.get("split"),
            fallbacks_that_found_a_path=rejection.get(
                "fallbacks_that_found_a_path"),
            coverage_caveat=("kappa < 1 puts the battery below E_min, so this "
                             "grid can only reach infeasible outcomes"))

    # 4 -- section 16, from the bridge's cohort B against the INDEPENDENT
    # reference, not merely against v1.
    if bridge is None:
        items[GATE_ITEMS[3]] = _item(None, "regression bridge not run")
    else:
        cohort_b = next((c for c in bridge["cohorts"] if c["cohort"] == "B"),
                        None)
        record = (cohort_b or {}).get("records", [{}])[0]
        ok = (record.get("verdict") == "AGREE"
              and bool(record.get("v1_matches_independent_reference"))
              and bool(record.get("v2_matches_independent_reference")))
        items[GATE_ITEMS[3]] = _item(
            ok, ("both arms return the independent reference "
                 f"J* = {record.get('independent_reference_cost')}"),
            v1_cost=record.get("v1", {}).get("cost"),
            v2_cost=record.get("v2", {}).get("cost"),
            verdict=record.get("verdict"))

    # 5 -- the real-city reject -> fallback -> FEASIBLE case. The one item
    # Stage 12-C could not satisfy.
    if fallback_case is None:
        items[GATE_ITEMS[4]] = _item(None, "fallback case record missing")
    else:
        ok = (fallback_case.get("outcome")
              == "REAL_CITY_BINDING_FALLBACK_CASE_PASSES")
        case = fallback_case.get("case", {})
        items[GATE_ITEMS[4]] = _item(
            ok, (f"{case.get('city')}/{case.get('subarea_name')}: "
                 f"{fallback_case.get('outcome')}"),
            requirements_passed=fallback_case.get("requirements_passed"),
            requirements_failed=fallback_case.get("requirements_failed"),
            operational_cap_raised=fallback_case.get("operational_cap_raised"),
            audit_cap=fallback_case.get("audit_cap"),
            audit_cap_note=fallback_case.get("audit_cap_note"))

    # 6 -- the independent exact reference, at audit conditions.
    if fallback_case is None:
        items[GATE_ITEMS[5]] = _item(None, "fallback case record missing")
    else:
        agreement = fallback_case.get("J_exact_agreement")
        reference = fallback_case.get("reference", {})
        # True -> PASS, False -> FAIL, None -> UNEVALUATED. All three are
        # distinct claims and only the first promotes. A reference that did not
        # finish has NOT disagreed, and recording it as a disagreement would
        # assert something much stronger than the record supports -- the same
        # distinction as `budget_exhausted` is not `infeasible`, one level up.
        if agreement is True:
            evidence = ("independent finite-battery exact solver agrees within "
                        f"{fallback_case.get('J_cost_difference')}")
        elif agreement is False:
            evidence = ("independent exact solver DISAGREES by "
                        f"{fallback_case.get('J_cost_difference')}")
        elif "reference" not in fallback_case:
            evidence = ("the independent exact reference was never STARTED: it "
                        "runs only on a path the fallback returned, and the "
                        "fallback returned none. Not a disagreement, and not "
                        "an unfinished solve -- an unreached step.")
        else:
            evidence = ("the independent exact reference did not complete: "
                        f"{reference.get('failure_reason') or 'no reason given'}"
                        ". Not a disagreement -- an unfinished check.")
        items[GATE_ITEMS[5]] = _item(
            agreement, evidence,
            reference_cost=reference.get("cost"),
            reference_completed=reference.get("success"),
            settled_labels=reference.get("settled_labels"),
            cost_difference=fallback_case.get("J_cost_difference"))

    # 7 -- the regression bridge.
    if bridge is None:
        items[GATE_ITEMS[6]] = _item(None, "regression bridge not run")
    else:
        summary = bridge["summary"]
        ok = (summary["outcome"] == "ZERO_SCIENTIFIC_DISAGREEMENTS"
              and summary["compared"] > 0)
        items[GATE_ITEMS[6]] = _item(
            ok, (f"{summary['agree']}/{summary['compared']} compared pairs "
                 f"agree, {summary['disagreements']} disagreements"),
            per_cohort=summary["per_cohort"],
            v1_unsolved_excluded=summary["v1_unsolved_excluded"],
            excluded_because=("`budget_exhausted` is not `infeasible`, so an "
                              "unsolved v1 leaves nothing to compare against"))

    # 8 -- three-city smoke path validity. Two independent sources: the Stage
    # 12-B smoke record, and cohort D of this bridge.
    smoke_valid = None
    smoke_detail = "smoke report missing"
    if smoke is not None:
        cities = smoke.get("cities", {})
        checks: list[bool] = []
        planned: list[bool] = []
        for _city, payload in (cities.items() if isinstance(cities, dict)
                               else []):
            probe = payload.get("probe") or {}
            planned.append(bool(probe.get("planned")))
            validity = probe.get("path_validity")
            if validity is not None:
                checks.append(bool(validity.get("valid")))
        # Every city must have produced a path AND that path must validate.
        # `all([])` is True, so the emptiness of `checks` is checked explicitly
        # rather than left to carry the item.
        smoke_valid = (len(checks) == len(planned) > 0
                       and all(planned) and all(checks))
        smoke_detail = (f"{sum(checks)}/{len(checks)} smoke paths validate "
                        f"across {len(planned)} cities")
    bridge_d = None
    if bridge is not None:
        cohort_d = next((c for c in bridge["cohorts"] if c["cohort"] == "D"),
                        None)
        if cohort_d is not None:
            verdicts = [r.get("verdict") for r in cohort_d["records"]
                        if not r.get("skipped")]
            bridge_d = bool(verdicts) and all(
                v in ("AGREE", "V1_UNSOLVED_EXCLUDED") for v in verdicts)
    items[GATE_ITEMS[7]] = _item(
        None if smoke_valid is None else bool(smoke_valid and bridge_d is not False),
        smoke_detail, bridge_cohort_d_clean=bridge_d)

    # 9 -- nothing formal moved.
    # Already an item; wrapping it again would push its computed status into
    # the `status` slot and silently turn a PASS into UNEVALUATED.
    items[GATE_ITEMS[8]] = _frozen_semantics_unchanged()

    failed = [k for k, v in items.items() if v["status"] != "PASS"]
    return {
        "stage": "12-D section 11: planner-v2 promotion gate",
        "rule": ("PROMOTE only if all nine items PASS. A single failing item "
                 "gives DO_NOT_PROMOTE; there is no weighting and no majority."),
        "runtime_is_not_evidence": (
            "no item reads a runtime, an expansion count or a solve rate. v2 "
            "being computationally different is the reason it exists and is "
            "never a substitute for a correctness item."),
        "items": items,
        "failed_items": failed,
        "decision": "PROMOTE" if not failed else "DO_NOT_PROMOTE",
    }
