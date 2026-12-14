"""
tests/test_stage12d_bridge_and_gate.py
--------------------------------------
Stage 12-D: the regression bridge's comparison rule, and the promotion gate.

These hold the two lines the stage brief draws hardest.

The first is that v2's advantage is COMPUTATIONAL and must never be allowed to
stand in for correctness. v2 is faster on the cohorts where it accepts; that is
the point of it, and it is exactly why a gate item that quietly read a runtime
would pass for the wrong reason. So both the comparison and the gate are tested
for what they do NOT look at.

The second is that an unsolved v1 is not a v2 win. `budget_exhausted` is not
`infeasible` -- nobody proved no route exists -- so those pairs are excluded,
not scored.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from evaluation import stage12d_promotion_gate as gate_mod
from evaluation import stage12d_regression_bridge as bridge
from evaluation.stage12d_promotion_gate import GATE_ITEMS, evaluate_gate
from evaluation.stage12d_regression_bridge import COST_TOL, compare
from planner.experiment_gate import DEFAULT_EXPANSION_CAP

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

START_ENERGY = 400.0
RESERVE = 104.0


def _arm(cost: float = 10.0, energy: float = 50.0, *, first=(1, 1, 1),
         last=(9, 9, 9), expansions: int = 100, wall: float = 1.0) -> dict:
    return {"solved": True, "cost": cost, "energy_wh": energy,
            "expansions": expansions, "wall_s": wall,
            "first_voxel": list(first), "last_voxel": list(last),
            "path_length": 12}


def _compare(v1: dict, v2: dict, replay: bool | None = True) -> dict:
    return compare(v1, v2, start_energy_wh=START_ENERGY, reserve_wh=RESERVE,
                   v2_replay_feasible=replay)


# --------------------------------------------------------------------------- #
# the comparison rule
# --------------------------------------------------------------------------- #
def test_identical_answers_agree() -> None:
    assert _compare(_arm(), _arm())["verdict"] == "AGREE"


def test_a_cost_difference_above_tolerance_is_a_disagreement() -> None:
    out = _compare(_arm(cost=10.0), _arm(cost=10.0 + 10 * COST_TOL))
    assert out["verdict"] == "DISAGREEMENT"
    assert any("cost differs" in r for r in out["disagreements"])


def test_a_cost_difference_below_tolerance_still_agrees() -> None:
    out = _compare(_arm(cost=10.0), _arm(cost=10.0 + COST_TOL / 10))
    assert out["verdict"] == "AGREE"


def test_a_reserve_breach_is_a_disagreement_even_when_costs_match() -> None:
    """Cost equality is not enough. A path that eats the reserve is wrong."""
    out = _compare(_arm(energy=50.0), _arm(energy=50.0))
    assert out["verdict"] == "AGREE"
    breach = _compare(_arm(energy=50.0),
                      _arm(energy=START_ENERGY - RESERVE + 1.0))
    assert breach["verdict"] == "DISAGREEMENT"
    assert any("reserve" in r for r in breach["disagreements"])


def test_a_failed_replay_is_a_disagreement() -> None:
    out = _compare(_arm(), _arm(), replay=False)
    assert out["verdict"] == "DISAGREEMENT"
    assert any("replay" in r for r in out["disagreements"])


def test_different_terminals_are_a_disagreement() -> None:
    out = _compare(_arm(), _arm(last=(8, 8, 8)))
    assert out["verdict"] == "DISAGREEMENT"
    assert any("goal voxel" in r for r in out["disagreements"])


def test_v2_failing_where_v1_solved_is_a_disagreement() -> None:
    out = _compare(_arm(), {"solved": False, "failure_reason": "budget"})
    assert out["verdict"] == "DISAGREEMENT"
    assert out["disagreements"] == ["v2_did_not_solve_where_v1_did"]


# --------------------------------------------------------------------------- #
# what the comparison must NOT do
# --------------------------------------------------------------------------- #
def test_an_unsolved_v1_is_excluded_not_scored() -> None:
    """`budget_exhausted` is not `infeasible`, so there is nothing to compare.

    Counting these as v2 wins is the single easiest way to turn a correctness
    bridge into a performance argument, so the verdict is its own value and the
    pair is marked not comparable.
    """
    out = _compare({"solved": False, "failure_reason": "budget exhausted"},
                   _arm())
    assert out["verdict"] == "V1_UNSOLVED_EXCLUDED"
    assert out["comparable"] is False
    assert "infeasible" in out["why"]


def test_runtime_and_expansions_never_decide_a_verdict() -> None:
    """v2 being 100x faster with 1000x fewer expansions changes nothing."""
    slow_v1 = _arm(expansions=400_000, wall=300.0)
    fast_v2 = _arm(expansions=210, wall=2.7)
    assert _compare(slow_v1, fast_v2)["verdict"] == "AGREE"

    # and the reverse: v2 being slower is not a failure either
    assert _compare(_arm(expansions=100, wall=1.0),
                    _arm(expansions=400_000, wall=300.0))["verdict"] == "AGREE"


def test_compare_reads_no_timing_or_expansion_field() -> None:
    """Source-level, because the behavioural test above can only sample.

    A future edit that made `compare` glance at `wall_s` would still pass the
    two cases above if it happened to agree on them.
    """
    tree = ast.parse(pathlib.Path(bridge.__file__).read_text(encoding="utf-8"))
    func = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "compare")
    forbidden = {"wall_s", "expansions", "total_expanded", "relaxed_expanded",
                 "fallback_expanded", "runtime_s"}
    seen = {node.value for node in ast.walk(func)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert not (seen & forbidden), (
        f"compare() names {sorted(seen & forbidden)}; the agreement rule is "
        "correctness only")


# --------------------------------------------------------------------------- #
# the bridge does not move the budget
# --------------------------------------------------------------------------- #
def test_the_bridge_runs_at_the_unraised_operational_cap() -> None:
    assert bridge.OPERATIONAL_CAP == DEFAULT_EXPANSION_CAP == 400_000
    assert bridge.BRIDGE_MANIFEST["operational_cap_raised"] is False
    cfg = bridge._base_config()
    assert cfg["planner"]["common"]["max_expansions"] == 400_000


def test_cohort_e_is_declared_agreements_only() -> None:
    """E's solve counts are reference. The affordability verdict is not
    correctness evidence for v2, and must not leak into the gate."""
    entry = bridge.BRIDGE_MANIFEST["cohorts"]["E_900m_cohort"]
    assert entry["contributes_to_gate"] == "agreements only"
    assert entry["extent_not_reopened"] is True
    assert entry["affordability_result_is_not_v2_evidence"] is True


# --------------------------------------------------------------------------- #
# the promotion gate
# --------------------------------------------------------------------------- #
def _passing_inputs() -> tuple[dict, dict]:
    fallback_case = {
        "outcome": "REAL_CITY_BINDING_FALLBACK_CASE_PASSES",
        "case": {"city": "shanghai", "subarea_name": "west"},
        "requirements_passed": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        "requirements_failed": [],
        "operational_cap_raised": False, "audit_cap": 8_000_000,
        "audit_cap_note": "correctness only",
        "J_exact_agreement": True, "J_cost_difference": 0.0,
        "reference": {"cost": 12.0, "settled_labels": 10, "success": True,
                      "failure_reason": ""},
    }
    section16 = {
        "cohort": "B", "verdict": "AGREE",
        "independent_reference_cost": 11.973935,
        "v1_matches_independent_reference": True,
        "v2_matches_independent_reference": True,
        "v1": {"cost": 11.973935}, "v2": {"cost": 11.973935},
    }
    bridge_record = {
        "cohorts": [{"cohort": "B", "records": [section16]},
                    {"cohort": "D", "records": [{"verdict": "AGREE"}]}],
        "summary": {"outcome": "ZERO_SCIENTIFIC_DISAGREEMENTS",
                    "compared": 60, "agree": 60, "disagreements": 0,
                    "v1_unsolved_excluded": 4, "per_cohort": {}},
    }
    return fallback_case, bridge_record


def test_all_nine_items_pass_gives_promote() -> None:
    fallback_case, bridge_record = _passing_inputs()
    decision = evaluate_gate(fallback_case=fallback_case, bridge=bridge_record)
    assert decision["failed_items"] == []
    assert decision["decision"] == "PROMOTE"
    assert set(decision["items"]) == set(GATE_ITEMS)


@pytest.mark.parametrize("break_it, expected", [
    (lambda f, b: f.update({"outcome": "REQUIREMENTS_NOT_MET"}),
     "5_real_city_reject_fallback_feasible_case_passes"),
    (lambda f, b: f.update({"J_exact_agreement": False}),
     "6_independent_exact_agreement_passes"),
    (lambda f, b: b["summary"].update(
        {"outcome": "SCIENTIFIC_DISAGREEMENTS_FOUND", "disagreements": 1}),
     "7_regression_bridge_zero_scientific_disagreements"),
    (lambda f, b: b["cohorts"][0]["records"][0].update(
        {"v2_matches_independent_reference": False}),
     "4_section16_passes"),
])
def test_any_single_failing_item_blocks_promotion(break_it, expected) -> None:
    """No weighting, no majority: one failure is a DO_NOT_PROMOTE."""
    fallback_case, bridge_record = _passing_inputs()
    break_it(fallback_case, bridge_record)
    decision = evaluate_gate(fallback_case=fallback_case, bridge=bridge_record)
    assert decision["decision"] == "DO_NOT_PROMOTE"
    assert expected in decision["failed_items"]


def test_a_missing_record_is_unevaluated_and_still_blocks(
        tmp_path, monkeypatch) -> None:
    """An absent record must never read as a pass.

    The absence is forced by repointing RESULT_DIR at an empty directory.
    Passing `fallback_case=None` alone is not enough -- the gate then loads the
    real record from disk, which is correct behaviour and was silently making
    this test pass for the wrong reason before Stage 12-D produced one.
    """
    monkeypatch.setattr(gate_mod, "RESULT_DIR", tmp_path)
    decision = evaluate_gate(fallback_case=None, bridge=None)
    for key in ("4_section16_passes",
                "5_real_city_reject_fallback_feasible_case_passes",
                "6_independent_exact_agreement_passes",
                "7_regression_bridge_zero_scientific_disagreements"):
        assert decision["items"][key]["status"] == "UNEVALUATED"
    assert decision["decision"] == "DO_NOT_PROMOTE"


def test_the_gate_reads_no_runtime_solve_rate_or_expansion_count() -> None:
    """The brief forbids runtime superiority as a substitute for any item."""
    tree = ast.parse(
        pathlib.Path(gate_mod.__file__).read_text(encoding="utf-8"))
    forbidden = {"wall_s", "runtime_s", "total_runtime_s", "expansions",
                 "total_expanded", "solve_rate", "solve_rate_400k",
                 "median_runtime_all_s"}
    # Only string SUBSCRIPTS and .get() keys count -- the module explains in
    # prose that it reads none of these, and that prose must not trip the test.
    named: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.slice,
                                                          ast.Constant):
            if isinstance(node.slice.value, str):
                named.add(node.slice.value)
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and node.func.attr == "get" and node.args
              and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)):
            named.add(node.args[0].value)
    assert not (named & forbidden), (
        f"the gate reads {sorted(named & forbidden)}")


def test_item_9_checks_the_frozen_tag_and_the_real_config() -> None:
    item = gate_mod._frozen_semantics_unchanged()
    assert item["status"] == "PASS", item["findings"]
    assert item["operational_cap"] == 400_000
    assert item["frozen_tag"] == "stage10-final-classical-planner"
    assert item["frozen_tag_commit"], "the frozen tag must still resolve"


# --------------------------------------------------------------------------- #
# writing the v2 config
# --------------------------------------------------------------------------- #
def test_the_v2_config_is_not_written_on_do_not_promote() -> None:
    """A config hand-written after a favourable read is indistinguishable,
    later, from one produced by the rule. So the rule writes it."""
    from evaluation.stage12d_promote import write_v2_config

    with pytest.raises(PermissionError):
        write_v2_config({"decision": "DO_NOT_PROMOTE", "failed_items": ["5"]},
                        {}, {"summary": {}})


def test_every_pinned_source_exists() -> None:
    from evaluation.stage12d_promote import PINNED_SOURCES, source_hashes

    hashes = source_hashes()
    assert set(hashes) == set(PINNED_SOURCES)
    assert all(len(v) == 64 for v in hashes.values())


def test_promotion_never_moves_the_v1_tag() -> None:
    from evaluation import stage12d_promote as promote

    assert promote.FROZEN_V1_TAG == "stage10-final-classical-planner"
    assert promote.V2_TAG == "stage12-final-certified-planner-v2"
    assert promote.V2_TAG != promote.FROZEN_V1_TAG
    record = promote.promotion_record(
        {"decision": "DO_NOT_PROMOTE", "failed_items": ["5"]}, {},
        {"summary": {}})
    assert record["frozen_v1_tag_moved"] is False
    assert record["tag_created"] is None
    assert record["config_created"] is None
    assert "BLOCKED" in record["formal_three_city_experiment"]


def test_item_6_separates_a_disagreement_from_an_unfinished_check() -> None:
    """Both block. They are not the same claim.

    The audit's exact reference is an exhaustive label-setting solve and can
    run out of its own audit budget. Recording that as FAIL would assert the
    two planners disagreed -- much stronger than the record supports, and the
    same error as calling `budget_exhausted` `infeasible`.
    """
    fallback_case, bridge_record = _passing_inputs()
    fallback_case["J_exact_agreement"] = None
    fallback_case["reference"] = {"success": False, "cost": None,
                                  "settled_labels": 80_000_000,
                                  "failure_reason": "settled-label budget"}
    decision = evaluate_gate(fallback_case=fallback_case, bridge=bridge_record)
    item = decision["items"]["6_independent_exact_agreement_passes"]
    assert item["status"] == "UNEVALUATED"
    assert "did not complete" in item["evidence"]
    assert decision["decision"] == "DO_NOT_PROMOTE"

    fallback_case["J_exact_agreement"] = False
    fallback_case["J_cost_difference"] = 0.31
    decision = evaluate_gate(fallback_case=fallback_case, bridge=bridge_record)
    item = decision["items"]["6_independent_exact_agreement_passes"]
    assert item["status"] == "FAIL"
    assert "DISAGREES" in item["evidence"]


def test_item_9_catches_a_moved_frozen_tag(monkeypatch) -> None:
    """"It still resolves" is not the claim. "It has not moved" is.

    `final_path_planner.yaml` records `frozen_at_commit: 4971b9f` -- the Stage
    10-D1 commit whose measurements the freeze rests on -- while the tag points
    at the freeze commit one step later. Both are right about different things,
    which is exactly why the expected target is pinned explicitly rather than
    read off the config.
    """
    monkeypatch.setattr(gate_mod, "EXPECTED_FROZEN_TAG_COMMIT", "deadbee")
    item = gate_mod._frozen_semantics_unchanged()
    assert item["status"] == "FAIL"
    assert any("has MOVED" in f for f in item["findings"])
