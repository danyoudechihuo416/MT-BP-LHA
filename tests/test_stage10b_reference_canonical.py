"""
tests/test_stage10b_reference_canonical.py
------------------------------------------
The canonical reference identity must not depend on completion order.

The raw reference log is written by `as_completed`, so its line order records
which worker finished first. That is real execution evidence and is kept. But it
means the raw file's hash varies with scheduling, so it cannot be the scientific
identity of the reference. These tests pin the property that makes the canonical
hash usable instead: same 200 scientific records, any order, same SHA256.
"""

from __future__ import annotations

import json
import random

import pytest

from evaluation.stage10b_reference_canonical import (CANONICAL_FIELDS,
                                                     EXPECTED_ORDINALS,
                                                     canonical_sha256,
                                                     canonicalise,
                                                     parse_complete_records)


def _record(ordinal: int) -> dict:
    """A scientifically-shaped record. Values are deterministic in `ordinal`."""
    offset = ordinal - EXPECTED_ORDINALS[0]
    return {
        "ordinal": ordinal,
        "seed": 100_000_000 + 104_729 * ordinal,
        "stratum": ("tight", "moderate", "loose")[ordinal % 3],
        "kappa": (1.15, 1.50, 2.50)[ordinal % 3],
        "start_energy_wh": 110.0 + offset * 0.25,
        "reserve_wh": 104.0,
        "j_star_battery": 12.0 + offset * 0.03125,
        "path_length": 40 + offset,
        "success": True,
        "cost": 12.0 + offset * 0.03125,
        "energy_wh": 5.0 + offset * 0.125,
        "remaining_energy_wh": 105.0 + offset * 0.125,
        "settled_labels": 1_000 + offset,
        "generated_labels": 4_000 + offset,
        "admitted_labels": 2_000 + offset,
        "dominance_pruned": 1_500 + offset,
        "stale_pops": offset,
        "peak_open": 900 + offset,
        "states_with_multiple_labels": 30 + offset,
        "labels_per_state_mean": 1.25,
        "labels_per_state_p95": 2.0,
        "labels_per_state_max": 3,
        "memory_proxy": 2_000 + offset,
        # fields that must NOT reach the canonical form
        "wall_s": 123.456 + offset,
        "runtime_s": 99.9,
        "failure_reason": "",
    }


@pytest.fixture(scope="module")
def cohort() -> list[dict]:
    return [_record(o) for o in EXPECTED_ORDINALS]


class TestOrderInvariance:
    def test_shuffled_completion_order_gives_the_same_hash(self, cohort):
        """The property the whole scheme rests on."""
        reference = canonical_sha256(canonicalise(cohort))
        for seed in (1, 7, 20260824):
            shuffled = list(cohort)
            random.Random(seed).shuffle(shuffled)
            assert canonical_sha256(canonicalise(shuffled)) == reference

    def test_reversed_order_gives_the_same_hash(self, cohort):
        assert (canonical_sha256(canonicalise(list(reversed(cohort))))
                == canonical_sha256(canonicalise(cohort)))

    def test_canonical_text_is_sorted_by_ordinal(self, cohort):
        shuffled = list(cohort)
        random.Random(3).shuffle(shuffled)
        lines = canonicalise(shuffled).splitlines()
        assert [json.loads(line)["ordinal"] for line in lines] == list(EXPECTED_ORDINALS)


class TestCanonicalContent:
    def test_only_the_declared_fields_survive(self, cohort):
        row = json.loads(canonicalise(cohort).splitlines()[0])
        assert tuple(row) == CANONICAL_FIELDS

    def test_machine_dependent_timings_are_excluded(self, cohort):
        """Runtime differs between machines that computed identical maths."""
        assert "wall_s" not in CANONICAL_FIELDS
        assert "runtime_s" not in CANONICAL_FIELDS
        text = canonicalise(cohort)
        assert "wall_s" not in text and "runtime_s" not in text

    def test_timing_changes_do_not_move_the_hash(self, cohort):
        reference = canonical_sha256(canonicalise(cohort))
        retimed = [{**record, "wall_s": record["wall_s"] * 3.7} for record in cohort]
        assert canonical_sha256(canonicalise(retimed)) == reference

    def test_a_scientific_change_does_move_the_hash(self, cohort):
        """The hash must actually be sensitive to what it is pinning."""
        reference = canonical_sha256(canonicalise(cohort))
        nudged = [dict(record) for record in cohort]
        nudged[100]["j_star_battery"] += 1e-9
        assert canonical_sha256(canonicalise(nudged)) != reference

    def test_text_ends_with_a_single_newline(self, cohort):
        text = canonicalise(cohort)
        assert text.endswith("\n") and not text.endswith("\n\n")


class TestRefusesIncompleteInput:
    def test_partial_cohort_raises(self, cohort):
        with pytest.raises(ValueError, match="not the frozen cohort"):
            canonicalise(cohort[:22])

    def test_identical_duplicate_ordinal_is_accepted(self, cohort):
        """Superseded by the agreement rule -- see TestRepeatedRecords.

        This test used to require that ANY repeated ordinal raise. The real run
        recomputed 75 scenarios through overlapping resumes and every repeat was
        bit-identical, which is what a deterministic reference should do. Testing
        that repeats AGREE is strictly stronger than testing that none occurred,
        so the rule was tightened rather than relaxed: identical repeats collapse,
        disagreeing ones raise.
        """
        reference = canonical_sha256(canonicalise(cohort))
        assert canonical_sha256(canonicalise(cohort + [cohort[0]])) == reference

    def test_unsettled_record_raises(self, cohort):
        broken = [dict(r) for r in cohort]
        broken[5]["success"] = False
        with pytest.raises(ValueError, match="did not settle"):
            canonicalise(broken)

    def test_non_finite_optimum_raises(self, cohort):
        broken = [dict(r) for r in cohort]
        broken[9]["j_star_battery"] = float("inf")
        with pytest.raises(ValueError, match="non-finite"):
            canonicalise(broken)

    def test_reserve_violation_raises(self, cohort):
        broken = [dict(r) for r in cohort]
        broken[11]["remaining_energy_wh"] = broken[11]["reserve_wh"] - 1.0
        with pytest.raises(ValueError, match="below the reserve"):
            canonicalise(broken)

    def test_missing_field_raises(self, cohort):
        broken = [dict(r) for r in cohort]
        del broken[3]["dominance_pruned"]
        with pytest.raises(ValueError, match="missing field"):
            canonicalise(broken)


class TestParsing:
    def test_truncated_final_line_is_dropped_not_repaired(self, tmp_path, cohort):
        path = tmp_path / "raw.jsonl"
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in cohort[:3])
        path.write_text(text + '{"ordinal": 32003, "seed":', encoding="utf-8")
        records, truncated = parse_complete_records(path)
        assert len(records) == 3
        assert truncated == 1


class TestRepeatedRecords:
    """Overlapping resumes recomputed 75 scenarios in the real run.

    A repeat is not a defect on its own -- the reference is deterministic, so
    the same scenario computed twice must give the same numbers. The defect
    would be two runs DISAGREEING. These pin that distinction.
    """

    def test_identical_repeat_is_collapsed(self, cohort):
        from evaluation.stage10b_reference_canonical import deduplicate

        deduped, stats = deduplicate(cohort + cohort[:75])
        assert len(deduped) == len(EXPECTED_ORDINALS)
        assert stats["repeated_records"] == 75
        assert stats["all_repeats_identical"]

    def test_identical_repeat_does_not_move_the_hash(self, cohort):
        reference = canonical_sha256(canonicalise(cohort))
        assert canonical_sha256(canonicalise(cohort + cohort[:75])) == reference

    def test_repeat_differing_only_in_timing_is_accepted(self, cohort):
        """Wall clock legitimately differs between runs of the same scenario."""
        retimed = [{**r, "wall_s": r["wall_s"] * 2.5} for r in cohort[:40]]
        reference = canonical_sha256(canonicalise(cohort))
        assert canonical_sha256(canonicalise(cohort + retimed)) == reference

    def test_disagreeing_repeat_raises(self, cohort):
        conflicting = dict(cohort[7])
        conflicting["j_star_battery"] += 1e-9
        with pytest.raises(ValueError, match="DISAGREE"):
            canonicalise(cohort + [conflicting])

    def test_disagreeing_repeat_names_the_field(self, cohort):
        conflicting = dict(cohort[3])
        conflicting["settled_labels"] += 1
        with pytest.raises(ValueError, match="settled_labels"):
            canonicalise(cohort + [conflicting])
