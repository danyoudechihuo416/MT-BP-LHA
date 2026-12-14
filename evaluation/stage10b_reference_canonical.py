"""
evaluation/stage10b_reference_canonical.py
------------------------------------------
Canonicalisation of the Stage 10-B2 finite-battery exact reference.

Stage      : 10-B2 fresh validation.
Status     : IMPLEMENTED.

Why a canonical form is needed
------------------------------
The raw reference log is append-only and written by `as_completed`, so its line
order reflects which worker happened to finish first. That order is *execution
evidence* -- it is genuine and must not be rewritten -- but it means the raw
file's SHA256 changes with scheduling luck. Hashing it would give the reference
an identity that depends on how many cores were free, which is not a scientific
property of anything.

So there are two hashes, with two different jobs:

* **raw archival SHA256** -- pins the exact bytes that were produced, including
  the completion order. Provenance only.
* **canonical SHA256** -- pins the 200 scientific records, sorted by ordinal and
  serialised deterministically. This is the reference identity every candidate
  and every frozen configuration cites.

Re-running the same 200 scenarios in a different completion order must yield the
same canonical SHA. `tests/test_stage10b_reference_canonical.py` enforces that.

What canonicalisation does NOT do
---------------------------------
It never recomputes `J*`, never repairs a record, never drops a scientific
field, and never invents one. It parses complete records, checks there is
exactly one per ordinal, sorts, and re-serialises. If the input is incomplete or
inconsistent it raises -- a canonical file built from a partial run would be a
convincing-looking artefact of nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "EXPECTED_ORDINALS",
    "CANONICAL_FIELDS",
    "parse_complete_records",
    "canonicalise",
    "deduplicate",
    "write_canonical",
    "canonical_sha256",
    "sha256_of_file",
]

#: The frozen validation cohort.
EXPECTED_ORDINALS = tuple(range(32_000, 32_200))

#: Scientific fields preserved verbatim, in this order. `wall_s`, `runtime_s`
#: and any other timing are DELIBERATELY excluded from the canonical form:
#: they are machine-dependent, they are descriptive only, and including them
#: would make the reference identity vary between machines that computed
#: identical mathematics.
CANONICAL_FIELDS: tuple[str, ...] = (
    "ordinal",
    "seed",
    "stratum",
    "kappa",
    "start_energy_wh",
    "reserve_wh",
    "j_star_battery",
    "path_length",
    "success",
    "cost",
    "energy_wh",
    "remaining_energy_wh",
    "settled_labels",
    "generated_labels",
    "admitted_labels",
    "dominance_pruned",
    "stale_pops",
    "peak_open",
    "states_with_multiple_labels",
    "labels_per_state_mean",
    "labels_per_state_p95",
    "labels_per_state_max",
    "memory_proxy",
)


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_complete_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Complete records and the count of truncated lines dropped.

    A truncated final line is evidence of an interruption. It is skipped, never
    repaired, and never counted into a statistic.
    """
    records: list[dict[str, Any]] = []
    truncated = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            truncated += 1
    return records, truncated


def deduplicate(records: Sequence[dict[str, Any]]
                ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collapse repeated ordinals, but only when they AGREE.

    Overlapping resumes recomputed some scenarios, so the append-only log can
    hold an ordinal twice. A repeat is not by itself a defect -- the reference
    is deterministic, so two runs of the same scenario must produce the same
    numbers. What would be a defect is two runs DISAGREEING, and that is what
    this checks: every scientific field must match exactly, or it raises.

    Testing agreement is strictly stronger than testing that nothing was
    computed twice. Timing fields are excluded because wall-clock legitimately
    differs between runs and is not part of the reference identity.
    """
    by_ordinal: dict[int, dict[str, Any]] = {}
    repeats = 0
    for record in records:
        ordinal = record["ordinal"]
        first = by_ordinal.get(ordinal)
        if first is None:
            by_ordinal[ordinal] = record
            continue
        repeats += 1
        differing = [field for field in CANONICAL_FIELDS
                     if first.get(field) != record.get(field)]
        if differing:
            raise ValueError(
                f"ordinal {ordinal} was computed more than once and the runs "
                f"DISAGREE on {differing}: "
                f"{ {f: (first.get(f), record.get(f)) for f in differing} }. "
                "The reference is deterministic, so this is a correctness "
                "failure, not a bookkeeping one."
            )
    return list(by_ordinal.values()), {
        "repeated_records": repeats,
        "ordinals_repeated": len(records) - len(by_ordinal),
        "all_repeats_identical": True,
    }


def _validate(records: Sequence[dict[str, Any]],
              expected: Iterable[int] = EXPECTED_ORDINALS) -> None:
    expected = list(expected)
    ordinals = [record["ordinal"] for record in records]
    if len(ordinals) != len(set(ordinals)):
        duplicates = sorted({o for o in ordinals if ordinals.count(o) > 1})
        raise ValueError(f"duplicate ordinals in the reference log: {duplicates}")
    if sorted(ordinals) != expected:
        missing = sorted(set(expected) - set(ordinals))
        extra = sorted(set(ordinals) - set(expected))
        raise ValueError(
            f"reference log is not the frozen cohort: {len(ordinals)} records, "
            f"{len(missing)} missing (e.g. {missing[:5]}), {len(extra)} unexpected"
        )
    for record in records:
        if not record.get("success"):
            raise ValueError(f"ordinal {record['ordinal']} did not settle")
        value = record.get("j_star_battery")
        if value is None or not math.isfinite(value):
            raise ValueError(f"ordinal {record['ordinal']} has a non-finite J*")
        if record["remaining_energy_wh"] < record["reserve_wh"] - 1e-9:
            raise ValueError(
                f"ordinal {record['ordinal']} ends below the reserve")
        for field in CANONICAL_FIELDS:
            if field not in record:
                raise ValueError(
                    f"ordinal {record['ordinal']} is missing field {field!r}")


def canonicalise(records: Sequence[dict[str, Any]],
                 expected: Iterable[int] = EXPECTED_ORDINALS) -> str:
    """Deterministic text for a complete reference cohort.

    Sorted by ordinal, one JSON object per line, fixed key order, fixed
    separators, `ensure_ascii` on, and a trailing newline. No value is altered.
    """
    records, _ = deduplicate(records)
    _validate(records, expected)
    lines = []
    for record in sorted(records, key=lambda r: r["ordinal"]):
        row = {field: record[field] for field in CANONICAL_FIELDS}
        lines.append(json.dumps(row, ensure_ascii=True, sort_keys=False,
                                separators=(",", ":")))
    return "\n".join(lines) + "\n"


def canonical_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_canonical(raw_path: Path, out_path: Path) -> dict[str, Any]:
    """Build the canonical snapshot beside the untouched raw log."""
    records, truncated = parse_complete_records(raw_path)
    deduped, repeat_stats = deduplicate(records)
    text = canonicalise(deduped)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return {
        "raw_path": str(raw_path),
        "raw_sha256_archival": sha256_of_file(raw_path),
        "raw_line_order_is_completion_order": True,
        "truncated_lines_dropped": truncated,
        "canonical_path": str(out_path),
        "canonical_reference_sha256": canonical_sha256(text),
        "record_count": len(deduped),
        "raw_line_count": len(records),
        **repeat_stats,
    }
