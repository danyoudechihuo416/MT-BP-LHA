"""
evaluation/stage12b_extent_design.py
------------------------------------
Formal-extent feasibility design. **Design only — nothing is selected here.**

The old 4 km x 4 km figure was a line in `configs/default.yaml`, written before
any importer existed. It is not a scientific result and is not preserved merely
because it came first.

This module states the criteria and the grid, and provides the measurement that a
LATER stage may run. The one rule that makes it trustworthy is the rule about
what may not enter it:

    the extent may be chosen from map memory, A1 build time, planner
    expansion/runtime feasibility, data coverage and terminal availability

    the extent may NOT be chosen from any Transformer-versus-greedy outcome

Choosing a map size after seeing which allocator it favours would make the
experiment's headline a function of its own configuration. `FORBIDDEN_INPUTS` is
enforced by a test, not by good intentions.
"""

from __future__ import annotations

from typing import Any

__all__ = ["EXTENT_GRID", "SELECTION_CRITERIA", "FORBIDDEN_INPUTS",
           "DESIGN_PREFERENCE", "design_record", "evaluate_extent"]

#: Content-blind grid. Includes the Stage 12-A/12-B smoke extent so the already
#: measured 600 m numbers slot straight in as one row.
EXTENT_GRID: tuple[float, ...] = (600.0, 900.0, 1200.0)

#: Every criterion is a property of the MAP or the PLANNER. None of them can be
#: computed from an allocator's output.
SELECTION_CRITERIA: dict[str, str] = {
    "map_memory_mb": "the voxel grid must fit comfortably in a worker process",
    "a1_build_seconds": ("the anchor build is the dominant planning cost "
                         "(Stage 11-C1R: median 8.41 s) and scales with the "
                         "flyable component"),
    "planner_expansions": ("must complete inside the 400 000 cap WITHOUT "
                           "raising it"),
    "planner_runtime_s": "a full cohort must be runnable in reasonable time",
    "data_coverage": ("OSM building density and DEM nodata over the extent -- "
                      "an extent whose data is mostly absent measures the gap, "
                      "not the city"),
    "terminal_availability": ("enough resolvable ground terminals for depots "
                              "and tasks, by the planner's own resolution rule"),
}

#: Named explicitly so a reviewer can check the rule was followed.
FORBIDDEN_INPUTS: tuple[str, ...] = (
    "transformer delivery outcome",
    "greedy_nearest delivery outcome",
    "any allocator comparison",
    "any paired statistic between arms",
    "energy-per-task difference between arms",
)

DESIGN_PREFERENCE = (
    "Prefer MULTIPLE fixed-size sub-areas per city over one large map, if the "
    "feasibility numbers allow it. Several independent sub-areas give "
    "replication, a paired structure and per-city variance; one 4 km map gives a "
    "single sample per city, which cannot support an interval or a paired test. "
    "The preference is stated in advance and is not conditional on any result.")


def evaluate_extent(measurement: dict[str, Any]) -> dict[str, Any]:
    """Apply the criteria to one measured extent. Mechanical; no judgement.

    `measurement` supplies the criteria keys. Anything absent is reported as
    unknown rather than assumed to pass.
    """
    checks: dict[str, Any] = {}
    for key in SELECTION_CRITERIA:
        checks[key] = measurement.get(key, None)
    expansions = measurement.get("planner_expansions")
    feasible = (expansions is not None and expansions < 400_000)
    return {
        "extent_m": measurement.get("extent_m"),
        "criteria": checks,
        "within_400k_cap": feasible,
        "unknown_criteria": [k for k, v in checks.items() if v is None],
        "note": ("a row with unknown criteria is NOT a passing row; it is an "
                 "unfinished measurement"),
    }


def design_record() -> dict[str, Any]:
    """The frozen design, for the docs and for a later stage to execute."""
    return {
        "stage": "12-B (design only)",
        "status": "PREPARED, NOT RUN -- no extent selected",
        "extent_grid_m": list(EXTENT_GRID),
        "selection_criteria": SELECTION_CRITERIA,
        "forbidden_inputs": list(FORBIDDEN_INPUTS),
        "design_preference": DESIGN_PREFERENCE,
        "old_4km_status": (
            "a configuration idea in configs/default.yaml, never a scientific "
            "result; not preserved merely because it was written first"),
        "already_measured_at_600m": {
            "note": ("from the Stage 12-B hardened smoke; a feasibility datum "
                     "for this design, NOT a selection"),
            "unbounded_a1_expansions": {"shenzhen": 17808, "chongqing": 62912,
                                        "shanghai": 31487},
            "area_ratio_to_4km": (4000.0 / 600.0) ** 2,
        },
        "rule": ("the extent is chosen from map and planner feasibility alone; "
                 "no allocator outcome may enter the decision"),
    }
