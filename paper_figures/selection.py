"""
paper_figures/selection.py
--------------------------
The deterministic selection rules for every publication spatial figure, frozen
BEFORE anything is rendered.

Nothing here reads a performance number, a metric, or an outcome. Every choice
is positional: the FIRST registered item under a rule that already existed in
the frozen experimental record. No panel was picked because it looked better.

This module is visualisation-only. It imports the frozen experiment modules to
READ their registries; it never runs, alters or re-scores an experiment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "paper_figures" / "spatial"
CACHE_ROOT = PROJECT_ROOT / "data" / "real_city"

#: Evidence freeze and final scientific experiment these figures illustrate.
EVIDENCE_FREEZE = "59028b3"
FINAL_EXPERIMENT = "41bcd55"

# --------------------------------------------------------------------------- #
# Figure A -- six-city environment overview
# --------------------------------------------------------------------------- #
#: Presentation order. Training cities first, then validation, then the two
#: sealed test cities -- the order the pipeline itself introduced them, not an
#: aesthetic ordering.
FIGURE_A_CITIES = ("shenzhen", "chongqing", "shanghai",
                   "guangzhou", "beijing", "chengdu")

FIGURE_A_EXTENT_M = 600.0

#: The selected panel subarea per city, fixed by RULE D below and frozen here
#: before rendering. Every entry is one of that city's own six REGISTERED
#: subareas, so no panel can cross a scientific role.
FIGURE_A_SUBAREAS: dict[str, int] = {
    "shenzhen": 2, "chongqing": 0, "shanghai": 1,
    "guangzhou": 1, "beijing": 0, "chengdu": 5,
}

#: Rule D's provenance floor. A DATA-QUALITY threshold, not an aesthetic one:
#: below it a panel's building heights are mostly the deterministic 9 m
#: fallback, so the panel shows height POLICY rather than the measured
#: morphology the figure claims to display.
FIGURE_A_MEASURED_FLOOR = 0.50

#: Rule D's axes. Closeness to the MEDIAN, never the maximum, so the rule
#: cannot drift towards "the densest subarea looks best".
FIGURE_A_AXES = ("footprint_coverage_ratio", "n_buildings_rasterised",
                 "terrain_relief_m")

FIGURE_A_RULE = (
    "RULE D, fixed before rendering and applied identically to all six "
    "cities. Candidates are that city's SIX REGISTERED 600 m subareas and "
    "nothing else. (1) Exclude any subarea whose measured-height fraction is "
    "below 0.50, where 'measured' means an OSM height tag, OSM levels x 3.0 m "
    "or a GlobalBuildingAtlas estimate -- that is, not the deterministic 9 m "
    "fallback. (2) Over the surviving pool compute, for each of "
    "footprint_coverage_ratio, n_buildings_rasterised and terrain_relief_m, "
    "the robust distance |x - median| / MAD, a zero MAD contributing 0; score "
    "each subarea by the mean of the three. (3) Take the minimum score; ties "
    "break to the lowest subarea index. No rendered image was inspected to "
    "choose any panel, and the rule targets closeness to the median rather "
    "than any extreme -- verified: it selects the maximum-coverage subarea in "
    "none of the six cities."
)

#: Superseded, kept so the change of rule is auditable rather than silent.
FIGURE_A_RULE_PREVIOUS = (
    "RULE A -- subarea 0 in every city, the first registered subarea index. "
    "Used for the figures published at commit 85504c1 and superseded because "
    "it drew Shenzhen, the densest high-rise city in the set, as six uniform "
    "9 m boxes at 2.8% footprint coverage with 0% measured heights."
)

#: Measured on the frozen offline caches during the selection audit. Recorded
#: so the selection can be re-checked without re-running that audit.
FIGURE_A_RULE_D_EVALUATION: dict[str, dict[str, Any]] = {
    "shenzhen": {"eligible_pool": [1, 2, 3, 5], "selected": 2,
                 "scores": {"2": 0.443, "1": 1.248, "5": 1.326, "3": 2.098}},
    "chongqing": {"eligible_pool": [0, 1, 2, 3], "selected": 0,
                  "scores": {"0": 0.649, "1": 1.598, "3": 2.454, "2": 3.115}},
    "shanghai": {"eligible_pool": [0, 1, 2, 3], "selected": 1,
                 "scores": {"1": 0.511, "2": 0.511, "3": 1.847, "0": 2.095},
                 "tie": "s1 and s2 score identically; resolved by the lowest "
                        "subarea index"},
    "guangzhou": {"eligible_pool": [0, 1, 2, 3], "selected": 1,
                  "scores": {"1": 0.348, "2": 0.908, "3": 1.092, "0": 7.625}},
    "beijing": {"eligible_pool": [0, 1, 2, 3], "selected": 0,
                "scores": {"0": 0.652, "1": 0.713, "3": 1.210, "2": 17.041}},
    "chengdu": {"eligible_pool": [2, 3, 5], "selected": 5,
                "scores": {"5": 0.667, "2": 1.141, "3": 15.880}},
}

#: The scientific role of each panel. Rule D can never cross one, because a
#: city's candidate pool contains only that city's own registered subareas.
FIGURE_A_ROLES = {
    "shenzhen": "training", "chongqing": "training", "shanghai": "training",
    "guangzhou": "validation",
    "beijing": "unseen final test", "chengdu": "unseen final test",
}

#: Required wording wherever these panels are described.
FIGURE_A_SCOPE_STATEMENT = (
    "These six panels are REPRESENTATIVE REGISTERED SUBAREAS, one per city, "
    "selected by a pre-defined morphology and height-provenance rule FOR "
    "VISUALISATION ONLY. They are not a redefinition of the quantitative "
    "train / validation / test splits and they change no experimental result. "
    "They must NOT be described as the exact maps used by every training "
    "scenario: each city's experiments span all six of its registered "
    "subareas, of which exactly one is drawn here."
)


def figure_a_panels() -> list[dict[str, Any]]:
    """`(panel_label, city, subarea, role, cache marker)` for the 2x3 layout."""
    panels = []
    for index, city in enumerate(FIGURE_A_CITIES):
        subarea = FIGURE_A_SUBAREAS[city]
        marker = (CACHE_ROOT / city / "raw" / "osm"
                  / f"s14_{city}_{int(FIGURE_A_EXTENT_M)}_{subarea}.json")
        panels.append({
            "panel": "(%s)" % "abcdef"[index],
            "city": city,
            "subarea": subarea,
            "role": FIGURE_A_ROLES[city],
            "extent_m": FIGURE_A_EXTENT_M,
            "osm_cache": marker.relative_to(PROJECT_ROOT).as_posix(),
            "osm_cache_exists": marker.exists(),
        })
    return panels


# --------------------------------------------------------------------------- #
# Figure B / C -- multi-UAV mission replay
# --------------------------------------------------------------------------- #
#: The paper-facing allocator. M2b is real-city trained on the repaired
#: terrain-relative (AGL) representation and carries NO geometry head. It is the
#: arm the geometry extension was measured against, and its system performance
#: is statistically indistinguishable from the absolute-token arm (p = 0.766 and
#: 0.120 on the two primary metrics), so choosing it asserts nothing that the
#: frozen record does not already support. The unsupported geometry-aware
#: extension is deliberately NOT used.
FIGURE_B_ARM = "M2b"

FIGURE_B_ARM_PUBLIC_NAME = ("Real-city-trained Transformer allocator "
                            "+ certified finite-battery planner")

FIGURE_B_RULE = (
    "Take the FIRST registered scenario of the sealed Beijing final-test block "
    "-- ordinal 57000, which stage15_final_test.scenario_ordinals() maps to "
    "subarea 0 -- and, for the companion panel, the FIRST registered Chengdu "
    "scenario, ordinal 57100, subarea 0. If a scenario cannot complete the "
    "visualisation replay because of an infrastructure error, advance to the "
    "next registered ordinal in ascending order and record every skip. No "
    "scenario is chosen, skipped or reordered on the basis of an outcome."
)

FIGURE_C_RULE = (
    "From the SAME replayed episode as Figure B panel (a), take the FIRST "
    "completed delivery leg in mission order: the lowest task index among "
    "missions that completed with a delivery path. Explanatory only; no "
    "objective value from this replay is quoted as a result."
)


def figure_b_candidates() -> list[dict[str, Any]]:
    """Registered ordinals in rule order, first choice first."""
    from evaluation.stage15_final_test import scenario_ordinals

    registered = scenario_ordinals()
    out = []
    for city in ("beijing", "chengdu"):
        rows = [(o, c, s) for (o, c, s) in registered if c == city]
        out.append({"city": city,
                    "preferred": {"ordinal": rows[0][0], "subarea": rows[0][2]},
                    "fallbacks": [{"ordinal": o, "subarea": s}
                                  for (o, _c, s) in rows[1:6]]})
    return out


# --------------------------------------------------------------------------- #
# Rendering parameters -- fixed once, identical for every city panel
# --------------------------------------------------------------------------- #
RENDER = {
    "figure_a": {
        "layout": "2 rows x 3 columns",
        "projection": "3d",
        "view_elev_deg": 30.0,
        "view_azim_deg": -60.0,
        "terrain_colormap": "Greys",
        "building_colormap": "viridis",
        "building_colour_variable": "building height above local ground [m]",
        "shared_building_colour_scale": True,
        "vertical_span_shared_m": "common span applied to every panel, so "
                                  "vertical exaggeration is identical across "
                                  "cities while each panel keeps its own "
                                  "absolute datum",
        "panel_label_style": "(a) ... (f), lower-case, no city name repeated "
                             "in a title bar",
        "scale_bar_m": 200.0,
        "north_indicator": True,
    },
    "figure_b": {
        "layout": "1 row x 2 columns (3D route panel + top-down companion)",
        "uav_encoding": "colour AND line style AND start marker shape",
        "depot_marker": "black square",
        "task_marker": "circle, filled when delivered, hollow when not",
        "view_elev_deg": 26.0,
        "view_azim_deg": -62.0,
    },
    "figure_c": {
        "layout": "1 row x 3 columns (3D leg, top-down, altitude vs terrain)",
        "view_elev_deg": 24.0,
        "view_azim_deg": -58.0,
    },
    "common": {
        "font_family": "DejaVu Sans",
        "base_font_pt": 8.0,
        "formats": ["pdf", "svg", "png"],
        "png_dpi": 400,
        "no_baked_in_figure_captions": True,
        "no_stage_labels": True,
        "no_commit_hashes_in_artwork": True,
        "no_internal_voxel_notation": True,
    },
}


def manifest() -> dict[str, Any]:
    """The frozen selection rules, hashed so the freeze is checkable."""
    body = {
        "purpose": "publication spatial figures; visualisation only",
        "evidence_freeze": EVIDENCE_FREEZE,
        "final_experiment": FINAL_EXPERIMENT,
        "figure_a": {
            "rule_id": "D",
            "rule": FIGURE_A_RULE,
            "rule_superseded": FIGURE_A_RULE_PREVIOUS,
            "measured_height_floor": FIGURE_A_MEASURED_FLOOR,
            "axes": list(FIGURE_A_AXES),
            "rule_evaluation": FIGURE_A_RULE_D_EVALUATION,
            "scope_statement": FIGURE_A_SCOPE_STATEMENT,
            "cities": list(FIGURE_A_CITIES),
            "subareas": dict(FIGURE_A_SUBAREAS),
            "roles": dict(FIGURE_A_ROLES),
            "extent_m": FIGURE_A_EXTENT_M,
            "panels": figure_a_panels(),
        },
        "figure_b": {
            "rule": FIGURE_B_RULE,
            "arm": FIGURE_B_ARM,
            "arm_public_name": FIGURE_B_ARM_PUBLIC_NAME,
            "geometry_extension_used": False,
        },
        "figure_c": {"rule": FIGURE_C_RULE},
        "render": RENDER,
        "constraints": [
            "offline only: a network guard raises on any HTTP call",
            "no scientific source modified",
            "no experiment run, no metric recomputed, no claim changed",
            "images written only under paper_figures/spatial/",
            "the three historical Stage 14 PNGs are not touched",
        ],
    }
    payload = json.dumps(body, indent=1, sort_keys=True)
    body["sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return body


if __name__ == "__main__":  # pragma: no cover - operator entry point
    print(json.dumps(manifest(), indent=1))
