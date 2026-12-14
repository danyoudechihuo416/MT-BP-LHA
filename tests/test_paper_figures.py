"""
tests/test_paper_figures.py
---------------------------
Guards for the publication spatial figures.

These are cheap and offline: they never build a city, never plan, and never
render. They exist so the frozen selection rules cannot drift, the provenance
contract cannot be weakened, and an internal arm name cannot quietly reach the
artwork.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPATIAL = PROJECT_ROOT / "paper_figures" / "spatial"


class TestSelectionRulesAreFrozen:
    """The rules must be positional, not aesthetic, and stated before render."""

    def test_the_panel_set_is_six_cities_labelled_a_to_f(self):
        from paper_figures.selection import figure_a_panels

        panels = figure_a_panels()
        assert len(panels) == 6
        assert [p["panel"] for p in panels] == ["(a)", "(b)", "(c)", "(d)",
                                                "(e)", "(f)"]
        assert all(p["osm_cache_exists"] for p in panels)

    def test_every_panel_subarea_is_one_the_registries_actually_use(self):
        """A panel may only draw a subarea its own city's experiments cover."""
        from evaluation.stage14_real_city_allocator import scenario_ordinals \
            as s14_ordinals
        from evaluation.stage15_final_test import scenario_ordinals \
            as s15_ordinals
        from paper_figures.selection import FIGURE_A_SUBAREAS

        registered: dict[str, set[int]] = {}
        for _ordinal, city, subarea, _slot in s14_ordinals():
            registered.setdefault(city, set()).add(subarea)
        for _ordinal, city, subarea in s15_ordinals():
            registered.setdefault(city, set()).add(subarea)

        for city, subarea in FIGURE_A_SUBAREAS.items():
            if city in registered:
                assert subarea in registered[city], (
                    f"{city} s{subarea} is not a registered subarea")

    def test_no_panel_crosses_a_scientific_role(self):
        """Rule D may only choose among a city's OWN registered subareas."""
        from paper_figures.selection import (FIGURE_A_CITIES, FIGURE_A_ROLES,
                                             FIGURE_A_SUBAREAS,
                                             figure_a_panels)

        assert set(FIGURE_A_SUBAREAS) == set(FIGURE_A_CITIES)
        assert FIGURE_A_ROLES == {
            "shenzhen": "training", "chongqing": "training",
            "shanghai": "training", "guangzhou": "validation",
            "beijing": "unseen final test", "chengdu": "unseen final test"}
        for panel in figure_a_panels():
            assert panel["role"] == FIGURE_A_ROLES[panel["city"]]
            assert f"_{panel['subarea']}.json" in panel["osm_cache"]
            assert panel["city"] in panel["osm_cache"]

    def test_rule_d_selects_what_its_recorded_evaluation_says(self):
        """The frozen selection and its recorded justification cannot drift."""
        from paper_figures.selection import (FIGURE_A_MEASURED_FLOOR,
                                             FIGURE_A_RULE_D_EVALUATION,
                                             FIGURE_A_SUBAREAS)

        assert FIGURE_A_MEASURED_FLOOR == 0.50
        for city, subarea in FIGURE_A_SUBAREAS.items():
            record = FIGURE_A_RULE_D_EVALUATION[city]
            assert record["selected"] == subarea
            assert subarea in record["eligible_pool"]
            best = min(record["scores"], key=lambda k: (record["scores"][k],
                                                        int(k)))
            assert int(best) == subarea, f"{city}: score minimum is not s{subarea}"

    def test_the_scope_statement_refuses_the_forbidden_reading(self):
        from paper_figures.selection import FIGURE_A_SCOPE_STATEMENT

        text = FIGURE_A_SCOPE_STATEMENT.lower()
        assert "visualisation only" in text
        assert "not a redefinition" in text
        assert "exact maps used by every training scenario" in text

    def test_figure_b_takes_the_first_registered_sealed_city_scenario(self):
        from paper_figures.selection import figure_b_candidates

        candidates = {row["city"]: row for row in figure_b_candidates()}
        assert candidates["beijing"]["preferred"] == {"ordinal": 57_000,
                                                      "subarea": 0}
        assert candidates["chengdu"]["preferred"] == {"ordinal": 57_100,
                                                      "subarea": 0}

    def test_the_geometry_aware_extension_is_not_the_figure_arm(self):
        """Section 35: M3 is a diagnostic, never the paper-facing method."""
        from evaluation.stage15_final_test import ARMS
        from paper_figures.selection import FIGURE_B_ARM

        assert FIGURE_B_ARM != "M3"
        assert ARMS[FIGURE_B_ARM]["geometry"] is False
        assert ARMS[FIGURE_B_ARM]["kind"] == "stage15"

    def test_the_manifest_hashes_its_own_rules(self):
        from paper_figures.selection import manifest

        first, second = manifest(), manifest()
        assert first["sha256"] == second["sha256"]
        assert len(first["sha256"]) == 64


class TestContextFigureIsVisualisationOnly:
    """Figure A0 shows a 2 km surround; the experiments stay at 600 m."""

    def test_the_context_is_a_viewport_not_an_experiment_extent(self):
        from evaluation.stage14_real_city_allocator import EXTENT_M
        from paper_figures.render_context import (CONTEXT_EXTENT_M,
                                                  ROI_EXTENT_M)

        assert ROI_EXTENT_M == EXTENT_M == 600.0
        assert CONTEXT_EXTENT_M == 2000.0
        assert CONTEXT_EXTENT_M > ROI_EXTENT_M

    def test_the_building_data_limit_is_stated(self):
        """The surround has no building data and the figure must say so."""
        from paper_figures.render_context import CONTEXT_DATA_LIMIT

        text = CONTEXT_DATA_LIMIT.lower()
        assert "only inside" in text
        assert "9.0%" in CONTEXT_DATA_LIMIT
        for forbidden in ("extrapolated", "duplicated", "stretched"):
            assert forbidden in text

    def test_the_scale_vocabulary_is_not_conflated(self):
        """600 m evaluation, 900 m scalability and a 2 km viewport differ."""
        from paper_figures.render_context import CONTEXT_RULE

        assert "viewport" in CONTEXT_RULE.lower()
        assert "never an experiment extent" in CONTEXT_RULE.lower()

    def test_the_roi_matches_the_registered_window(self):
        """The outlined rectangle is the registered subarea, not a redraw."""
        import yaml

        from evaluation.stage14_real_city_allocator import (EXTENT_M,
                                                            _subarea_record)
        from environment.real_city import build_frame, utm_epsg
        from paper_figures.render_context import (CONTEXT_EXTENT_M,
                                                  PROJECT_ROOT)
        from paper_figures.selection import (FIGURE_A_CITIES,
                                             FIGURE_A_SUBAREAS)

        cfg = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "default.yaml").read_text("utf-8"))
        for city in FIGURE_A_CITIES:
            small = _subarea_record(city, FIGURE_A_SUBAREAS[city], cfg)
            epsg = utm_epsg(small.center_lat, small.center_lon)
            wide = type(small)(key=small.key,
                               display_name=small.display_name,
                               center_lat=small.center_lat,
                               center_lon=small.center_lon,
                               extent_m=CONTEXT_EXTENT_M,
                               morphology_note=small.morphology_note)
            roi = build_frame(small, epsg)
            ctx = build_frame(wide, epsg)
            off_x = roi.local_origin_e - ctx.local_origin_e
            off_y = roi.local_origin_n - ctx.local_origin_n
            # The window must sit fully inside the context, centred.
            assert off_x > 0 and off_y > 0
            assert off_x + EXTENT_M < CONTEXT_EXTENT_M
            assert off_y + EXTENT_M < CONTEXT_EXTENT_M
            assert abs(off_x - (CONTEXT_EXTENT_M - EXTENT_M) / 2.0) < 1e-6
            assert abs(off_y - (CONTEXT_EXTENT_M - EXTENT_M) / 2.0) < 1e-6


class TestProvenanceContract:
    def test_only_three_classifications_are_legal(self):
        from paper_figures import sidecar

        assert sidecar.CLASSIFICATIONS == (
            "ENVIRONMENT_RENDER", "FROZEN_SCENARIO_REPLAY",
            "ILLUSTRATIVE_REPLAY")

    def test_an_unknown_classification_is_refused(self, tmp_path):
        from paper_figures import sidecar

        with pytest.raises(ValueError):
            sidecar.write(tmp_path / "x", purpose="p",
                          classification="LOOKS_FINE", files={}, cities=[])

    def test_a_replay_that_misses_the_frozen_summary_is_not_frozen(self):
        """The integrity rule must downgrade, never explain away."""
        from paper_figures import render_mission, sidecar

        replayed = {
            "ordinal": -1, "city": "nowhere", "subarea": 0, "arm": "M2b",
            "fleet": type("F", (), {"fleet_size": 0})(), "tasks": [],
            "provenance": {}, "summary": {},
        }
        report = render_mission.check_integrity(replayed)
        assert report["frozen_record_found"] is False
        assert report["classification"] == sidecar.ILLUSTRATIVE_REPLAY


class TestOfflineGuard:
    def test_the_guard_blocks_outbound_connections(self):
        import socket

        from paper_figures.offline import (NetworkAccessForbidden,
                                           forbid_network)

        forbid_network()
        with pytest.raises(NetworkAccessForbidden):
            socket.create_connection(("example.invalid", 80))


class TestRenderedArtwork:
    """Only runs where the figures have actually been generated."""

    BANNED = ("Stage 7", "Stage 10", "Stage 11", "Stage 13", "Stage 14",
              "Stage 15", "MT-BP-LHA", "@10.0 m", "[60, 60")
    STEMS = ("figure_A_six_city_environment", "figure_A2_six_city_3d",
             "figure_A0_six_city_context",
             "figure_B_multi_uav_real_city_mission",
             "figure_C_certified_delivery_leg")

    @pytest.mark.parametrize("stem", STEMS)
    def test_every_figure_ships_three_formats_and_a_sidecar(self, stem):
        if not SPATIAL.exists():
            pytest.skip("spatial figures not generated in this checkout")
        for suffix in ("pdf", "svg", "png"):
            assert (SPATIAL / f"{stem}.{suffix}").is_file()
        sidecar_path = SPATIAL / f"{stem}.provenance.json"
        assert sidecar_path.is_file()
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert payload["classification"] in (
            "ENVIRONMENT_RENDER", "FROZEN_SCENARIO_REPLAY",
            "ILLUSTRATIVE_REPLAY")
        assert payload["scientific_source_modified"] is False
        assert payload["selection_rule"]

    def test_the_historical_stage14_pngs_are_not_touched(self):
        legacy = PROJECT_ROOT / "outputs" / "figures"
        if not legacy.exists():
            pytest.skip("outputs/ is gitignored scratch space")
        for name in ("stage14_figure_A_tradeoff.png",
                     "stage14_figure_B_imbalance.png",
                     "stage14_figure_C_paired.png"):
            assert (legacy / name).is_file()
        assert not list(SPATIAL.glob("stage14_*")) if SPATIAL.exists() else True
