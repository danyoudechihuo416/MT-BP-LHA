"""Stage 15 PRE-TRAINING FREEZE: the schema revision, the coordinate repair,
the teacher protocol, and the guards that keep them honest.

Two of these tests exist because of specific past failures rather than for
tidiness:

* `test_every_manifest_is_tracked_by_git` -- at `930c360` and `9f1dc84` the
  Stage 15 manifest JSONs were silently dropped by `.gitignore`'s
  `experiments/*` rule, so "frozen and committed before first read" was true of
  the module source and not of the file. Nothing scientific was lost, and the
  next time it might be.
* `test_v2_is_a_bit_exact_selection_from_v1` -- the v2 vector is a SELECTION,
  never a reimplementation, so a retained feature cannot drift away from the
  value the section-9 audit measured.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from environment.real_city.config import CITY_RECORDS, utm_epsg
from evaluation import stage15_teacher as teacher_mod
from task_planning import coordinate_repair as repair
from task_planning.expert_solver import ExpertObjective
from task_planning.geometry_features import (FEATURE_DIM_V2, FEATURE_NAMES_V1,
                                             FEATURE_NAMES_V2,
                                             KEPT_DESPITE_COLLINEARITY_V2,
                                             KEPT_SCENARIO_CONTEXT_V2,
                                             REMOVED_V2, V2_FROM_V1_INDICES,
                                             pair_features, pair_features_v2)
from task_planning.task import TASK_TOKEN_FEATURES
from uav.uav_state import UAV_TOKEN_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "manifests"


def _manifest(name: str) -> dict:
    return json.loads((MANIFEST_DIR / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 1. the schema revision
# --------------------------------------------------------------------------- #
def test_v2_matches_its_frozen_manifest():
    schema = _manifest("stage15_feature_schema_v2.json")
    assert schema["dimension"] == FEATURE_DIM_V2
    assert tuple(f["name"] for f in schema["features"]) == FEATURE_NAMES_V2
    assert tuple(schema["v2_from_v1_indices"]) == V2_FROM_V1_INDICES


def test_v2_is_a_strict_subset_of_v1_in_the_original_order():
    assert set(FEATURE_NAMES_V2) < set(FEATURE_NAMES_V1)
    assert list(FEATURE_NAMES_V2) == [n for n in FEATURE_NAMES_V1
                                      if n in FEATURE_NAMES_V2]
    assert set(FEATURE_NAMES_V1) - set(FEATURE_NAMES_V2) == set(REMOVED_V2)


def test_v1_is_preserved_as_historical_provenance():
    """The section-9 audit must stay reproducible bit-for-bit."""
    v1 = _manifest("stage15_feature_schema.json")
    assert tuple(f["name"] for f in v1["features"]) == FEATURE_NAMES_V1
    assert v1["dimension"] == len(FEATURE_NAMES_V1)


def test_every_removal_carries_a_mechanical_or_semantic_ground():
    allowed = {"REMOVE_EXACT_DUPLICATE", "REMOVE_ARCHITECTURALLY_NULL"}
    for name, meta in REMOVED_V2.items():
        assert meta["classification"] in allowed, name
        assert meta["why"], name
        if meta["classification"] == "REMOVE_EXACT_DUPLICATE":
            assert meta["duplicate_of"] in FEATURE_NAMES_V2, name
            assert "1.000000000000" in meta["evidence"], name


def test_nothing_was_removed_for_being_merely_correlated():
    """0.9991 is not 1.000000000000, and the freeze bars correlation removals."""
    for name in KEPT_DESPITE_COLLINEARITY_V2:
        assert name in FEATURE_NAMES_V2
    schema = _manifest("stage15_feature_schema_v2.json")
    for ground in ("low correlation", "small apparent importance"):
        assert any(ground in g for g in schema["removal_grounds_forbidden"])


def test_a_scenario_constant_feature_is_kept_when_neither_rule_applies():
    for name in KEPT_SCENARIO_CONTEXT_V2:
        assert name in FEATURE_NAMES_V2
        assert name not in REMOVED_V2


class _Map:
    def __init__(self, ground: float) -> None:
        self.ground = ground
        self.spec = type("spec", (), dict(voxel_size=10.0, size_x=600.0,
                                          size_y=600.0,
                                          origin=(0.0, 0.0, ground)))

    def world_to_index(self, point):
        p = np.asarray(point, dtype=np.float64)
        return (int(p[0] // 10), int(p[1] // 10), int((p[2] - self.ground) // 10))

    def terrain_height_at(self, index):
        return self.ground

    def wind_at(self, index):
        return (1.0, 0.5, 0.0)


class _Checker:
    @staticmethod
    def is_flyable_fast(ix, iy, iz):
        return (ix + iy) % 3 != 0


class _Energy:
    class _Result:
        def __init__(self, wh):
            self.energy_wh = wh

    def edge_energy(self, a, b, mass, wind=None):
        return self._Result(float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
                            * 0.01 * mass)


class _UAV:
    def __init__(self, position):
        self.position = position
        self.empty_mass = 5.0
        self.remaining_energy = 400.0


class _Task:
    def __init__(self, location):
        self.location = location
        self.payload_weight = 1.5
        self.release_time = 0.0
        self.deadline = 900.0


def _ctx(ground: float = 0.0):
    from task_planning.geometry_features import GeometryContext

    return GeometryContext(
        voxel_map=_Map(ground), checker=_Checker(), energy_model=_Energy(),
        min_agl=20.0, max_altitude=ground + 260.0, battery_capacity_wh=520.0,
        reserve_wh=104.0, cruise_speed=12.0, deadline_horizon_s=900.0,
        payload_capacity_kg=2.5, wind_reference_speed=20.0)


def test_v2_is_a_bit_exact_selection_from_v1():
    ctx = _ctx()
    uav, task = _UAV((100.0, 100.0, 25.0)), _Task((400.0, 350.0, 55.0))
    full = pair_features(ctx, uav, task)
    reduced = pair_features_v2(ctx, uav, task)
    assert reduced.shape == (FEATURE_DIM_V2,)
    for out, name in enumerate(FEATURE_NAMES_V2):
        # bit-exact, not "statistically similar" -- the Stage 10-B1 rule
        assert reduced[out] == full[FEATURE_NAMES_V1.index(name)], name


# --------------------------------------------------------------------------- #
# 2. the coordinate repair
# --------------------------------------------------------------------------- #
def test_the_repair_touches_the_z_column_and_nothing_else():
    voxel_map = _Map(195.0)
    tokens = np.array([[100.0, 100.0, 244.7, 0.9, 0.2, 1.0, 1.0, 1.0, 12.0],
                       [200.0, 250.0, 260.0, 0.8, 0.0, 2.5, 0.0, 0.0, 40.0]])
    fixed = repair.repair_uav_tokens(tokens, voxel_map)
    keep = [i for i in range(tokens.shape[1]) if i != repair.UAV_Z_INDEX]
    assert np.array_equal(tokens[:, keep], fixed[:, keep])
    assert fixed[0, repair.UAV_Z_INDEX] == pytest.approx(244.7 - 195.0)
    assert fixed[1, repair.UAV_Z_INDEX] == pytest.approx(260.0 - 195.0)


def test_the_repair_is_invariant_to_the_datum():
    """The Chongqing case: a 195 m ground must not reach the model as +239.7."""
    low = repair.repair_uav_tokens(
        np.array([[100.0, 100.0, 25.0, 0.9, 0.2, 1.0, 1.0, 1.0, 12.0]]),
        _Map(0.0))
    high = repair.repair_uav_tokens(
        np.array([[100.0, 100.0, 220.0, 0.9, 0.2, 1.0, 1.0, 1.0, 12.0]]),
        _Map(195.0))
    assert low[0, repair.UAV_Z_INDEX] == pytest.approx(high[0, repair.UAV_Z_INDEX])


def test_the_z_column_is_resolved_by_name_not_by_position():
    assert UAV_TOKEN_FEATURES[repair.UAV_Z_INDEX] == "z"
    assert TASK_TOKEN_FEATURES[repair.TASK_Z_INDEX] == "z"


def test_a_token_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError):
        repair.repair_uav_tokens(np.zeros((2, 4)), _Map(0.0))


def test_x_y_and_distance_to_home_are_declared_untouched():
    for name in ("x", "y", "distance_to_home_m"):
        assert name in repair.NOT_REPAIRED
    assert "DIFFERENCE" in repair.NOT_REPAIRED["distance_to_home_m"].upper()


# --------------------------------------------------------------------------- #
# 3. the teacher
# --------------------------------------------------------------------------- #
def test_the_teacher_protocol_matches_its_frozen_manifest():
    stored = _manifest("stage15_teacher_protocol.json")
    assert stored["protocol_sha256"] == teacher_mod.protocol_sha256()


def test_the_teacher_does_not_redefine_the_objective():
    frozen = teacher_mod.TEACHER_PROTOCOL["objective_weights_frozen"]
    stage7 = ExpertObjective()
    for name in ("w_energy", "w_time", "w_balance", "w_risk",
                 "w_deadline_penalty", "w_infeasible_penalty"):
        assert frozen[name] == getattr(stage7, name), name


def test_the_teacher_replaces_exactly_the_two_geometry_energies():
    assert set(teacher_mod.TEACHER_PROTOCOL["replaces"]) == {
        "energy_out_wh", "energy_return_wh"}


def test_budget_exhausted_is_never_infeasible_in_the_teacher():
    vocab = teacher_mod.TEACHER_PROTOCOL["vocabulary"]
    assert vocab["never"] == "budget_exhausted -> infeasible"
    assert "budget_exhausted" in vocab["if_a_budget_is_ever_imposed"]


def test_A1_is_rejected_for_teacher_use():
    assert "REJECTED" in teacher_mod.TEACHER_PROTOCOL["why_not_A1"]
    assert "E_rev" not in teacher_mod.TEACHER_PROTOCOL["why_not_A1"]


# --------------------------------------------------------------------------- #
# 4. the ablation and the splits
# --------------------------------------------------------------------------- #
def test_the_primary_comparison_is_m3_against_m2b():
    ablation = _manifest("stage15_model_ablation_manifest.json")
    assert ablation["primary_comparison"] == "M3_vs_M2b"
    assert "NOT M3 vs M2" in ablation["primary_comparison_note"]


def test_the_three_trained_models_share_everything_but_the_method():
    ablation = _manifest("stage15_model_ablation_manifest.json")
    shared = set(ablation["identical_across_M2_M2b_M3"])
    for item in ("training scenarios", "expert labels", "training seeds",
                 "E_rev-derived teacher information", "batch budget",
                 "early stopping rule", "optimiser family",
                 "training/validation split"):
        assert item in shared, item
    forbidden = " ".join(ablation["forbidden"])
    assert "better teacher" in forbidden
    assert "auxiliary loss" in forbidden


def test_delivery_rate_is_barred_as_a_primary_metric():
    ablation = _manifest("stage15_model_ablation_manifest.json")
    assert "delivery_rate" in ablation["barred_metrics"]
    assert "delivery_rate" not in ablation["primary_metrics"]


def test_the_checkpoint_metric_is_not_a_primary_metric():
    ablation = _manifest("stage15_model_ablation_manifest.json")
    metric = ablation["checkpoint_selection"]["metric"]
    for primary in ablation["primary_metrics"]:
        assert primary not in metric


def test_the_final_test_verdict_may_not_be_declared_from_guangzhou():
    ablation = _manifest("stage15_model_ablation_manifest.json")
    stop = ablation["training_stage_stop_condition"]["forbidden"]
    assert "GEOMETRY_AWARE_SUPPORTED" in stop
    assert "Guangzhou" in stop


def test_the_dataset_blocks_are_disjoint_from_every_excluded_block():
    dataset = _manifest("stage15_dataset_manifest.json")
    new = list(dataset["train"]["blocks"].values()) + [dataset["validation"]["block"]]
    old = [v for k, v in dataset["excluded"].items() if k != "why"]
    for a in new:
        for b in old + [c for c in new if c is not a]:
            assert a[1] <= b[0] or b[1] <= a[0], (a, b)


def test_the_validation_city_is_guangzhou_and_the_test_cities_are_sealed():
    dataset = _manifest("stage15_dataset_manifest.json")
    assert dataset["validation"]["city"] == "guangzhou"
    assert set(dataset["sealed"]) == {"beijing", "chengdu"}
    for note in dataset["sealed"].values():
        assert "NO outcome read" in note


# --------------------------------------------------------------------------- #
# 5. the city registry
# --------------------------------------------------------------------------- #
def test_every_stage15_city_resolves_to_its_frozen_crs():
    frozen = _manifest("stage15_city_split.json")
    wanted: dict[str, int] = {}
    for key in ("training_cities", "validation_city", "final_unseen_test_cities"):
        wanted.update({c: v["epsg"] for c, v in frozen[key].items()})
    for city, epsg in wanted.items():
        record = CITY_RECORDS[city]
        assert utm_epsg(record.center_lat, record.center_lon) == epsg, city


# --------------------------------------------------------------------------- #
# 6. the manifest-tracking guard (section 13)
# --------------------------------------------------------------------------- #
def test_every_manifest_is_tracked_by_git():
    """`.gitignore` excludes `experiments/*`, which silently dropped eight
    manifests between Stage 13-A and Stage 15. A freeze that is not in the
    repository is not a freeze."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "ls-files", "experiments/manifests"],
            capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available here")
    tracked = {line.strip() for line in listed.stdout.splitlines() if line.strip()}
    on_disk = {f"experiments/manifests/{p.name}"
               for p in MANIFEST_DIR.glob("*.json")}
    missing = sorted(on_disk - tracked)
    assert not missing, (
        "these manifests are on disk but NOT tracked by git, so the freeze they "
        f"record is not in the repository: {missing}. Add them with "
        "`git add -f`, which .gitignore's experiments/* rule otherwise skips.")


# --------------------------------------------------------------------------- #
# v3 -- the observability amendment
# --------------------------------------------------------------------------- #
def test_v3_appends_to_v2_and_changes_nothing():
    from task_planning.geometry_features import (DYNAMIC_FEATURE_NAMES_V3,
                                                 FEATURE_DIM_V3,
                                                 FEATURE_NAMES_V2,
                                                 FEATURE_NAMES_V3)

    assert FEATURE_NAMES_V3[:len(FEATURE_NAMES_V2)] == FEATURE_NAMES_V2
    assert FEATURE_NAMES_V3[len(FEATURE_NAMES_V2):] == DYNAMIC_FEATURE_NAMES_V3
    assert FEATURE_DIM_V3 == len(FEATURE_NAMES_V2) + len(DYNAMIC_FEATURE_NAMES_V3)


def test_v3_matches_its_frozen_manifest():
    from task_planning.geometry_features import (FEATURE_DIM_V3,
                                                 FEATURE_NAMES_V3)

    schema = _manifest("stage15_feature_schema_v3.json")
    assert schema["dimension"] == FEATURE_DIM_V3
    assert tuple(f["name"] for f in schema["features"]) == FEATURE_NAMES_V3
    for older in ("330b155dd5b2115f", "5f874d3c6c22cb5f"):
        assert any(older in str(v) for v in schema["supersedes"].values())


def test_the_ingress_feature_was_removed_on_a_proof():
    """Not on correlation, not on a model result -- `is_valid_voxel` gates
    terminal resolution and already excludes masked voxels."""
    from task_planning.geometry_features import REMOVED_V3

    entry = REMOVED_V3["dynamic_ingress_block_fraction"]
    assert entry["classification"] == "REMOVE_PROVABLY_CONSTANT"
    assert "is_valid_voxel" in entry["proof"]
    assert set(entry["not_removed_for"]) >= {"correlation", "model performance"}


def test_the_dynamic_features_run_no_search():
    """A census walks the primitive dict once; it must not call a planner."""
    import ast

    from task_planning import geometry_features

    source = Path(geometry_features.__file__).read_text(encoding="utf-8")
    called = {node.func.attr for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)}
    for forbidden in ("plan", "plan_leg", "lookup", "build_reverse_energy",
                      "build_a1"):
        assert forbidden not in called, forbidden


def test_the_dynamic_features_refuse_to_default_silently():
    """Returning 0.0 without a planner would report a sealed depot as open."""
    import numpy as np

    from task_planning.geometry_features import dynamic_features

    ctx = _ctx()
    assert ctx.search is None and ctx.transition is None
    with pytest.raises(ValueError, match="sealed depot"):
        dynamic_features(ctx, _UAV((100.0, 100.0, 25.0)),
                         _Task((400.0, 350.0, 55.0)))


def test_the_time_convention_reads_no_outcome():
    from task_planning.geometry_features import DYNAMIC_TIME_CONVENTION

    schema = _manifest("stage15_feature_schema_v3.json")
    assert schema["time_convention"]["rule"] == DYNAMIC_TIME_CONVENTION
    never = set(schema["time_convention"]["never_read"])
    assert {"realised route", "planner solve result", "E_rev result",
            "no_path label", "final assignment outcome"} <= never


def test_the_local_semantics_are_the_planners_not_a_flood_fill():
    schema = _manifest("stage15_feature_schema_v3.json")
    semantics = schema["local_transition_semantics"]
    assert semantics["is_a_search"] is False
    respected = " ".join(semantics["respects"])
    for rule in ("forbid_corner_cutting", "climb", "flyability", "swept-mask"):
        assert rule in respected
    assert "flood-fill" in semantics["forbidden"]
