"""Stage 15 dataset generation: schema, split disjointness, the normalisation
leakage guard, the model-label identity guard, and the admission rule.

The tests that need the generated corpus skip cleanly when it is absent, so the
suite stays green on a fresh checkout; the ones that pin the *rules* run always,
because those are what must not drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation import stage15_dataset as gen
from evaluation import stage15_dataset_audit as audit_mod

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "manifests"


def _manifest(name: str) -> dict:
    return json.loads((MANIFEST_DIR / name).read_text(encoding="utf-8"))


def _corpus_or_skip():
    train = gen.DATA_DIR / "train"
    if not any(train.glob("*.npz")):
        pytest.skip("the Stage 15 corpus has not been generated in this tree")


# --------------------------------------------------------------------------- #
# rules -- always run
# --------------------------------------------------------------------------- #
def test_the_generator_reads_the_frozen_blocks_and_counts():
    dataset = _manifest("stage15_dataset_manifest.json")
    assert gen.TRAIN_BLOCKS == {
        c: tuple(b) for c, b in dataset["train"]["blocks"].items()}
    assert gen.TRAIN_TARGET * len(gen.TRAIN_BLOCKS) == dataset["train"]["total"]
    assert gen.VALIDATION_BLOCK == tuple(dataset["validation"]["block"])
    assert gen.VALIDATION_TARGET == dataset["validation"]["scenarios"]
    assert gen.VALIDATION_CITY == dataset["validation"]["city"]


def test_no_admission_rule_survives_the_amendment():
    """The rule was retired: a planner outcome is not a construction failure."""
    dataset = _manifest("stage15_dataset_manifest.json")
    assert gen.ADMISSION_REASONS == ()
    assert dataset["admission_rule"]["status"] == "RETIRED"
    assert (dataset["admission_rule"]["retired_name"],) == gen.RETIRED_ADMISSION_REASONS


def test_a_planner_outcome_can_never_reject_a_scenario():
    dataset = _manifest("stage15_dataset_manifest.json")
    forbidden = set(dataset["allowed_rejection_reasons"]["never_a_rejection_reason"])
    assert {"no_path", "budget_exhausted", "swept-mask blockage"} <= forbidden
    assert not forbidden & set(gen.CONSTRUCTION_REASONS)
    assert not forbidden & set(gen.ADMISSION_REASONS)


def test_construction_failures_are_the_only_permitted_refusals():
    assert not set(gen.CONSTRUCTION_REASONS) & set(gen.ADMISSION_REASONS)
    assert set(gen.CONSTRUCTION_REASONS) == {"scenario_refused", "build_error"}


def test_the_generator_no_longer_refuses_on_an_enclosed_depot():
    """An AST check, so the prose explaining the retirement cannot trip it."""
    import ast

    source = Path(gen.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
            name = getattr(node.value.func, "id", "")
            if name != "Refusal":
                continue
            literals = [a.value for a in node.value.args
                        if isinstance(a, ast.Constant)]
            assert "depot_enclosed_under_swept_mask" not in literals


def test_the_generator_pins_the_frozen_hashes():
    assert gen.FEATURE_SCHEMA_SHA == _manifest(
        "stage15_feature_schema_v3.json")["sha256"][:16]
    assert gen.TEACHER_PROTOCOL_SHA == _manifest(
        "stage15_teacher_protocol.json")["sha256"][:16]
    assert gen.DATASET_MANIFEST_SHA == _manifest(
        "stage15_dataset_manifest.json")["sha256"][:16]


def test_an_ordinals_subarea_does_not_depend_on_earlier_refusals():
    """A top-up draw must land on the map it would have landed on anyway."""
    block = gen.TRAIN_BLOCKS["shenzhen"]
    for offset in (0, 1, 5, 6, 61, 600, 659):
        assert gen._subarea_of(block, block[0] + offset, 6) == offset % 6


def test_planning_groups_keep_ascending_order_within_a_subarea():
    block = gen.TRAIN_BLOCKS["shanghai"]
    draw = list(range(block[0], block[0] + 60))
    work = gen._plan("shanghai", block, draw, "train", 6, chunk=7)
    for city, sub, ordinals, split in work:
        assert city == "shanghai" and split == "train"
        assert ordinals == sorted(ordinals)
        assert all(gen._subarea_of(block, o, 6) == sub for o in ordinals)
    assert sorted(o for _, _, ords, _ in work for o in ords) == draw


def test_the_teacher_wrapper_replaces_energy_and_nothing_else():
    """Duration and distance must pass through untouched."""
    import dataclasses

    class _Base:
        def edge_energy(self, a, b, mass, wind=None):
            return dataclasses.make_dataclass(
                "S", ["distance_m", "duration_s", "energy_wh"], frozen=True)(
                    123.0, 45.0, 6.0)

    class _Cache:
        planner = None

    wrapper = gen.TeacherEnergyModel(_Base(), _Cache(), empty_mass=7.0)
    wrapper._memo[((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 8.5)] = 99.0
    out = wrapper.edge_energy((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 8.5)
    assert out.energy_wh == 99.0
    assert out.distance_m == 123.0 and out.duration_s == 45.0


def test_the_wrapper_delegates_everything_it_does_not_override():
    class _Base:
        def hover_energy(self, mass, seconds, carrying_payload=True):
            return 1.25

        config = "the base config object"

    wrapper = gen.TeacherEnergyModel(_Base(), None, empty_mass=7.0)
    assert wrapper.hover_energy(8.0, 30.0) == 1.25
    assert wrapper.config == "the base config object"


# --------------------------------------------------------------------------- #
# the corpus -- skip when it is absent
# --------------------------------------------------------------------------- #
def test_every_shard_has_the_frozen_schema():
    _corpus_or_skip()
    from task_planning.geometry_features import FEATURE_DIM_V3

    for split, target in (("train", 600), ("validation", 200)):
        for city, arrays in audit_mod.load_split(split).items():
            n = arrays["assignment"].shape[0]
            assert n == target, (split, city, n)
            assert arrays["uav_tokens"].shape == (n, 6, 9)
            assert arrays["task_tokens"].shape == (n, 20, 8)
            assert arrays["phi"].shape == (n, 20, 6, FEATURE_DIM_V3)
            assert arrays["assignment"].shape == (n, 6, 20)
            assert arrays["task_order"].shape == (n, 20)
            assert arrays["env"].shape == (n, 12)


def test_the_two_token_representations_differ_only_in_z():
    _corpus_or_skip()
    for split in ("train", "validation"):
        for city, arrays in audit_mod.load_split(split).items():
            for raw, agl in (("uav_tokens", "uav_tokens_agl"),
                             ("task_tokens", "task_tokens_agl")):
                assert np.array_equal(np.delete(arrays[raw], 2, axis=-1),
                                      np.delete(arrays[agl], 2, axis=-1)), city
                assert not np.array_equal(arrays[raw][..., 2],
                                          arrays[agl][..., 2]), city


def test_the_splits_are_disjoint_from_each_other_and_from_history():
    _corpus_or_skip()
    train = {int(o) for city in audit_mod.load_split("train").values()
             for o in city["ordinal"]}
    val = {int(o) for city in audit_mod.load_split("validation").values()
           for o in city["ordinal"]}
    assert not train & val
    for lo, hi in ((51_000, 51_090), (50_000, 50_015),
                   (52_000, 52_090), (52_100, 52_112)):
        assert not any(lo <= o < hi for o in train | val)


def test_normalisation_is_fitted_on_training_cities_only():
    _corpus_or_skip()
    train = audit_mod.load_split("train")
    assert set(train) == set(audit_mod.TRAIN_CITIES)
    stats = audit_mod.fit_normalisation(train)
    for key, block in stats.items():
        assert block["n_rows"] > 0, key
        assert len(block["mean"]) == len(block["std"])
        assert all(s > 0 for s in block["std"]), key


def test_adding_guangzhou_would_move_the_statistics():
    """If it would not, the frozen values might already contain it."""
    _corpus_or_skip()
    train = audit_mod.load_split("train")
    validation = audit_mod.load_split("validation")
    frozen = audit_mod.fit_normalisation(train)
    leaked = audit_mod.fit_normalisation(
        {**train, audit_mod.VALIDATION_CITY: validation[audit_mod.VALIDATION_CITY]})
    assert any(frozen[k]["mean"] != leaked[k]["mean"] for k in frozen)


def test_no_nan_or_inf_anywhere():
    _corpus_or_skip()
    for split in ("train", "validation"):
        for city, arrays in audit_mod.load_split(split).items():
            for key, array in arrays.items():
                if np.issubdtype(array.dtype, np.floating):
                    assert np.isfinite(array).all(), (split, city, key)


def test_scenario_ids_are_unique():
    _corpus_or_skip()
    for split in ("train", "validation"):
        ids = [m["scenario_id"] for m in audit_mod._meta(split)]
        assert len(ids) == len(set(ids)), split


# --------------------------------------------------------------------------- #
# the amendment's observability finding
# --------------------------------------------------------------------------- #
def test_the_v2_features_still_cannot_see_dynamic_obstacles():
    """The section-3 finding, still true of the ELEVEN v2 features.

    v3 appends; it does not alter them. `pair_features` reads
    `is_flyable_fast`, the STATIC mask, and only the two v3 dynamic descriptors
    reach `dynamic_bytes`. Measured on the diagnosed cases: removing the
    obstacles moved every v2 feature by exactly 0.000e+00 while the dynamic
    ones moved.
    """
    import ast

    from task_planning import geometry_features

    source = Path(geometry_features.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    reaching_the_mask = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Attribute) and inner.attr == "dynamic_bytes":
                reaching_the_mask.add(node.name)
    # Only the dynamic layer may touch it, and `_masked` is its one accessor.
    assert reaching_the_mask <= {"_masked"}, reaching_the_mask
    for static_builder in ("pair_features", "pair_features_v2"):
        function = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef)
                        and n.name == static_builder)
        attributes = {i.attr for i in ast.walk(function)
                      if isinstance(i, ast.Attribute)}
        assert "dynamic_bytes" not in attributes, static_builder


def test_the_observability_verdict_is_decided_by_the_intervention():
    from evaluation import stage15_amendment_audit as amend

    verdict = amend.classify([], probes=[{
        "intervention_changes_the_planner_view": True,
        "phi_identical_under_intervention": True,
        "env_dynamic_obstacle_density": 1.0}])
    assert verdict["verdict"] == "OBSERVABILITY_NOT_SUPPORTED"
    assert verdict["decided_by"] == "intervention_probe"
    assert verdict["auc_diagnostic"]["status"].startswith("CONFOUNDED")

    seeing = amend.classify([], probes=[{
        "intervention_changes_the_planner_view": True,
        "phi_identical_under_intervention": False,
        "env_dynamic_obstacle_density": 0.4}])
    assert seeing["verdict"] == "OBSERVABILITY_SUPPORTED"


def test_an_intervention_that_changes_nothing_cannot_decide():
    from evaluation import stage15_amendment_audit as amend

    verdict = amend.classify([], probes=[{
        "intervention_changes_the_planner_view": False,
        "phi_identical_under_intervention": True,
        "env_dynamic_obstacle_density": 1.0}])
    assert verdict["verdict"] == "OBSERVABILITY_INCONCLUSIVE"
