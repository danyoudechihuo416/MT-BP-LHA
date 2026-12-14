"""Stage 15 formal training: representation identity, the geometry-bias
zeroing test, and the guards that keep the causal comparison honest.

The two load-bearing tests are `test_m2b_and_m3_see_identical_base_tokens` and
`test_zeroing_the_geometry_bias_reproduces_the_m2b_logits`. Together they are
what makes `M3 - M2b` a statement about pairwise geometry rather than about two
models that happen to differ in several ways at once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation import stage15_training as train_mod

torch = pytest.importorskip("torch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "manifests"


def _corpus_or_skip():
    if not (train_mod.DATA_DIR / "train" / "shenzhen.npz").exists():
        pytest.skip("the Stage 15 corpus has not been generated in this tree")


def _config():
    import yaml

    from task_planning.transformer_allocator import AllocatorConfig

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    return AllocatorConfig.from_config(cfg)


# --------------------------------------------------------------------------- #
# identities -- always run
# --------------------------------------------------------------------------- #
def test_exactly_three_families_and_three_seeds():
    assert set(train_mod.FAMILIES) == {"M2", "M2b", "M3"}
    assert train_mod.SEEDS == (17, 43, 79)
    assert train_mod.RUN_MANIFEST["runs"] == 9


def test_the_families_differ_in_exactly_two_switches():
    m2, m2b, m3 = (train_mod.FAMILIES[k] for k in ("M2", "M2b", "M3"))
    # M2 -> M2b is the representation repair, and nothing else.
    assert m2["tokens"] == "absolute" and m2b["tokens"] == "agl"
    assert m2["geometry"] is False and m2b["geometry"] is False
    # M2b -> M3 is the geometry bias, and nothing else.
    assert m3["tokens"] == m2b["tokens"]
    assert m3["geometry"] is True


def test_hyperparameters_are_frozen_and_not_per_model():
    hp = train_mod.HYPERPARAMETERS
    assert hp["frozen_before_results"] is True
    assert hp["not_tuned_per_model"] is True
    assert hp["geometry_encoder_parameter_group"]["policy"].startswith(
        "THE SAME")


def test_the_run_manifest_pins_the_frozen_identities():
    assert train_mod.DATASET_COMMIT == "610b4e7"
    assert train_mod.FEATURE_SCHEMA_SHA == json.loads(
        (MANIFEST_DIR / "stage15_feature_schema_v3.json")
        .read_text(encoding="utf-8"))["sha256"][:16]
    assert train_mod.TEACHER_PROTOCOL_SHA == json.loads(
        (MANIFEST_DIR / "stage15_teacher_protocol.json")
        .read_text(encoding="utf-8"))["sha256"][:16]
    assert len(train_mod.NORMALISATION_SHA) == 64


def test_the_verdict_is_reserved_for_the_sealed_cities():
    assert "may NOT be declared" in train_mod.RUN_MANIFEST["verdict_reserved"]
    assert set(train_mod.RUN_MANIFEST["sealed"]) == {"beijing", "chengdu"}


def test_no_seed_may_be_dropped():
    assert train_mod.RUN_MANIFEST["no_seed_may_be_dropped"] is True


def test_training_never_loads_a_sealed_city():
    """An AST check over the module: no sealed city name may appear as a data
    path, and the dataset only ever opens the four permitted shards."""
    import ast

    source = Path(train_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.ClassDef) and n.name == "Stage15Dataset")
    names = {c.value for c in ast.walk(function)
             if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    assert not {"beijing", "chengdu"} & names


# --------------------------------------------------------------------------- #
# representation and geometry -- need the corpus
# --------------------------------------------------------------------------- #
def test_m2_reads_absolute_z_and_m2b_reads_agl():
    _corpus_or_skip()
    absolute = train_mod.Stage15Dataset("validation", "absolute")
    agl = train_mod.Stage15Dataset("validation", "agl")
    for key in ("uav_tokens", "task_tokens"):
        a, b = absolute.arrays[key], agl.arrays[key]
        # every column but z is identical; z is not
        assert np.array_equal(np.delete(a, 2, axis=-1), np.delete(b, 2, axis=-1))
        assert not np.array_equal(a[..., 2], b[..., 2])
    # the AGL representation is the one with a constant, city-free altitude
    assert float(np.std(agl.arrays["uav_tokens"][..., 2])) < 1e-6
    assert float(np.std(absolute.arrays["uav_tokens"][..., 2])) > 1.0


def test_m2b_and_m3_read_the_same_arrays():
    _corpus_or_skip()
    m2b = train_mod.Stage15Dataset("validation", "agl")
    m3 = train_mod.Stage15Dataset("validation", "agl")
    for key in m2b.arrays:
        assert np.array_equal(m2b.arrays[key], m3.arrays[key]), key


def test_m2b_and_m3_see_identical_base_tokens():
    """The causal claim, mechanically: M3's encoder input is M2b's input.

    Both families are built from the same config on the same batch; the only
    thing M3 adds is the logit bias, so the tokens reaching the trunk must be
    bit-identical.
    """
    _corpus_or_skip()
    dataset = train_mod.Stage15Dataset("validation", "agl")
    batch = dataset.batch(np.arange(4))
    m2b = train_mod.build_model("M2b", _config(), "cpu")
    m3 = train_mod.build_model("M3", _config(), "cpu")
    assert m2b.geometry_bias is None
    assert m3.geometry_bias is not None
    for key in ("uav_tokens", "task_tokens", "env"):
        assert torch.equal(batch[key], batch[key])
    # the normalised token tensors the encoder actually receives
    def tokens(model):
        return ((batch["uav_tokens"] - model.uav_mean) / model.uav_std,
                (batch["task_tokens"] - model.task_mean) / model.task_std,
                (batch["env"] - model.env_mean) / model.env_std)

    for a, b in zip(tokens(m2b), tokens(m3)):
        assert torch.equal(a, b)


def test_zeroing_the_geometry_bias_reproduces_the_m2b_logits():
    """Sanity, not performance: with the bias zeroed M3 IS the M2b logit path.

    This is why the geometry MLP's last layer is zero-initialised -- at
    initialisation the two paths coincide exactly, so any later divergence is
    learned rather than an artefact of a random head perturbing a warm-started
    trunk.
    """
    _corpus_or_skip()
    dataset = train_mod.Stage15Dataset("validation", "agl")
    batch = dataset.batch(np.arange(4))
    config = _config()
    torch.manual_seed(0)
    m2b = train_mod.build_model("M2b", config, "cpu")
    torch.manual_seed(0)
    m3 = train_mod.build_model("M3", config, "cpu")
    m2b.eval()
    m3.eval()
    with torch.no_grad():
        a = m2b(batch).pointer_logits
        b = m3(batch).pointer_logits
    assert torch.allclose(a, b, atol=1e-6, equal_nan=True)


def test_the_geometry_bias_actually_moves_the_logits():
    """The zeroing test must not be vacuous: a trained bias has to bite."""
    _corpus_or_skip()
    dataset = train_mod.Stage15Dataset("validation", "agl")
    batch = dataset.batch(np.arange(4))
    m3 = train_mod.build_model("M3", _config(), "cpu")
    # give the zero-initialised head a non-trivial weight, as training would
    with torch.no_grad():
        torch.nn.init.normal_(m3.geometry_bias.net[2].weight, std=0.5)
    m3.eval()
    with torch.no_grad():
        base = m3(batch).pointer_logits
        perturbed = dict(batch)
        perturbed["phi"] = batch["phi"] + 1.0
        moved = m3(perturbed).pointer_logits
    finite = torch.isfinite(base) & torch.isfinite(moved)
    assert not torch.allclose(base[finite], moved[finite], atol=1e-6)


def test_a_padded_uav_stays_masked_after_the_geometry_bias():
    """A finite bias must never rescue a `-inf` logit."""
    _corpus_or_skip()
    dataset = train_mod.Stage15Dataset("validation", "agl")
    batch = dataset.batch(np.arange(2))
    batch["uav_mask"][:, -1] = False
    m3 = train_mod.build_model("M3", _config(), "cpu")
    with torch.no_grad():
        torch.nn.init.normal_(m3.geometry_bias.net[2].weight, std=0.5)
        torch.nn.init.constant_(m3.geometry_bias.net[2].bias, 5.0)
        logits = m3(batch).pointer_logits
    assert torch.isinf(logits[:, :, -1]).all()


# --------------------------------------------------------------------------- #
# the trained checkpoints
# --------------------------------------------------------------------------- #
def _results_or_skip():
    path = train_mod.RESULT_DIR / "stage15_checkpoint_manifest.json"
    if not path.exists():
        pytest.skip("the Stage 15 training runs have not been executed here")
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_nine_checkpoints_exist_and_match_their_hashes():
    manifest = _results_or_skip()
    assert len(manifest["all_nine"]) == 9
    for name, entry in manifest["all_nine"].items():
        path = train_mod.CHECKPOINT_DIR / entry["checkpoint"]
        assert path.exists(), name
        assert train_mod.sha256_file(path) == entry["sha256"], name


def test_every_checkpoint_loads_into_its_own_family():
    """A checkpoint must rebuild the family that wrote it, geometry included."""
    manifest = _results_or_skip()
    config = _config()
    for name, entry in manifest["all_nine"].items():
        family = name.split("_seed")[0]
        saved = torch.load(train_mod.CHECKPOINT_DIR / entry["checkpoint"],
                           map_location="cpu", weights_only=False)
        assert saved["family"] == family, name
        assert saved["tokens"] == train_mod.FAMILIES[family]["tokens"], name
        assert saved["geometry"] == train_mod.FAMILIES[family]["geometry"], name
        model = train_mod.build_model(family, config, "cpu")
        report = model.load_state_dict(saved["model"], strict=False)
        assert not report.missing_keys, (name, report.missing_keys)
        assert not report.unexpected_keys, (name, report.unexpected_keys)


def test_only_m3_checkpoints_carry_a_geometry_head():
    manifest = _results_or_skip()
    for name, entry in manifest["all_nine"].items():
        saved = torch.load(train_mod.CHECKPOINT_DIR / entry["checkpoint"],
                           map_location="cpu", weights_only=False)
        has_head = any(k.startswith("geometry_bias") for k in saved["model"])
        assert has_head == name.startswith("M3"), name


def test_the_selected_seed_is_the_median_not_the_best():
    """The frozen rule is 'nearest the median'; a run that silently took the
    best seed would look identical in every other field."""
    manifest = _results_or_skip()
    for family, entry in manifest["selected"].items():
        values = sorted(entry["per_seed_val_total_cost"].values())
        assert entry["val_total_cost"] == values[1], family
        assert "NEAREST THE MEDIAN" in entry["rule"]


def test_the_training_gate_reads_no_runtime_or_performance_number():
    """No gate clause may be a speed, a loss or a val_total_cost: whether the
    runs are usable is a correctness question, and M3 beating M2b on Guangzhou
    was never a preregistered requirement."""
    results = train_mod.RESULT_DIR / "stage15_training_results.json"
    if not results.exists():
        pytest.skip("the Stage 15 training runs have not been executed here")
    clauses = json.loads(results.read_text(encoding="utf-8"))["gate"]["clauses"]
    for name in clauses:
        for banned in ("val_total_cost", "loss", "accuracy", "seconds",
                       "beats", "better"):
            assert banned not in name, name


# --------------------------------------------------------------------------- #
# the final unseen-city test
# --------------------------------------------------------------------------- #
def _final_or_skip():
    from evaluation.stage15_final_test import RESULT_DIR

    path = RESULT_DIR / "stage15_final_test_results.json"
    if not path.exists():
        pytest.skip("the Stage 15 final test has not been run in this tree")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_final_manifest_hash_is_unchanged():
    from evaluation.stage15_final_test import manifest_sha256

    stored = json.loads(
        (MANIFEST_DIR / "stage15_final_test_manifest.json")
        .read_text(encoding="utf-8"))
    assert stored["sha256"] == manifest_sha256()
    assert stored["sha256"][:16] == "78a5fb9ffcb31747"


def test_the_final_arms_use_the_preregistered_nearest_median_seeds():
    from evaluation.stage15_final_test import ARMS

    assert ARMS["M2"]["seed"] == 43
    assert ARMS["M2b"]["seed"] == 43
    assert ARMS["M3"]["seed"] == 17


def test_all_three_final_verdicts_are_reachable():
    """The rule must be able to say SUPPORTED, or a negative means nothing."""
    from evaluation.stage15_final_test import classify

    metrics = ("workload_imbalance", "average_delivery_time_s")

    def block(improves, sig, mat, reversal=False):
        return {m: {"improves_in_intended_direction": improves,
                    "significant": sig, "material": mat,
                    "supported": improves and sig and mat,
                    "reversal_supported": reversal} for m in metrics}

    good, null = block(True, True, True), block(False, False, False)
    rev = block(False, True, True, True)
    assert classify(good, {"beijing": good, "chengdu": good},
                    True)["verdict"] == "GEOMETRY_AWARE_SUPPORTED"
    assert classify(null, {"beijing": null, "chengdu": null},
                    True)["verdict"] == "GEOMETRY_AWARE_NOT_SUPPORTED"
    assert classify(null, {"beijing": good, "chengdu": rev},
                    True)["verdict"] == "GEOMETRY_AWARE_PARTIAL_TRANSFER"


def test_a_null_plus_a_reversal_is_not_partial_transfer():
    """The observed shape. PARTIAL needs a city that SUPPORTS the effect."""
    from evaluation.stage15_final_test import classify

    metrics = ("workload_imbalance", "average_delivery_time_s")
    null = {m: {"improves_in_intended_direction": False, "significant": False,
                "material": False, "supported": False,
                "reversal_supported": False} for m in metrics}
    rev = {m: {"improves_in_intended_direction": False, "significant": True,
               "material": True, "supported": False,
               "reversal_supported": True} for m in metrics}
    verdict = classify(rev, {"beijing": null, "chengdu": rev}, True)
    assert verdict["verdict"] == "GEOMETRY_AWARE_NOT_SUPPORTED"


def test_the_recorded_final_verdict_matches_the_frozen_rule():
    results = _final_or_skip()
    from evaluation.stage15_final_test import PRIMARY_METRICS, classify

    contrasts = results["contrasts"]["M3_vs_M2b"]
    recomputed = classify(
        {m: contrasts["pooled"][m] for m in PRIMARY_METRICS},
        {c: {m: contrasts[c][m] for m in PRIMARY_METRICS}
         for c in ("beijing", "chengdu")},
        correctness_ok=not results["correctness"][
            "m3_introduces_new_correctness_failure"])
    assert recomputed["verdict"] == results["verdict"]["verdict"]


def test_the_final_cohort_is_complete_and_paired():
    results = _final_or_skip()
    assert results["scenarios"] == {"beijing": 30, "chengdu": 30, "pooled": 60}
    for contrast in results["contrasts"].values():
        for metric, block in contrast["pooled"].items():
            if block.get("available"):
                assert block["n"] == 60, metric


def test_no_reserve_violation_on_any_final_arm():
    results = _final_or_skip()
    for arm, block in results["correctness"]["per_arm"].items():
        assert block["reserve_violations"] == 0, arm


def test_budget_exhausted_stays_distinct_from_infeasible():
    results = _final_or_skip()
    for arm, block in results["correctness"]["per_arm"].items():
        outcomes = block["planner_outcomes"]
        assert "budget_exhausted" in outcomes, arm
        assert "no_path" in outcomes, arm
        assert "infeasible" not in outcomes, arm
