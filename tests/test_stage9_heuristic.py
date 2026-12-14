"""Stage 9-A: the exact-only dataset, the compact network, and the frozen loss.

The tests worth having here are the ones that would catch a Stage 9 result being
quietly produced under the wrong conditions: the legacy search state, a
reference label passed off as exact, a normaliser that saw the validation split,
a checkpoint loaded loosely, or the sealed split existing at all.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STAGE9 = ROOT / "data" / "heuristic" / "stage9"
REGISTRATION = ROOT / "data" / "heuristic" / "stage9_manifest.json"

torch = pytest.importorskip  # resolved per-test; the CPU env has no torch


@pytest.fixture(scope="module")
def config() -> dict:
    import yaml

    return yaml.safe_load(
        (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))


def _dataset_or_skip() -> None:
    if not (STAGE9 / "manifest.json").is_file():
        pytest.skip("the Stage 9-A dataset has not been generated in this checkout")


# --------------------------------------------------------------------------- #
# 1. the experiment gate
# --------------------------------------------------------------------------- #
def test_formal_entry_points_refuse_the_legacy_state_key(config) -> None:  # noqa: ANN001
    import copy

    from planner.experiment_gate import assert_experiment_state_key

    cfg = copy.deepcopy(config)
    assert cfg["planner"]["astar"]["state_key_mode"] == "legacy_voxel", (
        "the global default must stay legacy so Stage-4 numbers stay reproducible")
    with pytest.raises(PermissionError, match="voxel_heading"):
        assert_experiment_state_key(cfg, "Stage 9-A")


def test_formal_entry_points_accept_voxel_heading(config) -> None:  # noqa: ANN001
    import copy

    from planner.experiment_gate import assert_experiment_state_key

    cfg = copy.deepcopy(config)
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    assert assert_experiment_state_key(cfg, "Stage 9-A") == "voxel_heading"


def test_legacy_is_allowed_only_when_declared_an_ablation(config) -> None:  # noqa: ANN001
    import copy

    from planner.experiment_gate import assert_experiment_state_key

    cfg = copy.deepcopy(config)
    cfg["planner"]["astar"]["legacy_ablation"] = True
    assert assert_experiment_state_key(cfg, "ablation") == "legacy_voxel"

    # A truthy value is not the flag. A flag that can be set by accident is not
    # a flag.
    for sloppy in ("true", 1, "yes"):
        cfg["planner"]["astar"]["legacy_ablation"] = sloppy
        with pytest.raises(PermissionError):
            assert_experiment_state_key(cfg, "Stage 9-A")

    # An ablation must name what it is ablating.
    cfg["planner"]["astar"]["legacy_ablation"] = True
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading_timebin"
    with pytest.raises(PermissionError, match="must name the mode"):
        assert_experiment_state_key(cfg, "Stage 9-A")


def test_generation_refuses_without_the_diversity_sweep(config, tmp_path) -> None:  # noqa: ANN001
    import copy

    from transformer.stage9_dataset import generate_stage9

    cfg = copy.deepcopy(config)
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = False
    with pytest.raises(ValueError, match="diversity sweep"):
        generate_stage9(cfg, tmp_path, REGISTRATION, workers=1, limit=1)


def test_generation_refuses_the_sealed_split(config, tmp_path) -> None:  # noqa: ANN001
    import copy

    from transformer.stage9_dataset import SEALED_SPLIT, generate_stage9

    cfg = copy.deepcopy(config)
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    with pytest.raises(PermissionError, match="stays sealed"):
        generate_stage9(cfg, tmp_path, REGISTRATION, splits=[SEALED_SPLIT],
                        workers=1, limit=1)


# --------------------------------------------------------------------------- #
# 2. the sealed split
# --------------------------------------------------------------------------- #
def test_the_sealed_split_was_not_generated() -> None:
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    assert registration["splits"]["heuristic_final"]["status"] == "sealed_not_generated"

    for candidate in ("heuristic_final", "final", "final_test"):
        assert not (STAGE9 / candidate).exists(), (
            f"{STAGE9 / candidate} exists -- the sealed split was generated")
    if (STAGE9 / "manifest.json").is_file():
        manifest = json.loads((STAGE9 / "manifest.json").read_text(encoding="utf-8"))
        assert "heuristic_final" not in manifest["splits"]
        assert manifest["sealed"]["status"] == "sealed_not_generated"


def test_no_stage9_module_reads_the_sealed_or_stage7_data() -> None:
    for name in ("stage9_dataset.py", "train_heuristic.py", "heuristic_network.py"):
        body = (ROOT / "transformer" / name).read_text(encoding="utf-8")
        assert "data/final_test" not in body
        assert "final_test_manifest" not in body


# --------------------------------------------------------------------------- #
# 3. determinism and seeds
# --------------------------------------------------------------------------- #
def test_diversity_draws_are_deterministic_in_the_seed(config) -> None:  # noqa: ANN001
    import copy

    from transformer.heuristic_data_generator import (
        Stage8Config, build_scenario, block_seeds)

    cfg = copy.deepcopy(config)
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    cfg["data_generation"]["heuristic"]["map_size"] = 200.0
    stage8 = Stage8Config.from_config(cfg)
    seed = block_seeds("stage85_diagnostic", 60)[-1]

    first = build_scenario(cfg, seed, stage8)
    second = build_scenario(cfg, seed, stage8)
    assert first.parameters == second.parameters
    assert first.start_index == second.start_index
    assert first.goal_index == second.goal_index
    assert first.payload_kg == second.payload_kg


def test_worker_count_does_not_change_the_data(config) -> None:  # noqa: ANN001
    import copy

    from transformer.heuristic_data_generator import (
        Stage8Config, block_seeds, generate_scenarios, shard_fingerprint)

    cfg = copy.deepcopy(config)
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    cfg["data_generation"]["heuristic"]["map_size"] = 200.0
    cfg["data_generation"]["heuristic"]["samples_per_scenario"] = 10
    stage8 = Stage8Config.from_config(cfg)
    seeds = block_seeds("stage85_diagnostic", 64)[-3:]

    single, _ = generate_scenarios(cfg, seeds, stage8, workers=1)
    parallel, _ = generate_scenarios(cfg, seeds, stage8, workers=2)
    for a, b in zip(single, parallel):
        assert shard_fingerprint(a) == shard_fingerprint(b)


def test_stage9_split_seeds_are_disjoint_everywhere() -> None:
    from transformer.heuristic_data_generator import (
        STAGE7_SEED_MAX, block_seeds)

    blocks = {
        name: set(block_seeds(name, 400))
        for name in ("pilot", "stage85_diagnostic", "stage9_train", "stage9_val",
                     "stage9_development", "stage9_heuristic_final")
    }
    names = sorted(blocks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (blocks[a] & blocks[b]), f"{a} and {b} overlap"

    stage7 = {2026 + 7919 * i for i in range(1300)}
    for name, seeds in blocks.items():
        assert min(seeds) > STAGE7_SEED_MAX
        assert not (seeds & stage7), f"{name} collides with Stage 7"


# --------------------------------------------------------------------------- #
# 4. the dataset on disk
# --------------------------------------------------------------------------- #
def test_dataset_is_exact_only_with_no_tier_b() -> None:
    _dataset_or_skip()
    from transformer.heuristic_data_generator import LABEL_QUALITY, LABEL_SOLVERS
    from transformer.stage9_dataset import STAGE9_SPLITS, Stage9Dataset

    exact = LABEL_QUALITY.index("exact")
    forbidden = LABEL_SOLVERS.index("forward_astar_time_indexed")
    for split in STAGE9_SPLITS:
        data = Stage9Dataset(STAGE9, split)
        assert np.all(np.asarray(data.arrays["label_quality"]) == exact)
        assert forbidden not in set(np.unique(data.arrays["label_solver"]).tolist()), (
            f"{split} contains a Tier B reference label")
        assert np.all(np.asarray(data.arrays["optimality_known"], dtype=bool))


def test_dataset_integrity_report_is_all_zero() -> None:
    _dataset_or_skip()
    from transformer.stage9_dataset import integrity_report

    report = integrity_report(STAGE9)
    failing = {k: v for k, v in report["checks"].items() if v != 0}
    assert not failing, f"integrity checks failed: {failing}"
    assert report["passed"] is True


def test_targets_are_non_negative_and_finite() -> None:
    _dataset_or_skip()
    from transformer.stage9_dataset import STAGE9_SPLITS, Stage9Dataset

    for split in STAGE9_SPLITS:
        data = Stage9Dataset(STAGE9, split)
        mask = data.reachable_mask
        target = np.asarray(data.arrays["target_cost_to_go"], dtype=np.float64)[mask]
        assert np.isfinite(target).all()
        assert (target >= -1e-9).all(), "a cost-to-go is negative"
        analytic = np.asarray(data.arrays["analytic_heuristic"], dtype=np.float64)
        assert np.isfinite(analytic).all()


def test_loader_schema_and_model_inputs() -> None:
    _dataset_or_skip()
    from transformer.stage9_dataset import (
        ARRAYS_REQUIRED, Stage9Dataset, model_input_names)

    data = Stage9Dataset(STAGE9, "train")
    for key in ARRAYS_REQUIRED:
        assert key in data.arrays, f"the shard is missing {key}"
    inputs = data.model_inputs()
    assert inputs.shape[0] == len(data)
    assert inputs.shape[1] == len(model_input_names()) == 32
    assert inputs.dtype == np.float32
    # The local patch must NOT be in the model input.
    assert inputs.shape[1] < data.arrays["environment_features"].shape[1]


def test_manifest_records_the_provenance_a_training_run_will_be_asked_for() -> None:
    _dataset_or_skip()
    manifest = json.loads((STAGE9 / "manifest.json").read_text(encoding="utf-8"))
    for field in ("schema_version", "generator_version", "git_commit",
                  "cost_weights", "state_key_mode", "heading_encoding_version",
                  "feature_schema_version", "seed_space", "splits", "diversity",
                  "samples", "generated_utc", "generation",
                  "label_quality_policy"):
        assert field in manifest, f"the manifest lacks {field}"
    assert manifest["state_key_mode"] == "voxel_heading"
    assert manifest["cost_weights"]["w_turn"] == pytest.approx(0.05)
    assert manifest["generation"]["workers"] >= 1


def test_shard_hashes_match_sha256sums() -> None:
    _dataset_or_skip()
    import hashlib

    listed = {}
    for line in (STAGE9 / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.split(None, 1)
            listed[path.strip()] = digest
    assert listed, "SHA256SUMS.txt is empty"
    for path, digest in listed.items():
        actual = hashlib.sha256((STAGE9 / path).read_bytes()).hexdigest()
        assert actual == digest, f"{path} does not match its recorded hash"


# --------------------------------------------------------------------------- #
# 5. the loss
# --------------------------------------------------------------------------- #
def test_loss_with_zero_lambda_is_exactly_smooth_l1() -> None:
    torch_mod = pytest.importorskip("torch")
    import torch.nn.functional as F

    from transformer.train_heuristic import heuristic_loss

    generator = torch_mod.Generator().manual_seed(0)
    prediction = torch_mod.rand(512, generator=generator) * 20.0
    target = torch_mod.rand(512, generator=generator) * 20.0

    ours = heuristic_loss(prediction, target, lambda_over=0.0, beta=1.0)
    reference = F.smooth_l1_loss(prediction, target, beta=1.0)
    assert float(ours) == float(reference), (
        "lambda_over=0 must reduce EXACTLY to SmoothL1, or the sweep has no "
        "meaningful baseline")


def test_overestimate_penalty_only_punishes_overestimates() -> None:
    torch_mod = pytest.importorskip("torch")

    from transformer.train_heuristic import heuristic_loss

    target = torch_mod.full((64,), 10.0)
    under = torch_mod.full((64,), 8.0)
    over = torch_mod.full((64,), 12.0)

    # Symmetric absolute error, so SmoothL1 is identical for both.
    base_under = float(heuristic_loss(under, target, 0.0))
    base_over = float(heuristic_loss(over, target, 0.0))
    assert base_under == pytest.approx(base_over)

    penalised_under = float(heuristic_loss(under, target, 1.0))
    penalised_over = float(heuristic_loss(over, target, 1.0))
    assert penalised_under == pytest.approx(base_under), (
        "the penalty fired on an UNDER-estimate")
    assert penalised_over > base_over + 1.0, (
        "the penalty did not fire on an over-estimate")
    assert penalised_over - base_over == pytest.approx(4.0, rel=1e-6), (
        "the penalty is not lambda * mean(excess^2)")


def test_loss_scales_with_lambda() -> None:
    torch_mod = pytest.importorskip("torch")

    from transformer.train_heuristic import heuristic_loss

    target = torch_mod.full((32,), 5.0)
    over = torch_mod.full((32,), 7.0)
    base = float(heuristic_loss(over, target, 0.0))
    values = [float(heuristic_loss(over, target, w)) - base
              for w in (0.25, 0.5, 1.0, 2.0)]
    assert values == pytest.approx([1.0, 2.0, 4.0, 8.0], rel=1e-6)


def test_regression_metrics_condition_overestimates_correctly() -> None:
    from transformer.train_heuristic import regression_metrics

    target = np.array([10.0, 10.0, 10.0, 10.0])
    prediction = np.array([12.0, 14.0, 8.0, 10.0])
    metrics = regression_metrics(prediction, target)
    assert metrics["overestimate_rate"] == pytest.approx(0.5)
    assert metrics["underestimate_rate"] == pytest.approx(0.25)
    # Conditioned on the over-estimating rows only, not the whole population.
    assert metrics["mean_positive_overestimate"] == pytest.approx(3.0)
    assert metrics["max_positive_overestimate"] == pytest.approx(4.0)
    assert metrics["bias"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 6. the network
# --------------------------------------------------------------------------- #
def test_network_output_is_non_negative_and_scalar(config) -> None:  # noqa: ANN001
    torch_mod = pytest.importorskip("torch")

    from transformer.heuristic_network import (
        CompactHeuristicNetwork, HeuristicNetworkConfig, count_parameters)

    network_config = HeuristicNetworkConfig.from_config(config)
    model = CompactHeuristicNetwork(network_config)
    features = torch_mod.randn(128, network_config.input_dim) * 50.0
    out = model(features)
    assert out.shape == (128,), "the network must emit one scalar per state"
    assert bool((out >= 0.0).all()), "a cost-to-go prediction went negative"
    assert count_parameters(model) < 500_000, (
        "the Stage 9-A model is meant to be cheap enough to call once per "
        "expanded node")


def test_network_is_far_smaller_than_the_stage7_allocator(config) -> None:  # noqa: ANN001
    pytest.importorskip("torch")

    from transformer.heuristic_network import (
        CompactHeuristicNetwork, HeuristicNetworkConfig, count_parameters)

    model = CompactHeuristicNetwork(HeuristicNetworkConfig.from_config(config))
    # The Stage 7 checkpoints are ~46.5 MB of float32, i.e. ~11.6 M parameters.
    assert count_parameters(model) < 11_600_000 * 0.05


def test_network_does_not_use_the_local_patch(config) -> None:  # noqa: ANN001
    from transformer.heuristic_network import HeuristicNetworkConfig
    from transformer.stage9_dataset import model_input_names

    assert config["heuristic_network"]["stage9a"]["use_local_patch"] is False
    assert HeuristicNetworkConfig.from_config(config).input_dim == len(
        model_input_names())
    assert not any(name.startswith("patch_") for name in model_input_names())


def test_checkpoint_reloads_strictly(config, tmp_path) -> None:  # noqa: ANN001
    torch_mod = pytest.importorskip("torch")

    from transformer.heuristic_network import (
        CompactHeuristicNetwork, HeuristicNetworkConfig)

    network_config = HeuristicNetworkConfig.from_config(config)
    model = CompactHeuristicNetwork(network_config)
    path = tmp_path / "ckpt.pt"
    torch_mod.save({"state_dict": model.state_dict(),
                    "network_config": vars(network_config)}, path)

    blob = torch_mod.load(path, map_location="cpu", weights_only=False)
    clone = CompactHeuristicNetwork(HeuristicNetworkConfig(**blob["network_config"]))
    clone.load_state_dict(blob["state_dict"], strict=True)

    features = torch_mod.randn(16, network_config.input_dim)
    model.eval(); clone.eval()
    with torch_mod.no_grad():
        assert torch_mod.allclose(model(features), clone(features))

    # A shape mismatch must be refused, not tolerated.
    wider = CompactHeuristicNetwork(
        HeuristicNetworkConfig(**{**blob["network_config"], "hidden_dim": 64}))
    with pytest.raises(RuntimeError):
        wider.load_state_dict(blob["state_dict"], strict=True)


# --------------------------------------------------------------------------- #
# 7. normalisation discipline
# --------------------------------------------------------------------------- #
def test_normalizer_is_fitted_on_train_only() -> None:
    from transformer.heuristic_network import FeatureNormalizer

    train = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]], dtype=np.float32)
    other = np.array([[100.0, -50.0]], dtype=np.float32)

    normalizer = FeatureNormalizer.fit(train)
    assert normalizer.mean[0] == pytest.approx(2.0)
    # A constant column keeps std = 1 rather than exploding on a near-zero std.
    assert normalizer.std[1] == pytest.approx(1.0)

    before = normalizer.as_dict()
    normalizer.transform(other)
    assert normalizer.as_dict() == before, (
        "transform() mutated the statistics -- validation data would leak in")


def test_normalizer_cannot_be_fitted_on_two_splits_at_once() -> None:
    import inspect

    from transformer.heuristic_network import FeatureNormalizer

    parameters = set(inspect.signature(FeatureNormalizer.fit).parameters)
    assert parameters <= {"cls", "features", "eps"}, (
        "fit() grew an argument that could carry a second split")


def test_training_refuses_held_out_splits() -> None:
    from transformer.train_heuristic import TRAINING_SPLITS, assert_split_allowed

    assert TRAINING_SPLITS == frozenset({"train", "val"})
    for split in ("train", "val"):
        assert_split_allowed(split)
    for split in ("development", "heuristic_final", "test"):
        with pytest.raises(PermissionError, match="may not read"):
            assert_split_allowed(split)


def test_checkpoint_rule_is_frozen_and_applied_as_written() -> None:
    from transformer.train_heuristic import CHECKPOINT_RULE, select_checkpoint

    assert CHECKPOINT_RULE["primary"] == "val_mae"
    assert CHECKPOINT_RULE["guardrail"] == "val_overestimate_rate"

    history = [
        {"epoch": 1, "val_mae": 1.00, "val_overestimate_rate": 0.10},
        {"epoch": 2, "val_mae": 0.90, "val_overestimate_rate": 0.40},
        # Within the 0.02 tolerance of the best MAE, but much safer.
        {"epoch": 3, "val_mae": 0.91, "val_overestimate_rate": 0.12},
        {"epoch": 4, "val_mae": 0.95, "val_overestimate_rate": 0.01},
    ]
    chosen = select_checkpoint(history)
    assert chosen["epoch"] == 3, (
        "the guardrail did not break the tie, or it overrode MAE entirely")


def test_the_saved_checkpoint_is_the_rule_selected_epoch(config, tmp_path) -> None:  # noqa: ANN001
    """The weights on disk must be the epoch the rule chose.

    Regression test for a real Stage 9-A defect: `train()` kept only the
    running-best-MAE weights while reporting the rule's epoch in its log. The
    two differ whenever the guardrail breaks a near-tie -- in the first sweep
    the log said epoch 15 and the file held epoch 24 -- so the documented
    selection rule was decoration and the development pass scored a model
    nobody had selected.
    """
    import inspect

    from transformer import train_heuristic

    source = inspect.getsource(train_heuristic.train)
    assert "states[int(chosen[\"epoch\"])]" in source, (
        "train() no longer loads the rule-selected epoch's weights")
    assert "best_state" not in source, (
        "the running-best snapshot is back; it is what caused the mismatch")

    # And the rule itself must be capable of disagreeing with argmin(MAE),
    # otherwise this whole distinction is untestable.
    from transformer.train_heuristic import select_checkpoint

    history = [
        {"epoch": 1, "val_mae": 1.10, "val_overestimate_rate": 0.45},
        {"epoch": 2, "val_mae": 1.09, "val_overestimate_rate": 0.49},
    ]
    assert select_checkpoint(history)["epoch"] == 1
    assert min(history, key=lambda r: r["val_mae"])["epoch"] == 2


# --------------------------------------------------------------------------- #
# 8. nothing upstream moved
# --------------------------------------------------------------------------- #
def test_cost_weights_and_stage7_are_unchanged(config) -> None:  # noqa: ANN001
    import subprocess

    from planner.astar3d import CostWeights

    weights = CostWeights.from_config(config["planner"]["common"]["cost"])
    assert (weights.w_distance, weights.w_energy) == (0.0, 1.0)
    assert weights.w_time == pytest.approx(0.2)
    assert weights.w_risk == pytest.approx(0.4)
    assert weights.w_turn == pytest.approx(0.05)

    frozen = [
        "experiments/logs/stage75_final_evaluation.json",
        "experiments/logs/stage75_final_summary.json",
        "experiments/checkpoints/STAGE7_CHECKPOINTS.sha256",
        "data/final_test_manifest.json",
    ]
    changed = subprocess.run(
        ["git", "diff", "--name-only", "stage7-complete", "HEAD", "--", *frozen],
        cwd=ROOT, capture_output=True, text=True)
    if changed.returncode == 0:
        assert not changed.stdout.strip(), f"Stage 7 moved:\n{changed.stdout}"


def test_stage8_pilot_shards_are_unchanged() -> None:
    import hashlib

    manifest_path = ROOT / "data" / "heuristic" / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("the Stage 8 pilot is not present in this checkout")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split, entry in manifest["splits"].items():
        shard = ROOT / "data" / "heuristic" / entry["shard"]
        digest = hashlib.sha256(shard.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"the Stage 8 pilot {split} shard changed under Stage 9")
