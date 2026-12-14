"""Stage 7.4-B: the frozen production configuration, and the held-out guard.

The design is frozen here, so the tests that matter are the ones that would
notice it silently drifting: the config values themselves, and the guard that
stops a training run reading a split it must not see.

That guard exists because a convention did not hold. In Stage 7.4-A all twelve
sweep runs scored `development_test` as a side effect of `train()`, despite the
stage forbidding it, because nothing enforced the rule. `final_test_pass` and
`assert_split_allowed` replace the convention with a mechanism.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 43, 61, 79)


# --------------------------------------------------------------------------- #
# the frozen configuration
# --------------------------------------------------------------------------- #
def test_lambda_order_is_frozen_at_the_swept_value(config) -> None:  # noqa: ANN001
    from task_planning.train_allocator import TrainConfig

    cfg = TrainConfig.from_config(config)
    assert cfg.lambda_order == pytest.approx(0.25), (
        "lambda_order was re-scanned across 4 settings x 3 seeds in Stage 7.4-A "
        "and frozen at 0.25; changing it invalidates the multi-seed results"
    )


def test_decoder_is_frozen(config) -> None:  # noqa: ANN001
    from task_planning.transformer_allocator import DecodeConfig

    dec = DecodeConfig.from_config(config)
    assert dec.mode == "load_aware_greedy"
    assert dec.score_scale == "standardized"
    assert dec.load_penalty_alpha == pytest.approx(0.1)
    assert dec.load_proxy == "task_count"
    assert dec.task_order_policy == "margin_desc"


def test_production_schedule_is_unchanged(config) -> None:  # noqa: ANN001
    from task_planning.train_allocator import TrainConfig

    cfg = TrainConfig.from_config(config)
    assert (cfg.epochs, cfg.batch_size) == (60, 64)
    assert cfg.lr == pytest.approx(3.0e-4)
    assert cfg.warmup_steps == 80
    assert cfg.scheduler == "cosine"
    assert cfg.weight_decay == pytest.approx(0.01)
    assert cfg.grad_clip == pytest.approx(1.0)
    assert cfg.early_stopping_patience == 10
    assert cfg.save_best_metric == "val_total_cost"
    # 80 / (13 steps/epoch x 60) is ~10% -- the Stage 7.0 fix must still hold
    assert cfg.warmup_steps < 13 * cfg.epochs


def test_training_never_scores_a_held_out_split_by_default(config) -> None:  # noqa: ANN001
    from task_planning.train_allocator import TrainConfig

    assert TrainConfig.from_config(config).final_test_pass is False, (
        "a training run that scores a held-out split spends it, whether or not "
        "anyone reads the number"
    )


# --------------------------------------------------------------------------- #
# the guard is a mechanism, not a convention
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("split", ["train", "val"])
def test_training_splits_are_allowed(split: str) -> None:
    from task_planning.train_allocator import assert_split_allowed

    assert_split_allowed(split)


@pytest.mark.parametrize("split", ["test", "development_test", "final_test", "holdout"])
def test_held_out_splits_are_refused(split: str) -> None:
    from task_planning.train_allocator import assert_split_allowed

    with pytest.raises(PermissionError, match="may not read"):
        assert_split_allowed(split)


def test_sealed_final_test_seeds_are_refused() -> None:
    """Even if a seed reached the scorer some other way, it must be rejected."""
    from task_planning.train_allocator import assert_not_sealed_seeds

    sealed = json.loads(
        (ROOT / "data/final_test_manifest.json").read_text(encoding="utf-8"))["seeds"]
    assert_not_sealed_seeds([2026, 9945, 123456])            # ordinary seeds pass
    with pytest.raises(PermissionError, match="SEALED"):
        assert_not_sealed_seeds([sealed[0]])
    with pytest.raises(PermissionError, match="SEALED"):
        assert_not_sealed_seeds(np.array([2026, sealed[17], 9945]))


def test_the_shipped_splits_contain_no_sealed_seed() -> None:
    from task_planning.train_allocator import assert_not_sealed_seeds
    from task_planning.task_dataset import TaskPlanningDataset

    for split in ("train", "val"):
        ds = TaskPlanningDataset("data/task_allocation", split=split, lazy=True)
        assert_not_sealed_seeds([ds[i]["seed"] for i in range(len(ds))])


def test_final_test_was_evaluated_exactly_once() -> None:
    m = json.loads((ROOT / "data/final_test_manifest.json").read_text(encoding="utf-8"))
    # Stage 7.5 spent the seal: the split was generated and evaluated exactly once
    # against the design frozen at `stage7-allocator-trained`. What must hold from
    # here is that it was used ONCE and is recorded as such -- never that it is
    # still untouched.
    assert m["status"] == "evaluated_once"
    assert m["evaluated"] is True
    assert m["evaluation"]["result_sha256"], "the one evaluation must be pinned"
    assert m["samples"] == 300


# --------------------------------------------------------------------------- #
# the runs themselves
# --------------------------------------------------------------------------- #
def _logs() -> list[pathlib.Path]:
    return sorted((ROOT / "experiments/logs").glob("stage74b_seed*_training_log.json"))


def test_every_seed_has_its_own_checkpoint() -> None:
    logs = _logs()
    if not logs:
        pytest.skip("Stage 7.4-B runs have not been executed in this checkout")
    assert len(logs) == len(SEEDS)
    seen_ckpt, seen_seed = set(), set()
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        ckpt = blob["checkpoint"]
        assert ckpt not in seen_ckpt, f"two runs share {ckpt}"
        assert blob["training_seed"] not in seen_seed
        seen_ckpt.add(ckpt)
        seen_seed.add(blob["training_seed"])
        assert f"seed{blob['training_seed']}" in ckpt
    assert seen_seed == set(SEEDS)


def test_runs_used_the_frozen_design_and_never_touched_a_held_out_split() -> None:
    logs = _logs()
    if not logs:
        pytest.skip("Stage 7.4-B runs have not been executed in this checkout")
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        assert blob["lambda_order"] == pytest.approx(0.25)
        assert blob["score_scale"] == "standardized"
        assert blob["load_penalty_alpha"] == pytest.approx(0.1)
        assert blob["decoder_mode"] == "load_aware_greedy"
        assert blob["task_order_policy"] == "margin_desc"
        assert blob["order_aware_metric"] is True
        assert blob["final_test_pass"] is False
        assert not blob.get("test"), "a run scored a held-out split"
        assert blob["warmup_steps"] == 80
        body = json.dumps(blob)
        assert "data/final_test" not in body and "final_test_manifest" not in body


def test_run_histories_are_finite_and_complete() -> None:
    logs = _logs()
    if not logs:
        pytest.skip("Stage 7.4-B runs have not been executed in this checkout")
    required = ("train_loss", "train_assign_loss", "train_order_loss", "val_loss",
                "val_accuracy", "val_order_loss", "val_order_pair_accuracy",
                "val_total_cost", "val_energy_wh", "val_completion_time_s",
                "val_deadline_violations", "val_workload_imbalance",
                "val_battery_risk", "val_unassigned", "val_matched_accuracy",
                "val_used_uav_count", "val_idle_uav_ratio", "val_max_queue_length",
                "val_queue_length_std", "lr", "grad_norm", "gpu_peak_mib", "seconds")
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        assert blob["history"], f"{path.name} has no epochs"
        for row in blob["history"]:
            for key in required:
                assert key in row, f"{path.name} epoch {row['epoch']} lacks {key}"
                value = row[key]
                if isinstance(value, (int, float)):
                    assert np.isfinite(value), f"{path.name}: {key} is {value}"


def test_no_seed_collapsed_the_allocation() -> None:
    """Collapse is the failure this whole decoder line exists to prevent."""
    logs = _logs()
    if not logs:
        pytest.skip("Stage 7.4-B runs have not been executed in this checkout")
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        best = min(blob["history"], key=lambda r: r["val_total_cost"])
        assert best["val_used_uav_count"] > 3.0, (
            f"{path.name} used only {best['val_used_uav_count']:.2f} UAVs"
        )
        assert best["val_idle_uav_ratio"] < 0.2
