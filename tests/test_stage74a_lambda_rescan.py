"""Stage 7.4-A: the standardized decoder scale, and the experiment's hygiene.

The lambda sweep is only worth running if one alpha is valid for all four
settings, which is what `score_scale: standardized` buys: under `raw` the best
alpha moves proportionally with a checkpoint's logit spread, so four
differently-confident models would each be penalised differently and the sweep
would measure that instead of lambda.

These also guard the split discipline: this stage may look at validation only.
`development_test` informed the Stage 7.3 method design and the final test is
sealed.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import yaml

from task_planning.transformer_allocator import (
    SCORE_SCALES,
    DecodeConfig,
    decode_load_aware,
    standardize_scores,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAMBDA_TAGS = ("000", "025", "050", "100")


def _logits(n_uav, n_task, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    lg = rng.normal(scale=scale, size=(64, 16))
    lg[:, n_uav:] = -np.inf
    return lg


# --------------------------------------------------------------------------- #
# 1-4. the standardized scale
# --------------------------------------------------------------------------- #
def test_production_standardize_matches_the_diagnostic() -> None:
    """(1) The shipped scale must be the one Stage 7.3-C measured.

    Two implementations that drift apart would mean the alpha recommendation was
    validated against something other than what runs.
    """
    from evaluation.stage73c_signal_audit import feasible_mask, normalise_logits

    n_uav, n_task = 6, 20
    lg = _logits(n_uav, n_task, seed=4)
    uav = np.zeros((16, 9), np.float32); uav[:n_uav, 5] = 5.0
    task = np.zeros((64, 8), np.float32); task[:n_task, 3] = 1.0
    feas = feasible_mask(uav, task, n_uav, n_task)

    mine = standardize_scores(lg, n_task, n_uav)
    theirs = normalise_logits(lg, feas, n_task, n_uav, "standardized")
    finite = np.isfinite(mine[:n_task, :n_uav])
    assert finite.any()
    assert np.allclose(mine[:n_task, :n_uav][finite],
                       theirs[:n_task, :n_uav][finite], atol=1e-9)


def test_a_single_feasible_uav_does_not_produce_nan() -> None:
    """(2) std is undefined for one sample; z must be 0, not NaN."""
    n_uav, n_task = 4, 5
    lg = np.full((64, 16), -np.inf)
    lg[:n_task, 2] = 3.7                     # exactly one feasible UAV per task
    out = standardize_scores(lg, n_task, n_uav)
    block = out[:n_task, :n_uav]
    assert not np.isnan(block[np.isfinite(block)]).any()
    assert np.allclose(block[:, 2], 0.0)
    # and it is still the only one that can be chosen
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    a = decode_load_aware(lg, um, tm, n_uav, n_task,
                          DecodeConfig(score_scale="standardized",
                                       load_penalty_alpha=0.1))
    assert a[2, :n_task].sum() == n_task


def test_zero_variance_logits_do_not_produce_nan() -> None:
    """(3) All-equal logits: z = 0 everywhere, load penalty decides."""
    n_uav, n_task = 5, 15
    lg = np.zeros((64, 16)); lg[:, n_uav:] = -np.inf
    out = standardize_scores(lg, n_task, n_uav)
    block = out[:n_task, :n_uav]
    assert np.isfinite(block).all() and not np.isnan(block).any()
    assert np.allclose(block, 0.0)
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    a = decode_load_aware(lg, um, tm, n_uav, n_task,
                          DecodeConfig(score_scale="standardized",
                                       load_penalty_alpha=0.1))
    counts = a[:n_uav, :n_task].sum(axis=1)
    assert (counts > 0).all(), "with no preference the load penalty must spread"
    assert counts.max() - counts.min() <= 1


def test_scaling_the_logits_does_not_change_a_standardized_assignment() -> None:
    """(4) The whole point: alpha keeps its meaning across checkpoints."""
    n_uav, n_task = 6, 22
    base = _logits(n_uav, n_task, seed=11, scale=1.0)
    cfg = DecodeConfig(score_scale="standardized", load_penalty_alpha=0.1)
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    ref = decode_load_aware(base, um, tm, n_uav, n_task, cfg)
    for mult in (0.25, 0.5, 2.0, 4.0, 16.0):
        scaled = np.where(np.isfinite(base), base * mult, -np.inf)
        got = decode_load_aware(scaled, um, tm, n_uav, n_task, cfg)
        assert np.array_equal(got, ref), f"assignment moved at scale x{mult}"


def test_raw_scale_is_still_available_for_ablation() -> None:
    assert "raw" in SCORE_SCALES and "standardized" in SCORE_SCALES
    assert DecodeConfig(score_scale="raw").score_scale == "raw"
    with pytest.raises(ValueError, match="score_scale"):
        DecodeConfig(score_scale="minmax")


def test_standardized_still_respects_feasibility_and_assigns_once() -> None:
    n_uav, n_task = 5, 16
    lg = _logits(n_uav, n_task, seed=2)
    lg[:n_task, 1] = -np.inf                 # UAV 1 infeasible for everything
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    for alpha in (0.0, 0.1, 1.0, 50.0):
        a = decode_load_aware(lg, um, tm, n_uav, n_task,
                              DecodeConfig(score_scale="standardized",
                                           load_penalty_alpha=alpha))
        assert a[1, :n_task].sum() == 0
        assert (a[:n_uav, :n_task].sum(axis=0) == 1).all()
        assert a[n_uav:, :].sum() == 0 and a[:, n_task:].sum() == 0


def test_standardized_traversal_is_permutation_stable() -> None:
    rng = np.random.default_rng(21)
    cfg = DecodeConfig(score_scale="standardized", load_penalty_alpha=0.1)
    for _ in range(10):
        n_uav, n_task = int(rng.integers(3, 9)), int(rng.integers(8, 28))
        lg = _logits(n_uav, n_task, seed=int(rng.integers(0, 999)), scale=0.4)
        um = np.zeros(16, bool); um[:n_uav] = True
        tm = np.zeros(64, bool); tm[:n_task] = True
        base = decode_load_aware(lg, um, tm, n_uav, n_task, cfg)
        perm = rng.permutation(n_task)
        sh = lg.copy(); sh[:n_task] = lg[perm]
        got = decode_load_aware(sh, um, tm, n_uav, n_task, cfg)
        back = np.zeros_like(got); back[:, :n_task][:, perm] = got[:, :n_task]
        assert np.array_equal(back[:n_uav, :n_task], base[:n_uav, :n_task])


# --------------------------------------------------------------------------- #
# 5-6. alpha comes from configuration, overrides stay overrides
# --------------------------------------------------------------------------- #
def test_alpha_is_not_hard_coded(config) -> None:  # noqa: ANN001
    """(5) A literal in the model would make the config a lie."""
    import copy

    cfg = copy.deepcopy(config)
    cfg["task_planning"]["allocator"]["decoding"]["load_penalty_alpha"] = 0.37
    assert DecodeConfig.from_config(cfg).load_penalty_alpha == pytest.approx(0.37)

    src = (ROOT / "task_planning/transformer_allocator.py").read_text(encoding="utf-8")
    body = src.split("def decode_load_aware", 1)[1].split("\ndef ", 1)[0]
    assert "0.1" not in body, "an alpha literal leaked into the decoder"


def test_stage74a_overrides_do_not_touch_default_yaml(config) -> None:  # noqa: ANN001
    """(6) The experiment must not silently become the project default."""
    default_alloc = config["training"]["allocator"]
    assert default_alloc["warmup_steps"] == 80, "production warmup was changed"
    assert default_alloc["epochs"] == 60
    # score_scale is NOT asserted to be `raw` any more: Stage 7.4-B froze the
    # production decoder at `standardized` as a deliberate, separately reviewed
    # decision. What this test still guards is that the SHORT experiment schedule
    # (20 epochs, warmup 25) never leaked into the production config.

    for tag in LAMBDA_TAGS:
        path = ROOT / f"configs/stage74a_lambda{tag}.yaml"
        assert path.exists(), f"missing {path.name}"
        ov = yaml.safe_load(path.read_text(encoding="utf-8"))
        alloc = ov["training"]["allocator"]
        assert alloc["epochs"] == 20
        assert alloc["warmup_steps"] == 25
        dec = ov["task_planning"]["allocator"]["decoding"]
        assert dec["score_scale"] == "standardized"
        assert dec["load_penalty_alpha"] == 0.1
        # the sweep must not score a held-out split as a side effect
        assert alloc["final_test_pass"] is False
        # only lambda differs between the four
        assert set(alloc) == {"epochs", "warmup_steps", "lambda_order",
                              "final_test_pass"}


def test_the_four_configs_differ_only_in_lambda() -> None:
    seen = {}
    for tag in LAMBDA_TAGS:
        ov = yaml.safe_load((ROOT / f"configs/stage74a_lambda{tag}.yaml")
                            .read_text(encoding="utf-8"))
        lam = ov["training"]["allocator"].pop("lambda_order")
        seen[tag] = (lam, json.dumps(ov, sort_keys=True))
    bodies = {v[1] for v in seen.values()}
    assert len(bodies) == 1, "the configs differ by more than lambda_order"
    assert sorted(v[0] for v in seen.values()) == [0.0, 0.25, 0.5, 1.0]


# --------------------------------------------------------------------------- #
# 7-8. split discipline
# --------------------------------------------------------------------------- #
def test_stage74a_configs_do_not_point_at_a_held_out_split() -> None:
    """(7) + (8) Nothing in this experiment may READ a held-out split.

    `final_test_pass: false` is the switch that enforces it, so the check is that
    the switch is set -- not that the string is absent, which would be satisfied
    by simply not having the guard at all.
    """
    for tag in LAMBDA_TAGS:
        path = ROOT / f"configs/stage74a_lambda{tag}.yaml"
        ov = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert ov["training"]["allocator"]["final_test_pass"] is False
        # and nothing repoints the dataset at a held-out directory
        assert "data_generation" not in ov
        assert "output" not in path.read_text(encoding="utf-8")


def test_stage74a_logs_never_scored_a_held_out_split() -> None:
    """The runs must have selected on validation alone."""
    logs = sorted((ROOT / "experiments/logs").glob("stage74a_*_training_log.json"))
    if not logs:
        pytest.skip("Stage 7.4-A runs have not been executed in this checkout")
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        assert blob.get("order_aware_metric") is True
        # the sealed final test must never appear in a training log
        assert "final_test_manifest" not in json.dumps(blob)
        assert "data/final_test" not in json.dumps(blob)


def test_final_test_is_still_sealed() -> None:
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
# 9-10. run bookkeeping
# --------------------------------------------------------------------------- #
def test_checkpoint_paths_are_unique_per_lambda_and_seed() -> None:
    """(9) A shared path would have runs silently overwriting each other."""
    logs = sorted((ROOT / "experiments/logs").glob("stage74a_*_training_log.json"))
    if not logs:
        pytest.skip("Stage 7.4-A runs have not been executed in this checkout")
    paths, keys = set(), set()
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        ckpt = blob.get("checkpoint")
        if ckpt is None:
            continue
        assert ckpt not in paths, f"two runs share checkpoint {ckpt}"
        paths.add(ckpt)
        key = (blob["lambda_order"], blob["training_seed"])
        assert key not in keys, f"duplicate (lambda, seed) {key}"
        keys.add(key)
        assert f"seed{blob['training_seed']}" in ckpt


def test_training_logs_carry_full_provenance() -> None:
    """(10) A number nobody can reproduce is not a measurement."""
    logs = sorted((ROOT / "experiments/logs").glob("stage74a_*_training_log.json"))
    if not logs:
        pytest.skip("Stage 7.4-A runs have not been executed in this checkout")
    required = ("lambda_order", "training_seed", "warmup_steps", "decoder_mode",
                "score_scale", "load_penalty_alpha", "load_proxy",
                "task_order_policy", "order_aware_metric", "objective_weights",
                "git_commit", "metric_path", "device", "seed")
    for path in logs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        for key in required:
            assert key in blob, f"{path.name} is missing provenance key {key}"
        assert blob["score_scale"] == "standardized"
        assert blob["load_penalty_alpha"] == pytest.approx(0.1)
        assert blob["warmup_steps"] == 25
        for row in blob["history"]:
            for k in ("val_matched_accuracy", "val_used_uav_count",
                      "val_idle_uav_ratio", "val_queue_length_std", "grad_norm"):
                assert k in row, f"{path.name} epoch row is missing {k}"
