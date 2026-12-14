"""Stage 7 acceptance: the allocator model, its loss, and the training entry point.

torch is an optional dependency of this project — the standard regression
environment (`mt-bp-lha-py311`) does not have it, and the suite must stay green
there. Everything that needs torch is therefore behind `importorskip`; the
config-parsing and CLI-wiring tests run everywhere.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from task_planning.transformer_allocator import AllocatorConfig


# --------------------------------------------------------------------------- #
# config, no torch required
# --------------------------------------------------------------------------- #
def test_allocator_config_reads_the_real_yaml(config) -> None:  # noqa: ANN001
    cfg = AllocatorConfig.from_config(config)
    assert (cfg.d_model, cfg.n_heads) == (256, 8)
    assert (cfg.max_uavs, cfg.max_tasks) == (16, 64)
    # these three must match the dataset or every label is mis-read
    assert (cfg.uav_feature_dim, cfg.task_feature_dim, cfg.env_feature_dim) == (9, 8, 12)


def test_allocator_config_rejects_incoherent_shapes() -> None:
    with pytest.raises(ValueError, match="divisible"):
        AllocatorConfig(d_model=100, n_heads=8)
    with pytest.raises(ValueError, match="pointer_temperature"):
        AllocatorConfig(pointer_temperature=0.0)


def test_train_config_reads_the_real_yaml(config) -> None:  # noqa: ANN001
    from task_planning.train_allocator import TrainConfig

    cfg = TrainConfig.from_config(config)
    assert cfg.loss == "pointer_cross_entropy"
    assert cfg.optimizer == "adamw"
    assert cfg.save_best_metric == "val_total_cost"
    assert cfg.rl_finetune_enabled is False


def test_warmup_is_shorter_than_the_run(config) -> None:  # noqa: ANN001
    """The Stage 7.0 fix, pinned so it cannot silently regress.

    A warmup longer than the whole run means the decay phase never begins, and
    nothing in the training loop would complain -- the learning-rate curve would
    just be quietly wrong.
    """
    from task_planning.train_allocator import TrainConfig

    cfg = TrainConfig.from_config(config)
    steps_per_epoch = -(-800 // cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    assert cfg.warmup_steps < total_steps, (
        f"warmup {cfg.warmup_steps} >= total steps {total_steps}: the cosine "
        "schedule would never start"
    )


def test_rl_finetune_cannot_be_switched_on(config) -> None:  # noqa: ANN001
    """RL as a planner is out of scope by project rule; the config stanza is a
    placeholder, and turning it on must fail loudly rather than train something."""
    from task_planning.train_allocator import TrainConfig

    cfg = copy.deepcopy(config)
    cfg["training"]["allocator"]["rl_finetune"]["enabled"] = True
    with pytest.raises(ValueError, match="reinforcement"):
        TrainConfig.from_config(cfg)


def test_train_allocator_is_no_longer_a_pending_stub() -> None:
    """It is implemented, so it must NOT be a `_pending` closure any more."""
    import main as cli

    _help, handler = cli.STAGE_COMMANDS["train-allocator"]
    assert handler.__name__ == "cmd_train_allocator", (
        "train-allocator still points at a pending stub"
    )


# --------------------------------------------------------------------------- #
# model + loss, torch required
# --------------------------------------------------------------------------- #
@pytest.fixture()
def small_batch():
    """A tiny hand-built batch with known masks, so the assertions are exact."""
    torch = pytest.importorskip("torch")
    b, u, t = 2, 16, 64
    n_uav, n_task = [3, 5], [4, 7]
    uav_mask = torch.zeros(b, u, dtype=torch.bool)
    task_mask = torch.zeros(b, t, dtype=torch.bool)
    assignment = torch.zeros(b, u, t)
    for i in range(b):
        uav_mask[i, : n_uav[i]] = True
        task_mask[i, : n_task[i]] = True
        for j in range(n_task[i]):
            assignment[i, j % n_uav[i], j] = 1.0
    return {
        "uav_tokens": torch.randn(b, u, 9) * torch.rand(9),
        "uav_mask": uav_mask,
        "task_tokens": torch.randn(b, t, 8),
        "task_mask": task_mask,
        "env": torch.randn(b, 12),
        "assignment": assignment,
        "n_uav": torch.tensor(n_uav),
        "n_task": torch.tensor(n_task),
    }


def _model():
    pytest.importorskip("torch")
    from task_planning.transformer_allocator import TransformerAllocator

    # deliberately tiny: this tests wiring, not capacity
    return TransformerAllocator(
        AllocatorConfig(d_model=32, n_heads=4, encoder_layers=1,
                        decoder_layers=1, ffn_dim=64, dropout=0.0)
    )


def test_logits_have_the_shape_the_labels_need(small_batch) -> None:  # noqa: ANN001
    logits, scores = _model()(small_batch)
    assert tuple(logits.shape) == (2, 64, 16), "(B, max_tasks, max_uavs)"
    assert tuple(scores.shape) == (2, 64), "one ranking score per task slot"


def test_padded_uavs_can_never_win(small_batch) -> None:  # noqa: ANN001
    torch = pytest.importorskip("torch")
    logits, _scores = _model()(small_batch)
    padded = ~small_batch["uav_mask"][:, None, :].expand_as(logits)
    assert torch.isneginf(logits[padded]).all(), (
        "a padded UAV slot must be -inf, or the argmax can select a UAV that "
        "does not exist"
    )


def test_pointer_targets_pick_the_labelled_uav(small_batch) -> None:  # noqa: ANN001
    from task_planning.train_allocator import pointer_targets

    target = pointer_targets(small_batch["assignment"], small_batch["task_mask"])
    assert tuple(target.shape) == (2, 64)
    for i, n_task in enumerate([4, 7]):
        assert (target[i, :n_task] >= 0).all(), "every real task needs a target"
        assert (target[i, n_task:] == -100).all(), "padding must be ignored"
    n_uav = [3, 5]
    for i in range(2):
        for j in range([4, 7][i]):
            assert int(target[i, j]) == j % n_uav[i]


def test_loss_is_finite_with_label_smoothing_and_masked_logits(small_batch) -> None:  # noqa: ANN001
    """Regression test for the defect this stage actually hit.

    `nn.CrossEntropyLoss(label_smoothing=0.05)` over logits that are -inf on
    padded UAVs returns `inf`, because smoothing assigns probability mass to a
    class whose log-probability is -inf. The first Stage-7.1 run reported
    `train_loss inf` for all five epochs and still produced a checkpoint, so
    nothing downstream caught it either.
    """
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import pointer_cross_entropy, pointer_targets

    logits, _scores = _model()(small_batch)
    target = pointer_targets(small_batch["assignment"], small_batch["task_mask"])

    loss = pointer_cross_entropy(logits, target, small_batch["uav_mask"],
                                 label_smoothing=0.05)
    assert torch.isfinite(loss), "label smoothing must not leak onto -inf classes"
    assert float(loss.detach()) > 0.0

    # and the naive version really does blow up -- proving the guard is needed
    naive = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
    blown = naive(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
    assert not torch.isfinite(blown), (
        "if this ever becomes finite, the custom loss may no longer be needed"
    )


def test_loss_backpropagates(small_batch) -> None:  # noqa: ANN001
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import pointer_cross_entropy, pointer_targets

    model = _model()
    logits, _scores = model(small_batch)
    target = pointer_targets(small_batch["assignment"], small_batch["task_mask"])
    pointer_cross_entropy(logits, target, small_batch["uav_mask"], 0.05).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads), "non-finite gradient"


def test_decoded_allocation_is_structurally_legal(small_batch) -> None:  # noqa: ANN001
    """Padding clean, one owner per task, order a 0..k-1 permutation."""
    pytest.importorskip("torch")
    assignment, order = _model().allocate(small_batch)

    assert assignment.shape == (2, 16, 64)
    assert set(np.unique(assignment).tolist()) <= {0, 1}
    for i, (n_uav, n_task) in enumerate(zip([3, 5], [4, 7])):
        a, o = assignment[i], order[i]
        assert a[n_uav:, :].sum() == 0, "a padded UAV was given work"
        assert a[:, n_task:].sum() == 0, "a padded task slot was assigned"
        assert (o[n_task:] == -1).all(), "a padded task slot carries an order"
        assert (a[:n_uav, :n_task].sum(axis=0) == 1).all(), "each task exactly once"
        for u in range(n_uav):
            queue = np.flatnonzero(a[u, :n_task])
            if len(queue):
                assert np.array_equal(np.sort(o[queue]), np.arange(len(queue)))


def test_capacity_masking_refuses_an_overweight_parcel() -> None:
    """`feasibility_masking` must stop a UAV being handed a parcel it cannot lift."""
    torch = pytest.importorskip("torch")
    model = _model()
    b, u, t = 1, 16, 64
    uav_mask = torch.zeros(b, u, dtype=torch.bool); uav_mask[0, :2] = True
    task_mask = torch.zeros(b, t, dtype=torch.bool); task_mask[0, :1] = True
    uav_tokens = torch.zeros(b, u, 9)
    uav_tokens[0, 0, 5] = 0.5      # UAV 0 has 0.5 kg of capacity left
    uav_tokens[0, 1, 5] = 5.0      # UAV 1 has 5.0 kg
    task_tokens = torch.zeros(b, t, 8)
    task_tokens[0, 0, 3] = 4.0     # a 4 kg parcel: only UAV 1 can take it
    batch = {
        "uav_tokens": uav_tokens, "uav_mask": uav_mask,
        "task_tokens": task_tokens, "task_mask": task_mask,
        "env": torch.zeros(b, 12),
    }
    assignment, _ = model.allocate(batch)
    assert assignment[0, 1, 0] == 1, "the only UAV that can carry it must get it"
    assert assignment[0, 0, 0] == 0


def test_normalisation_ignores_padding(small_batch) -> None:  # noqa: ANN001
    """Fitting on padded zeros would drag every mean toward zero."""
    torch = pytest.importorskip("torch")
    model = _model()
    model.fit_normalisation(
        small_batch["uav_tokens"], small_batch["uav_mask"],
        small_batch["task_tokens"], small_batch["task_mask"], small_batch["env"],
    )
    real = small_batch["uav_tokens"][small_batch["uav_mask"].bool()]
    assert torch.allclose(model.uav_mean, real.mean(dim=0), atol=1e-5)
    assert (model.uav_std > 0).all(), "a zero std would divide by zero"
