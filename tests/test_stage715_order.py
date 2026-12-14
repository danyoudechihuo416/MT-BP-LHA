"""Stage 7.1.5 acceptance: supervising the delivery order inside each UAV queue.

`assignment` says who flies a task; `task_order` says when. Only the first was
supervised before this stage, which meant the model could not express the half of
the objective that depends on sequencing (two plans with identical assignments but
reversed queues have different makespans).

As in `test_stage7_allocator.py`, anything needing torch is behind
`importorskip` so the torch-free regression environment stays green.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from task_planning.transformer_allocator import AllocatorConfig


# --------------------------------------------------------------------------- #
# 1. the label itself
# --------------------------------------------------------------------------- #
def test_task_order_is_read_correctly_from_the_dataset() -> None:
    """`task_order` is a per-queue 0..k-1 permutation, -1 where unassigned."""
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    checked = 0
    for i in range(10):
        s = ds[i]
        assignment = np.asarray(s["assignment"])
        order = np.asarray(s["task_order"])
        n_uav, n_task = int(s["n_uav"]), int(s["n_task"])

        assert assignment.shape == (16, 64)
        assert order.shape == (64,)
        # padding never carries an order
        assert (order[n_task:] == -1).all()
        # every assigned task has a rank; every rank belongs to an assigned task
        owned = assignment[:n_uav, :n_task].sum(axis=0) > 0
        assert (order[:n_task][owned] >= 0).all()
        assert (order[:n_task][~owned] == -1).all()
        # within each queue the ranks are exactly 0..k-1
        for u in range(n_uav):
            queue = np.flatnonzero(assignment[u, :n_task])
            if len(queue):
                assert np.array_equal(np.sort(order[queue]), np.arange(len(queue)))
        checked += 1
    assert checked == 10


def test_config_exposes_the_order_knobs(config) -> None:  # noqa: ANN001
    """lambda_order must be configuration, not a literal inside the loop."""
    from task_planning.train_allocator import TrainConfig

    cfg = TrainConfig.from_config(config)
    assert cfg.order_loss == "plackett_luce"
    assert cfg.lambda_order >= 0.0
    assert "lambda_order" in config["training"]["allocator"]
    assert "order_loss" in config["training"]["allocator"]


def test_order_config_is_validated(config) -> None:  # noqa: ANN001
    from task_planning.train_allocator import TrainConfig

    bad = copy.deepcopy(config)
    bad["training"]["allocator"]["order_loss"] = "bogus"
    with pytest.raises(ValueError, match="order_loss"):
        TrainConfig.from_config(bad)

    bad = copy.deepcopy(config)
    bad["training"]["allocator"]["lambda_order"] = -1.0
    with pytest.raises(ValueError, match="lambda_order"):
        TrainConfig.from_config(bad)


# --------------------------------------------------------------------------- #
# torch-side fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def queued_batch():
    """Two samples with hand-built queues, so expected ranks are known exactly.

    sample 0: UAV0 <- tasks [0,1,2] in that order; UAV1 <- [3]
    sample 1: UAV0 <- tasks [1,0]  (deliberately reversed); UAV1 <- [2,3]
    """
    torch = pytest.importorskip("torch")
    b, u, t = 2, 16, 64
    assignment = torch.zeros(b, u, t)
    order = torch.full((b, t), -1, dtype=torch.long)
    uav_mask = torch.zeros(b, u, dtype=torch.bool)
    task_mask = torch.zeros(b, t, dtype=torch.bool)

    uav_mask[0, :2] = True; task_mask[0, :4] = True
    for rank, j in enumerate([0, 1, 2]):
        assignment[0, 0, j] = 1.0; order[0, j] = rank
    assignment[0, 1, 3] = 1.0; order[0, 3] = 0

    uav_mask[1, :2] = True; task_mask[1, :4] = True
    for rank, j in enumerate([1, 0]):
        assignment[1, 0, j] = 1.0; order[1, j] = rank
    for rank, j in enumerate([2, 3]):
        assignment[1, 1, j] = 1.0; order[1, j] = rank

    return {
        "uav_tokens": torch.randn(b, u, 9),
        "uav_mask": uav_mask,
        "task_tokens": torch.randn(b, t, 8),
        "task_mask": task_mask,
        "env": torch.randn(b, 12),
        "assignment": assignment,
        "task_order": order,
    }


def _model(**kw):
    pytest.importorskip("torch")
    from task_planning.transformer_allocator import TransformerAllocator

    return TransformerAllocator(
        AllocatorConfig(d_model=32, n_heads=4, encoder_layers=1,
                        decoder_layers=1, ffn_dim=64, dropout=0.0, **kw)
    )


# --------------------------------------------------------------------------- #
# 2. padding must not enter the loss
# --------------------------------------------------------------------------- #
def test_padding_cannot_influence_the_order_loss(queued_batch) -> None:  # noqa: ANN001
    """Scores on padded / unassigned slots must be irrelevant.

    The strongest form of the check: shove the padded scores to wild values and
    require the loss not to move at all. If padding leaked in, it would.
    """
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import plackett_luce_order_loss

    scores = torch.randn(2, 64)
    base = plackett_luce_order_loss(scores, queued_batch["assignment"],
                                    queued_batch["task_order"],
                                    queued_batch["uav_mask"])

    poisoned = scores.clone()
    poisoned[:, 4:] = 1.0e6          # every padded task slot
    poisoned[0, 4:] = -1.0e6
    after = plackett_luce_order_loss(poisoned, queued_batch["assignment"],
                                     queued_batch["task_order"],
                                     queued_batch["uav_mask"])
    assert torch.allclose(base, after), "padding leaked into the order loss"


def test_unassigned_real_tasks_are_excluded(queued_batch) -> None:  # noqa: ANN001
    """A real task the expert left unassigned has order -1 and must be skipped."""
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import plackett_luce_order_loss

    batch = {k: (v.clone() if hasattr(v, "clone") else v)
             for k, v in queued_batch.items()}
    batch["task_mask"][0, 4] = True          # a fifth real task...
    assert int(batch["task_order"][0, 4]) == -1   # ...that nobody was given

    scores = torch.randn(2, 64)
    before = plackett_luce_order_loss(scores, batch["assignment"],
                                      batch["task_order"], batch["uav_mask"])
    scores[0, 4] = 1.0e6
    after = plackett_luce_order_loss(scores, batch["assignment"],
                                     batch["task_order"], batch["uav_mask"])
    assert torch.allclose(before, after)


def test_queues_are_scored_independently(queued_batch) -> None:  # noqa: ANN001
    """No term may couple two UAVs, or the objective's assumption breaks."""
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import plackett_luce_order_loss

    scores = torch.zeros(2, 64)
    args = (queued_batch["assignment"], queued_batch["task_order"],
            queued_batch["uav_mask"])

    # shifting one queue's scores by a constant changes nothing (softmax is
    # shift-invariant); if queues were pooled, the shift WOULD change the loss
    shifted = scores.clone()
    shifted[1, 2:4] += 50.0                      # sample 1, UAV1's queue only
    assert torch.allclose(plackett_luce_order_loss(scores, *args),
                          plackett_luce_order_loss(shifted, *args))


# --------------------------------------------------------------------------- #
# 3. the loss is finite, and it means something
# --------------------------------------------------------------------------- #
def test_order_loss_is_finite_and_differentiable(queued_batch) -> None:  # noqa: ANN001
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import plackett_luce_order_loss

    model = _model()
    _logits, scores = model(queued_batch)
    loss = plackett_luce_order_loss(scores, queued_batch["assignment"],
                                    queued_batch["task_order"],
                                    queued_batch["uav_mask"])
    assert torch.isfinite(loss), "order loss must be finite"
    assert float(loss.detach()) > 0.0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_perfect_scores_beat_reversed_scores(queued_batch) -> None:  # noqa: ANN001
    """The loss must actually prefer the expert's permutation."""
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import plackett_luce_order_loss

    args = (queued_batch["assignment"], queued_batch["task_order"],
            queued_batch["uav_mask"])
    order = queued_batch["task_order"].to(torch.float32)
    good = torch.where(order >= 0, -order, torch.zeros_like(order)) * 10.0
    bad = -good
    assert float(plackett_luce_order_loss(good, *args)) < \
           float(plackett_luce_order_loss(bad, *args))


def test_single_task_queues_contribute_nothing() -> None:
    """A one-task queue has exactly one ordering, so it carries no signal."""
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import plackett_luce_order_loss

    b, u, t = 1, 16, 64
    assignment = torch.zeros(b, u, t); assignment[0, 0, 0] = 1.0
    order = torch.full((b, t), -1, dtype=torch.long); order[0, 0] = 0
    uav_mask = torch.zeros(b, u, dtype=torch.bool); uav_mask[0, 0] = True
    loss = plackett_luce_order_loss(torch.randn(b, t), assignment, order, uav_mask)
    assert float(loss) == pytest.approx(0.0)


def test_pair_accuracy_is_1_for_the_expert_order(queued_batch) -> None:  # noqa: ANN001
    torch = pytest.importorskip("torch")
    from task_planning.train_allocator import order_pair_accuracy

    order = queued_batch["task_order"].to(torch.float32)
    good = torch.where(order >= 0, -order, torch.zeros_like(order))
    agree, pairs = order_pair_accuracy(good, queued_batch["assignment"],
                                       queued_batch["task_order"],
                                       queued_batch["uav_mask"])
    assert pairs > 0 and agree == pairs
    agree_bad, _ = order_pair_accuracy(-good, queued_batch["assignment"],
                                       queued_batch["task_order"],
                                       queued_batch["uav_mask"])
    assert agree_bad == 0


# --------------------------------------------------------------------------- #
# 4. the assignment head is unaffected
# --------------------------------------------------------------------------- #
def test_assignment_output_is_unchanged_by_the_order_head(queued_batch) -> None:  # noqa: ANN001
    """The order head must not perturb the pointer logits.

    Both heads read the same trunk, so this pins the one-way dependency: order is
    read OFF the representation, it does not feed back into the pointer within a
    forward pass.
    """
    torch = pytest.importorskip("torch")
    model = _model()
    model.eval()
    with torch.no_grad():
        logits_a, _ = model(queued_batch)
        # perturbing only the order head cannot move the pointer logits
        for p in model.order_head.parameters():
            p.add_(torch.randn_like(p) * 10.0)
        logits_b, scores_b = model(queued_batch)
    assert torch.equal(logits_a, logits_b), "the order head moved the pointer logits"
    assert torch.isfinite(scores_b).all()


def test_decoded_allocation_still_legal_with_learned_order(queued_batch) -> None:  # noqa: ANN001
    """Ordering by score must keep every structural guarantee from Stage 7.1."""
    pytest.importorskip("torch")
    assignment, order = _model().allocate(queued_batch)

    assert assignment.shape == (2, 16, 64)
    for b, (n_uav, n_task) in enumerate([(2, 4), (2, 4)]):
        a, o = assignment[b], order[b]
        assert a[n_uav:, :].sum() == 0 and a[:, n_task:].sum() == 0
        assert (o[n_task:] == -1).all()
        assert (a[:n_uav, :n_task].sum(axis=0) == 1).all()
        for u in range(n_uav):
            queue = np.flatnonzero(a[u, :n_task])
            if len(queue):
                assert np.array_equal(np.sort(o[queue]), np.arange(len(queue))), (
                    "task_order must remain a 0..k-1 permutation per queue"
                )


def test_decode_follows_the_scores(queued_batch) -> None:  # noqa: ANN001
    """The emitted queue order is the score order, not the task index order."""
    torch = pytest.importorskip("torch")
    from task_planning.transformer_allocator import decode_assignment

    b, u, t = 1, 16, 64
    logits = torch.full((b, t, u), -10.0)
    logits[0, :3, 0] = 10.0                      # tasks 0,1,2 -> UAV 0
    uav_mask = torch.zeros(b, u, dtype=torch.bool); uav_mask[0, :1] = True
    task_mask = torch.zeros(b, t, dtype=torch.bool); task_mask[0, :3] = True

    scores = torch.zeros(b, t)
    scores[0, 0], scores[0, 1], scores[0, 2] = 1.0, 3.0, 2.0   # want 1, 2, 0
    _a, order = decode_assignment(logits, uav_mask, task_mask, scores)
    assert [int(order[0, j]) for j in range(3)] == [2, 0, 1]


# --------------------------------------------------------------------------- #
# 5. old checkpoints still load
# --------------------------------------------------------------------------- #
def test_a_stage71_checkpoint_without_the_order_head_still_loads() -> None:
    """`strict=False`, but only for the order head -- nothing else may be missing."""
    torch = pytest.importorskip("torch")
    from task_planning.transformer_allocator import load_allocator_state

    model = _model()
    legacy = {k: v for k, v in model.state_dict().items()
              if not k.startswith("order_head.")}
    fresh = _model()
    report = load_allocator_state(fresh, legacy)
    assert all(k.startswith("order_head.") for k in report["missing"])
    assert report["unexpected"] == []
    assert report["missing"], "the fixture should actually be missing the head"


def test_a_genuinely_broken_checkpoint_is_rejected() -> None:
    """strict=False must not become a licence to load half an encoder."""
    torch = pytest.importorskip("torch")
    from task_planning.transformer_allocator import load_allocator_state

    model = _model()
    broken = {k: v for k, v in model.state_dict().items()
              if not k.startswith(("order_head.", "encoder."))}
    with pytest.raises(RuntimeError, match="does not match"):
        load_allocator_state(_model(), broken)
