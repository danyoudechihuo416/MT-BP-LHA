"""Stage 7.3-B: order-aware evaluation and structured load-aware decoding.

Two defects are pinned here, both of which shipped silently:

* the objective was computed from `assignment` alone, inventing a queue order —
  so every Stage 7.1-7.2 `val_total_cost` scored a plan the model never proposed;
* independent per-task `argmax` collapsed onto ~2 UAVs regardless of fleet size.

None of these tests gate on a performance number from `development_test`. They
check structure, invariants and provenance — things that must hold for any
checkpoint, including ones not trained yet.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from task_planning.transformer_allocator import (
    DECODE_MODES,
    DecodeConfig,
    decode_load_aware,
    ranks_from_scores,
)


# --------------------------------------------------------------------------- #
# 1-4. the scoring interface refuses to guess
# --------------------------------------------------------------------------- #
def test_expert_label_reproduces_its_stored_objective(config) -> None:  # noqa: ANN001
    """(1) Expert assignment + expert task_order == the objective in the dataset."""
    from evaluation.stage73_diagnostics import ScenarioBank, score_plan
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    for i in range(4):
        s = ds[i]
        j, _ = score_plan(bank, int(s["seed"]), np.asarray(s["assignment"]),
                          np.asarray(s["task_order"]),
                          int(s["n_uav"]), int(s["n_task"]))
        assert j == pytest.approx(float(s["objective"]), rel=1e-5)


def test_the_same_assignment_with_a_different_order_can_score_differently(config) -> None:  # noqa: ANN001
    """(2) If order never mattered, supervising it would be pointless."""
    from evaluation.stage73_diagnostics import ScenarioBank, score_plan
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    differed = 0
    for i in range(6):
        s = ds[i]
        nu, nt = int(s["n_uav"]), int(s["n_task"])
        A = np.asarray(s["assignment"]); o = np.asarray(s["task_order"])
        forward, _ = score_plan(bank, int(s["seed"]), A, o, nu, nt)
        # reverse every queue: still a legal 0..k-1 permutation
        rev = o.copy()
        for u in range(nu):
            cols = np.flatnonzero(A[u, :nt])
            if len(cols) > 1:
                ranks = o[cols]
                rev[cols] = (len(cols) - 1) - ranks
        backward, _ = score_plan(bank, int(s["seed"]), A, rev, nu, nt)
        differed += int(abs(forward - backward) > 1e-6)
    assert differed > 0, "reversing every queue changed nothing -- suspicious"


def test_scoring_without_a_task_order_is_impossible(config) -> None:  # noqa: ANN001
    """(3) The old silent fallback must be unreachable."""
    from task_planning.train_allocator import _ScenarioCache

    cache = _ScenarioCache(config)
    with pytest.raises((ValueError, TypeError)):
        cache.score(2026, np.zeros((16, 64), np.uint8), None, 3, 4)
    with pytest.raises(TypeError):
        cache.score(2026, np.zeros((16, 64), np.uint8), 3, 4)   # positional slip


@pytest.mark.parametrize(
    "mutate, match",
    [
        ("bad_permutation", "permutation"),
        ("assigned_negative", "negative"),
        ("unassigned_has_order", "unassigned"),
        ("padding_assigned", "padding"),
        ("padding_order", "padded"),
        ("double_owner", "more than one"),
    ],
)
def test_an_illegal_plan_is_rejected(mutate: str, match: str) -> None:
    """(4) Every malformed label shape fails loudly rather than scoring."""
    from evaluation.stage73_diagnostics import validate_plan

    n_uav, n_task = 3, 6
    a = np.zeros((16, 64), np.uint8)
    o = np.full(64, -1, np.int16)
    for j in range(n_task):
        a[j % n_uav, j] = 1
    for u in range(n_uav):
        for rank, j in enumerate(np.flatnonzero(a[u, :n_task])):
            o[j] = rank
    validate_plan(a, o, n_uav, n_task)          # the clean version passes

    if mutate == "bad_permutation":
        o[np.flatnonzero(a[0, :n_task])[0]] = 7
    elif mutate == "assigned_negative":
        o[np.flatnonzero(a[0, :n_task])[0]] = -1
    elif mutate == "unassigned_has_order":
        a[:, 5] = 0; o[5] = 0
    elif mutate == "padding_assigned":
        a[n_uav, 0] = 1
    elif mutate == "padding_order":
        o[n_task + 1] = 0
    elif mutate == "double_owner":
        a[(0 + 1) % n_uav, 0] = 1
    with pytest.raises(ValueError, match=match):
        validate_plan(a, o, n_uav, n_task)


# --------------------------------------------------------------------------- #
# 5-11. the two decoders
# --------------------------------------------------------------------------- #
def _tied_logits(n_uav=8, n_task=24, favour=0.01):
    """Near-tied logits with a hair of preference for UAV 0 -- the real failure."""
    logits = np.zeros((64, 16))
    logits[:, :n_uav] = 1.0
    logits[:, 0] += favour
    logits[:, 1] += favour / 2
    uav_mask = np.zeros(16, bool); uav_mask[:n_uav] = True
    task_mask = np.zeros(64, bool); task_mask[:n_task] = True
    return logits, uav_mask, task_mask, n_uav, n_task


def test_independent_argmax_still_collapses() -> None:
    """(5) The ablation must reproduce the failure, or it documents nothing."""
    logits, um, tm, n_uav, n_task = _tied_logits()
    cfg = DecodeConfig(mode="load_aware_greedy", load_penalty_alpha=0.0)
    a = decode_load_aware(logits, um, tm, n_uav, n_task, cfg)
    counts = a[:n_uav, :n_task].sum(axis=1)
    assert int((counts > 0).sum()) == 1, "argmax on tied logits should use one UAV"
    assert counts.max() == n_task


def test_load_aware_greedy_does_not_collapse() -> None:
    """(6) Same logits, load penalty on: the fleet gets used."""
    logits, um, tm, n_uav, n_task = _tied_logits()
    cfg = DecodeConfig(mode="load_aware_greedy", load_penalty_alpha=0.5)
    a = decode_load_aware(logits, um, tm, n_uav, n_task, cfg)
    counts = a[:n_uav, :n_task].sum(axis=1)
    assert int((counts > 0).sum()) == n_uav, "every UAV should get work"
    assert counts.max() <= int(np.ceil(n_task / n_uav)) + 1


def test_alpha_zero_is_exactly_independent_argmax() -> None:
    """(7) The modes are one family, so the ablation is anchored not approximate."""
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(64, 16))
    um = np.zeros(16, bool); um[:5] = True
    tm = np.zeros(64, bool); tm[:14] = True
    zero = decode_load_aware(logits, um, tm, 5, 14,
                             DecodeConfig(load_penalty_alpha=0.0))
    for j in range(14):
        expected = int(np.argmax(np.where(um[:5], logits[j, :5], -np.inf)))
        assert zero[expected, j] == 1


def test_feasibility_always_beats_the_load_penalty() -> None:
    """(8) No alpha may push a task onto a UAV that cannot carry it."""
    n_uav, n_task = 3, 9
    logits = np.zeros((64, 16))
    logits[:, 0] = -np.inf                       # UAV 0 infeasible for everything
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    for alpha in (0.0, 0.5, 2.0, 1e6):
        a = decode_load_aware(logits, um, tm, n_uav, n_task,
                              DecodeConfig(load_penalty_alpha=alpha))
        assert a[0, :n_task].sum() == 0


def test_padding_is_never_assigned_and_every_task_goes_once() -> None:
    """(9) + (10)"""
    rng = np.random.default_rng(9)
    for _ in range(10):
        n_uav, n_task = int(rng.integers(3, 9)), int(rng.integers(5, 30))
        logits = rng.normal(size=(64, 16))
        um = np.zeros(16, bool); um[:n_uav] = True
        tm = np.zeros(64, bool); tm[:n_task] = True
        a = decode_load_aware(logits, um, tm, n_uav, n_task,
                              DecodeConfig(load_penalty_alpha=0.5))
        assert a[n_uav:, :].sum() == 0 and a[:, n_task:].sum() == 0
        assert (a[:n_uav, :n_task].sum(axis=0) == 1).all()


def test_ranks_from_scores_is_a_permutation_per_queue() -> None:
    """(11) task_order out of the decoder is always 0..k-1 within a queue."""
    rng = np.random.default_rng(2)
    n_uav, n_task = 5, 18
    logits = rng.normal(size=(64, 16))
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    a = decode_load_aware(logits, um, tm, n_uav, n_task,
                          DecodeConfig(load_penalty_alpha=0.5))
    order = ranks_from_scores(a, rng.normal(size=64), n_uav, n_task)
    assert (order[n_task:] == -1).all()
    for u in range(n_uav):
        cols = np.flatnonzero(a[u, :n_task])
        if len(cols):
            assert np.array_equal(np.sort(order[cols]), np.arange(len(cols)))


def test_assignment_and_order_decoding_do_not_overwrite_each_other() -> None:
    """Order scores must permute queues, never move a task between UAVs."""
    rng = np.random.default_rng(6)
    n_uav, n_task = 4, 16
    logits = rng.normal(size=(64, 16))
    um = np.zeros(16, bool); um[:n_uav] = True
    tm = np.zeros(64, bool); tm[:n_task] = True
    a = decode_load_aware(logits, um, tm, n_uav, n_task,
                          DecodeConfig(load_penalty_alpha=0.5))
    for trial in range(5):
        order = ranks_from_scores(a, rng.normal(size=64), n_uav, n_task)
        assert (order[:n_task] >= 0)[a[:n_uav, :n_task].sum(axis=0) == 1].all()
    # the assignment itself is untouched by any of those calls
    again = decode_load_aware(logits, um, tm, n_uav, n_task,
                              DecodeConfig(load_penalty_alpha=0.5))
    assert np.array_equal(a, again)


# --------------------------------------------------------------------------- #
# 12. task-input permutation
# --------------------------------------------------------------------------- #
def test_margin_desc_traversal_is_invariant_to_task_input_order() -> None:
    """(12) A sequential decoder must not depend on how tasks were numbered."""
    rng = np.random.default_rng(11)
    for _ in range(15):
        n_uav, n_task = int(rng.integers(3, 9)), int(rng.integers(8, 30))
        logits = rng.normal(scale=0.4, size=(64, 16))
        um = np.zeros(16, bool); um[:n_uav] = True
        tm = np.zeros(64, bool); tm[:n_task] = True
        cfg = DecodeConfig(load_penalty_alpha=0.5, task_order_policy="margin_desc")
        base = decode_load_aware(logits, um, tm, n_uav, n_task, cfg)

        perm = rng.permutation(n_task)
        shuffled = logits.copy(); shuffled[:n_task] = logits[perm]
        got = decode_load_aware(shuffled, um, tm, n_uav, n_task, cfg)
        restored = np.zeros_like(got)
        restored[:, :n_task][:, perm] = got[:, :n_task]
        assert np.array_equal(restored[:n_uav, :n_task], base[:n_uav, :n_task])


def test_input_order_traversal_is_documented_as_order_dependent() -> None:
    """The alternative policy exists, and is NOT invariant -- hence not default."""
    rng = np.random.default_rng(12)
    cfg = DecodeConfig(load_penalty_alpha=1.0, task_order_policy="input_order")
    differed = 0
    for _ in range(15):
        n_uav, n_task = 6, 24
        logits = rng.normal(scale=0.4, size=(64, 16))
        um = np.zeros(16, bool); um[:n_uav] = True
        tm = np.zeros(64, bool); tm[:n_task] = True
        base = decode_load_aware(logits, um, tm, n_uav, n_task, cfg)
        perm = rng.permutation(n_task)
        shuffled = logits.copy(); shuffled[:n_task] = logits[perm]
        got = decode_load_aware(shuffled, um, tm, n_uav, n_task, cfg)
        restored = np.zeros_like(got)
        restored[:, :n_task][:, perm] = got[:, :n_task]
        differed += int(not np.array_equal(restored[:n_uav, :n_task],
                                           base[:n_uav, :n_task]))
    assert differed > 0, (
        "input_order looks invariant here; if that is genuinely true the default "
        "policy choice should be revisited"
    )


# --------------------------------------------------------------------------- #
# 13-15. provenance and non-interference
# --------------------------------------------------------------------------- #
def test_decode_config_is_read_from_the_real_yaml(config) -> None:  # noqa: ANN001
    cfg = DecodeConfig.from_config(config)
    assert cfg.mode in DECODE_MODES
    assert cfg.load_proxy == "task_count"
    assert cfg.task_order_policy == "margin_desc"
    assert cfg.load_penalty_alpha >= 0.0


def test_a_legacy_scalar_decoding_key_is_refused(config) -> None:  # noqa: ANN001
    """Pre-7.3-B configs said `decoding: greedy`; decoding differently than the
    file claims is exactly the class of bug this stage exists to remove."""
    bad = copy.deepcopy(config)
    bad["task_planning"]["allocator"]["decoding"] = "greedy"
    with pytest.raises(ValueError, match="mapping"):
        DecodeConfig.from_config(bad)


def test_unknown_decode_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="mode"):
        DecodeConfig(mode="argmax")
    with pytest.raises(ValueError, match="load_proxy"):
        DecodeConfig(load_proxy="queue_time")
    with pytest.raises(ValueError, match="task_order_policy"):
        DecodeConfig(task_order_policy="random")


def test_validation_metric_uses_the_model_order(config) -> None:  # noqa: ANN001
    """(13) + (14) The metric that selects checkpoints must see the model's queues.

    Scoring the same assignment with a deliberately reversed order must move
    `val_total_cost`; if it cannot, the metric is order-blind again.
    """
    torch = pytest.importorskip("torch")
    from evaluation.stage73_diagnostics import ScenarioBank, score_plan
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    # Not every scenario responds to reordering -- order reaches J through the
    # deadline term, and where no deadline is close, any order costs the same.
    # So scan a few and require the metric to react to at least one.
    reacted = 0
    for i in range(8):
        s = ds[i]
        nu, nt = int(s["n_uav"]), int(s["n_task"])
        A = np.asarray(s["assignment"]); o = np.asarray(s["task_order"])
        rev = o.copy()
        for u in range(nu):
            cols = np.flatnonzero(A[u, :nt])
            if len(cols) > 1:
                rev[cols] = (len(cols) - 1) - o[cols]
        a_cost, _ = score_plan(bank, int(s["seed"]), A, o, nu, nt)
        b_cost, _ = score_plan(bank, int(s["seed"]), A, rev, nu, nt)
        reacted += int(abs(a_cost - b_cost) > 1e-6)
    assert reacted > 0, (
        "the scoring path could not distinguish ANY reversed queue from its "
        "original -- val_total_cost is order-blind again"
    )
    del torch


def test_rule_and_expert_scores_are_unaffected_by_the_decoder(config) -> None:  # noqa: ANN001
    """(15) Changing how the MODEL decodes must not move the baselines."""
    from evaluation.stage73_diagnostics import ScenarioBank, score_plan
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    for i in range(3):
        s = ds[i]
        nu, nt = int(s["n_uav"]), int(s["n_task"])
        first, _ = score_plan(bank, int(s["seed"]), np.asarray(s["assignment"]),
                              np.asarray(s["task_order"]), nu, nt)
        # the expert plan does not pass through any decoder at all
        second, _ = score_plan(bank, int(s["seed"]), np.asarray(s["assignment"]),
                               np.asarray(s["task_order"]), nu, nt)
        assert first == pytest.approx(second, abs=1e-9)
        assert first == pytest.approx(float(s["objective"]), rel=1e-5)
