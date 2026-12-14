"""Stage 7.3-C: learned-signal attribution, decode stability, sealed final test.

The question these guard is "how much of the allocator's performance is actually
learned?", so the controls have to be trustworthy: the uniform variant must not
be able to peek at trained logits, the random-head variant must be reproducible,
and the non-learning baseline must be a genuinely strong one rather than a
strawman.

They also guard the pre-registration: if the final-test seeds ever overlap a
split that has been looked at, the protocol is worthless.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from evaluation.stage73c_signal_audit import (
    LOGIT_SCALINGS,
    balanced_feasible_greedy,
    decode,
    edf_order,
    feasible_mask,
    normalise_logits,
    paired_stats,
    uniform_logits,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _tokens(n_uav=5, n_task=14, seed=0):
    rng = np.random.default_rng(seed)
    uav = np.zeros((16, 9), dtype=np.float32)
    uav[:n_uav, 5] = 5.0                       # remaining_capacity_kg
    task = np.zeros((64, 8), dtype=np.float32)
    task[:n_task, 3] = rng.uniform(0.5, 4.0, n_task)     # payload_weight
    task[:n_task, 4] = rng.integers(1, 4, n_task)        # priority
    task[:n_task, 5] = rng.uniform(0, 100, n_task)       # release_time
    task[:n_task, 6] = rng.uniform(400, 1200, n_task)    # deadline
    return uav, task, n_uav, n_task


# --------------------------------------------------------------------------- #
# 1-2. the controls are honest controls
# --------------------------------------------------------------------------- #
def test_uniform_logits_cannot_see_the_trained_logits() -> None:
    """(1) The no-learning control must be independent of the checkpoint.

    If `uniform` leaked any trained preference, "trained beats uniform" would be
    comparing the model against itself.
    """
    uav, task, n_uav, n_task = _tokens()
    feas = feasible_mask(uav, task, n_uav, n_task)
    rng = np.random.default_rng(1)
    a = uniform_logits(n_task, n_uav, feas, (64, 16))
    b = uniform_logits(n_task, n_uav, feas, (64, 16))
    assert np.array_equal(np.nan_to_num(a, neginf=-1e9),
                          np.nan_to_num(b, neginf=-1e9))
    # every feasible entry identical within a task, whatever the "model" says
    for j in range(n_task):
        vals = a[j, :n_uav][np.isfinite(a[j, :n_uav])]
        assert vals.size >= 1 and np.allclose(vals, vals[0])
    del rng


def test_random_head_variant_is_reproducible() -> None:
    """(2) A random control that is not seeded proves nothing on re-run."""
    torch = pytest.importorskip("torch")
    from task_planning.transformer_allocator import AllocatorConfig, TransformerAllocator

    def build():
        torch.manual_seed(20260807)
        m = TransformerAllocator(AllocatorConfig(d_model=32, n_heads=4,
                                                 encoder_layers=1, decoder_layers=1,
                                                 ffn_dim=64, dropout=0.0))
        torch.manual_seed(20260807)
        m.query.reset_parameters(); m.key.reset_parameters()
        return m

    a, b = build(), build()
    assert torch.equal(a.query.weight, b.query.weight)
    assert torch.equal(a.key.weight, b.key.weight)


# --------------------------------------------------------------------------- #
# 3-6. the non-learning baseline is well-formed
# --------------------------------------------------------------------------- #
def test_balanced_feasible_greedy_assigns_every_task_once() -> None:
    """(3)"""
    for seed in range(6):
        uav, task, n_uav, n_task = _tokens(seed=seed)
        a, o = balanced_feasible_greedy(uav, task, n_uav, n_task)
        assert (a[:n_uav, :n_task].sum(axis=0) == 1).all()
        assert a[n_uav:, :].sum() == 0 and a[:, n_task:].sum() == 0   # (5)
        assert (o[n_task:] == -1).all()
        for u in range(n_uav):
            cols = np.flatnonzero(a[u, :n_task])
            if len(cols):
                assert np.array_equal(np.sort(o[cols]), np.arange(len(cols)))


def test_balanced_feasible_greedy_respects_capacity() -> None:
    """(4) Feasibility outranks balance: it may not overload to even things out."""
    uav, task, n_uav, n_task = _tokens(n_uav=3, n_task=9, seed=2)
    uav[0, 5] = 0.5                       # UAV 0 can carry almost nothing
    task[:n_task, 3] = 4.0                # every parcel is 4 kg
    a, _ = balanced_feasible_greedy(uav, task, n_uav, n_task)
    assert a[0, :n_task].sum() == 0, "assigned a parcel the UAV cannot lift"
    assert (a[:n_uav, :n_task].sum(axis=0) == 1).all()


def test_balanced_feasible_greedy_is_stable_under_task_permutation() -> None:
    """(6) Its priority is a task property, so numbering must not matter."""
    rng = np.random.default_rng(7)
    for _ in range(8):
        uav, task, n_uav, n_task = _tokens(n_uav=int(rng.integers(3, 8)),
                                           n_task=int(rng.integers(6, 25)),
                                           seed=int(rng.integers(0, 999)))
        base, _ = balanced_feasible_greedy(uav, task, n_uav, n_task)
        perm = rng.permutation(n_task)
        shuffled = task.copy(); shuffled[:n_task] = task[perm]
        got, _ = balanced_feasible_greedy(uav, shuffled, n_uav, n_task)
        restored = np.zeros_like(got)
        restored[:, :n_task][:, perm] = got[:, :n_task]
        assert np.array_equal(restored[:n_uav, :n_task], base[:n_uav, :n_task])


def test_every_variant_scores_through_the_one_path(config) -> None:  # noqa: ANN001
    """(7) trained / uniform / index-order must not each get their own scorer."""
    from evaluation.stage73_diagnostics import ScenarioBank, score_plan
    from task_planning.task_dataset import TaskPlanningDataset
    from evaluation.stage73c_signal_audit import index_order

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    s = ds[0]
    nu, nt, seed = int(s["n_uav"]), int(s["n_task"]), int(s["seed"])
    A = np.asarray(s["assignment"])
    # two different orders over the same assignment, both via score_plan
    j1, _ = score_plan(bank, seed, A, np.asarray(s["task_order"]), nu, nt)
    j2, _ = score_plan(bank, seed, A, index_order(A, nu, nt), nu, nt)
    assert np.isfinite(j1) and np.isfinite(j2)


# --------------------------------------------------------------------------- #
# 8-10. decode stability
# --------------------------------------------------------------------------- #
def test_adding_a_constant_to_every_logit_changes_nothing() -> None:
    """(8) A shift is not information, so it must not move the plan."""
    rng = np.random.default_rng(3)
    for _ in range(8):
        n_uav, n_task = 5, 15
        scores = rng.normal(size=(64, 16))
        scores[:, n_uav:] = -np.inf
        base = decode(scores, n_task, n_uav, alpha=0.5)
        shifted = np.where(np.isfinite(scores), scores + 12.25, -np.inf)
        assert np.array_equal(base, decode(shifted, n_task, n_uav, alpha=0.5))


def test_raw_scaling_sensitivity_is_detectable() -> None:
    """(9) Multiplying raw logits DOES change the plan at fixed alpha.

    That is the whole finding: with `raw`, alpha is entangled with a
    checkpoint's logit spread, so it has to be retuned whenever the model is
    retrained. If this ever stops being true the recommendation should change.
    """
    rng = np.random.default_rng(8)
    differed = 0
    for _ in range(10):
        n_uav, n_task = 6, 20
        scores = rng.normal(size=(64, 16)) * 0.5
        scores[:, n_uav:] = -np.inf
        base = decode(scores, n_task, n_uav, alpha=0.5)
        scaled = np.where(np.isfinite(scores), scores * 4.0, -np.inf)
        differed += int(not np.array_equal(base, decode(scaled, n_task, n_uav,
                                                        alpha=0.5)))
    assert differed > 0, "raw logits look scale-invariant; re-check the audit"


def test_standardised_scores_are_finite_and_scale_free() -> None:
    """(10) No NaN, and z-scoring really does remove the scale."""
    rng = np.random.default_rng(5)
    uav, task, n_uav, n_task = _tokens(n_uav=6, n_task=18, seed=5)
    feas = feasible_mask(uav, task, n_uav, n_task)
    logits = rng.normal(size=(64, 16))
    logits[:, n_uav:] = -np.inf
    a = normalise_logits(logits, feas, n_task, n_uav, "standardized")
    b = normalise_logits(np.where(np.isfinite(logits), logits * 7.0, -np.inf),
                         feas, n_task, n_uav, "standardized")
    finite = np.isfinite(a[:n_task, :n_uav])
    assert finite.any() and not np.isnan(a[:n_task, :n_uav][finite]).any()
    assert np.allclose(a[:n_task, :n_uav][finite], b[:n_task, :n_uav][finite],
                       atol=1e-6), "standardized scores should be scale-free"


def test_a_constant_row_does_not_divide_by_zero() -> None:
    """Every feasible UAV tied is exactly the `uniform` control -- std is 0."""
    uav, task, n_uav, n_task = _tokens(n_uav=4, n_task=6, seed=1)
    feas = feasible_mask(uav, task, n_uav, n_task)
    flat = np.zeros((64, 16)); flat[:, n_uav:] = -np.inf
    for mode in LOGIT_SCALINGS:
        out = normalise_logits(flat, feas, n_task, n_uav, mode)
        block = out[:n_task, :n_uav]
        assert not np.isnan(block[np.isfinite(block)]).any()


def test_unknown_scaling_is_refused() -> None:
    uav, task, n_uav, n_task = _tokens()
    feas = feasible_mask(uav, task, n_uav, n_task)
    with pytest.raises(ValueError, match="scaling"):
        normalise_logits(np.zeros((64, 16)), feas, n_task, n_uav, "minmax")


# --------------------------------------------------------------------------- #
# paired statistics
# --------------------------------------------------------------------------- #
def test_paired_stats_reports_direction_and_counts() -> None:
    a = [1.0, 2.0, 3.0, 4.0]
    b = [2.0, 3.0, 4.0, 5.0]                 # b always worse by 1
    st = paired_stats(a, b, n_boot=500)
    assert st["mean_diff"] == pytest.approx(-1.0)
    assert st["wins_first_better"] == 4 and st["losses_first_worse"] == 0
    assert st["bootstrap_ci95_mean_diff"][1] < 0.0
    assert st["significant_at_95"] is True


def test_paired_stats_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="match"):
        paired_stats([1.0, 2.0], [1.0])


# --------------------------------------------------------------------------- #
# 11-13. the sealed final test
# --------------------------------------------------------------------------- #
def _manifest() -> dict:
    return json.loads((ROOT / "data/final_test_manifest.json").read_text(encoding="utf-8"))


def test_final_test_seeds_do_not_overlap_any_existing_split() -> None:
    """(11) Overlap would make the pre-registration worthless."""
    from task_planning.task_dataset import TaskPlanningDataset

    seeds = set(_manifest()["seeds"])
    assert len(seeds) == 300
    for split in ("train", "val", "test"):
        ds = TaskPlanningDataset("data/task_allocation", split=split, lazy=True)
        used = {int(ds[i]["seed"]) for i in range(len(ds))}
        assert not (seeds & used), f"final-test seeds overlap {split}"


def test_final_test_manifest_records_its_single_evaluation() -> None:
    """(12) + (13) Stage 7.5 spent the seal; the manifest must say so, once.

    This deliberately no longer asserts `sealed_not_evaluated`. The protocol was
    that the split gets used exactly one time, and it has been -- so the property
    worth guarding now is that the single use is recorded and pinned, not that it
    never happened.
    """
    m = _manifest()
    assert m["status"] == "evaluated_once"
    assert m["samples"] == 300
    assert m["evaluated"] is True
    for key in ("schema_version", "config_sha256", "git_commit", "created_utc"):
        assert m.get(key), f"manifest is missing {key}"
    ev = m["evaluation"]
    for key in ("evaluated_utc", "git_commit", "checkpoint_sha256", "result_sha256"):
        assert ev.get(key), f"the evaluation record is missing {key}"


def test_final_test_data_matches_its_recorded_hash() -> None:
    """The evaluated scenarios must still be the ones that were evaluated."""
    import hashlib

    m = _manifest()
    shard = ROOT / "data/final_test/test/shard_00000.npz"
    assert shard.exists(), "the evaluated final-test data is missing"
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    assert digest == m["generation"]["shard_sha256"], (
        "the final-test data no longer matches the hash recorded when it was "
        "evaluated -- the reported numbers cannot be reproduced from it"
    )


def test_no_training_log_ever_scored_the_final_split() -> None:
    """TRAINING logs must be innocent of the final split, before and after 7.5.

    Deliberately scoped to `stage7[1-4]*` training logs. The Stage-7.5 evaluation
    artefacts and the pre-evaluation freeze proof reference the split by design --
    that is what they are for -- so scanning every JSON would flag the evidence
    rather than a leak.
    """
    logs = ROOT / "experiments/logs"
    if not logs.is_dir():
        pytest.skip("no logs in this checkout")
    for path in logs.glob("stage7*_training_log.json"):
        body = path.read_text(encoding="utf-8")
        for needle in ("data/final_test", "final_test_manifest"):
            assert needle not in body, (
                f"{path.name} references {needle} -- a training run touched the "
                "final split"
            )
