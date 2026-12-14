"""Stage 7.3-A acceptance: the diagnostic tools, and the defect they exposed.

The Stage-7.2 metric scored a plan from its `assignment` alone and built every
queue in ascending task-index order, so the model's predicted `task_order` never
reached the objective. These tests pin the corrected behaviour so it cannot
regress, and pin the properties the diagnosis relies on.

Nothing here trains or needs a checkpoint. Cases needing scipy (the Hungarian
matcher) are behind `importorskip`, as the torch-dependent Stage-7 cases are:
scipy is a `requirements-dev` package and is deliberately absent from the
standard regression environment.
"""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.stage73_diagnostics import (
    hungarian_match_accuracy,
    load_aware_decode,
    recompute_objective,
)  # noqa: F401  -- load_aware_decode is the Stage-7.3-A diagnostic prototype


# --------------------------------------------------------------------------- #
# the objective is internally consistent
# --------------------------------------------------------------------------- #
def test_recompute_objective_matches_the_configured_weights(config) -> None:  # noqa: ANN001
    terms = {"total_energy_wh": 500.0, "completion_time_s": 800.0,
             "workload_imbalance": 0.5, "battery_risk": 0.06,
             "deadline_violations": 2.0, "unassigned": 0.0}
    w = config["task_planning"]["expert"]["objective"]
    expected = (w["w_energy"] * 500.0 + w["w_time"] * 800.0
                + w["w_balance"] * 0.5 + w["w_risk"] * 0.06
                + w["w_deadline_penalty"] * 2.0 + w["w_infeasible_penalty"] * 0.0)
    assert recompute_objective(terms, config) == pytest.approx(expected, abs=1e-9)


def test_recompute_objective_agrees_with_the_expert_solver(config) -> None:  # noqa: ANN001
    """J from the term breakdown must equal the J the solver reports.

    This is the check that would have caught a genuine evaluation bug. It did not
    fire -- the Stage-7.2 defect was upstream, in which plan got scored, not in
    how the score was formed.
    """
    from evaluation.stage73_diagnostics import ScenarioBank, score_plan
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    for i in range(3):
        s = ds[i]
        nu, nt = int(s["n_uav"]), int(s["n_task"])
        j, terms = score_plan(bank, int(s["seed"]), np.asarray(s["assignment"]),
                              np.asarray(s["task_order"]), nu, nt)
        assert j == pytest.approx(recompute_objective(terms, config), abs=1e-6)


def test_score_plan_honours_the_queue_order(config) -> None:  # noqa: ANN001
    """The Stage-7.2 defect, pinned.

    Scoring the expert's own label must reproduce the objective stored in the
    dataset. Ignoring `task_order` -- which is what the training-time metric did
    -- gives a different, worse number, so the two must NOT agree.
    """
    from evaluation.stage73_diagnostics import (
        ScenarioBank, score_plan, score_plan_index_order)
    from task_planning.task_dataset import TaskPlanningDataset

    ds = TaskPlanningDataset("data/task_allocation", split="val", lazy=True)
    bank = ScenarioBank(config)
    differed = 0
    for i in range(5):
        s = ds[i]
        nu, nt = int(s["n_uav"]), int(s["n_task"])
        A = np.asarray(s["assignment"])
        with_order, _ = score_plan(bank, int(s["seed"]), A,
                                   np.asarray(s["task_order"]), nu, nt)
        index_order, _ = score_plan_index_order(bank, int(s["seed"]), A, nu, nt)
        # float32 storage in the .npz caps how exactly this can round-trip
        assert with_order == pytest.approx(float(s["objective"]), rel=1e-5)
        differed += int(abs(with_order - index_order) > 1e-6)
    assert differed > 0, (
        "if order never changes J, the order head cannot matter and this whole "
        "diagnosis needs revisiting"
    )


# --------------------------------------------------------------------------- #
# permutation matching
# --------------------------------------------------------------------------- #
def test_matched_accuracy_is_never_below_raw() -> None:
    """Re-labelling UAVs can only help; a matcher that ever hurt would be wrong."""
    pytest.importorskip("scipy")          # requirements-dev, like pytest itself
    rng = np.random.default_rng(0)
    for _ in range(20):
        n_uav, n_task = int(rng.integers(2, 7)), int(rng.integers(4, 20))
        truth = np.zeros((16, 64), dtype=bool)
        pred = np.zeros((16, 64), dtype=bool)
        for j in range(n_task):
            truth[rng.integers(n_uav), j] = True
            pred[rng.integers(n_uav), j] = True
        raw, matched, perm = hungarian_match_accuracy(pred, truth, n_uav, n_task)
        assert matched >= raw - 1e-12
        assert sorted(perm) == list(range(n_uav)), "must be a permutation"


def test_a_pure_relabelling_scores_a_perfect_match() -> None:
    """Identical plan, UAV indices rotated: raw accuracy 0, matched accuracy 1."""
    pytest.importorskip("scipy")
    n_uav, n_task = 3, 9
    truth = np.zeros((16, 64), dtype=bool)
    pred = np.zeros((16, 64), dtype=bool)
    for j in range(n_task):
        u = j % n_uav
        truth[u, j] = True
        pred[(u + 1) % n_uav, j] = True        # every UAV renamed
    raw, matched, _ = hungarian_match_accuracy(pred, truth, n_uav, n_task)
    assert raw == pytest.approx(0.0)
    assert matched == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# load-aware decoding
# --------------------------------------------------------------------------- #
def _toy(n_uav=4, n_task=12, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(64, 16)).astype(np.float64)
    uav_mask = np.zeros(16, dtype=bool); uav_mask[:n_uav] = True
    task_mask = np.zeros(64, dtype=bool); task_mask[:n_task] = True
    return logits, uav_mask, task_mask, n_uav, n_task


def test_alpha_zero_reproduces_independent_argmax() -> None:
    """The sweep must be anchored on the CURRENT behaviour, or it proves nothing."""
    logits, uav_mask, task_mask, n_uav, n_task = _toy()
    got = load_aware_decode(logits, uav_mask, task_mask, n_uav, n_task, alpha=0.0)
    for j in range(n_task):
        expected = int(np.argmax(np.where(uav_mask[:n_uav], logits[j, :n_uav], -np.inf)))
        assert got[expected, j] == 1
        assert got[:, j].sum() == 1


def test_load_aware_output_is_structurally_legal() -> None:
    logits, uav_mask, task_mask, n_uav, n_task = _toy(n_uav=5, n_task=17, seed=3)
    for alpha in (0.0, 0.25, 1.0):
        a = load_aware_decode(logits, uav_mask, task_mask, n_uav, n_task, alpha)
        assert (a[:n_uav, :n_task].sum(axis=0) == 1).all(), "each task exactly once"
        assert a[n_uav:, :].sum() == 0, "a padded UAV was used"
        assert a[:, n_task:].sum() == 0, "a padded task slot was filled"
        assert set(np.unique(a).tolist()) <= {0, 1}


def test_a_positive_alpha_spreads_the_load() -> None:
    """With logits that all favour one UAV, alpha must break the pile-up."""
    n_uav, n_task = 4, 12
    logits = np.zeros((64, 16))
    logits[:, 0] = 5.0                      # every task prefers UAV 0
    logits[:, 1:4] = 4.9                    # ...but only just
    uav_mask = np.zeros(16, dtype=bool); uav_mask[:n_uav] = True
    task_mask = np.zeros(64, dtype=bool); task_mask[:n_task] = True

    greedy = load_aware_decode(logits, uav_mask, task_mask, n_uav, n_task, 0.0)
    spread = load_aware_decode(logits, uav_mask, task_mask, n_uav, n_task, 1.0)

    assert int(greedy[0, :n_task].sum()) == n_task, "argmax should pile up here"
    assert int((greedy[:n_uav, :n_task].sum(axis=1) == 0).sum()) == n_uav - 1
    counts = spread[:n_uav, :n_task].sum(axis=1)
    assert counts.max() < n_task, "alpha failed to spread anything"
    assert (counts > 0).all(), "every UAV should get work once load is penalised"


def test_load_aware_respects_the_feasibility_mask() -> None:
    """A -inf logit means the UAV cannot carry it; no alpha may override that."""
    n_uav, n_task = 3, 6
    logits = np.zeros((64, 16))
    logits[:, 0] = -np.inf                  # UAV 0 cannot take any of them
    uav_mask = np.zeros(16, dtype=bool); uav_mask[:n_uav] = True
    task_mask = np.zeros(64, dtype=bool); task_mask[:n_task] = True
    for alpha in (0.0, 0.5, 1.0, 10.0):
        a = load_aware_decode(logits, uav_mask, task_mask, n_uav, n_task, alpha)
        assert a[0, :n_task].sum() == 0, "assigned to a masked-out UAV"


# --------------------------------------------------------------------------- #
# split hygiene
# --------------------------------------------------------------------------- #
def test_splits_share_no_scenario_seed() -> None:
    """A leaked seed would make every generalisation number meaningless."""
    from task_planning.task_dataset import TaskPlanningDataset

    seeds = {}
    for split in ("train", "val", "test"):
        ds = TaskPlanningDataset("data/task_allocation", split=split, lazy=True)
        seeds[split] = {int(ds[i]["seed"]) for i in range(len(ds))}
        assert len(seeds[split]) == len(ds), f"{split} contains duplicate seeds"
    assert not (seeds["train"] & seeds["val"])
    assert not (seeds["train"] & seeds["test"])
    assert not (seeds["val"] & seeds["test"])
