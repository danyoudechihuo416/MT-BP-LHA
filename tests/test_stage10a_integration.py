"""Stage 10-A: the heuristic provider, batched inference, and the cache identity.

These tests cover the INTEGRATION. They deliberately do not cover an operating
point, because Stage 10-A did not select one: the Stage 9-A model turned out to
be evaluated far outside its training distribution at search time, and the last
test here pins that finding so it cannot be forgotten or rediscovered.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "experiments" / "checkpoints" / "stage9a_lambda00_heuristic_best.pt"
STAGE9 = ROOT / "data" / "heuristic" / "stage9"


@pytest.fixture(scope="module")
def config() -> dict:
    import copy

    import yaml

    cfg = yaml.safe_load(
        (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["planner"]["astar"]["state_key_mode"] = "voxel_heading"
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    cfg["data_generation"]["heuristic"]["map_size"] = 200.0
    return cfg


@pytest.fixture(scope="module")
def build(config):  # noqa: ANN001, ANN201
    from transformer.heuristic_data_generator import (
        Stage8Config, block_seeds, build_scenario)

    stage8 = Stage8Config.from_config(config)
    seed = block_seeds("stage10_search_validation", 1)[0]
    scenario = build_scenario(config, seed, stage8)
    scenario.planner.constraints.disable_dynamic()
    return scenario


def _checkpoint_or_skip() -> None:
    if not CHECKPOINT.is_file():
        pytest.skip("the Stage 9-A checkpoint is not present in this checkout")


def _context(build):  # noqa: ANN001, ANN202
    """The query context a scenario really has.

    The battery capacity and reserve MUST be the scenario's own: they scale
    `energy_ratio` and `reserve_ratio`, so a placeholder capacity would make the
    provider disagree with `build_features` for reasons that have nothing to do
    with the code under test.
    """
    from planner.heuristic_provider import QueryContext

    return QueryContext(
        goal=build.goal_index, home=build.home_index, mass=build.mass,
        payload_kg=build.payload_kg, mission_state_code=0,
        battery_capacity_wh=build.battery_capacity_wh,
        reserve_wh=build.reserve_wh,
        voxel_map=build.scenario.voxel_map, checker=build.planner.constraints,
        scenario=build.scenario)


def _plan(config, build, provider=None, **kwargs):  # noqa: ANN001, ANN202
    from planner.astar3d import AStar3D
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    planner = AStar3D.from_config(
        config, voxel_map, obstacles=build.scenario.obstacles,
        state_key_mode=kwargs.pop("state_key_mode", "voxel_heading"),
        heuristic_provider=provider, **kwargs)
    for candidate in (provider, getattr(provider, "learned", None)):
        if candidate is not None and hasattr(candidate, "bind_scenario"):
            candidate.bind_scenario(build)
    return planner.plan(
        voxel_map.index_to_world(build.start_index),
        voxel_map.index_to_world(build.goal_index),
        payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
        start_energy_wh=None, snap=False, dynamic_mode="ignore")


# --------------------------------------------------------------------------- #
# 1. the gate
# --------------------------------------------------------------------------- #
def test_stage10_entry_points_refuse_legacy_voxel(config) -> None:  # noqa: ANN001
    import copy

    from planner.experiment_gate import assert_experiment_state_key

    cfg = copy.deepcopy(config)
    cfg["planner"]["astar"]["state_key_mode"] = "legacy_voxel"
    with pytest.raises(PermissionError, match="voxel_heading"):
        assert_experiment_state_key(cfg, "Stage 10-A")
    cfg["planner"]["astar"]["legacy_ablation"] = True
    assert assert_experiment_state_key(cfg, "Stage 10-A ablation") == "legacy_voxel"


# --------------------------------------------------------------------------- #
# 2. providers preserve the baseline
# --------------------------------------------------------------------------- #
def test_analytic_provider_reproduces_the_inline_search(config, build) -> None:  # noqa: ANN001
    """Routing h through a provider must change nothing about the baseline."""
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import AnalyticHeuristicProvider

    inline = _plan(config, build, None)
    helper = AStar3D.from_config(config, build.scenario.voxel_map,
                                 obstacles=build.scenario.obstacles,
                                 state_key_mode="voxel_heading")
    routed = _plan(config, build, AnalyticHeuristicProvider(helper))
    assert inline.success and routed.success
    assert routed.cost == pytest.approx(inline.cost, rel=1e-12)
    assert routed.expanded_nodes == inline.expanded_nodes
    assert routed.path == inline.path


def test_g_cost_is_untouched_by_the_heuristic(config, build) -> None:  # noqa: ANN001
    """Replay the learned path through TransitionModel: g must still be g."""
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import LearnedHeuristicProvider

    provider = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)
    result = _plan(config, build, provider)
    if not result.success:
        pytest.skip("no route under the learned heuristic in this scenario")

    planner = AStar3D.from_config(config, build.scenario.voxel_map,
                                  obstacles=build.scenario.obstacles,
                                  state_key_mode="voxel_heading")
    model = planner.transition_model(build.mass, build.carrying)
    total, previous = 0.0, None
    for a, b in zip(result.path, result.path[1:]):
        total += model.step_cost(a, b, previous)
        previous = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    assert total == pytest.approx(result.cost, abs=1e-9), (
        "the learned heuristic leaked into g")


def test_feasibility_does_not_depend_on_the_heuristic(config, build) -> None:  # noqa: ANN001
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.heuristic_provider import LearnedHeuristicProvider

    import copy

    # Generous budget: the Stage 9-A heuristic is out of distribution at search
    # time (see test_stage9_energy_ratio_band_is_too_narrow_for_search) and
    # expands several times more nodes, so the default limits would turn an
    # inefficiency into an apparent infeasibility.
    cfg = copy.deepcopy(config)
    cfg["planner"]["common"]["timeout_s"] = 300.0
    cfg["planner"]["common"]["max_expansions"] = 2_000_000

    baseline = _plan(cfg, build, None)
    learned = _plan(cfg, build,
                    LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0))
    assert baseline.success == learned.success, (
        "changing h changed whether a route exists, which only constraints may do")


# --------------------------------------------------------------------------- #
# 3. the learned provider
# --------------------------------------------------------------------------- #
def test_learned_provider_loads_strictly_with_its_normalizer() -> None:
    _checkpoint_or_skip()
    torch = pytest.importorskip("torch")

    from planner.heuristic_provider import LearnedHeuristicProvider

    provider = LearnedHeuristicProvider(CHECKPOINT, device="cpu")
    assert provider.provenance["input_dim"] == 32
    assert len(provider.input_names) == 32
    assert provider.normalizer.mean.shape == (32,)

    blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    np.testing.assert_allclose(
        provider.normalizer.mean, np.asarray(blob["normalizer"]["mean"],
                                             dtype=np.float32))


def test_provider_features_match_build_features(config, build) -> None:  # noqa: ANN001
    """The fast path is a fast path, not a second definition."""
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from transformer.heuristic_data_generator import build_features
    from planner.heuristic_provider import LearnedHeuristicProvider

    provider = LearnedHeuristicProvider(CHECKPOINT, device="cpu")
    provider.bind_scenario(build)
    provider.reset(_context(build))

    rng = np.random.default_rng(4)
    flyable = np.argwhere(build.planner.constraints.flyable)
    for i in rng.permutation(len(flyable))[:40]:
        index = tuple(int(v) for v in flyable[i])
        heading = int(rng.integers(0, 27))
        time_s = float(rng.uniform(0.0, 300.0))
        fast = provider._features([(index, heading, float("inf"), time_s)])[0]
        state, goal, env = build_features(build, index, heading, float("inf"),
                                          time_s, 2)
        reference = np.concatenate([state, goal, env[-9:]]).astype(np.float32)
        np.testing.assert_array_equal(fast, reference)


# --------------------------------------------------------------------------- #
# 4. cache identity
# --------------------------------------------------------------------------- #
def test_cache_key_covers_every_path_dependent_feature() -> None:
    """`SearchNode.key` is not enough, and the audit table says which fields.

    If a future change moves `energy_ratio` or `time_norm` out of the model
    input, this becomes over-strict -- which is the right failure, because the
    cache could then be widened deliberately rather than by accident.
    """
    from planner.heuristic_provider import FEATURE_IDENTITY, HeuristicFeatureKey

    path_dependent = {k for k, v in FEATURE_IDENTITY.items() if v == "path"}
    assert path_dependent == {
        "energy_ratio", "time_norm", "mover_count_near",
        "mover_min_distance_norm"}
    fields = set(HeuristicFeatureKey.__slots__)
    assert {"remaining_energy_bits", "time_bits"} <= fields, (
        "the cache key does not cover the path-dependent inputs")
    assert {"index", "heading"} <= fields


def test_cache_key_does_not_merge_distinct_model_inputs() -> None:
    from planner.heuristic_provider import HeuristicFeatureKey

    base = HeuristicFeatureKey.build((3, 4, 5), 7, 100.0, 12.0)
    assert base == HeuristicFeatureKey.build((3, 4, 5), 7, 100.0, 12.0)
    # Each of the four fields must be able to split the key on its own.
    assert base != HeuristicFeatureKey.build((3, 4, 6), 7, 100.0, 12.0)
    assert base != HeuristicFeatureKey.build((3, 4, 5), 8, 100.0, 12.0)
    assert base != HeuristicFeatureKey.build((3, 4, 5), 7, 100.5, 12.0)
    assert base != HeuristicFeatureKey.build((3, 4, 5), 7, 100.0, 12.5)


def test_cache_on_and_off_give_identical_predictions(config, build) -> None:  # noqa: ANN001
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.heuristic_provider import LearnedHeuristicProvider

    rng = np.random.default_rng(5)
    flyable = np.argwhere(build.planner.constraints.flyable)
    states = []
    for i in rng.permutation(len(flyable))[:60]:
        index = tuple(int(v) for v in flyable[i])
        states.append((index, int(rng.integers(0, 27)), float("inf"),
                       float(rng.uniform(0, 200))))
    # Repeat some states so the cache actually has something to hit.
    states = states + states[:20]

    cached = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=4096)
    uncached = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)
    for provider in (cached, uncached):
        provider.bind_scenario(build)
        provider.reset(_context(build))

    a = cached.h_batch(states)
    b = uncached.h_batch(states)
    np.testing.assert_allclose(a, b, rtol=0, atol=0)
    assert cached.stats.cache_hits == 0, "a single batch cannot hit its own cache"
    a2 = cached.h_batch(states)
    np.testing.assert_allclose(a, a2, rtol=0, atol=0)
    assert cached.stats.cache_hits > 0, "the second round hit nothing"


def test_batched_and_single_state_inference_agree(config, build) -> None:  # noqa: ANN001
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.heuristic_provider import LearnedHeuristicProvider

    provider = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)
    provider.bind_scenario(build)
    provider.reset(_context(build))

    rng = np.random.default_rng(6)
    flyable = np.argwhere(build.planner.constraints.flyable)
    states = [(tuple(int(v) for v in flyable[i]), int(rng.integers(0, 27)),
               float("inf"), float(rng.uniform(0, 200)))
              for i in rng.permutation(len(flyable))[:32]]

    batched = provider.h_batch(states)
    provider.reset(_context(build))
    one_by_one = [provider.h_batch([state])[0] for state in states]
    np.testing.assert_allclose(batched, one_by_one, rtol=1e-6, atol=1e-6)


def test_batching_never_crosses_the_frontier(config, build) -> None:  # noqa: ANN001
    """Each h_batch call must hold the successors of exactly one expansion.

    A batch larger than the branching factor would mean several popped nodes
    were expanded before the next pop, which changes search ordering rather than
    just h.
    """
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.heuristic_provider import LearnedHeuristicProvider

    provider = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)
    result = _plan(config, build, provider)
    if not result.success:
        pytest.skip("no route in this scenario")
    assert provider.stats.batch_sizes
    assert max(provider.stats.batch_sizes) <= 26, (
        f"a batch held {max(provider.stats.batch_sizes)} states; a 26-connected "
        "expansion can generate at most 26")


# --------------------------------------------------------------------------- #
# 5. hybrid and min-clip
# --------------------------------------------------------------------------- #
def test_hybrid_beta_zero_is_exactly_the_analytic_search(config, build) -> None:  # noqa: ANN001
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import (
        AnalyticHeuristicProvider, HybridHeuristicProvider,
        LearnedHeuristicProvider)

    helper = AStar3D.from_config(config, build.scenario.voxel_map,
                                 obstacles=build.scenario.obstacles,
                                 state_key_mode="voxel_heading")
    analytic = AnalyticHeuristicProvider(helper)
    learned = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)
    hybrid = HybridHeuristicProvider(analytic, learned, beta=0.0)

    baseline = _plan(config, build, None)
    blended = _plan(config, build, hybrid)
    assert blended.cost == pytest.approx(baseline.cost, rel=1e-12)
    assert blended.expanded_nodes == baseline.expanded_nodes
    assert learned.stats.forward_calls == 0, (
        "beta=0 evaluated the network; it must short-circuit")


def test_hybrid_formula_is_the_documented_one(config, build) -> None:  # noqa: ANN001
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import (
        AnalyticHeuristicProvider, HybridHeuristicProvider,
        LearnedHeuristicProvider)

    helper = AStar3D.from_config(config, build.scenario.voxel_map,
                                 obstacles=build.scenario.obstacles,
                                 state_key_mode="voxel_heading")
    analytic = AnalyticHeuristicProvider(helper)
    learned = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)

    rng = np.random.default_rng(7)
    flyable = np.argwhere(build.planner.constraints.flyable)
    states = [(tuple(int(v) for v in flyable[i]), int(rng.integers(0, 27)),
               float("inf"), 0.0) for i in rng.permutation(len(flyable))[:40]]

    for beta in (0.25, 0.5, 1.0):
        hybrid = HybridHeuristicProvider(analytic, learned, beta)
        hybrid.reset(_context(build))
        for provider in (analytic, learned):
            if hasattr(provider, "bind_scenario"):
                provider.bind_scenario(build)
        blended = hybrid.h_batch(states)

        analytic.reset(_context(build))
        base = analytic.h_batch(states)
        learned.reset(_context(build))
        learned.bind_scenario(build)
        raw = learned.h_batch(states)
        expected = [b + beta * max(0.0, l - b) for b, l in zip(base, raw)]
        np.testing.assert_allclose(blended, expected, rtol=1e-6, atol=1e-6)
        assert all(v >= b - 1e-9 for v, b in zip(blended, base)), (
            "the blend dipped below the analytic bound")


def test_min_clip_can_never_beat_the_analytic_bound(config, build) -> None:  # noqa: ANN001
    """Why `clip_to_admissible_bound` is an ablation and not a main route.

    `min(h_learned, h_analytic) <= h_analytic` pointwise, so it can only expand
    at least as many nodes as plain A* -- while paying for a network call per
    state. It is admissible and useless as a speed-up.
    """
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import (
        AnalyticHeuristicProvider, LearnedHeuristicProvider,
        MinClipHeuristicProvider)

    helper = AStar3D.from_config(config, build.scenario.voxel_map,
                                 obstacles=build.scenario.obstacles,
                                 state_key_mode="voxel_heading")
    analytic = AnalyticHeuristicProvider(helper)
    learned = LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0)
    clipped = MinClipHeuristicProvider(analytic, learned)
    assert clipped.admissible is True

    rng = np.random.default_rng(8)
    flyable = np.argwhere(build.planner.constraints.flyable)
    states = [(tuple(int(v) for v in flyable[i]), int(rng.integers(0, 27)),
               float("inf"), 0.0) for i in rng.permutation(len(flyable))[:40]]
    clipped.reset(_context(build))
    learned.bind_scenario(build)
    values = clipped.h_batch(states)

    analytic.reset(_context(build))
    base = analytic.h_batch(states)
    assert all(v <= b + 1e-9 for v, b in zip(values, base)), (
        "min-clip exceeded the analytic bound, which is arithmetically impossible")


# --------------------------------------------------------------------------- #
# 6. correctness against the exact reference
# --------------------------------------------------------------------------- #
def test_corrected_astar_matches_the_exact_reverse_reference(config, build) -> None:  # noqa: ANN001
    from planner.node import HEADING_START
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
    exact = labels.get((*build.start_index, HEADING_START))
    result = _plan(config, build, None)
    if exact is None or not result.success:
        pytest.skip("no comparable route in this scenario")
    assert result.cost == pytest.approx(exact, abs=1e-9)


def test_no_method_returns_a_cost_below_the_exact_optimum(config, build) -> None:  # noqa: ANN001
    """A sub-exact cost is a software error, never a better search."""
    _checkpoint_or_skip()
    pytest.importorskip("torch")
    from planner.node import HEADING_START
    from planner.heuristic_provider import LearnedHeuristicProvider
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
    exact = labels.get((*build.start_index, HEADING_START))
    if exact is None:
        pytest.skip("the reverse search did not settle the start")
    learned = _plan(config, build,
                    LearnedHeuristicProvider(CHECKPOINT, device="cpu", cache_size=0))
    if learned.success:
        assert learned.cost >= exact - 1e-9


def test_weighted_astar_uses_the_corrected_state(config, build) -> None:  # noqa: ANN001
    from planner.astar3d import WeightedAStar3D

    planner = WeightedAStar3D.from_config(
        config, build.scenario.voxel_map, obstacles=build.scenario.obstacles,
        state_key_mode="voxel_heading", epsilon=1.25)
    assert planner.state_key_mode == "voxel_heading"
    assert planner.epsilon == pytest.approx(1.25)


# --------------------------------------------------------------------------- #
# 7. the blocking finding
# --------------------------------------------------------------------------- #
def test_stage9_energy_ratio_band_is_too_narrow_for_search(config) -> None:  # noqa: ANN001
    """Stage 10-A's blocking finding, pinned so it cannot quietly disappear.

    Stage 8 sampled `remaining_energy = reserve + straight_line_bound * factor`,
    which puts every training row within a hair of the reserve: `energy_ratio`
    spans 0.200-0.284 and `reserve_ratio` has ZERO variance. A real `plan()`
    supplies 1.0 and 0.0, so the network is extrapolated at search time and
    over-estimates ~2.9x.

    This test fails -- correctly -- once the dataset is regenerated with a
    representative battery range, which is exactly when the finding stops
    applying.
    """
    if not (STAGE9 / "manifest.json").is_file():
        pytest.skip("the Stage 9-A dataset is not present in this checkout")
    from transformer.stage9_dataset import Stage9Dataset, model_input_names

    data = Stage9Dataset(STAGE9, "val")
    inputs = data.model_inputs()[data.reachable_mask]
    names = model_input_names()
    energy = inputs[:, names.index("energy_ratio")]
    reserve = inputs[:, names.index("reserve_ratio")]

    assert energy.max() - energy.min() < 0.15, (
        "the energy_ratio band widened; if the dataset was regenerated, the "
        "Stage 10-A out-of-distribution finding should be re-measured")
    assert float(reserve.std()) == pytest.approx(0.0, abs=1e-6)
    assert energy.max() < 0.9, (
        "no training row has a nearly-full battery, which is what every real "
        "flight starts with")


# --------------------------------------------------------------------------- #
# 8. nothing upstream moved
# --------------------------------------------------------------------------- #
def test_frozen_stages_are_untouched() -> None:
    import hashlib
    import subprocess

    frozen = [
        "experiments/logs/stage75_final_evaluation.json",
        "experiments/logs/stage75_final_summary.json",
        "data/final_test_manifest.json",
        "experiments/checkpoints/STAGE7_CHECKPOINTS.sha256",
        "experiments/checkpoints/STAGE9A_CHECKPOINTS.sha256",
        "data/heuristic/stage9/SHA256SUMS.txt",
    ]
    changed = subprocess.run(
        ["git", "diff", "--name-only", "stage9-heuristic-trained", "HEAD", "--",
         *frozen], cwd=ROOT, capture_output=True, text=True)
    if changed.returncode == 0:
        assert not changed.stdout.strip(), f"a frozen file moved:\n{changed.stdout}"

    pilot = ROOT / "data" / "heuristic" / "manifest.json"
    if pilot.is_file():
        manifest = json.loads(pilot.read_text(encoding="utf-8"))
        for entry in manifest["splits"].values():
            shard = ROOT / "data" / "heuristic" / entry["shard"]
            assert hashlib.sha256(shard.read_bytes()).hexdigest() == entry["sha256"]


def test_cost_weights_unchanged(config) -> None:  # noqa: ANN001
    from planner.astar3d import CostWeights

    weights = CostWeights.from_config(config["planner"]["common"]["cost"])
    assert weights.w_turn == pytest.approx(0.05)
    assert weights.w_energy == 1.0
    assert weights.w_risk == pytest.approx(0.4)


def test_sealed_heuristic_final_still_not_generated() -> None:
    registration = json.loads(
        (ROOT / "data" / "heuristic" / "stage9_manifest.json").read_text(
            encoding="utf-8"))
    assert registration["splits"]["heuristic_final"]["status"] == "sealed_not_generated"
    for candidate in ("heuristic_final", "final", "final_test"):
        assert not (STAGE9 / candidate).exists()


def test_stage10_seed_blocks_are_disjoint_from_everything() -> None:
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, STAGE7_SEED_MAX, block_seeds)

    ranges = sorted(SEED_BLOCKS.values())
    for (a_start, a_stop), (b_start, b_stop) in zip(ranges, ranges[1:]):
        assert a_stop <= b_start

    stage7 = {2026 + 7919 * i for i in range(1300)}
    for block in ("stage10_search_validation", "stage10_search_development"):
        assert block in SEED_BLOCKS
        seeds = set(block_seeds(block, 200))
        assert min(seeds) > STAGE7_SEED_MAX
        assert not (seeds & stage7)
        for other in ("pilot", "stage85_diagnostic", "stage9_train", "stage9_val",
                      "stage9_development", "stage9_heuristic_final"):
            start, stop = SEED_BLOCKS[other]
            assert not (seeds & set(block_seeds(other, min(500, stop - start))))
