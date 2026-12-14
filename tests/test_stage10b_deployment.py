"""Stage 10-B1: metric semantics, and a bit-exact deployment fast path.

Two independent claims are under test. First, that the corrected metric names
mean what they say -- a budget exhaustion is not an infeasibility, and a
conditional gap is not a common-solved gap. Second, that the optimized feature
builder changed nothing except speed: same features, same predictions, same
path, same cost, same expansions.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGS = ROOT / "experiments" / "logs"
V2_CK = (ROOT / "experiments" / "checkpoints"
         / "stage9a_prime_lambda05_static_v2_heuristic_best.pt")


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
    scenario = build_scenario(
        config, block_seeds("stage10b_runtime_profiling", 1)[0], stage8)
    scenario.planner.constraints.disable_dynamic()
    return scenario


def _ck_or_skip() -> None:
    if not V2_CK.is_file():
        pytest.skip("the static-v2 checkpoint is not present")


def _context(build):  # noqa: ANN001, ANN202
    from planner.heuristic_provider import QueryContext

    return QueryContext(
        goal=build.goal_index, home=build.home_index, mass=build.mass,
        payload_kg=build.payload_kg, mission_state_code=0,
        battery_capacity_wh=build.battery_capacity_wh, reserve_wh=build.reserve_wh,
        voxel_map=build.scenario.voxel_map, checker=build.planner.constraints,
        scenario=build.scenario)


def _states(build, n, seed=3):  # noqa: ANN001, ANN202
    rng = np.random.default_rng(seed)
    flyable = np.argwhere(build.planner.constraints.flyable)
    return [(tuple(int(v) for v in flyable[i]), int(rng.integers(0, 27)),
             float("inf"), 0.0)
            for i in rng.permutation(len(flyable))[:n]]


# --------------------------------------------------------------------------- #
# 1. provenance of the Stage 10-A record set
# --------------------------------------------------------------------------- #
def test_corrected_astar_has_a_formal_pure_analytic_record() -> None:
    """`exact_reference` IS the corrected-A* operational run, not a proxy.

    Same planner, same pure-analytic provider, same 400 000 cap. It is recorded
    once and used for both roles, which is why the Pareto table listed 27
    methods over 26 JSONL method ids.
    """
    path = LOGS / "stage10a_exact_reference.jsonl"
    if not path.is_file():
        pytest.skip("Stage 10-A logs are not present")
    from evaluation.stage10_search_experiments import load_complete_records

    records, dropped = load_complete_records(path)
    assert len(records) == 200 and dropped == 0
    sample = next(iter(records.values()))
    assert sample["kind"] == "analytic"
    assert sample["checkpoint"] is None, "the baseline used no network"
    assert sample["network_seconds"] == 0.0 and sample["feature_seconds"] == 0.0
    assert sample["state_key_mode"] == "voxel_heading"

    validation, _ = load_complete_records(LOGS / "stage10a_search_validation.jsonl")
    assert len({r["method_id"] for r in validation.values()}) == 26


def test_offline_exact_reference_is_complete_and_uncapped() -> None:
    path = LOGS / "stage10a_exact_reference_offline.jsonl"
    if not path.is_file():
        pytest.skip("the offline reference has not been generated")
    rows = [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 200
    assert len({r["seed"] for r in rows}) == 200, "duplicate scenario"
    assert all(r["J_exact"] is not None for r in rows), "a scenario has no J_exact"
    assert all(np.isfinite(r["J_exact"]) for r in rows)
    # The whole point: it is NOT limited by the operational budget.
    assert not any(r["operational_cap_applied"] for r in rows)
    assert not any(r["budget_exhausted"] for r in rows)
    assert all(r["optimality_known"] for r in rows)
    assert all(r["offline_budget"] > 400_000 for r in rows)


def test_offline_reference_agrees_with_the_operational_one_where_both_exist() -> None:
    """Two independent solvers; where the capped one finished, they must match."""
    offline_path = LOGS / "stage10a_exact_reference_offline.jsonl"
    if not offline_path.is_file():
        pytest.skip("the offline reference has not been generated")
    from evaluation.stage10_search_experiments import load_complete_records

    offline = {r["seed"]: r["J_exact"] for r in
               (json.loads(line) for line in
                offline_path.read_text(encoding="utf-8").splitlines() if line.strip())}
    operational, _ = load_complete_records(LOGS / "stage10a_exact_reference.jsonl")
    checked = 0
    for record in operational.values():
        if not record["success"]:
            continue
        seed = int(record["seed"])
        assert record["cost"] == pytest.approx(offline[seed], rel=1e-9), seed
        checked += 1
    assert checked >= 190


# --------------------------------------------------------------------------- #
# 2. metric semantics
# --------------------------------------------------------------------------- #
def test_budget_exhaustion_is_not_infeasibility() -> None:
    from evaluation.stage10_metrics import (
        OPERATIONAL_EXPANSION_CAP, STATUS_BUDGET_EXHAUSTED, STATUS_SOLVED,
        classify_status)

    assert OPERATIONAL_EXPANSION_CAP == 400_000
    assert classify_status({"success": False}) == STATUS_BUDGET_EXHAUSTED
    assert classify_status({"success": True}) == STATUS_SOLVED
    # The word must not appear as a status anywhere in the module.
    body = (ROOT / "evaluation" / "stage10_metrics.py").read_text(encoding="utf-8")
    assert 'STATUS_INFEASIBLE' not in body
    assert '"infeasible"' not in body


def test_invalid_path_is_its_own_status() -> None:
    from evaluation.stage10_metrics import STATUS_INVALID_PATH, classify_status

    assert classify_status({"success": True}, path_valid=False) == STATUS_INVALID_PATH
    assert classify_status({"success": True}, path_valid=True) == "solved"


def test_failed_scenarios_stay_in_the_runtime_statistics() -> None:
    """A budget-exhausted scenario burned wall clock; dropping it flatters."""
    from evaluation.stage10_metrics import method_metrics

    records = [
        {"seed": 1, "success": True, "cost": 10.0, "expansions": 100, "seconds": 1.0},
        {"seed": 2, "success": False, "cost": None, "expansions": 400_000,
         "seconds": 60.0},
    ]
    metrics = method_metrics(records, {1: 10.0, 2: 12.0})
    assert metrics["scenarios"] == 2
    assert metrics["solve_rate_400k"] == pytest.approx(0.5)
    assert metrics["budget_exhausted"] == 1
    # 30.5 = (1 + 60)/2 -- the failure is counted.
    assert metrics["mean_runtime_all_s"] == pytest.approx(30.5)
    assert metrics["median_runtime_solved_s"] == pytest.approx(1.0)
    assert metrics["gap_scenarios"] == 1


def test_common_solved_subset_prevents_a_flattering_conditional_gap() -> None:
    """A method that only solves the easy scenario must not look better for it."""
    from evaluation.stage10_metrics import compare

    exact = {1: 10.0, 2: 10.0}
    by_method = {
        "thorough": [
            {"seed": 1, "success": True, "cost": 10.5, "expansions": 5, "seconds": 1.0},
            {"seed": 2, "success": True, "cost": 12.0, "expansions": 5, "seconds": 1.0}],
        "picky": [
            {"seed": 1, "success": True, "cost": 10.6, "expansions": 5, "seconds": 1.0},
            {"seed": 2, "success": False, "cost": None, "expansions": 9,
             "seconds": 9.0}],
    }
    out = compare(by_method, ["thorough", "picky"], exact)
    assert out["common_solved_count"] == 1 and out["common_solved_seeds"] == [1]

    conditional = out["method_solved_view"]
    assert conditional["picky"]["mean_gap_pct"] < conditional["thorough"]["mean_gap_pct"]

    fair = out["common_solved_view"]
    assert fair["thorough"]["mean_gap_pct"] < fair["picky"]["mean_gap_pct"], (
        "on the shared scenario the thorough method is better; the common-solved "
        "view has to show that")


def test_stage10a_no_selection_verdict_is_preserved() -> None:
    """Stage 10-A's outcome is history and may not be reinterpreted as a pass."""
    path = LOGS / "stage10a_validation_summary.json"
    if not path.is_file():
        pytest.skip("Stage 10-A summary is not present")
    summary = json.loads(path.read_text(encoding="utf-8"))
    for key in ("learned_verdict", "weighted_verdict"):
        assert summary[key]["winner"] is None
        assert "NO OPERATING POINT SATISFIED" in summary[key]["verdict"]
    from evaluation.stage10_search_experiments import QUALITY_GUARDRAIL

    assert QUALITY_GUARDRAIL == {"feasibility": 1.0, "mean_gap_pct": 0.10,
                                 "p95_gap_pct": 0.50, "max_gap_pct": 1.00}


# --------------------------------------------------------------------------- #
# 3. the dependency audit and the optimized builder
# --------------------------------------------------------------------------- #
def test_v2_schema_is_unchanged() -> None:
    from transformer.feature_schema import FEATURE_SCHEMA_V2

    assert FEATURE_SCHEMA_V2.version == "v2_static"
    assert FEATURE_SCHEMA_V2.dim == 25
    assert FEATURE_SCHEMA_V2.names[0] == "x_norm"
    assert FEATURE_SCHEMA_V2.names[-1] == "clearance_voxels"


def test_v2_has_no_energy_time_or_mover_dependency() -> None:
    from transformer.feature_schema import (
        FEATURE_DEPENDENCY_V2, FEATURE_SCHEMA_V2, dependency_blocks)

    assert set(FEATURE_DEPENDENCY_V2) == set(FEATURE_SCHEMA_V2.names)
    for forbidden in ("energy_ratio", "time_norm", "reserve_ratio",
                      "mover_count_near", "mover_min_distance_norm",
                      "swept_blocked", "mission_state_code"):
        assert forbidden not in FEATURE_SCHEMA_V2.names

    blocks = dependency_blocks()
    assert len(blocks["query"]) == 7
    assert len(blocks["voxel"]) == 14
    assert len(blocks["heading"]) == 4
    assert blocks["both"] == (), (
        "a feature now couples voxel and heading; the precomputation "
        "decomposition in LearnedHeuristicProvider is no longer valid")


def test_heading_lut_matches_the_authoritative_headings(config, build) -> None:  # noqa: ANN001
    _ck_or_skip()
    pytest.importorskip("torch")
    import math

    from planner.heuristic_provider import LearnedHeuristicProvider
    from planner.node import HEADINGS, HEADING_START

    provider = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=0)
    provider.bind_scenario(build)
    provider.reset(_context(build))
    lut = provider._heading_lut
    columns = provider._col

    assert lut.shape[0] == HEADING_START + 1 == 27
    assert lut[HEADING_START, columns["is_root"]] == 1.0
    assert lut[HEADING_START, columns["heading_x"]] == 0.0
    for index, delta in enumerate(HEADINGS):
        norm = math.sqrt(sum(d * d for d in delta))
        assert lut[index, columns["heading_x"]] == pytest.approx(delta[0] / norm)
        assert lut[index, columns["is_root"]] == 0.0


def test_optimized_builder_is_bit_exact(config, build) -> None:  # noqa: ANN001
    """Features AND predictions, byte for byte, on real search states."""
    _ck_or_skip()
    pytest.importorskip("torch")
    from planner.heuristic_provider import LearnedHeuristicProvider

    old = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=0,
                                   optimized=False)
    new = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=0,
                                   optimized=True)
    for provider in (old, new):
        provider.bind_scenario(build)
        provider.reset(_context(build))
    assert old.optimized is False and new.optimized is True

    states = _states(build, 520)
    for start in range(0, len(states), 26):
        chunk = states[start:start + 26]
        np.testing.assert_array_equal(old._features_v2(chunk),
                                      new._features_v2_fast(chunk))
        np.testing.assert_array_equal(np.asarray(old.h_batch(chunk)),
                                      np.asarray(new.h_batch(chunk)))


def test_optimized_search_is_identical_end_to_end(config, build) -> None:  # noqa: ANN001
    """Same path, same cost, same expansions, same generated states."""
    _ck_or_skip()
    pytest.importorskip("torch")
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import LearnedHeuristicProvider
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    results = {}
    for tag, optimized in (("old", False), ("new", True)):
        provider = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=16384,
                                            optimized=optimized)
        planner = AStar3D.from_config(
            config, voxel_map, obstacles=build.scenario.obstacles,
            state_key_mode="voxel_heading", heuristic_provider=provider)
        provider.bind_scenario(build)
        results[tag] = planner.plan(
            voxel_map.index_to_world(build.start_index),
            voxel_map.index_to_world(build.goal_index),
            payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
            start_energy_wh=None, snap=False, dynamic_mode="ignore")
    old, new = results["old"], results["new"]
    assert old.success == new.success
    assert old.cost == new.cost, "the optimization changed the path cost"
    assert old.expanded_nodes == new.expanded_nodes
    assert old.generated_nodes == new.generated_nodes
    assert old.path == new.path


def test_cache_state_does_not_change_the_search(config, build) -> None:  # noqa: ANN001
    """cache off / LRU 4096 / LRU 65536 must all give the same search."""
    _ck_or_skip()
    pytest.importorskip("torch")
    from planner.astar3d import AStar3D
    from planner.heuristic_provider import LearnedHeuristicProvider
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    outcomes = []
    for cache_size in (0, 4096, 65536):
        provider = LearnedHeuristicProvider(V2_CK, device="cpu",
                                            cache_size=cache_size, optimized=True)
        planner = AStar3D.from_config(
            config, voxel_map, obstacles=build.scenario.obstacles,
            state_key_mode="voxel_heading", heuristic_provider=provider)
        provider.bind_scenario(build)
        result = planner.plan(
            voxel_map.index_to_world(build.start_index),
            voxel_map.index_to_world(build.goal_index),
            payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
            start_energy_wh=None, snap=False, dynamic_mode="ignore")
        outcomes.append((result.success, result.cost, result.expanded_nodes,
                         result.generated_nodes, tuple(result.path)))
    assert outcomes[0] == outcomes[1] == outcomes[2], (
        "cache size changed the search; the cache is not prediction-neutral")


def test_profiling_run_reports_identical_behaviour() -> None:
    path = LOGS / "stage10b_provider_profiling.json"
    if not path.is_file():
        pytest.skip("the Stage 10-B profiling run is not present")
    blob = json.loads(path.read_text(encoding="utf-8"))
    assert blob["identical_scenarios"] == len(blob["rows"]) == 40
    for row in blob["rows"]:
        assert row["identical"] is True
        assert row["old"]["expansions"] == row["new"]["expansions"]
        assert row["old"]["cost"] == row["new"]["cost"]
        assert row["old"]["batch_max"] <= 26


# --------------------------------------------------------------------------- #
# 4. splits and seals
# --------------------------------------------------------------------------- #
def test_stage10b_seed_blocks_are_fresh() -> None:
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, STAGE7_SEED_MAX, block_seeds)

    ranges = sorted(SEED_BLOCKS.values())
    for (a_start, a_stop), (b_start, b_stop) in zip(ranges, ranges[1:]):
        assert a_stop <= b_start, "seed blocks overlap"

    stage7 = {2026 + 7919 * i for i in range(1300)}
    for block in ("stage10b_runtime_profiling", "stage10b_search_validation"):
        assert block in SEED_BLOCKS
        seeds = set(block_seeds(block))
        assert min(seeds) > STAGE7_SEED_MAX
        assert not (seeds & stage7)
        for other in SEED_BLOCKS:
            if other != block:
                assert not (seeds & set(block_seeds(other))), (
                    f"{block} overlaps {other}")


def test_stage10b_validation_is_registered_but_unused() -> None:
    """Pre-registered for 10-B2. Running it now would spend it."""
    from transformer.heuristic_data_generator import SEED_BLOCKS, block_seeds

    start, stop = SEED_BLOCKS["stage10b_search_validation"]
    assert stop - start == 200
    used = set(block_seeds("stage10b_search_validation"))
    for name in ("stage10a_search_validation.jsonl", "stage10a_exact_reference.jsonl",
                 "stage10a_exact_reference_offline.jsonl"):
        path = LOGS / name
        if not path.is_file():
            continue
        seeds = {json.loads(line)["seed"] for line in
                 path.read_text(encoding="utf-8").splitlines() if line.strip()}
        assert not (seeds & used), f"{name} already used Stage 10-B validation seeds"


def test_development_and_final_remain_untouched() -> None:
    from transformer.heuristic_data_generator import block_seeds

    registration = json.loads(
        (ROOT / "data" / "heuristic" / "stage9_manifest.json").read_text(
            encoding="utf-8"))
    assert registration["splits"]["heuristic_final"]["status"] == "sealed_not_generated"
    stage9 = ROOT / "data" / "heuristic" / "stage9"
    for name in ("heuristic_final", "final", "final_test"):
        assert not (stage9 / name).exists()
    assert not (ROOT / "configs" / "stage10_frozen.yaml").exists(), (
        "an operating point was frozen without a guardrail pass")

    from transformer.heuristic_data_generator import stage8_seed

    development = set(block_seeds("stage10_search_development"))
    for path in LOGS.glob("stage10*.jsonl"):
        seeds: set[int] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            # Later stages key their logs on ORDINAL rather than seed. Deriving
            # the seed from the ordinal keeps this check TOTAL: a `.get("seed")`
            # would silently skip those logs, which is the one thing a seal test
            # must never do.
            if "seed" in record:
                seeds.add(record["seed"])
            elif "ordinal" in record:
                seeds.add(stage8_seed(record["ordinal"]))
            else:
                raise AssertionError(
                    f"{path.name} has a record with neither seed nor ordinal, so "
                    "the development-split seal cannot be verified on it")
        assert not (seeds & development), f"{path.name} read the development split"


def test_frozen_upstream_artefacts_unchanged() -> None:
    """Each artefact is compared against the commit that froze IT.

    Stage 10-A's summary was created by commit 9cfbdc4, so diffing it against
    the Stage 9 tag would always report it as added -- a baseline error, not a
    moved file.
    """
    import subprocess

    baselines = {
        "stage9-static-heuristic-corrected": [
            "data/final_test_manifest.json",
            "experiments/checkpoints/STAGE7_CHECKPOINTS.sha256",
            "experiments/checkpoints/STAGE9A_CHECKPOINTS.sha256",
            "experiments/checkpoints/STAGE9A_PRIME_CHECKPOINTS.sha256",
            "data/heuristic/stage9/SHA256SUMS.txt",
        ],
        # Stage 10-A's own results are frozen as of the commit that produced them.
        "9cfbdc4": [
            "experiments/logs/stage10a_validation_summary.json",
            "experiments/logs/stage10a_pareto_analysis.json",
            "experiments/logs/stage10a_systems_profiling.json",
        ],
    }
    for baseline, paths in baselines.items():
        changed = subprocess.run(
            ["git", "diff", "--name-only", baseline, "HEAD", "--", *paths],
            cwd=ROOT, capture_output=True, text=True)
        if changed.returncode == 0:
            assert not changed.stdout.strip(), (
                f"a file frozen at {baseline} moved: {changed.stdout}")


def test_cost_weights_unchanged(config) -> None:  # noqa: ANN001
    from planner.astar3d import CostWeights

    weights = CostWeights.from_config(config["planner"]["common"]["cost"])
    assert weights.w_turn == pytest.approx(0.05)
    assert weights.w_energy == 1.0
    assert weights.w_time == pytest.approx(0.2)
    assert weights.w_risk == pytest.approx(0.4)
