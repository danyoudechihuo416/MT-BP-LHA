"""Stage 8.5: the corrected search state, and the protocol Stage 9 is frozen to.

Two things are being defended here.

The first is a correctness correction: `SearchNode.key` had no incoming heading
while `w_turn > 0`, so the search closed genuinely different states as one. The
tests pin both halves of that -- the legacy behaviour, so it stays reproducible,
and the corrected behaviour, so it stays correct.

The second is a pre-registration. Stage 9's splits, its seed blocks and its
sealed final set are written down before any of them exists, and the tests here
are what make that binding rather than aspirational.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STAGE9_MANIFEST = ROOT / "data" / "heuristic" / "stage9_manifest.json"


@pytest.fixture(scope="module")
def small_config() -> dict:
    """A small city, so a full-state enumeration is actually enumerable."""
    import copy

    import yaml

    cfg = yaml.safe_load(
        (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["data_generation"]["heuristic"]["map_size"] = 150.0
    cfg["data_generation"]["heuristic"]["reverse_budget"] = 400_000
    return cfg


@pytest.fixture(scope="module")
def build(small_config):  # noqa: ANN001, ANN201
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, build_scenario, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]
    return build_scenario(small_config, stage8_seed(start), stage8)


# --------------------------------------------------------------------------- #
# 1. the two keys, and what distinguishes them
# --------------------------------------------------------------------------- #
def test_legacy_key_is_unchanged() -> None:
    """The Stage-4 key must keep its exact shape and contents.

    Every published Stage-4 expansion count came from it. If this changes, those
    numbers stop being reproducible and the roadmap has quietly rewritten
    history.
    """
    from uav.uav_state import MissionState
    from planner.node import SearchNode

    node = SearchNode(index=(3, 4, 5), mission_state=MissionState.DELIVERY)
    assert node.key == (3, 4, 5, 0, 0, 0)
    assert len(node.key) == 6


def test_heading_key_extends_rather_than_replaces() -> None:
    from uav.uav_state import MissionState
    from planner.node import HEADING_START, SearchNode

    parent = SearchNode(index=(3, 4, 5), mission_state=MissionState.DELIVERY)
    child = SearchNode(index=(4, 4, 5), mission_state=MissionState.DELIVERY,
                       parent=parent)
    assert child.heading_key[:6] == child.key
    assert len(child.heading_key) == 7
    assert parent.heading_key[-1] == HEADING_START, (
        "a node with no parent must occupy the distinct START state")


def test_same_voxel_different_heading_are_different_states() -> None:
    """The whole point of the correction, at the level of the key itself."""
    from uav.uav_state import MissionState
    from planner.node import SearchNode

    here = (5, 5, 5)
    from_west = SearchNode(index=here, mission_state=MissionState.DELIVERY,
                           parent=SearchNode(index=(4, 5, 5),
                                             mission_state=MissionState.DELIVERY))
    from_south = SearchNode(index=here, mission_state=MissionState.DELIVERY,
                            parent=SearchNode(index=(5, 4, 5),
                                              mission_state=MissionState.DELIVERY))
    assert from_west.key == from_south.key, "legacy must still merge them"
    assert from_west.heading_key != from_south.heading_key, (
        "the corrected key must separate them")


def test_start_heading_is_not_one_of_the_26_directions() -> None:
    from planner.node import HEADINGS, HEADING_START, heading_index

    assert HEADING_START == 26 == len(HEADINGS)
    assert HEADING_START not in {heading_index(d) for d in HEADINGS}
    assert heading_index(None) == HEADING_START
    # The ordering is written into every Stage 8 shard's `heading` column.
    assert HEADINGS[0] == (-1, -1, -1) and HEADINGS[-1] == (1, 1, 1)


def test_the_generator_and_the_planner_share_one_heading_table() -> None:
    """Two orderings that agree today are one edit from disagreeing."""
    from planner import node as planner_node
    from transformer import heuristic_data_generator as generator

    assert generator.HEADINGS is planner_node.HEADINGS
    assert generator.HEADING_NONE == planner_node.HEADING_START


def test_key_modes_are_declared_and_validated(small_config) -> None:
    from planner.astar3d import STATE_KEY_MODES, AStar3D
    from environment import CityGenerator

    assert STATE_KEY_MODES == (
        "legacy_voxel", "voxel_heading", "voxel_heading_timebin")
    scenario = CityGenerator.from_config(small_config).generate(seed=101_010_101)
    with pytest.raises(ValueError, match="state_key_mode"):
        AStar3D.from_config(small_config, scenario.voxel_map,
                            state_key_mode="whatever")


# --------------------------------------------------------------------------- #
# 2. behaviour: the two keys agree iff the turn penalty is off
# --------------------------------------------------------------------------- #
def _plan(cfg, build, mode, **kwargs):  # noqa: ANN001, ANN202
    from planner.astar3d import AStar3D
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    planner = AStar3D.from_config(cfg, voxel_map, obstacles=build.scenario.obstacles,
                                  state_key_mode=mode, **kwargs)
    return planner.plan(
        voxel_map.index_to_world(build.start_index),
        voxel_map.index_to_world(build.goal_index),
        payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
        start_energy_wh=None, snap=False, dynamic_mode="ignore",
    )


def test_both_keys_agree_when_the_turn_penalty_is_zero(small_config) -> None:
    """With `w_turn = 0` the heading stops being part of the state.

    This is the control: it shows the divergence measured elsewhere is caused by
    the turn term specifically, not by some unrelated difference between the two
    code paths.
    """
    import copy

    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, build_scenario, stage8_seed)

    cfg = copy.deepcopy(small_config)
    cfg["planner"]["common"]["cost"]["w_turn"] = 0.0
    stage8 = Stage8Config.from_config(cfg)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]

    compared = 0
    for offset in range(4):
        build = build_scenario(cfg, stage8_seed(start + offset), stage8)
        legacy = _plan(cfg, build, "legacy_voxel")
        heading = _plan(cfg, build, "voxel_heading")
        if not (legacy.success and heading.success):
            continue
        assert heading.cost == pytest.approx(legacy.cost, rel=1e-12), (
            f"seed {build.seed}: the keys disagree at w_turn = 0, so something "
            "other than the turn penalty differs between them")
        compared += 1
    assert compared >= 2


def test_heading_key_matches_the_exact_reference(small_config) -> None:
    """The claim Stage 8.5 rests on: corrected A* == exact reverse Dijkstra.

    Two independent implementations -- a forward best-first search and a backward
    label-correcting one -- over the same state space, agreeing to 1e-9. If this
    fails, the correction is wrong and Stage 9 must not start.
    """
    from evaluation.stage85_state_consistency import COST_TOLERANCE
    from planner.node import HEADING_START
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, build_scenario, reverse_cost_to_go, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    assert small_config["planner"]["common"]["cost"]["w_turn"] > 0.0
    start, _ = SEED_BLOCKS["stage85_diagnostic"]

    compared = 0
    for offset in range(5):
        build = build_scenario(small_config, stage8_seed(start + offset), stage8)
        labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
        exact = labels.get((*build.start_index, HEADING_START))
        result = _plan(small_config, build, "voxel_heading")
        if exact is None or not result.success:
            continue
        assert result.cost == pytest.approx(exact, abs=COST_TOLERANCE), (
            f"seed {build.seed}: corrected A* {result.cost} vs exact {exact}")
        compared += 1
    assert compared >= 3, "too few comparable scenarios to conclude anything"


def test_legacy_is_never_cheaper_than_the_exact_optimum(small_config) -> None:
    """Legacy may be worse than optimal. It must never be better."""
    from evaluation.stage85_state_consistency import COST_TOLERANCE
    from planner.node import HEADING_START
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, build_scenario, reverse_cost_to_go, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]
    for offset in range(5):
        build = build_scenario(small_config, stage8_seed(start + offset), stage8)
        labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
        exact = labels.get((*build.start_index, HEADING_START))
        result = _plan(small_config, build, "legacy_voxel")
        if exact is None or not result.success:
            continue
        assert result.cost >= exact - COST_TOLERANCE, (
            f"seed {build.seed}: legacy found {result.cost}, cheaper than the "
            f"supposed optimum {exact} -- the reference is wrong")


# --------------------------------------------------------------------------- #
# 3. full-state exactness of the reverse search (section 5)
# --------------------------------------------------------------------------- #
def test_the_diagnostic_scenario_has_the_features_the_proof_needs(build) -> None:
    """An exactness proof on a degenerate map proves nothing."""
    voxel_map = build.scenario.voxel_map
    checker = build.planner.constraints

    assert build.planner.weights.w_turn > 0.0, "no turn cost: the graph is undirected"

    wind = np.asarray(voxel_map.wind, dtype=np.float64)
    assert wind.size, "no wind field"
    spread = float(np.std(wind.reshape(-1, wind.shape[-1]), axis=0).max())
    assert spread > 1e-6, "the wind field is uniform, so the graph is symmetric"
    mean = wind.reshape(-1, wind.shape[-1]).mean(axis=0)
    assert abs(float(mean[0])) > 1e-6 or abs(float(mean[1])) > 1e-6, (
        "the wind has no net direction: cost a->b would equal cost b->a")

    assert len(build.scenario.obstacles) > 0, "no dynamic obstacle in the scenario"
    assert 0.0 < checker.flyable_ratio < 1.0, "the map is empty or solid"


def test_reverse_and_forward_dijkstra_agree_on_every_probed_state(build) -> None:
    """One reverse pass vs a forward Dijkstra per state, on a directed graph.

    Reverse Dijkstra is only obviously correct on an undirected graph. Here the
    graph is directed twice over -- wind makes a->b cost differently from b->a,
    and the turn penalty makes the cost of an edge depend on the previous one --
    so the implementation is checked against the slow, unarguable method.
    """
    from evaluation.stage85_state_consistency import enumerate_reverse_exactness
    from planner.node import HEADING_START
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
    assert labels, "the reverse search settled nothing"

    rng = np.random.default_rng(20260808)
    keys = list(labels)
    probes = [keys[int(i)] for i in rng.permutation(len(keys))[:60]]
    # Guarantee the two special cases are probed, not left to the shuffle.
    probes.append((*build.start_index, HEADING_START))
    multi = [k for k in keys if k[:3] == probes[0][:3]][:3]
    probes.extend(multi)
    assert len({k[3] for k in multi}) > 1 or len(multi) < 2, (
        "expected several headings into the same voxel")

    report = enumerate_reverse_exactness(build, labels, probes)
    assert not report["mismatches"], (
        f"{len(report['mismatches'])} states disagree, worst "
        f"{report['max_abs_error']:.3e}: {report['mismatches'][:3]}")
    assert not report["reachability_disagreements"], (
        f"reverse and forward disagree about reachability: "
        f"{report['reachability_disagreements'][:3]}")
    assert report["reachable_checked"] >= 20


def test_unreachable_states_agree_in_both_directions(build) -> None:
    """A voxel inside a building is unreachable from both ends, and stays absent."""
    from evaluation.stage85_state_consistency import enumerate_reverse_exactness
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
    checker = build.planner.constraints
    voxel_map = build.scenario.voxel_map
    nx, ny, nz = voxel_map.shape[:3]

    blocked = []
    for x in range(1, nx - 1):
        for y in range(1, ny - 1):
            for z in range(1, nz - 1):
                if not checker.is_flyable_fast(x, y, z):
                    blocked.append((x, y, z, 0))
                if len(blocked) >= 8:
                    break
            if len(blocked) >= 8:
                break
        if len(blocked) >= 8:
            break
    if not blocked:
        pytest.skip("this map draw has no blocked interior voxel")

    for state in blocked:
        assert state not in labels, (
            "the reverse search settled a state inside an obstacle")
    report = enumerate_reverse_exactness(build, labels, blocked)
    assert report["unreachable_both"] == len(blocked)
    assert not report["reachability_disagreements"]


# --------------------------------------------------------------------------- #
# 4. the time-bin candidate (section 6)
# --------------------------------------------------------------------------- #
def test_time_bin_key_separates_states_by_arrival_time(small_config) -> None:
    """The candidate key does what it claims; whether it is worth it is separate."""
    from planner.astar3d import AStar3D
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, build_scenario, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]
    build = build_scenario(small_config, stage8_seed(start), stage8)
    planner = AStar3D.from_config(
        small_config, build.scenario.voxel_map, obstacles=build.scenario.obstacles,
        state_key_mode="voxel_heading_timebin", state_time_bin_s=5.0)
    assert planner.state_time_bin_s == 5.0
    with pytest.raises(ValueError, match="state_time_bin_s"):
        AStar3D.from_config(small_config, build.scenario.voxel_map,
                            state_key_mode="voxel_heading_timebin",
                            state_time_bin_s=0.0)


def test_time_bin_default_matches_the_dynamic_slice(small_config) -> None:
    """A state bin and an occupancy slice should mean the same interval.

    If they differ, a state can be closed at a time bin that straddles two
    occupancy slices, which is a subtler version of the very bug the time key
    exists to fix.
    """
    astar = small_config["planner"]["astar"]
    common = small_config["planner"]["common"]
    assert astar["state_time_bin_s"] == common["dynamic_slice_s"]


# --------------------------------------------------------------------------- #
# 5. what must not have changed
# --------------------------------------------------------------------------- #
def test_cost_weights_are_unchanged(small_config) -> None:
    from planner.astar3d import CostWeights

    weights = CostWeights.from_config(
        small_config["planner"]["common"]["cost"])
    assert weights.w_distance == 0.0
    assert weights.w_energy == 1.0
    assert weights.w_time == pytest.approx(0.2)
    assert weights.w_risk == pytest.approx(0.4)
    assert weights.w_turn == pytest.approx(0.05), (
        "w_turn changed -- Stage 8's labels and Stage 8.5's whole argument "
        "depend on it being non-zero and on this value")


def test_default_key_mode_is_still_legacy(small_config) -> None:
    """Stage 8.5 adds a corrected mode; it does not silently switch to it.

    Flipping the default would change Stage-4 baseline numbers for every existing
    caller without anyone asking. Stage 9 and 10 opt in explicitly.
    """
    from planner.astar3d import AStar3D
    from environment import CityGenerator

    assert small_config["planner"]["astar"]["state_key_mode"] == "legacy_voxel"
    scenario = CityGenerator.from_config(small_config).generate(seed=101_010_101)
    planner = AStar3D.from_config(small_config, scenario.voxel_map)
    assert planner.state_key_mode == "legacy_voxel"


def test_stage7_frozen_files_are_untouched() -> None:
    """Stage 8.5 may not disturb a sealed result, however indirectly."""
    import hashlib
    import subprocess

    manifest = json.loads(
        (ROOT / "data" / "final_test_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "evaluated_once"
    assert manifest["evaluated"] is True

    shard = ROOT / "data" / "final_test" / "test" / "shard_00000.npz"
    if shard.is_file():
        digest = hashlib.sha256(shard.read_bytes()).hexdigest()
        assert digest == manifest["generation"]["shard_sha256"]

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
        assert not changed.stdout.strip(), (
            f"Stage 7 frozen files changed since stage7-complete:\n{changed.stdout}")


# --------------------------------------------------------------------------- #
# 6. seeds and the Stage 9 pre-registration
# --------------------------------------------------------------------------- #
def test_stage8_seed_blocks_do_not_overlap() -> None:
    from transformer.heuristic_data_generator import SEED_BLOCKS

    ranges = sorted(SEED_BLOCKS.values())
    for (a_start, a_stop), (b_start, b_stop) in zip(ranges, ranges[1:]):
        assert a_stop <= b_start, (
            f"blocks [{a_start},{a_stop}) and [{b_start},{b_stop}) overlap")


def test_stage9_seeds_avoid_stage7_and_the_stage8_pilot() -> None:
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, STAGE7_SEED_MAX, block_seeds, stage8_seed)

    stage7 = {2026 + 7919 * i for i in range(1300)}
    pilot = set(block_seeds("pilot", 200))
    for block in ("stage9_train", "stage9_val", "stage9_development",
                  "stage9_heuristic_final", "stage85_diagnostic"):
        start, stop = SEED_BLOCKS[block]
        sample = {stage8_seed(i) for i in range(start, min(stop, start + 500))}
        assert min(sample) > STAGE7_SEED_MAX
        assert not (sample & stage7), f"{block} collides with a Stage 7 seed"
        assert not (sample & pilot), f"{block} collides with the Stage 8 pilot"


def test_stage9_manifest_is_pre_registered_and_final_is_sealed() -> None:
    assert STAGE9_MANIFEST.is_file(), "the Stage 9 pre-registration is missing"
    manifest = json.loads(STAGE9_MANIFEST.read_text(encoding="utf-8"))

    assert manifest["status"] == "pre_registered"
    assert manifest["splits"]["train"]["scenarios"] == 3200
    assert manifest["splits"]["val"]["scenarios"] == 400
    assert manifest["splits"]["development"]["scenarios"] == 400
    assert manifest["splits"]["heuristic_final"]["scenarios"] == 500
    assert manifest["splits"]["heuristic_final"]["status"] == "sealed_not_generated"
    assert manifest["totals"]["training_pool_node_samples"] == 200_000


def test_the_sealed_heuristic_final_split_does_not_exist_on_disk() -> None:
    """Pre-registered means pre-registered. Nothing may have been generated."""
    root = ROOT / "data" / "heuristic"
    for name in ("heuristic_final", "final", "final_test"):
        assert not (root / name).exists(), (
            f"{root / name} exists -- the sealed split was generated")

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        pilot = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "heuristic_final" not in pilot["splits"]


def test_stage9_supervision_and_loss_policy_are_frozen() -> None:
    manifest = json.loads(STAGE9_MANIFEST.read_text(encoding="utf-8"))
    policy = manifest["supervision_policy"]
    assert policy["stage9_a"]["optimality_known"] is True
    assert policy["stage9_b"]["optimality_known"] is False
    assert "never called ground truth" in policy["stage9_b"]["rule"]

    loss = manifest["loss_policy"]
    assert "SmoothL1" in loss["form"] and "ReLU" in loss["form"]
    assert loss["admissibility"].startswith("NOT guaranteed")
    for metric in ("mae", "rmse", "overestimate_rate",
                   "mean_positive_overestimate", "p95_positive_overestimate"):
        assert metric in loss["report_metrics"]
    for metric in ("expansions", "runtime", "path_cost", "optimality_gap",
                   "feasibility"):
        assert metric in loss["stage10_search_metrics"]

    assert manifest["state_key"]["authoritative_static"] == "voxel_heading"


# --------------------------------------------------------------------------- #
# 7. diversity and generation
# --------------------------------------------------------------------------- #
def test_diversity_sweep_ranges_come_from_config_and_span_more_than_the_pilot(
    small_config,
) -> None:
    from transformer.heuristic_data_generator import DiversitySweep

    sweep = DiversitySweep.from_config(
        small_config["data_generation"]["heuristic"])
    assert sweep.enabled is False, "the pilot must remain reproducible by default"
    # The pilot's 300 m must be inside the range and must not be the whole of it.
    # Not "strictly below 300": smaller cities stop being meaningful search
    # problems, so the span is upward.
    assert sweep.map_size[0] <= 300.0 < sweep.map_size[1], (
        "the map-size sweep does not span more than the pilot's 300 m")
    assert sweep.map_size[1] >= 2.0 * sweep.map_size[0], (
        "the map-size sweep covers less than a factor of two")
    assert sweep.payload_kg[0] < 2.0 < sweep.payload_kg[1], (
        "the payload sweep does not span more than the pilot's 2 kg")
    for name in ("fill_ratio", "wind_speed", "start_goal_fraction",
                 "battery_margin"):
        low, high = getattr(sweep, name)
        assert high > low, f"{name} is not a real range"


def test_sweep_draws_are_a_pure_function_of_the_seed(small_config) -> None:
    import copy

    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, build_scenario, stage8_seed)

    cfg = copy.deepcopy(small_config)
    cfg["data_generation"]["heuristic"]["vary"]["enabled"] = True
    stage8 = Stage8Config.from_config(cfg)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]

    first = build_scenario(cfg, stage8_seed(start + 7), stage8)
    second = build_scenario(cfg, stage8_seed(start + 7), stage8)
    assert first.parameters == second.parameters
    assert first.parameters["swept"] is True
    other = build_scenario(cfg, stage8_seed(start + 8), stage8)
    assert other.parameters != first.parameters, (
        "two different seeds drew identical parameters")


def test_multiprocessing_is_deterministic(small_config) -> None:
    """1 worker and N workers must produce identical arrays, in identical order.

    Determinism is not a nice-to-have here: the shard hashes go into the Stage 9
    manifest, and a dataset whose contents depend on how many cores the machine
    had is not reproducible by anyone else.
    """
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, generate_scenarios, shard_fingerprint,
        stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]
    seeds = [stage8_seed(start + 20 + i) for i in range(4)]

    single, _ = generate_scenarios(small_config, seeds, stage8, workers=1)
    parallel, _ = generate_scenarios(small_config, seeds, stage8, workers=2)

    assert len(single) == len(parallel) == len(seeds)
    for i, (a, b) in enumerate(zip(single, parallel)):
        assert shard_fingerprint(a) == shard_fingerprint(b), (
            f"scenario {i} ({seeds[i]}) differs between 1 and 2 workers")
    # Order follows `seeds`, not completion.
    for i, seed in enumerate(seeds):
        assert int(parallel[i]["scenario_seed"][0]) == seed


def test_worker_count_does_not_change_shard_order(small_config) -> None:
    from transformer.heuristic_data_generator import (
        SEED_BLOCKS, Stage8Config, generate_scenarios, shard_fingerprint,
        stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    start, _ = SEED_BLOCKS["stage85_diagnostic"]
    seeds = [stage8_seed(start + 30 + i) for i in range(4)]

    def merged(workers: int) -> str:
        blocks, _ = generate_scenarios(small_config, seeds, stage8, workers=workers)
        return shard_fingerprint({
            key: np.concatenate([b[key] for b in blocks], axis=0)
            for key in blocks[0]
        })

    assert merged(1) == merged(3)
