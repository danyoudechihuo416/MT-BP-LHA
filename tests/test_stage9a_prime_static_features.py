"""Stage 9-A': the static causal feature schema, and why each input left.

The claim under test is narrow and checkable: for a FEASIBLE Tier-A state, the
exact cost-to-go does not depend on remaining energy, reserve or arrival time.
Everything else here follows from that -- which features may be dropped, why the
cache identity collapses, and why a v1 checkpoint must never load under v2.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STAGE9 = ROOT / "data" / "heuristic" / "stage9"
V1_CK = ROOT / "experiments" / "checkpoints" / "stage9a_lambda00_heuristic_best.pt"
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
    scenario = build_scenario(config, block_seeds("stage10_search_validation", 1)[0],
                              stage8)
    scenario.planner.constraints.disable_dynamic()
    return scenario


# --------------------------------------------------------------------------- #
# 1. pricing variables vs feasibility variables
# --------------------------------------------------------------------------- #
def test_exact_cost_to_go_cannot_depend_on_energy_or_time_by_construction() -> None:
    """The strongest form of the argument: the solver never receives them."""
    import inspect

    from transformer.heuristic_data_generator import reverse_cost_to_go

    parameters = set(inspect.signature(reverse_cost_to_go).parameters)
    assert not ({"remaining_energy", "energy", "time_s", "t0", "reserve"}
                & parameters), (
        "the exact solver grew an energy or time argument; the Tier-A "
        "independence argument would need re-deriving")
    assert parameters <= {"build", "budget", "dynamic_mode"}


def test_remaining_energy_does_not_change_a_feasible_remaining_cost(config, build) -> None:  # noqa: ANN001
    """Same query, different battery: identical cost while feasible."""
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    start = voxel_map.index_to_world(build.start_index)
    goal = voxel_map.index_to_world(build.goal_index)

    def run(energy, reserve):  # noqa: ANN001, ANN202
        return build.planner.plan(
            start, goal, payload_weight=build.payload_kg,
            mission_state=MissionState.DELIVERY, start_energy_wh=energy,
            reserve_energy_wh=reserve, snap=False, dynamic_mode="ignore")

    unbounded = run(None, 0.0)
    if not unbounded.success:
        pytest.skip("no route between the drawn endpoints")

    costs = []
    for factor in (1.2, 2.0, 5.0):
        result = run(build.reserve_wh + factor * unbounded.energy_wh,
                     build.reserve_wh)
        assert result.success, "a battery above the route cost was refused"
        costs.append(result.cost)
    for cost in costs:
        assert cost == pytest.approx(unbounded.cost, rel=1e-12), (
            "remaining energy re-priced a feasible route; it is supposed to be "
            "a feasibility variable only")


def test_reserve_does_not_change_a_feasible_remaining_cost(config, build) -> None:  # noqa: ANN001
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    start = voxel_map.index_to_world(build.start_index)
    goal = voxel_map.index_to_world(build.goal_index)
    baseline = build.planner.plan(
        start, goal, payload_weight=build.payload_kg,
        mission_state=MissionState.DELIVERY, start_energy_wh=None, snap=False,
        dynamic_mode="ignore")
    if not baseline.success:
        pytest.skip("no route between the drawn endpoints")

    for reserve in (0.0, 50.0, 104.0):
        result = build.planner.plan(
            start, goal, payload_weight=build.payload_kg,
            mission_state=MissionState.DELIVERY,
            start_energy_wh=reserve + 10.0 * baseline.energy_wh,
            reserve_energy_wh=reserve, snap=False, dynamic_mode="ignore")
        assert result.success
        assert result.cost == pytest.approx(baseline.cost, rel=1e-12)


def test_departure_time_does_not_change_a_static_remaining_cost(config, build) -> None:  # noqa: ANN001
    """Under static geometry the step cost has no time term, so t0 is inert."""
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    start = voxel_map.index_to_world(build.start_index)
    goal = voxel_map.index_to_world(build.goal_index)
    costs = []
    for t0 in (0.0, 45.0, 300.0):
        result = build.planner.plan(
            start, goal, payload_weight=build.payload_kg,
            mission_state=MissionState.DELIVERY, start_energy_wh=None,
            snap=False, t0=t0, dynamic_mode="ignore")
        if not result.success:
            pytest.skip("no route between the drawn endpoints")
        costs.append(result.cost)
    assert costs[0] == pytest.approx(costs[1], rel=1e-12)
    assert costs[0] == pytest.approx(costs[2], rel=1e-12)


def test_energy_does_change_feasibility(config, build) -> None:  # noqa: ANN001
    """The other half: it is a feasibility variable, not an inert one."""
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    start = voxel_map.index_to_world(build.start_index)
    goal = voxel_map.index_to_world(build.goal_index)
    unbounded = build.planner.plan(
        start, goal, payload_weight=build.payload_kg,
        mission_state=MissionState.DELIVERY, start_energy_wh=None, snap=False,
        dynamic_mode="ignore")
    if not unbounded.success:
        pytest.skip("no route between the drawn endpoints")
    starved = build.planner.plan(
        start, goal, payload_weight=build.payload_kg,
        mission_state=MissionState.DELIVERY,
        start_energy_wh=build.reserve_wh + 0.05 * unbounded.energy_wh,
        reserve_energy_wh=build.reserve_wh, snap=False, dynamic_mode="ignore")
    assert not starved.success, (
        "energy must still gate feasibility -- dropping it from the FEATURES "
        "does not mean dropping it from the CONSTRAINTS")


# --------------------------------------------------------------------------- #
# 2. the schema itself
# --------------------------------------------------------------------------- #
def test_v2_excludes_every_confirmed_non_causal_feature() -> None:
    from transformer.feature_schema import (
        DROPPED_V2, FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2)

    assert FEATURE_SCHEMA_V1.dim == 32
    assert FEATURE_SCHEMA_V2.dim == 25
    for name in ("energy_ratio", "reserve_ratio", "time_norm",
                 "mission_state_code", "mover_count_near",
                 "mover_min_distance_norm", "swept_blocked"):
        assert name not in FEATURE_SCHEMA_V2.names, f"{name} survived into v2"
        assert name in DROPPED_V2, f"{name} was dropped without a written reason"
        assert len(DROPPED_V2[name]) > 80, f"{name}'s reason is not a reason"
    # Every dropped name must be a real v1 feature, and nothing else may vanish.
    assert set(DROPPED_V2) <= set(FEATURE_SCHEMA_V1.names)
    assert (set(FEATURE_SCHEMA_V1.names) - set(FEATURE_SCHEMA_V2.names)
            == set(DROPPED_V2))


def test_mover_features_were_dropped_on_solver_semantics(config, build) -> None:  # noqa: ANN001
    """Not because of the cache: the Tier-A solver never saw a mover.

    `reverse_cost_to_go` refuses any time-dependent view, and the labels were
    generated with `dynamic_mode='ignore'`, so no mover can have influenced a
    Tier-A target. That -- not the hit rate -- is the reason.
    """
    from transformer.feature_schema import drop_reason
    from transformer.heuristic_data_generator import reverse_cost_to_go

    with pytest.raises(ValueError, match="time-free"):
        reverse_cost_to_go(build, budget=1000, dynamic_mode="time_indexed")

    for name in ("mover_count_near", "mover_min_distance_norm"):
        reason = drop_reason(name)
        assert "NON-CAUSAL" in reason
        assert "ignore" in reason or "SOLVER" in reason


def test_payload_ratio_was_broken_in_v1_and_is_causal_in_v2() -> None:
    """The payload-sensitive model had no payload input. v2 restores it."""
    if not (STAGE9 / "manifest.json").is_file():
        pytest.skip("the Stage 9-A dataset is not present in this checkout")
    from transformer.feature_schema import (
        FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, payload_capacity_from_config,
        project_v1_to_v2)
    from transformer.stage9_dataset import Stage9Dataset

    import yaml

    cfg = yaml.safe_load(
        (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    capacity = payload_capacity_from_config(cfg)

    data = Stage9Dataset(STAGE9, "val")
    mask = data.reachable_mask
    v1 = data.model_inputs()[mask]
    payload = np.asarray(data.arrays["payload"], dtype=np.float32)[mask]

    old = v1[:, FEATURE_SCHEMA_V1.index("payload_ratio")]
    assert float(old.var()) == pytest.approx(0.0, abs=1e-12), (
        "v1 payload_ratio was supposed to be the constant 1.0 bug")
    assert payload.std() > 0.5, "the payload column itself does vary"

    v2 = project_v1_to_v2(v1, payload, capacity)
    new = v2[:, FEATURE_SCHEMA_V2.index("payload_ratio")]
    assert float(new.var()) > 1e-3, "v2 payload_ratio is still constant"
    np.testing.assert_allclose(new, payload / capacity, rtol=1e-6)
    assert new.max() <= 1.0 + 1e-6 and new.min() >= 0.0


def test_projection_preserves_every_kept_column_and_the_target() -> None:
    if not (STAGE9 / "manifest.json").is_file():
        pytest.skip("the Stage 9-A dataset is not present in this checkout")
    from transformer.feature_schema import (
        FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, project_v1_to_v2)
    from transformer.stage9_dataset import Stage9Dataset

    data = Stage9Dataset(STAGE9, "val")
    mask = data.reachable_mask
    v1 = data.model_inputs()[mask]
    payload = np.asarray(data.arrays["payload"], dtype=np.float32)[mask]
    before_target = np.asarray(data.arrays["target_cost_to_go"]).copy()
    before_seed = np.asarray(data.arrays["scenario_seed"]).copy()

    v2 = project_v1_to_v2(v1, payload, 5.0)
    for name in FEATURE_SCHEMA_V2.names:
        if name == "payload_ratio":
            continue
        np.testing.assert_array_equal(
            v2[:, FEATURE_SCHEMA_V2.index(name)],
            v1[:, FEATURE_SCHEMA_V1.index(name)],
            err_msg=f"projection altered {name}")
    np.testing.assert_array_equal(data.arrays["target_cost_to_go"], before_target)
    np.testing.assert_array_equal(data.arrays["scenario_seed"], before_seed)


# --------------------------------------------------------------------------- #
# 3. schema binding
# --------------------------------------------------------------------------- #
def test_a_v1_checkpoint_cannot_be_loaded_as_v2() -> None:
    torch = pytest.importorskip("torch")
    if not V1_CK.is_file():
        pytest.skip("the v1 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider

    provider = LearnedHeuristicProvider(V1_CK, device="cpu")
    assert provider.schema_version == "v1"
    assert provider.network_config.input_dim == 32

    blob = torch.load(V1_CK, map_location="cpu", weights_only=False)
    assert blob.get("feature_schema_version", "v1") == "v1"


def test_a_v2_checkpoint_declares_and_validates_its_schema() -> None:
    pytest.importorskip("torch")
    if not V2_CK.is_file():
        pytest.skip("the v2 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider
    from transformer.feature_schema import FEATURE_SCHEMA_V2

    provider = LearnedHeuristicProvider(V2_CK, device="cpu")
    assert provider.schema_version == FEATURE_SCHEMA_V2.version
    assert provider.network_config.input_dim == FEATURE_SCHEMA_V2.dim == 25
    assert tuple(provider.input_names) == FEATURE_SCHEMA_V2.names


def test_a_mismatched_schema_fails_loudly(tmp_path) -> None:  # noqa: ANN001
    torch = pytest.importorskip("torch")
    if not V2_CK.is_file():
        pytest.skip("the v2 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider

    blob = torch.load(V2_CK, map_location="cpu", weights_only=False)
    tampered = dict(blob)
    tampered["input_names"] = list(blob["input_names"])[:-1] + ["not_a_feature"]
    path = tmp_path / "tampered.pt"
    torch.save(tampered, path)
    with pytest.raises(ValueError, match="names do not match"):
        LearnedHeuristicProvider(path, device="cpu")

    tampered2 = dict(blob)
    tampered2["feature_schema_version"] = "v99"
    path2 = tmp_path / "tampered2.pt"
    torch.save(tampered2, path2)
    with pytest.raises(ValueError, match="unknown feature schema"):
        LearnedHeuristicProvider(path2, device="cpu")


# --------------------------------------------------------------------------- #
# 4. one schema source for training and deployment
# --------------------------------------------------------------------------- #
def test_deployment_builder_matches_the_training_projection(config, build) -> None:  # noqa: ANN001
    """The defect that started Stage 9-A' must be impossible by construction."""
    pytest.importorskip("torch")
    if not V2_CK.is_file():
        pytest.skip("the v2 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider, QueryContext
    from transformer.feature_schema import (
        FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, project_v1_to_v2)
    from transformer.heuristic_data_generator import build_features

    provider = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=0)
    provider.bind_scenario(build)
    provider.reset(QueryContext(
        goal=build.goal_index, home=build.home_index, mass=build.mass,
        payload_kg=build.payload_kg, mission_state_code=0,
        battery_capacity_wh=build.battery_capacity_wh, reserve_wh=build.reserve_wh,
        voxel_map=build.scenario.voxel_map, checker=build.planner.constraints,
        scenario=build.scenario))

    rng = np.random.default_rng(11)
    flyable = np.argwhere(build.planner.constraints.flyable)
    for i in rng.permutation(len(flyable))[:30]:
        index = tuple(int(v) for v in flyable[i])
        heading = int(rng.integers(0, 27))
        deployed = provider._features_v2([(index, heading, float("inf"), 0.0)])[0]

        state, goal, env = build_features(build, index, heading, float("inf"),
                                          0.0, 2)
        v1_row = np.concatenate([state, goal, env[-9:]]).astype(np.float32)[None, :]
        projected = project_v1_to_v2(
            v1_row, np.array([build.payload_kg], dtype=np.float32),
            provider.payload_capacity)[0]
        np.testing.assert_array_equal(deployed, projected)


def test_v2_prediction_ignores_energy_and_time(config, build) -> None:  # noqa: ANN001
    pytest.importorskip("torch")
    if not V2_CK.is_file():
        pytest.skip("the v2 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider, QueryContext

    provider = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=0)
    provider.bind_scenario(build)
    provider.reset(QueryContext(
        goal=build.goal_index, home=build.home_index, mass=build.mass,
        payload_kg=build.payload_kg, mission_state_code=0,
        battery_capacity_wh=build.battery_capacity_wh, reserve_wh=build.reserve_wh,
        voxel_map=build.scenario.voxel_map, checker=build.planner.constraints,
        scenario=build.scenario))

    rng = np.random.default_rng(12)
    flyable = np.argwhere(build.planner.constraints.flyable)
    states = [(tuple(int(v) for v in flyable[i]), int(rng.integers(0, 27)))
              for i in rng.permutation(len(flyable))[:40]]

    empty = provider.h_batch([(s, h, 110.0, 0.0) for s, h in states])
    full = provider.h_batch([(s, h, 520.0, 250.0) for s, h in states])
    unbounded = provider.h_batch([(s, h, float("inf"), 999.0) for s, h in states])
    np.testing.assert_array_equal(empty, full)
    np.testing.assert_array_equal(empty, unbounded)


# --------------------------------------------------------------------------- #
# 5. cache identity under v2
# --------------------------------------------------------------------------- #
def test_v2_cache_key_collapses_to_voxel_and_heading(config, build) -> None:  # noqa: ANN001
    pytest.importorskip("torch")
    if not V2_CK.is_file():
        pytest.skip("the v2 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider, QueryContext

    provider = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=4096)
    provider.bind_scenario(build)
    context = QueryContext(
        goal=build.goal_index, home=build.home_index, mass=build.mass,
        payload_kg=build.payload_kg, mission_state_code=0,
        battery_capacity_wh=build.battery_capacity_wh, reserve_wh=build.reserve_wh,
        voxel_map=build.scenario.voxel_map, checker=build.planner.constraints,
        scenario=build.scenario)
    provider.reset(context)

    flyable = np.argwhere(build.planner.constraints.flyable)
    index = tuple(int(v) for v in flyable[0])
    first = provider.h_batch([(index, 3, float("inf"), 0.0)])
    # Same voxel and heading, wildly different energy and time: must be a HIT
    # under v2, because neither is an input any more.
    before = provider.stats.cache_hits
    second = provider.h_batch([(index, 3, 137.0, 812.0)])
    assert provider.stats.cache_hits == before + 1
    assert first == second

    # A different heading is still a different state.
    provider.h_batch([(index, 4, float("inf"), 0.0)])
    assert provider.stats.cache_misses >= 2


def test_cache_does_not_survive_into_the_next_query(config, build) -> None:  # noqa: ANN001
    """A cached value carries this query's goal, home and payload in it."""
    pytest.importorskip("torch")
    if not V2_CK.is_file():
        pytest.skip("the v2 checkpoint is not present")
    from planner.heuristic_provider import LearnedHeuristicProvider, QueryContext

    provider = LearnedHeuristicProvider(V2_CK, device="cpu", cache_size=4096)
    provider.bind_scenario(build)

    def context(goal):  # noqa: ANN001, ANN202
        return QueryContext(
            goal=goal, home=build.home_index, mass=build.mass,
            payload_kg=build.payload_kg, mission_state_code=0,
            battery_capacity_wh=build.battery_capacity_wh,
            reserve_wh=build.reserve_wh, voxel_map=build.scenario.voxel_map,
            checker=build.planner.constraints, scenario=build.scenario)

    flyable = np.argwhere(build.planner.constraints.flyable)
    index = tuple(int(v) for v in flyable[0])
    provider.reset(context(build.goal_index))
    first = provider.h_batch([(index, 3, float("inf"), 0.0)])[0]

    other = tuple(int(v) for v in flyable[len(flyable) // 2])
    provider.reset(context(other))
    assert provider.stats.cache_hits == 0, "the cache survived a reset"
    second = provider.h_batch([(index, 3, float("inf"), 0.0)])[0]
    assert first != pytest.approx(second, abs=1e-9) or other == build.goal_index


# --------------------------------------------------------------------------- #
# 6. discipline
# --------------------------------------------------------------------------- #
def test_normalization_is_fitted_on_train_only() -> None:
    import inspect

    from transformer.heuristic_network import FeatureNormalizer
    from transformer import train_heuristic

    assert set(inspect.signature(FeatureNormalizer.fit).parameters) <= {
        "cls", "features", "eps"}
    source = inspect.getsource(train_heuristic.train)
    assert "FeatureNormalizer.fit(x_train)" in source, (
        "the normaliser is no longer fitted on the train split alone")


def test_held_out_splits_are_still_refused() -> None:
    from transformer.train_heuristic import TRAINING_SPLITS, assert_split_allowed

    assert TRAINING_SPLITS == frozenset({"train", "val"})
    for split in ("development", "heuristic_final"):
        with pytest.raises(PermissionError):
            assert_split_allowed(split)


def test_support_audit_found_no_blocking_feature() -> None:
    path = ROOT / "experiments" / "logs" / "stage9a_prime_support_audit.json"
    if not path.is_file():
        pytest.skip("the support audit has not been run in this checkout")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["blocking"] == [], (
        f"a v2 feature is still out of distribution in real search: "
        f"{report['blocking']}")
    for name, block in report["features"].items():
        assert block["outside_train_minmax_rate"] <= 0.05, name


def test_sealed_and_development_splits_are_untouched() -> None:
    registration = json.loads(
        (ROOT / "data" / "heuristic" / "stage9_manifest.json").read_text(
            encoding="utf-8"))
    assert registration["splits"]["heuristic_final"]["status"] == "sealed_not_generated"
    for name in ("heuristic_final", "final", "final_test"):
        assert not (STAGE9 / name).exists()

    # No Stage 9-A' artefact may mention a held-out split.
    for log in (ROOT / "experiments" / "logs").glob("stage9a_prime_*.json"):
        body = log.read_text(encoding="utf-8")
        assert "development" not in body, f"{log.name} references development"
        assert "heuristic_final" not in body


def test_v1_history_is_preserved() -> None:
    """v1 is regression-valid history, not a mistake to be erased."""
    assert (ROOT / "experiments" / "checkpoints"
            / "STAGE9A_CHECKPOINTS.sha256").is_file()
    for name in ("stage9a_lambda_sweep.json",
                 "stage9a_development_confirmation.json"):
        assert (ROOT / "experiments" / "logs" / name).is_file(), (
            f"{name} was deleted; v1 logs must be kept")
    assert (ROOT / "experiments" / "logs" / "void").is_dir()


def test_frozen_upstream_artefacts_unchanged() -> None:
    import subprocess

    frozen = [
        "data/final_test_manifest.json",
        "experiments/checkpoints/STAGE7_CHECKPOINTS.sha256",
        "experiments/checkpoints/STAGE9A_CHECKPOINTS.sha256",
        "data/heuristic/stage9/SHA256SUMS.txt",
        "data/heuristic/stage9/manifest.json",
        "data/heuristic/manifest.json",
    ]
    changed = subprocess.run(
        ["git", "diff", "--name-only", "stage9-heuristic-trained", "HEAD", "--",
         *frozen], cwd=ROOT, capture_output=True, text=True)
    if changed.returncode == 0:
        assert not changed.stdout.strip(), f"a frozen file moved:\n{changed.stdout}"
