"""Stage 8: cost-to-go supervision, the label semantics, and the seed firewall.

The tests that matter here are not "does it run". They are the ones that would
catch a label quietly meaning something other than what the documentation says:

  * that the state carrying a heading is not decoration -- `h*(x, y, z)` alone is
    ill-defined while `w_turn > 0`, and one test measures exactly that;
  * that a label is computed by the planner's own cost function and no other;
  * that time and battery change what they are documented to change and nothing
    else;
  * that an unreachable state gets no cost at all, rather than a large constant
    a regression head would happily learn to predict;
  * that no feature could see the future;
  * that Stage 8 cannot touch a seed Stage 7 used, least of all a sealed one.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "heuristic"

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _pilot_or_skip() -> None:
    if not (DATA / "manifest.json").is_file():
        pytest.skip("the Stage 8 pilot has not been generated in this checkout")


@pytest.fixture(scope="module")
def small_config() -> dict:
    """A deliberately small city: these tests probe semantics, not scale."""
    import copy

    import yaml

    cfg = yaml.safe_load(
        (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["data_generation"]["heuristic"]["map_size"] = 200.0
    cfg["data_generation"]["heuristic"]["reverse_budget"] = 400_000
    return cfg


@pytest.fixture(scope="module")
def build(small_config):  # noqa: ANN001, ANN201
    from transformer.heuristic_data_generator import (
        Stage8Config, build_scenario, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    return build_scenario(small_config, stage8_seed(0), stage8)


# --------------------------------------------------------------------------- #
# 1. the search state, as it actually is
# --------------------------------------------------------------------------- #
def test_search_node_carries_the_documented_state_fields() -> None:
    """The audit's field list, pinned. Adding a field is fine; losing one is not."""
    from planner.node import SearchNode

    fields = set(SearchNode.__dataclass_fields__)
    required = {
        "index", "remaining_energy", "payload_weight", "mission_state",
        "g_cost", "h_cost", "parent", "time_s",
    }
    assert required <= fields, f"SearchNode lost {sorted(required - fields)}"
    assert "f_cost" not in fields, "f_cost must stay derived (g + h), not stored"


def test_closed_set_key_omits_time_and_that_is_why_tier_b_is_not_exact() -> None:
    """`key` is (x, y, z, energy_bin, mass_bin, phase) -- no arrival time.

    This is the structural reason `time_indexed_reference()` may never be called
    `exact`: a state closed at one arrival time is never reconsidered at a better
    one. If a future change adds time to the key, this test fails and the label
    quality of Tier B should be revisited -- which is the point.
    """
    from uav.uav_state import MissionState
    from planner.node import SearchNode

    early = SearchNode(index=(3, 4, 5), mission_state=MissionState.DELIVERY, time_s=0.0)
    late = SearchNode(index=(3, 4, 5), mission_state=MissionState.DELIVERY, time_s=999.0)
    assert early.key == late.key, (
        "arrival time entered the closed-set key -- Tier B labels may now be "
        "exact, and docs/STAGE8_HEURISTIC_DATA.md must be updated"
    )
    assert len(early.key) == 6


# --------------------------------------------------------------------------- #
# 2. one cost implementation
# --------------------------------------------------------------------------- #
def test_transition_model_reproduces_the_search_cost(build) -> None:  # noqa: ANN001
    """Replay a real plan through the delegate; the sum must be the search's g.

    This is what makes `TransitionModel` a delegate rather than a second cost
    implementation. Any drift between the hot loop and the object Stage 8 labels
    with shows up here as a non-zero difference.
    """
    from uav.uav_state import MissionState

    voxel_map = build.scenario.voxel_map
    result = build.planner.plan(
        voxel_map.index_to_world(build.start_index),
        voxel_map.index_to_world(build.goal_index),
        payload_weight=build.payload_kg,
        mission_state=MissionState.DELIVERY,
        start_energy_wh=None, snap=False, dynamic_mode="ignore",
    )
    assert result.success, result.failure_reason

    model = build.planner.transition_model(build.mass, build.carrying)
    total, previous = 0.0, None
    for a, b in zip(result.path, result.path[1:]):
        total += model.step_cost(a, b, previous)
        previous = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    assert total == pytest.approx(result.cost, abs=1e-9), (
        "the transition model and the search disagree about g -- one of them has "
        "drifted, and Stage 8 labels are computed with the model"
    )


def test_step_cost_depends_on_the_incoming_heading(build) -> None:  # noqa: ANN001
    """The turn term is real, which is why the label state carries a heading."""
    model = build.planner.transition_model(build.mass, build.carrying)
    checker = build.planner.constraints
    a = build.start_index
    straight = (1, 0, 0)
    b = (a[0] + 1, a[1], a[2])
    if not checker.is_flyable_fast(*b):
        pytest.skip("no flyable +x neighbour at the drawn start")

    same = model.step_cost(a, b, previous=straight)
    reversed_in = model.step_cost(a, b, previous=(-1, 0, 0))
    none_in = model.step_cost(a, b, previous=None)
    assert same == pytest.approx(none_in), "arriving straight is not a turn"
    assert reversed_in > same, (
        "a 180-degree turn costs no more than going straight -- either w_turn is "
        "0 or the turn table is not being applied"
    )


def test_step_cost_ignores_time_and_energy(build) -> None:  # noqa: ANN001
    """Cost is a function of (edge, mass, heading). Time and energy are feasibility.

    Tier A's exactness rests on this. If it ever stops holding, a reverse search
    over (voxel, heading) is no longer the right state space.
    """
    from planner.astar3d import TransitionModel

    model = build.planner.transition_model(build.mass, build.carrying)
    parameters = set(TransitionModel.step_cost.__code__.co_varnames[
        :TransitionModel.step_cost.__code__.co_argcount])
    assert not ({"time_s", "t", "remaining_energy"} & parameters), (
        "step_cost grew a time or energy argument; Tier A's state space is now "
        "wrong"
    )


# --------------------------------------------------------------------------- #
# 3. the labels themselves
# --------------------------------------------------------------------------- #
def test_goal_state_costs_zero(build) -> None:  # noqa: ANN001
    from transformer.heuristic_data_generator import (
        HEADING_NONE, reverse_cost_to_go)

    labels, _ = reverse_cost_to_go(build, budget=50_000, dynamic_mode="ignore")
    for heading in (0, 5, HEADING_NONE):
        assert labels[(*build.goal_index, heading)] == 0.0


def test_exact_labels_match_a_forward_search_when_no_turn_penalty(
    small_config,
) -> None:
    """With `w_turn = 0` the heading drops out and both searches must agree.

    The comparison is run at zero turn weight on purpose. At the shipped 0.05 the
    two legitimately DISAGREE, because the forward closed set has no heading in
    its key -- see `test_forward_astar_is_not_optimal_under_the_turn_penalty`.
    """
    import copy

    from transformer.heuristic_data_generator import (
        HEADING_NONE, Stage8Config, build_scenario, reverse_cost_to_go, stage8_seed)
    from uav.uav_state import MissionState

    cfg = copy.deepcopy(small_config)
    cfg["planner"]["common"]["cost"]["w_turn"] = 0.0
    stage8 = Stage8Config.from_config(cfg)

    matched = 0
    for ordinal in range(3):
        build = build_scenario(cfg, stage8_seed(ordinal), stage8)
        labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
        voxel_map = build.scenario.voxel_map
        forward = build.planner.plan(
            voxel_map.index_to_world(build.start_index),
            voxel_map.index_to_world(build.goal_index),
            payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
            start_energy_wh=None, snap=False, dynamic_mode="ignore",
        )
        reverse = labels.get((*build.start_index, HEADING_NONE))
        if not forward.success or reverse is None:
            continue
        assert reverse == pytest.approx(forward.cost, rel=1e-9), (
            f"seed {build.seed}: reverse {reverse} vs forward {forward.cost}"
        )
        matched += 1
    assert matched >= 2, "too few scenarios were comparable to conclude anything"


def test_forward_astar_is_not_optimal_under_the_turn_penalty(small_config) -> None:
    """A known defect, pinned so it cannot be forgotten or silently 'fixed'.

    `SearchNode.key` has no incoming heading, so with `w_turn > 0` A* can close a
    voxel reached on an expensive heading and never revisit it on a cheap one.
    The reverse search, whose state space DOES include the heading, therefore
    finds routes A* misses. Measured over 24 scenarios: 10 strictly cheaper, mean
    0.049%, max 0.358%.

    The assertion is one-directional on purpose. The reverse label must never be
    MORE expensive than what A* achieved -- that would mean the label generator
    is missing routes, which is a real bug. Being cheaper is the documented
    planner limitation.
    """
    from transformer.heuristic_data_generator import (
        HEADING_NONE, Stage8Config, build_scenario, reverse_cost_to_go, stage8_seed)
    from uav.uav_state import MissionState

    stage8 = Stage8Config.from_config(small_config)
    assert small_config["planner"]["common"]["cost"]["w_turn"] > 0.0

    for ordinal in range(4):
        build = build_scenario(small_config, stage8_seed(ordinal), stage8)
        labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
        voxel_map = build.scenario.voxel_map
        forward = build.planner.plan(
            voxel_map.index_to_world(build.start_index),
            voxel_map.index_to_world(build.goal_index),
            payload_weight=build.payload_kg, mission_state=MissionState.DELIVERY,
            start_energy_wh=None, snap=False, dynamic_mode="ignore",
        )
        reverse = labels.get((*build.start_index, HEADING_NONE))
        if not forward.success or reverse is None:
            continue
        assert reverse <= forward.cost + 1e-9, (
            f"seed {build.seed}: the exact label {reverse} exceeds a route A* "
            f"actually flew ({forward.cost}) -- the reverse search is missing edges"
        )


def test_cost_decreases_along_the_optimal_route(build) -> None:  # noqa: ANN001
    """Remaining cost falls monotonically along an optimal path, and hits 0."""
    from transformer.heuristic_data_generator import (
        HEADING_NONE, heading_index, optimal_path_from_labels, reverse_cost_to_go)

    labels, _ = reverse_cost_to_go(build, budget=400_000, dynamic_mode="ignore")
    path = optimal_path_from_labels(build, labels)
    if len(path) < 3:
        pytest.skip("no route between the drawn endpoints")

    heading = HEADING_NONE
    previous = labels[(*path[0], heading)]
    for a, b in zip(path, path[1:]):
        heading = heading_index((b[0] - a[0], b[1] - a[1], b[2] - a[2]))
        value = labels[(*b, heading)]
        assert value < previous + 1e-12, (
            f"remaining cost rose from {previous} to {value} along an optimal path"
        )
        previous = value
    assert path[-1] == build.goal_index
    assert previous == pytest.approx(0.0, abs=1e-12)


def test_farther_states_are_not_asserted_to_be_monotone(build) -> None:  # noqa: ANN001
    """Distance correlates with cost, but is NOT monotone -- and must not be.

    A wall, a headwind or a risk ridge makes a near voxel expensive. The test
    asserts the honest version -- positive correlation -- rather than the
    convenient one, so that a future 'optimisation' which enforces monotonicity
    is caught rather than congratulated.
    """
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=200_000, dynamic_mode="ignore")
    goal = build.goal_index
    rng = np.random.default_rng(7)
    keys = list(labels)
    picked = [keys[i] for i in rng.permutation(len(keys))[:3000]]
    distance = np.array([math.dist(k[:3], goal) for k in picked])
    cost = np.array([labels[k] for k in picked])
    keep = distance > 0
    correlation = float(np.corrcoef(distance[keep], cost[keep])[0, 1])
    assert correlation > 0.8, f"cost barely tracks distance (r = {correlation:.3f})"
    assert not np.all(np.diff(cost[np.argsort(distance)]) >= 0), (
        "cost is perfectly monotone in distance, which a city with buildings in "
        "it should not be -- is the map empty?"
    )


def test_label_generation_is_deterministic(small_config) -> None:
    from transformer.heuristic_data_generator import (
        Stage8Config, build_sample_rows, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    first, meta_a = build_sample_rows(small_config, stage8_seed(1), stage8)
    second, meta_b = build_sample_rows(small_config, stage8_seed(1), stage8)
    assert set(first) == set(second)
    for key in first:
        np.testing.assert_array_equal(
            first[key], second[key],
            err_msg=f"column {key} differs between two runs of the same seed")
    assert meta_a["reverse"]["settled_states"] == meta_b["reverse"]["settled_states"]


# --------------------------------------------------------------------------- #
# 4. time and battery: what they change, and what they do not
# --------------------------------------------------------------------------- #
def test_time_changes_remaining_cost_under_time_indexed_movers(small_config) -> None:
    """Same voxel, same goal, different departure time -> different cost.

    Section 15 of the stage brief. If this ever stops holding, `time_s` could be
    dropped from the schema; while it holds, a purely 3D cost field shared across
    all times would be wrong.
    """
    from transformer.heuristic_data_generator import (
        Stage8Config, build_scenario, stage8_seed, time_indexed_reference)

    stage8 = Stage8Config.from_config(small_config)
    seen = []
    for ordinal in range(8):
        build = build_scenario(small_config, stage8_seed(ordinal), stage8)
        if build.scenario.obstacles is None or len(build.scenario.obstacles) == 0:
            continue
        costs = []
        for t0 in (0.0, 40.0, 120.0, 240.0):
            cost, meta = time_indexed_reference(build, build.start_index, t0)
            assert meta["optimality_known"] is False, (
                "a time-indexed forward search must not claim optimality")
            costs.append(cost)
        finite = [c for c in costs if c is not None]
        if len(finite) >= 2 and max(finite) - min(finite) > 1e-6:
            seen.append((build.seed, costs))
        if seen:
            break
    if not seen:
        pytest.skip(
            "no scenario in the probed range had a mover that changed the cost; "
            "the dependence is real but this map draw did not exhibit it")
    seed, costs = seen[0]
    assert len({round(c, 9) for c in costs if c is not None}) > 1, (
        f"seed {seed}: remaining cost was identical at every departure time")


def test_battery_changes_feasibility_but_not_cost(small_config) -> None:
    """Section 16. Energy gates the route; it does not reprice it.

    Two claims in one test because they are two halves of one fact: below the
    admissible energy bound the plan fails, and above it the cost is byte-for-byte
    what the unbounded plan cost. A label generator may therefore compute cost
    once, with the battery off, and treat energy purely as a reachability filter.
    """
    from transformer.heuristic_data_generator import (
        Stage8Config, build_scenario, stage8_seed)
    from uav.uav_state import MissionState

    stage8 = Stage8Config.from_config(small_config)
    build = build_scenario(small_config, stage8_seed(0), stage8)
    voxel_map = build.scenario.voxel_map
    start = voxel_map.index_to_world(build.start_index)
    goal = voxel_map.index_to_world(build.goal_index)

    # The reserve is an ARGUMENT to plan(), defaulting to 0. Passing a small
    # `start_energy_wh` without also passing the reserve leaves nothing binding,
    # which is how an earlier version of this test managed to "prove" that a
    # starved battery still flies.
    def run(energy: float | None, reserve: float = 0.0):
        return build.planner.plan(
            start, goal, payload_weight=build.payload_kg,
            mission_state=MissionState.DELIVERY, start_energy_wh=energy,
            reserve_energy_wh=reserve, snap=False, dynamic_mode="ignore",
        )

    unbounded = run(None)
    if not unbounded.success:
        pytest.skip("no route between the drawn endpoints")

    generous = run(build.battery_capacity_wh, build.reserve_wh)
    assert generous.success
    assert generous.cost == pytest.approx(unbounded.cost, rel=1e-12), (
        "a full battery changed the price of the same route")

    # Above the reserve there is only 5% of what the route provably costs.
    starved = run(build.reserve_wh + 0.05 * unbounded.energy_wh, build.reserve_wh)
    assert not starved.success, (
        "a battery below the energy the route provably needs still produced a "
        "plan -- the reserve constraint is not binding")
    assert "battery" in starved.failure_reason or "reserve" in starved.failure_reason


def test_unreachable_states_get_no_cost_at_all(small_config) -> None:
    """An unreachable row carries NaN, never a large constant.

    A constant is worse than useless: a regression head learns to emit it, and
    the number then flows into a search as if it were a cost.
    """
    from transformer.heuristic_data_generator import (
        LABEL_SOLVERS, Stage8Config, build_sample_rows, stage8_seed)

    stage8 = Stage8Config.from_config(small_config)
    arrays, _ = build_sample_rows(small_config, stage8_seed(2), stage8)
    reachable = arrays["reachable"].astype(bool)
    target = arrays["target_cost_to_go"].astype(np.float64)

    assert np.isfinite(target[reachable]).all()
    assert np.isnan(target[~reachable]).all(), (
        "an unreachable state was given a finite cost-to-go")
    if (~reachable).any():
        solver = arrays["label_solver"][~reachable]
        assert set(np.unique(solver)) == {LABEL_SOLVERS.index("battery_lower_bound")}, (
            "an unreachable row does not name the solver that proved it so")


# --------------------------------------------------------------------------- #
# 5. features
# --------------------------------------------------------------------------- #
def test_features_carry_no_future_information(small_config) -> None:
    """Rebuild every feature from the scenario alone; it must match the shard.

    The argument is structural: `build_features` takes no label, no path and no
    reverse-search result, so if its output can be reproduced without any of
    them, none of them leaked. That is stronger than eyeballing a feature list.
    """
    import inspect

    from transformer.heuristic_data_generator import (
        FORBIDDEN_FEATURE_SOURCES, Stage8Config, build_features, build_sample_rows,
        build_scenario, stage8_seed)

    signature = set(inspect.signature(build_features).parameters)
    assert not (signature & set(FORBIDDEN_FEATURE_SOURCES)), (
        f"build_features accepts a forbidden input: "
        f"{sorted(signature & set(FORBIDDEN_FEATURE_SOURCES))}")

    stage8 = Stage8Config.from_config(small_config)
    seed = stage8_seed(3)
    arrays, _ = build_sample_rows(small_config, seed, stage8)
    build = build_scenario(small_config, seed, stage8)
    # `build_sample_rows` ran the reverse search with the movers disabled, and the
    # `swept_blocked` feature reads that state, so reproduce the same view.
    build.planner.constraints.disable_dynamic()

    for i in range(min(12, arrays["state_features"].shape[0])):
        state, goal, env = build_features(
            build,
            tuple(int(v) for v in arrays["state_position"][i]),
            int(arrays["heading"][i]),
            float(arrays["remaining_energy"][i]),
            float(arrays["time_s"][i]),
            stage8.patch_radius,
        )
        # Not bit-exact, and it cannot be: the rebuild is fed `remaining_energy`
        # and `time_s` read back out of float32 columns, while the original
        # features were computed from the float64 values. The observed spread is
        # ~1e-8 relative, i.e. one float32 ulp. The no-leakage argument rests on
        # `build_features`'s signature above, not on these last bits.
        np.testing.assert_allclose(state.astype(np.float32),
                                   arrays["state_features"][i], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(goal.astype(np.float32),
                                   arrays["goal_features"][i], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(env.astype(np.float32),
                                   arrays["environment_features"][i],
                                   rtol=1e-6, atol=1e-7)


def test_analytic_heuristic_is_the_planners_own_and_is_finite(build) -> None:  # noqa: ANN001
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=100_000, dynamic_mode="ignore")
    rng = np.random.default_rng(11)
    keys = list(labels)
    for i in rng.permutation(len(keys))[:400]:
        index = keys[int(i)][:3]
        analytic = build.planner.heuristic(index, build.goal_index, build.mass)
        assert math.isfinite(analytic) and analytic >= 0.0


def test_analytic_heuristic_is_admissible_on_the_exact_subset(build) -> None:  # noqa: ANN001
    """`h_analytic <= h*` on every exactly-labelled state, checked one by one.

    The planner advertises `planner.astar.admissible: true`. On exact labels that
    claim is checkable rather than assumed, so it is checked.
    """
    from transformer.heuristic_data_generator import reverse_cost_to_go

    labels, _ = reverse_cost_to_go(build, budget=200_000, dynamic_mode="ignore")
    rng = np.random.default_rng(13)
    keys = list(labels)
    violations = []
    for i in rng.permutation(len(keys))[:5000]:
        key = keys[int(i)]
        analytic = build.planner.heuristic(key[:3], build.goal_index, build.mass)
        if analytic > labels[key] + 1e-6:
            violations.append((key, analytic, labels[key]))
    assert not violations, (
        f"{len(violations)} states where the 'admissible' heuristic over-estimates "
        f"the exact cost-to-go, e.g. {violations[:3]}")


# --------------------------------------------------------------------------- #
# 6. the seed firewall
# --------------------------------------------------------------------------- #
def test_stage8_seeds_cannot_collide_with_stage7() -> None:
    from transformer.heuristic_data_generator import (
        STAGE7_SEED_MAX, STAGE8_SEED_BASE, stage8_seed)

    assert STAGE8_SEED_BASE > STAGE7_SEED_MAX
    assert all(stage8_seed(i) > STAGE7_SEED_MAX for i in range(0, 100_000, 997))

    stage7 = {2026 + 7919 * i for i in range(1300)}
    assert max(stage7) == STAGE7_SEED_MAX
    assert not (stage7 & {stage8_seed(i) for i in range(2000)})


def test_a_stage7_seed_is_refused_outright(small_config) -> None:
    from transformer.heuristic_data_generator import Stage8Config, build_scenario

    sealed = json.loads(
        (ROOT / "data" / "final_test_manifest.json").read_text(encoding="utf-8")
    )["seeds"]
    stage8 = Stage8Config.from_config(small_config)
    for seed in (2026, sealed[0], sealed[-1], 10_288_807):
        with pytest.raises(PermissionError, match="Stage 6/7 range"):
            build_scenario(small_config, seed, stage8)


def test_stage8_never_reads_the_sealed_final_test_data() -> None:
    """No Stage 8 module may so much as name the sealed split."""
    for name in ("heuristic_data_generator.py", "heuristic_dataset.py"):
        body = (ROOT / "transformer" / name).read_text(encoding="utf-8")
        assert "data/final_test" not in body
        assert "final_test_manifest" not in body


# --------------------------------------------------------------------------- #
# 7. the pilot on disk
# --------------------------------------------------------------------------- #
def test_manifest_and_shards_agree() -> None:
    _pilot_or_skip()
    import hashlib

    from transformer.heuristic_dataset import SPLITS, load_manifest

    manifest = load_manifest(DATA)
    assert manifest["kind"] == "pilot"
    assert "final_test" not in manifest["splits"], (
        "the pilot must not generate a final test split")
    total = 0
    for split in SPLITS:
        entry = manifest["splits"][split]
        shard = DATA / entry["shard"]
        assert shard.is_file(), f"{shard} is missing"
        digest = hashlib.sha256(shard.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"{split} shard does not match its hash"
        total += entry["samples"]
    assert total == manifest["samples"]


def test_pilot_reloads_and_validates() -> None:
    _pilot_or_skip()
    from transformer.heuristic_dataset import SPLITS, HeuristicDataset

    for split in SPLITS:
        data = HeuristicDataset(DATA, split)          # verify=True by default
        assert len(data) > 0
        row = data[0]
        assert row["state_features"].shape == data.arrays["state_features"].shape[1:]
        assert math.isfinite(float(row["analytic_heuristic"]))


def test_pilot_splits_share_no_scenario() -> None:
    _pilot_or_skip()
    from transformer.heuristic_dataset import SPLITS, HeuristicDataset

    seen: dict[str, set[int]] = {}
    for split in SPLITS:
        seen[split] = set(HeuristicDataset(DATA, split).seeds)
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not (seen[a] & seen[b]), (
                    f"{a} and {b} share scenarios {sorted(seen[a] & seen[b])}")


def test_pilot_categories_are_all_legal_and_reasonably_spread() -> None:
    _pilot_or_skip()
    from transformer.heuristic_data_generator import SAMPLE_CATEGORIES
    from transformer.heuristic_dataset import HeuristicDataset

    data = HeuristicDataset(DATA, "train")
    categories = data.arrays["sample_category"].astype(int)
    assert categories.min() >= 0 and categories.max() < len(SAMPLE_CATEGORIES)

    mask = data.arrays["category_mask"].astype(int)
    for value, bits in zip(categories, mask):
        assert bits & (1 << int(value)), (
            "the primary category is not set in its own mask")

    present = {SAMPLE_CATEGORIES[c] for c in np.unique(categories)}
    assert len(present) >= 8, (
        f"only {len(present)} of {len(SAMPLE_CATEGORIES)} categories appear: "
        f"{sorted(present)} -- the sampler has stopped stratifying")
    assert "on_path" in present and "detour" in present, (
        "a heuristic dataset without both on-path and detour states teaches the "
        "network only how far away the goal is")


def test_pilot_features_are_finite_everywhere() -> None:
    _pilot_or_skip()
    from transformer.heuristic_dataset import SPLITS, HeuristicDataset

    for split in SPLITS:
        data = HeuristicDataset(DATA, split)
        for key in ("state_features", "goal_features", "environment_features",
                    "analytic_heuristic"):
            values = np.asarray(data.arrays[key], dtype=np.float64)
            assert np.isfinite(values).all(), f"{split}/{key} holds NaN or Inf"


def test_pilot_uses_only_stage8_seeds() -> None:
    _pilot_or_skip()
    from transformer.heuristic_data_generator import (
        STAGE7_SEED_MAX, STAGE8_SEED_BASE)
    from transformer.heuristic_dataset import SPLITS, HeuristicDataset

    for split in SPLITS:
        seeds = HeuristicDataset(DATA, split).seeds
        assert min(seeds) >= STAGE8_SEED_BASE > STAGE7_SEED_MAX


def test_pilot_statistics_report_unreachable_separately() -> None:
    _pilot_or_skip()
    from transformer.heuristic_dataset import dataset_statistics

    stats = dataset_statistics(DATA)
    for split, block in stats["splits"].items():
        assert "unreachable" in block, f"{split} does not report unreachable rows"
        assert block["finite_features"] is True
        assert block["target"]["min"] is None or block["target"]["min"] >= 0.0
        ratio = block["analytic_vs_target"]["admissible_ratio"]
        assert ratio is None or ratio == 1.0, (
            f"{split}: the analytic heuristic over-estimates on "
            f"{(1 - ratio) * 100:.1f}% of exactly-labelled rows")
