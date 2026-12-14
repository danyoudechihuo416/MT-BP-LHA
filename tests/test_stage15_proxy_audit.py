"""Stage 15 sections 9 and 11: the frozen schema, the frozen rules, and the
one property the whole stage rests on -- that no absolute world coordinate
reaches the geometry vector.

Stage 14 measured a normalised UAV altitude of +239.7 in Chongqing against +0.0
in Shanghai, with the city ordering of that shift identical to the city ordering
of the performance reversal. `test_features_are_invariant_to_the_z_datum` is the
regression test for that finding: it shifts the entire vertical datum and
requires the feature vector not to move.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation import stage15_offline_teacher as teacher
from evaluation import stage15_proxy_audit as audit
from task_planning.geometry_features import (CORRIDOR_SAMPLES, FEATURE_DIM,
                                             FEATURE_NAMES, GeometryContext,
                                             pair_features)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "manifests"


# --------------------------------------------------------------------------- #
# the frozen schema
# --------------------------------------------------------------------------- #
def test_the_builder_matches_the_frozen_feature_schema():
    schema = json.loads((MANIFEST_DIR / "stage15_feature_schema.json")
                        .read_text(encoding="utf-8"))
    assert schema["dimension"] == FEATURE_DIM
    assert tuple(f["name"] for f in schema["features"]) == FEATURE_NAMES
    assert schema["sampling"]["corridor_samples"] == CORRIDOR_SAMPLES


def test_no_feature_is_an_absolute_world_coordinate():
    """The Stage 14 diagnosis, held as a naming invariant.

    Names are not semantics, so this is a guard rail rather than a proof -- the
    proof is `test_features_are_invariant_to_the_z_datum` below.
    """
    for name in FEATURE_NAMES:
        assert not name.startswith(("x_", "y_", "z_"))
        assert name not in {"altitude", "position", "world_x", "world_y",
                            "world_z"}


def test_the_frozen_manifests_are_committed_and_unchanged():
    for module, filename in (
            (audit, "stage15_proxy_audit_manifest.json"),
            (teacher, "stage15_offline_teacher_manifest.json")):
        stored = json.loads((MANIFEST_DIR / filename).read_text(encoding="utf-8"))
        assert stored["sha256"] == module.manifest_sha256(), (
            f"{filename} no longer matches the module it was frozen from")
        assert module.CRITERIA["frozen_before_results"] is True


# --------------------------------------------------------------------------- #
# the property the stage rests on
# --------------------------------------------------------------------------- #
class _Map:
    """The minimal map surface `pair_features` touches."""

    class spec:
        voxel_size = 10.0
        size_x = size_y = 600.0
        origin = (0.0, 0.0, 0.0)

    def __init__(self, ground: float) -> None:
        self.ground = ground
        self.spec = _Map.spec

    def world_to_index(self, point):
        p = np.asarray(point, dtype=np.float64)
        return (int(p[0] // 10), int(p[1] // 10), int((p[2] - self.ground) // 10))

    def terrain_height_at(self, index):
        return self.ground

    def wind_at(self, index):
        return (1.0, 0.5, 0.0)


class _Checker:
    @staticmethod
    def is_flyable_fast(ix, iy, iz):
        return (ix + iy) % 3 != 0


class _Energy:
    """Delta-only, so the test isolates the BUILDER's datum dependence.

    The project's real `EnergyModel.edge_energy` is called with the same frozen
    convention `return_energy_estimate` uses; whether it is itself altitude
    dependent is a property of the physical model, not of this builder, and is
    not what this test is about.
    """

    class _Result:
        def __init__(self, wh):
            self.energy_wh = wh

    def edge_energy(self, a, b, mass, wind=None):
        return self._Result(float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
                            * 0.01 * mass)


class _UAV:
    def __init__(self, position):
        self.position = position
        self.empty_mass = 5.0
        self.remaining_energy = 400.0


class _Task:
    def __init__(self, location):
        self.location = location
        self.payload_weight = 1.5
        self.release_time = 0.0
        self.deadline = 900.0


def _context(ground: float) -> GeometryContext:
    voxel_map = _Map(ground)
    # `band` is max_altitude - origin[2], so a datum shift must move BOTH.
    voxel_map.spec = type("spec", (), dict(voxel_size=10.0, size_x=600.0,
                                           size_y=600.0,
                                           origin=(0.0, 0.0, ground)))
    return GeometryContext(
        voxel_map=voxel_map, checker=_Checker(), energy_model=_Energy(),
        min_agl=20.0, max_altitude=ground + 260.0, battery_capacity_wh=520.0,
        reserve_wh=104.0, cruise_speed=12.0, deadline_horizon_s=900.0,
        payload_capacity_kg=2.5, wind_reference_speed=20.0)


def test_features_are_invariant_to_the_z_datum():
    """Shift the whole vertical datum; the feature vector must not move.

    This is the Stage 14 failure, reproduced as a property. A Chongqing map sits
    at `origin_z = 195` where a Shanghai map sits near 0, and the Stage 7
    allocator read the difference as a +239.7 z-score.
    """
    low = pair_features(_context(0.0), _UAV((100.0, 100.0, 25.0)),
                        _Task((400.0, 350.0, 55.0)))
    shift = 195.0
    high = pair_features(_context(shift),
                         _UAV((100.0, 100.0, 25.0 + shift)),
                         _Task((400.0, 350.0, 55.0 + shift)))
    assert np.array_equal(low, high), (
        "the geometry vector moved under a pure datum shift: "
        f"{dict(zip(FEATURE_NAMES, (high - low).tolist()))}")


def test_a_real_geometric_change_does_move_the_features():
    """The invariance above must not be vacuous."""
    base = pair_features(_context(0.0), _UAV((100.0, 100.0, 25.0)),
                         _Task((400.0, 350.0, 55.0)))
    moved = pair_features(_context(0.0), _UAV((100.0, 100.0, 25.0)),
                          _Task((200.0, 150.0, 95.0)))
    assert not np.array_equal(base, moved)


# --------------------------------------------------------------------------- #
# the frozen decision rules -- every verdict reachable
# --------------------------------------------------------------------------- #
def _city(energy, timing, order):
    return {"energy": {"spearman": energy}, "time": {"spearman": timing},
            "order_consistency": {"consistency": order}}


@pytest.mark.parametrize("energy,timing,order,expected", [
    (0.80, 0.80, 0.85, "PROXY_SUPPORTED"),
    (0.30, 0.30, 0.60, "PROXY_PARTIALLY_SUPPORTED"),
    (-0.20, -0.20, 0.40, "PROXY_NOT_SUPPORTED"),
])
def test_every_proxy_verdict_is_reachable(energy, timing, order, expected):
    cities = {c: _city(energy, timing, order)
              for c in ("shenzhen", "chongqing", "shanghai")}
    assert audit.classify(cities)["verdict"] == expected


def test_a_single_failing_city_cannot_hide_behind_the_other_two():
    """Section 6 of the brief: a good pooled number must not mask one city."""
    cities = {"shenzhen": _city(0.80, 0.80, 0.85),
              "chongqing": _city(0.80, 0.80, 0.85),
              "shanghai": _city(0.30, 0.80, 0.85)}
    assert audit.classify(cities)["verdict"] != "PROXY_SUPPORTED"


def _teacher_city(objective, energy):
    return {"objective": {"teacher_spearman": objective[0],
                          "proxy_spearman": objective[1]},
            "energy": {"teacher_spearman": energy[0],
                       "proxy_spearman": energy[1]}}


@pytest.mark.parametrize("objective,energy,expected", [
    ((0.9, 0.5), (0.9, 0.5), "OFFLINE_TEACHER_USEFUL"),
    ((0.5, 0.5), (0.5, 0.5), "OFFLINE_TEACHER_UNNECESSARY"),
])
def test_every_teacher_verdict_is_reachable(objective, energy, expected):
    cities = {c: _teacher_city(objective, energy)
              for c in ("shenzhen", "chongqing", "shanghai")}
    assert teacher.classify(cities)["verdict"] == expected


def test_a_large_gain_in_one_city_and_a_large_loss_in_another_is_inconclusive():
    """INCONCLUSIVE exists so ambiguity cannot fall through to either answer."""
    cities = {"shenzhen": _teacher_city((0.9, 0.5), (0.9, 0.5)),
              "chongqing": _teacher_city((0.9, 0.5), (0.9, 0.5)),
              "shanghai": _teacher_city((0.1, 0.9), (0.1, 0.9))}
    assert teacher.classify(cities)["verdict"] == "OFFLINE_TEACHER_INCONCLUSIVE"


def test_each_teacher_is_scored_only_on_the_quantity_it_bounds():
    """A1 is credited for J, E_rev for energy -- never the other way round.

    Crediting A1 for predicting energy would measure the correlation between two
    planner outputs rather than the teacher.
    """
    cities = {c: _teacher_city((0.5, 0.5), (0.9, 0.5))
              for c in ("shenzhen", "chongqing", "shanghai")}
    per_teacher = teacher.classify(cities)["per_teacher"]
    assert per_teacher["A1"]["quantity"] == "objective"
    assert per_teacher["A1"]["label"] == "UNNECESSARY"
    assert per_teacher["E_rev"]["quantity"] == "energy"
    assert per_teacher["E_rev"]["label"] == "USEFUL"


# --------------------------------------------------------------------------- #
# vocabulary and split hygiene
# --------------------------------------------------------------------------- #
def test_budget_exhausted_is_never_called_infeasible():
    for module in (audit, teacher):
        assert module.MANIFEST["vocabulary"]["never"] == (
            "budget_exhausted -> infeasible")


def test_the_two_stage15_splits_are_disjoint_and_training_city_only():
    a, b = audit.BLOCK, teacher.BLOCK
    assert a[1] <= b[0] or b[1] <= a[0]
    for module in (audit, teacher):
        assert tuple(module.TRAINING_CITIES) == ("shenzhen", "chongqing",
                                                 "shanghai")
        assert set(module.MANIFEST["not_inspected"]) == {"guangzhou", "beijing",
                                                         "chengdu"}


def test_order_consistency_counts_only_comparable_pairs():
    """Ties carry no ordering information and must not be scored as agreement."""
    result = audit.order_consistency([([1.0, 2.0, 3.0], [1.0, 1.0, 9.0])])
    assert result["comparable_pairs"] == 2
    assert result["concordant"] == 2
    assert result["consistency"] == 1.0
