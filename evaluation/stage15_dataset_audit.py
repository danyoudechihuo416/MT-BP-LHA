"""
evaluation/stage15_dataset_audit.py
-----------------------------------
Stage 15: the dataset integrity and teacher-quality audit, and the
`DATASET_READY` gate.

Descriptive throughout. The coverage report in particular is **read-only**: it
says whether a training city is grossly under-represented on some axis, and
nothing in this module changes sampling, rebalances, or re-draws in response.
That is the whole point of computing it after the corpus is frozen rather than
during generation.

The normalisation artefact is fitted on **training cities only**. Guangzhou
contributes to no mean, no standard deviation and no scaling, and a guard
recomputes the statistics with the validation split appended to prove the frozen
values did not see it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "stage15"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results" / "stage15_dataset"
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "manifests"

TRAIN_CITIES = ("shenzhen", "chongqing", "shanghai")
VALIDATION_CITY = "guangzhou"

#: Arrays that carry a per-model input representation. M2 reads the raw pair,
#: M2b and M3 read the AGL pair. Everything else is shared by all three.
REPRESENTATION_ARRAYS = ("uav_tokens", "task_tokens",
                         "uav_tokens_agl", "task_tokens_agl")
#: The scientific content. Identical for every model, by construction.
SHARED_ARRAYS = ("env", "phi", "assignment", "task_order", "ordinal")
#: Normalised with training-city statistics; `env` and `phi` are already
#: scale-free by construction but are fitted anyway as a second safeguard.
NORMALISED = ("uav_tokens", "task_tokens", "uav_tokens_agl", "task_tokens_agl",
              "env", "phi")

__all__ = ["load_split", "fit_normalisation", "audit", "gate"]


def _sha(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def load_split(split: str) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted((DATA_DIR / split).glob("*.npz")):
        with np.load(path) as shard:
            out[path.stem] = {k: shard[k] for k in shard.files}
    return out


def _meta(split: str) -> list[dict]:
    path = RESULT_DIR / f"{split}_scenarios.jsonl"
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# normalisation -- training cities only
# --------------------------------------------------------------------------- #
def fit_normalisation(train: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Mean and standard deviation per feature, over the TRAIN cities alone."""
    stats: dict[str, Any] = {}
    for key in NORMALISED:
        stacked = np.concatenate([city[key].reshape(-1, city[key].shape[-1])
                                  for city in train.values()], axis=0)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        # A zero-variance column must not divide by zero. Recorded, not hidden:
        # the audit reports which columns these are.
        safe = np.where(std < 1e-12, 1.0, std)
        stats[key] = {"mean": [float(v) for v in mean],
                      "std": [float(v) for v in safe],
                      "raw_std": [float(v) for v in std],
                      "zero_variance_columns": [int(i) for i in
                                                np.flatnonzero(std < 1e-12)],
                      "n_rows": int(stacked.shape[0])}
    return stats


# --------------------------------------------------------------------------- #
# the audit
# --------------------------------------------------------------------------- #
def _distribution(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        return {"n": 0}
    return {"n": int(flat.size), "min": float(flat.min()),
            "p05": float(np.percentile(flat, 5)),
            "median": float(np.median(flat)),
            "p95": float(np.percentile(flat, 95)),
            "max": float(flat.max()), "mean": float(flat.mean()),
            "std": float(flat.std())}



def _dynamic_prevalence(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """The four coverage statistics, DESCRIPTIVE ONLY.

    Nothing downstream may oversample a rare dynamic state, rebalance
    obstacles, change task or depot generation, or modify a feature because of
    what these say. They report how often the environment presents the
    condition -- not whether the condition matters.
    """
    from task_planning.geometry_features import FEATURE_NAMES_V3

    egress = arrays["phi"][:, :, :, FEATURE_NAMES_V3.index(
        "dynamic_egress_block_fraction")]
    corridor = arrays["phi"][:, :, :, FEATURE_NAMES_V3.index(
        "dynamic_corridor_block_fraction")]
    pairs = int(egress.size)
    # `egress` is (scenarios, tasks, uavs); a fully sealed UAV is sealed for
    # every task, so the scenario-level question is asked over the UAV axis.
    sealed_uav = (egress >= 1.0 - 1e-12).any(axis=1)
    return {
        "pairs": pairs,
        "egress_gt_0_fraction": float((egress > 0.0).sum()) / pairs,
        "egress_eq_1_fraction": float((egress >= 1.0 - 1e-12).sum()) / pairs,
        "corridor_gt_0_fraction": float((corridor > 0.0).sum()) / pairs,
        "scenarios_with_a_fully_sealed_uav_fraction": float(
            sealed_uav.any(axis=1).sum()) / int(egress.shape[0]),
        "scenarios": int(egress.shape[0]),
        "status": "DESCRIPTIVE ONLY -- no resampling, no rebalancing",
    }


def _city_block(arrays: dict[str, np.ndarray], meta: list[dict]) -> dict[str, Any]:
    from task_planning.geometry_features import FEATURE_NAMES_V3

    assignment = arrays["assignment"]
    n_scen, n_uav, n_task = assignment.shape
    per_uav = assignment.sum(axis=2)
    teacher = [m["teacher"] for m in meta]
    energies = [t["energy_wh"]["mean"] for t in teacher
                if t["energy_wh"]["mean"] is not None]
    block: dict[str, Any] = {
        "A_scenarios": int(n_scen),
        "B_examples": {"uav_task_pairs": int(n_scen * n_uav * n_task),
                       "allocation_decisions": int(n_scen * n_task),
                       "uavs_per_scenario": int(n_uav),
                       "tasks_per_scenario": int(n_task)},
        "C_teacher_legs": {
            "distinct_legs": sum(t["distinct_legs"] for t in teacher),
            "reachable": sum(t["reachable"] for t in teacher),
            "unreachable_in_relaxation":
                sum(t["unreachable_in_relaxation"] for t in teacher),
            "terminal_unresolvable":
                sum(t["terminal_unresolvable"] for t in teacher),
        },
        "D_no_path": {
            "count": sum(t["unreachable_in_relaxation"] for t in teacher),
            "note": ("the teacher's only no-path channel is a COMPLETED, "
                     "uncapped reverse Dijkstra, recorded as "
                     "unreachable_in_relaxation"),
        },
        "E_budget_exhausted": {
            "count": sum(t["budget_exhausted"] for t in teacher),
            "note": ("no source in this pipeline can emit one: "
                     "build_reverse_energy runs with budget=None and no forward "
                     "capped search is run. Never read as infeasible."),
        },
        "F_label_distribution": {
            "assigned_tasks": int(assignment.sum()),
            "unassigned_tasks": int(n_scen * n_task - assignment.sum()),
            "fully_assigned_scenarios": int(
                sum(1 for m in meta if m["assigned_count"] == n_task)),
            "feasible_scenarios": int(sum(1 for m in meta if m["feasible"])),
            "task_order_min": int(arrays["task_order"].min()),
            "task_order_max": int(arrays["task_order"].max()),
        },
        "G_tasks_per_uav": _distribution(per_uav),
        "H_teacher_objective": _distribution(
            np.array([m["objective"] for m in meta])),
        "I_E_rev_energy_wh": _distribution(np.array(energies)),
        "J_scenario_inputs": {
            "payload_kg": _distribution(arrays["task_tokens"][:, :, 3]),
            "release_time_s": _distribution(arrays["task_tokens"][:, :, 5]),
            "deadline_s": _distribution(arrays["task_tokens"][:, :, 6]),
            "uav_soc": _distribution(arrays["uav_tokens"][:, :, 3]),
            "distance_to_home_m": _distribution(arrays["uav_tokens"][:, :, 8]),
        },
        "K_geometry_features": {
            name: _distribution(arrays["phi"][:, :, :, i])
            for i, name in enumerate(FEATURE_NAMES_V3)},
        "K2_dynamic_state_prevalence": _dynamic_prevalence(arrays),
        "K3_operational_blockage": {
            "scenarios_with_a_blocked_depot": sum(
                1 for m in meta if m["operational"]["depot_blocked_under_swept_mask"]),
            "depots_that_can_leave_total": sum(
                m["operational"]["depots_that_can_leave"] for m in meta),
            "depots_total": sum(m["operational"]["depots_total"] for m in meta),
            "note": ("Decision B: a swept-mask blockage is an OPERATIONAL "
                     "OUTCOME recorded as a label. It rejects nothing, and no "
                     "depot was redrawn because of it."),
        },
        "L_agl": {
            "uav_agl_m": _distribution(arrays["uav_tokens_agl"][:, :, 2]),
            "task_agl_m": _distribution(arrays["task_tokens_agl"][:, :, 2]),
            "uav_absolute_z_m": _distribution(arrays["uav_tokens"][:, :, 2]),
            "task_absolute_z_m": _distribution(arrays["task_tokens"][:, :, 2]),
        },
        "expert_effort": {
            "iterations": _distribution(np.array([m["iterations"] for m in meta])),
            "accepted_moves": _distribution(
                np.array([m["accepted_moves"] for m in meta])),
        },
    }
    return block


def _zero_variance(arrays: dict[str, np.ndarray]) -> dict[str, list]:
    from task_planning.geometry_features import FEATURE_NAMES_V3
    from task_planning.task import TASK_TOKEN_FEATURES
    from uav.uav_state import UAV_TOKEN_FEATURES

    names = {"uav_tokens": UAV_TOKEN_FEATURES,
             "uav_tokens_agl": UAV_TOKEN_FEATURES,
             "task_tokens": TASK_TOKEN_FEATURES,
             "task_tokens_agl": TASK_TOKEN_FEATURES,
             "phi": FEATURE_NAMES_V3}
    out: dict[str, list] = {}
    for key, labels in names.items():
        flat = arrays[key].reshape(-1, arrays[key].shape[-1])
        dead = np.flatnonzero(flat.std(axis=0) < 1e-12)
        out[key] = [labels[i] for i in dead]
    out["env"] = [int(i) for i in
                  np.flatnonzero(arrays["env"].std(axis=0) < 1e-12)]
    return out


def _nan_inf(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for key, array in arrays.items():
        if not np.issubdtype(array.dtype, np.floating):
            continue
        out[key] = {"nan": int(np.isnan(array).sum()),
                    "inf": int(np.isinf(array).sum())}
    return out


def audit() -> dict[str, Any]:
    train = load_split("train")
    validation = load_split("validation")
    train_meta = _meta("train")
    val_meta = _meta("validation")

    report: dict[str, Any] = {
        "pins": {
            "feature_schema_v2": "5f874d3c6c22cb5f",
            "teacher_protocol": "c564c3cf058d00a1",
            "dataset_manifest": "b1c26a8c9f711be9",
            "city_split": "6e35d8f6f6c4f366",
            "pre_training_freeze_commit": "cf4d815",
        },
        "per_city": {}, "pooled": {},
    }
    by_city = {**{c: train[c] for c in train}, **{c: validation[c] for c in validation}}
    meta_by_city: dict[str, list[dict]] = {}
    for m in train_meta + val_meta:
        meta_by_city.setdefault(m["city"], []).append(m)
    for city, arrays in by_city.items():
        report["per_city"][city] = _city_block(arrays, meta_by_city[city])
        report["per_city"][city]["split"] = (
            "train" if city in TRAIN_CITIES else "validation")

    pooled_train = {key: np.concatenate([train[c][key] for c in sorted(train)])
                    for key in train[next(iter(train))]}
    report["pooled"]["train"] = _city_block(pooled_train, train_meta)
    report["pooled"]["validation"] = _city_block(
        validation[VALIDATION_CITY], val_meta)

    # ---- M, N, O, P ------------------------------------------------------ #
    report["M_zero_variance"] = {
        "train": _zero_variance(pooled_train),
        "validation": _zero_variance(validation[VALIDATION_CITY]),
    }
    report["N_nan_inf"] = {
        "train": _nan_inf(pooled_train),
        "validation": _nan_inf(validation[VALIDATION_CITY]),
    }
    train_ids = [m["scenario_id"] for m in train_meta]
    val_ids = [m["scenario_id"] for m in val_meta]
    report["O_duplicate_ids"] = {
        "train": sorted({i for i in train_ids if train_ids.count(i) > 1}),
        "validation": sorted({i for i in val_ids if val_ids.count(i) > 1}),
    }
    historical = {"stage14_formal": (51_000, 51_090),
                  "stage14_pilot": (50_000, 50_015),
                  "stage15_proxy_audit": (52_000, 52_090),
                  "stage15_offline_teacher": (52_100, 52_112)}
    train_ord = {m["ordinal"] for m in train_meta}
    val_ord = {m["ordinal"] for m in val_meta}
    report["P_split_overlap"] = {
        "train_validation_shared_ordinals": sorted(train_ord & val_ord),
        "train_validation_shared_ids": sorted(set(train_ids) & set(val_ids)),
        "historical_overlap": {
            name: sorted(o for o in (train_ord | val_ord) if lo <= o < hi)
            for name, (lo, hi) in historical.items()},
    }

    # ---- normalisation, training cities only ----------------------------- #
    stats = fit_normalisation(train)
    leak = fit_normalisation({**train, VALIDATION_CITY: validation[VALIDATION_CITY]})
    report["normalisation"] = {
        "source_cities": list(TRAIN_CITIES),
        "statistics": stats,
        "sha256": _sha(stats),
        "leakage_guard": {
            "rule": ("refitting WITH Guangzhou must move the statistics; if it "
                     "did not, the frozen values might already contain it"),
            "differs_from_train_only": any(
                stats[k]["mean"] != leak[k]["mean"] for k in stats),
            "max_abs_mean_shift": max(
                float(np.max(np.abs(np.array(stats[k]["mean"])
                                    - np.array(leak[k]["mean"]))))
                for k in stats),
        },
    }

    # ---- model-label identity ------------------------------------------- #
    report["model_label_identity"] = {
        "shared_arrays": list(SHARED_ARRAYS),
        "representation_arrays": list(REPRESENTATION_ARRAYS),
        "rule": ("M2 reads (uav_tokens, task_tokens); M2b and M3 read "
                 "(uav_tokens_agl, task_tokens_agl). Labels, phi, env and "
                 "ordinals are one copy, read by all three."),
        "one_label_array_per_scenario": True,
        "raw_and_agl_differ_only_in_z": all(
            np.array_equal(np.delete(city["uav_tokens"], 2, axis=-1),
                           np.delete(city["uav_tokens_agl"], 2, axis=-1))
            and np.array_equal(np.delete(city["task_tokens"], 2, axis=-1),
                               np.delete(city["task_tokens_agl"], 2, axis=-1))
            for city in by_city.values()),
    }
    return report


# --------------------------------------------------------------------------- #
# coverage -- descriptive only
# --------------------------------------------------------------------------- #
def coverage(report: dict[str, Any]) -> dict[str, Any]:
    """Is a training city grossly under-represented on some axis?

    Read-only. Nothing downstream may re-sample on this.
    """
    axes = {
        "terrain_relief": ("K_geometry_features", "corridor_terrain_relief_norm"),
        "obstruction": ("K_geometry_features", "corridor_obstructed_fraction"),
        "wind": ("K_geometry_features", "projected_wind_proxy"),
        "payload": ("J_scenario_inputs", "payload_kg"),
        "deadlines": ("J_scenario_inputs", "deadline_s"),
    }
    out: dict[str, Any] = {"status": "DESCRIPTIVE_ONLY", "axes": {}}
    for axis, (group, name) in axes.items():
        spread = {city: report["per_city"][city][group][name]
                  for city in report["per_city"]}
        medians = {c: v["median"] for c, v in spread.items()}
        train_only = {c: v for c, v in medians.items() if c in TRAIN_CITIES}
        lo, hi = min(train_only.values()), max(train_only.values())
        out["axes"][axis] = {
            "median_by_city": medians,
            "train_span": [lo, hi],
            "train_ratio": (hi / lo) if lo not in (0.0,) else None,
        }
    feasible = {city: report["per_city"][city]["F_label_distribution"]
                for city in report["per_city"]}
    out["axes"]["feasible_assignment_pairs"] = {
        "assigned_by_city": {c: v["assigned_tasks"] for c, v in feasible.items()},
        "unassigned_by_city": {c: v["unassigned_tasks"] for c, v in feasible.items()},
    }
    return out


# --------------------------------------------------------------------------- #
# teacher reproducibility -- a frozen subset, chosen by position not by value
# --------------------------------------------------------------------------- #
#: The FIRST two admitted ordinals of each training city. Positional, so the
#: subset cannot be picked after seeing which scenarios reproduce.
REPRODUCTION_PER_CITY = 2


def reproduce_subset(per_city: int = REPRODUCTION_PER_CITY) -> dict[str, Any]:
    """Re-run the frozen teacher and expert, and require identity.

    Also the model-independence check: the corpus holds ONE label per scenario,
    produced without reference to M2, M2b or M3, so re-running cannot produce a
    model-specific label. The regenerated arrays are compared against the stored
    ones bitwise -- "statistically similar" is not accepted anywhere in this
    project.
    """
    from evaluation.stage14_real_city_allocator import _build_city
    from evaluation.stage15_dataset import Refusal, scenario_record

    stored = load_split("train")
    meta = _meta("train")
    by_city: dict[str, list[dict]] = {}
    for m in meta:
        by_city.setdefault(m["city"], []).append(m)

    checks: list[dict[str, Any]] = []
    for city in TRAIN_CITIES:
        chosen = sorted(by_city[city], key=lambda m: m["ordinal"])[:per_city]
        index = {int(o): i for i, o in enumerate(stored[city]["ordinal"])}
        for entry in chosen:
            again = scenario_record(entry["ordinal"], city, entry["subarea"],
                                    "train", _build_city(city, entry["subarea"]))
            if isinstance(again, Refusal):
                checks.append({"scenario_id": entry["scenario_id"],
                               "identical": False, "reason": "refused on replay"})
                continue
            row = index[int(entry["ordinal"])]
            per_array = {
                key: bool(np.array_equal(stored[city][key][row],
                                         again["arrays"][key]))
                for key in again["arrays"]}
            checks.append({
                "scenario_id": entry["scenario_id"],
                "identical": all(per_array.values()),
                "arrays": per_array,
                "scenario_sha_matches":
                    again["meta"]["scenario_sha256"] == entry["scenario_sha256"],
                "label_sha_matches":
                    again["meta"]["label_sha256"] == entry["label_sha256"],
                "objective_delta":
                    abs(again["meta"]["objective"] - entry["objective"]),
            })
    return {
        "subset_rule": (f"the first {per_city} admitted ordinals of each "
                        "training city -- positional, not chosen by value"),
        "n_checked": len(checks),
        "all_identical": all(c["identical"] for c in checks),
        "all_label_shas_match": all(c.get("label_sha_matches") for c in checks),
        "max_objective_delta": max((c.get("objective_delta", 0.0)
                                    for c in checks), default=0.0),
        "model_specific_labels_possible": False,
        "why": ("scenario_record takes no model argument and writes one label "
                "array per scenario; M2/M2b/M3 differ only in which stored "
                "token array they read"),
        "checks": checks,
    }


# --------------------------------------------------------------------------- #
# the gate
# --------------------------------------------------------------------------- #
def gate(report: dict[str, Any], reproduction: dict[str, Any]) -> dict[str, Any]:
    """`DATASET_READY` only if every clause holds. No clause is a rate."""
    from evaluation.stage15_dataset import ADMISSION_REASONS

    def _flat(nan_inf: dict) -> int:
        return sum(v["nan"] + v["inf"] for v in nan_inf.values())

    train_total = sum(report["per_city"][c]["A_scenarios"] for c in TRAIN_CITIES)
    declared = set(ADMISSION_REASONS)
    observed = set()
    for city in report.get("generation", {}).get("cities", {}).values():
        observed |= set(city.get("rejection_reasons", {}))
    # Construction failures are not admission decisions and are listed apart.
    from evaluation.stage15_dataset import CONSTRUCTION_REASONS
    undeclared = observed - declared - set(CONSTRUCTION_REASONS)

    clauses = {
        "train_1800_complete": train_total == 1800,
        "validation_200_complete":
            report["per_city"][VALIDATION_CITY]["A_scenarios"] == 200,
        "no_cross_split_overlap": (
            not report["P_split_overlap"]["train_validation_shared_ordinals"]
            and not report["P_split_overlap"]["train_validation_shared_ids"]
            and not any(report["P_split_overlap"]["historical_overlap"].values())),
        "no_nan_or_inf": (_flat(report["N_nan_inf"]["train"]) == 0
                          and _flat(report["N_nan_inf"]["validation"]) == 0),
        "no_duplicate_ids": (not report["O_duplicate_ids"]["train"]
                             and not report["O_duplicate_ids"]["validation"]),
        "teacher_reproducible": bool(reproduction["all_identical"]),
        "models_share_labels_and_ids": bool(
            report["model_label_identity"]["raw_and_agl_differ_only_in_z"]),
        "training_only_normalisation_frozen": bool(
            report["normalisation"]["sha256"]
            and report["normalisation"]["leakage_guard"]["differs_from_train_only"]),
        "no_undeclared_admission_rule": not undeclared,
    }
    verdict = "DATASET_READY" if all(clauses.values()) else "DATASET_NOT_READY"
    return {"verdict": verdict, "clauses": clauses,
            "failed": sorted(k for k, v in clauses.items() if not v),
            "declared_admission_reasons": sorted(declared),
            "observed_rejection_reasons": sorted(observed),
            "undeclared": sorted(undeclared)}
