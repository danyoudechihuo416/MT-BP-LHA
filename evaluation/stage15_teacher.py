"""
evaluation/stage15_teacher.py
-----------------------------
Stage 15 section 7: the frozen expert-label rule for the Stage 15 dataset.

**What changes, and nothing else.** The Stage 7 expert scores a candidate
assignment with a straight-line surrogate. Exactly two of its quantities are
geometry-cost estimates:

* `FeasibilityCheck.energy_out_wh`    -- `edge_energy(start, task, delivery_mass)`
* `FeasibilityCheck.energy_return_wh` -- `edge_energy(task, home, return_mass)`

Both are replaced by an `E_rev`-derived **full-leg** energy. Everything else --
durations, distances, hover energy, the battery formula, the deadline test and
every objective weight -- is untouched.

**Why only energy.** Section 11 measured `E_rev` against realised leg energy at
Spearman 0.9818 / 0.9677 / 0.9765 against the straight-line proxy's 0.6289 /
0.8218 / 0.6305 -- a material gain in all three training cities. It measured A1
against the objective at a gain in *one* city of three, and slightly WORSE than
the free proxy in Shenzhen. So `E_rev` earns its place on the quantity it
bounds, and A1 is not used at all. `E_rev` bounds energy, not time, so the
durations stay exactly as they were.

**The objective is NOT redefined.** `ExpertObjective`'s weights -- `w_energy`
1.0, `w_time` 0.05, `w_balance` 25.0, `w_risk` 50.0, `w_deadline_penalty` 200.0,
`w_infeasible_penalty` 1000.0 -- are the Stage 7 values and are frozen here
before any dataset exists. A better energy estimate changes what
`total_energy_wh` and `battery_risk` MEASURE; it does not change what the expert
is trying to minimise.

**`expert_solver.py` and `assignment.py` are NOT modified.** They are
load-bearing for every published Stage 6 and Stage 7 number, so the teacher is
injected by the Stage 15 generator rather than patched into them. A second
scoring path is forbidden (rule 7) and this is not one: the battery decision
still runs through `Battery.check_feasible` and the terminal stubs still come
from `PathPlanner.terminal_energy_terms`, which is the single Stage 13-C
definition the production planner and the resource certificate both use.

**Vocabulary.** `budget_exhausted` is never `infeasible`, and the teacher cannot
even produce a `budget_exhausted`: `build_reverse_energy` runs to completion
with `budget=None`, so an infinite lookup is a COMPLETED Dijkstra proving no
path exists in the static relaxed graph. If a future protocol ever caps the
table, an incomplete table must be recorded as `budget_exhausted` and must NOT
be read as unreachable. The 400 000 forward cap is untouched and unused here.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

#: Bumped, never edited in place.
TEACHER_VERSION = "stage15.teacher.1"

#: Frozen BEFORE any dataset generation.
TEACHER_PROTOCOL: dict[str, Any] = {
    "version": TEACHER_VERSION,
    "frozen_before": "any Stage 15 dataset generation, any training",
    "replaces": {
        "energy_out_wh": {
            "was": "EnergyModel.edge_energy(start, task.location, delivery_mass, wind)",
            "now": ("full-leg E_rev: lift stub + E_rev(resolved start | goal = "
                    "resolved task, mass = delivery_mass) + drop stub"),
        },
        "energy_return_wh": {
            "was": "EnergyModel.edge_energy(task.location, home_base, return_mass, wind)",
            "now": ("full-leg E_rev: lift stub + E_rev(resolved task | goal = "
                    "resolved home, mass = return_mass) + drop stub"),
        },
    },
    "unchanged_straight_line_quantities": [
        "duration_out_s", "duration_total_s", "distance_out_m",
        "energy_hover_wh (hover is not a geometry cost)",
    ],
    "unchanged_machinery": [
        "Battery.check_feasible -- the battery formula stays in one place",
        "the deadline test arrival <= task.deadline",
        "ExpertObjective weights and ExpertSolver local search",
        "PathPlanner.terminal_energy_terms -- the Stage 13-C single definition",
        "the 400 000 forward expansion cap, which this path never runs",
    ],
    "objective_weights_frozen": {
        "w_energy": 1.0, "w_time": 0.05, "w_balance": 25.0, "w_risk": 50.0,
        "w_deadline_penalty": 200.0, "w_infeasible_penalty": 1000.0,
        "note": ("the Stage 7 values, unchanged. A better energy ESTIMATE is "
                 "not a redefinition of the objective."),
    },
    "why_not_A1": ("section 11 measured A1 at a material gain in 1 of 3 cities "
                   "and slightly WORSE than the free proxy in Shenzhen, for a "
                   "median 6.1-7.6 s per goal. REJECTED for teacher use."),
    "why_not_online": ("E_rev costs a measured 4.57 s per (goal, mass) table "
                       "against a 24.99 ms allocator inference. OFFLINE ONLY; "
                       "it never reaches inference."),
    "dynamic_mode": "swept_mask -- inside RESOURCE_SAFE_DYNAMIC_MODES",
    "table_key": ("(resolved goal voxel, mass) -- step_energy takes only (a, b), "
                  "so minimum energy-to-go is a function of the VOXEL alone at "
                  "fixed mass, and one table serves every start"),
    "vocabulary": {
        "never": "budget_exhausted -> infeasible",
        "unreachable": ("an infinite E_rev lookup from a COMPLETED, uncapped "
                        "Dijkstra proves no path exists in the static relaxed "
                        "graph. Recorded as `unreachable_in_relaxation`."),
        "if_a_budget_is_ever_imposed": ("an incomplete table is "
                                        "`budget_exhausted` and must NOT be "
                                        "read as unreachable"),
    },
    "feasibility_handling": {
        "capacity": "unchanged -- uav.can_carry(task.payload_weight)",
        "battery": ("unchanged formula, better inputs: Battery.check_feasible("
                    "E_out_full + hover, E_return_full, extra_reserve_wh)"),
        "unreachable_task": ("counted in the expert's existing `unassigned` "
                             "term at w_infeasible_penalty 1000.0, and "
                             "recorded separately in the dataset report so the "
                             "count is never confused with a battery refusal"),
        "direction_of_change": ("E_rev >= the straight-line energy, because "
                                "obstacles force detours. The teacher is "
                                "therefore MORE conservative than Stage 7's, "
                                "never less."),
    },
}


def protocol_sha256() -> str:
    blob = json.dumps(TEACHER_PROTOCOL, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


__all__ = ["TEACHER_VERSION", "TEACHER_PROTOCOL", "protocol_sha256",
           "ReverseEnergyCache", "teacher_leg_energy"]


class ReverseEnergyCache:
    """One `E_rev` table per `(resolved goal, mass)`, built at most once.

    The keying is what makes the teacher affordable. `TransitionModel.step_energy`
    takes only `(a, b)`, so minimum energy-to-go depends on the goal voxel and
    the mass and on nothing else -- not the start, not the heading, not the
    remaining battery. Measured on a Shenzhen 600 m scenario: 120 UAV-task pairs
    collapse to **20** outbound tables plus **2** return tables, because the
    fleet shares one empty mass, and each table costs a measured 4.57 s.
    """

    def __init__(self, planner: Any, *, dynamic_mode: str = "swept_mask",
                 t0: float = 0.0) -> None:
        self.planner = planner
        self.dynamic_mode = str(dynamic_mode)
        self.t0 = float(t0)
        self._tables: dict[tuple[tuple[int, int, int], int], Any] = {}
        self.builds = 0
        self.build_seconds = 0.0

    def resolve(self, world: Sequence[float]) -> tuple[int, int, int] | None:
        """The voxel the SEARCH would use, under the search's own dynamic view.

        Installing the view first is the Stage 11-C1R ordering rule: a table
        built for a voxel resolved under a stale view is not a bound on the leg
        the planner will actually fly.
        """
        self.planner.search.prepare_dynamic(self.t0, self.dynamic_mode)
        resolved = self.planner.search._resolve(world, snap=True, t=self.t0)
        return None if resolved is None else tuple(int(v) for v in resolved)

    def table(self, goal: tuple[int, int, int], mass: float) -> Any:
        import time

        from planner.energy_bound import build_reverse_energy

        key = (goal, int(round(float(mass) * 1e6)))
        table = self._tables.get(key)
        if table is None:
            started = time.perf_counter()
            table = build_reverse_energy(
                self.planner.search,
                self.planner.search.transition_model(float(mass), True),
                goal, mass=float(mass), dynamic_mode=self.dynamic_mode,
                t0=self.t0)
            self.build_seconds += time.perf_counter() - started
            self.builds += 1
            self._tables[key] = table
        return table


def teacher_leg_energy(cache: ReverseEnergyCache, origin: Sequence[float],
                       target: Sequence[float], *, mass: float, carrying: bool,
                       home: Sequence[float] | None = None,
                       empty_mass: float | None = None) -> dict[str, Any]:
    """Full-leg minimum energy for one leg, or an explicit unreachable record.

    `E_full = lift_stub + E_rev(resolved start) + drop_stub`, with the stubs
    taken from `PathPlanner.terminal_energy_terms` -- the Stage 13-C single
    definition, so the teacher and the production planner cannot drift onto
    different terminal semantics.
    """
    goal = cache.resolve(target)
    start = cache.resolve(origin)
    if goal is None or start is None:
        return {"status": "terminal_unresolvable", "energy_wh": None,
                "goal": goal, "start": start}

    lift, drop, _extra = cache.planner.terminal_energy_terms(
        origin, target, float(mass), bool(carrying), home, empty_mass,
        cache.t0)
    interior = float(cache.table(goal, mass).lookup(start))
    if math.isinf(interior):
        # A COMPLETED, uncapped Dijkstra. This is a proof, not a timeout, and
        # the field name says which of the two it is.
        return {"status": "unreachable_in_relaxation", "energy_wh": None,
                "goal": goal, "start": start}
    return {"status": "reachable",
            "energy_wh": float(lift) + interior + float(drop),
            "interior_wh": interior, "lift_stub_wh": float(lift),
            "drop_stub_wh": float(drop), "goal": goal, "start": start}
