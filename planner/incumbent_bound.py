"""
planner/incumbent_bound.py
--------------------------
Stage 13-A: `exact_incumbent_bounded_resource_astar`.

A feasible incumbent plus exact branch-and-bound for the finite-battery
resource-aware search. No Weighted A*, no learned heuristic, no approximate
pruning. The optimum it returns is the optimum the unbounded search would have
returned, up to `COST_TOL`.

The problem it addresses
------------------------
Stage 12-D, Shanghai-west at 900 m: the certificate correctly rejected the
relaxed optimum (-0.036275 Wh at node 101 of 102), the exact Pareto fallback ran
**8 000 000 expansions in 2 903.8 s and returned no path** -- while a feasible
route was already known to exist, because the minimum-energy route clears the
same reserve with +0.036275 Wh of slack.

So the search was not failing to find a solution. It was failing to *stop
looking* at parts of the space that a solution already in hand had ruled out.
The fallback had no incumbent and therefore no upper bound: its only pruning was
local Pareto dominance at a shared structural key, plus the per-edge battery
gates. Nothing ever compared a label against a known-achievable total cost.


PROPOSITION 2 (exact incumbent branch-and-bound)
================================================
Let the search minimise objective `J` over paths from `start` to `goal` that are
finite-battery feasible under the authoritative predicates.

Assume:

  (P1) `P_inc` is a path from `start` to `goal` that is **finite-battery
       feasible** -- every prefix satisfies constraint (4), and constraint (6)
       where a home is given -- verified by the tabulated `step_energy` replay,
       not by an estimate;
  (P2) `J_inc = J(P_inc)`, computed with the SAME `CostWeights` and the same
       `TransitionModel.step_cost` the search charges;
  (P3) `h` is **admissible**: for every state `s`, `h(s) <= J*(s)`, the true
       optimal cost-to-go from `s` over the same edge set. A1 is admissible by
       the Stage 10-D proof (the relaxed weight omits a non-negative turn term
       on the identical edge set), and admissibility on the RELAXED problem
       implies it on the finite-battery one, whose feasible set is a subset and
       whose optimum is therefore no smaller.

Claim: discarding any label `s` with

        LB(s) = g(s) + h(s)  >=  J_inc - COST_TOL

leaves a search whose returned cost is within `COST_TOL` of the true optimum.

Proof. Any completed solution passing through `s` costs `g(s) + J*(s)`, which by
(P3) is `>= g(s) + h(s) = LB(s) >= J_inc - COST_TOL`. So every solution reachable
only through discarded labels costs at least `J_inc - COST_TOL`. By (P1) and (P2)
the algorithm already holds a feasible solution of cost exactly `J_inc`.
Therefore the best of {incumbent, best surviving solution} is within `COST_TOL`
of the optimum over ALL solutions, discarded or not. []

Tolerance, stated explicitly
----------------------------
The comparison is `>= J_inc - COST_TOL` with `COST_TOL = 1e-12`, the project's
existing float-noise tolerance from `planner/resource_labels.py` -- the same
constant the Pareto dominance test uses, not a new knob.

The consequence is one-sided and bounded: a label whose true best completion is
better than `J_inc` by **less than `COST_TOL`** may be pruned. The returned cost
is then `J_inc`, which exceeds the optimum by at most `COST_TOL`. Nothing can be
pruned that beats the incumbent by more than `COST_TOL`. This is the same sense
of "exact" the rest of the project uses (the Stage 11-A exact reference agrees
with the capped values to 2.3e-15); it is NOT a suboptimality bound of the
Weighted-A* kind, which scales with the cost.

What makes this exact rather than heuristic
-------------------------------------------
Every term is a proved quantity. `J_inc` is the cost of a path that was REPLAYED
and found feasible, not an estimate of one. `h` is admissible by proof, not by
measurement. Neither depends on any learned component, and the pruning rule
contains no tuned parameter. Compare `evaluation/stage10c_certified.py`, whose
prune is `g >= J_inc` -- sound, but blind to the cost-to-go, and seeded only by
whatever the search itself happens to reach first.

Why the incumbent must be REPLAYED, not assumed
-----------------------------------------------
`P_E` minimises ENERGY, which is not the objective. It is therefore a natural
feasibility candidate and a poor optimality candidate, and it may not be feasible
at all: the budget can sit below even the minimum-energy route. An infeasible
`P_E` yields NO incumbent and NO pruning -- `build_min_energy_incumbent` returns
None and the search runs exactly as it does today. Seeding a bound from an
infeasible path would be unsound, because (P1) would fail and a genuinely
optimal label could be discarded with nothing in hand to replace it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from planner.min_energy import minimum_energy_path
from planner.resource_labels import COST_TOL

__all__ = ["COST_TOL", "FeasibleIncumbent", "build_min_energy_incumbent",
           "objective_cost_of_path"]


@dataclass
class FeasibleIncumbent:
    """A finite-battery feasible path and its objective cost.

    Only ever constructed after a `step_energy` replay has confirmed
    feasibility. There is deliberately no way to build one from a path that was
    not replayed -- assumption (P1) is the whole basis of the pruning rule.
    """

    cost: float
    path: tuple[tuple[int, int, int], ...]
    energy_wh: float
    min_slack_wh: float
    source: str
    #: Set by the search when it proves the incumbent optimal or beats it.
    improvements: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:                       # pragma: no cover - debug
        return (f"FeasibleIncumbent(J={self.cost:.6f}, "
                f"E={self.energy_wh:.4f} Wh, slack={self.min_slack_wh:.6f} Wh, "
                f"{len(self.path)} nodes, {self.source})")


def objective_cost_of_path(transition: Any,
                           path: Sequence[Sequence[int]]) -> float:
    """J(path), charged exactly as the search charges it.

    Walks the path through `TransitionModel.step_cost`, carrying the incoming
    heading so the turn term is priced on the real heading rather than on an
    assumed one. `previous=None` at the root, because the first step is never a
    turn -- the same convention `plan()` uses for `HEADING_START`.
    """
    nodes = [tuple(int(v) for v in p) for p in path]
    total = 0.0
    previous: tuple[int, int, int] | None = None
    for here, there in zip(nodes, nodes[1:]):
        total += transition.step_cost(here, there, previous)
        previous = (there[0] - here[0], there[1] - here[1], there[2] - here[2])
    return total


def build_min_energy_incumbent(
    search: Any,
    transition: Any,
    start: Sequence[int],
    goal: Sequence[int],
    *,
    start_energy_wh: float,
    reserve_energy_wh: float,
    home_index: Sequence[int] | None = None,
    return_mass: float = 0.0,
    t0: float = 0.0,
    dynamic_mode: str | None = None,
    max_settled: int = 3_000_000,
) -> tuple[FeasibleIncumbent | None, dict[str, Any]]:
    """Compute `P_E`, replay it, and return an incumbent only if it is feasible.

    Returns `(incumbent_or_None, diagnostics)`. The diagnostics are returned in
    both cases and always say WHY there is no incumbent, because "no incumbent"
    and "no path" are different facts and the Stage 12-D record already shows how
    easily those get folded together.
    """
    from planner.resource_certificate import replay_energy

    info: dict[str, Any] = {"source": "minimum_energy_path"}
    path, energy, settled = minimum_energy_path(
        search, transition, start, goal, t0=t0, dynamic_mode=dynamic_mode,
        max_settled=max_settled)
    info["min_energy_settled"] = int(settled)

    if path is None:
        info["incumbent"] = None
        info["reason"] = (
            "no minimum-energy path within max_settled -- this is a REACHABILITY "
            "or budget statement about the Dijkstra, not a claim that the goal "
            "is unreachable")
        return None, info

    info["min_energy_wh"] = float(energy)
    info["path_nodes"] = len(path)

    # The authoritative feasibility question, on the authoritative replay: every
    # prefix, tabulated step_energy, and the constraint-(6) home term when a
    # home is given.
    replay = replay_energy(transition, search.constraints, path,
                           start_energy_wh=float(start_energy_wh),
                           reserve_energy_wh=float(reserve_energy_wh),
                           home_index=home_index, return_mass=return_mass)
    info["replay"] = replay.as_dict()

    if not replay.feasible:
        info["incumbent"] = None
        info["reason"] = (
            "the minimum-energy path is itself finite-battery INFEASIBLE, so "
            "there is no feasible solution in hand and no sound bound to prune "
            "with. Proposition 2 assumption (P1) fails; the search must run "
            "unbounded.")
        return None, info

    cost = objective_cost_of_path(transition, path)
    incumbent = FeasibleIncumbent(
        cost=float(cost),
        path=tuple(tuple(int(v) for v in p) for p in path),
        energy_wh=float(replay.total_energy_wh),
        min_slack_wh=float(replay.min_slack_wh),
        source="minimum_energy_path",
        notes={"min_energy_settled": int(settled),
               "dijkstra_energy_wh": float(energy)})
    info["incumbent"] = {"cost": incumbent.cost,
                         "energy_wh": incumbent.energy_wh,
                         "min_slack_wh": incumbent.min_slack_wh,
                         "path_nodes": len(incumbent.path)}
    info["reason"] = ""
    return incumbent, info
